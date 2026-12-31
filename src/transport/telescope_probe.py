import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
torch.set_num_threads(4)

MODEL_ID = "HuggingFaceTB/SmolLM-135M"
print(f"Loading {MODEL_ID} ...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float32, attn_implementation="eager")
model.eval()
cfg = model.config
L, D = cfg.num_hidden_layers, cfg.hidden_size
H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
HD = D // H
REP = H // KV
layers = model.model.layers
EPS = cfg.rms_norm_eps

W = {}
for l in range(L):
    la = layers[l]
    W[l] = {
        "g1": la.input_layernorm.weight.detach().numpy().astype(np.float64),
        "g2": la.post_attention_layernorm.weight.detach().numpy().astype(np.float64),
        "Wv": la.self_attn.v_proj.weight.detach().numpy().astype(np.float64),
        "Wo": la.self_attn.o_proj.weight.detach().numpy().astype(np.float64),
        "Wg": la.mlp.gate_proj.weight.detach().numpy().astype(np.float64),
        "Wu": la.mlp.up_proj.weight.detach().numpy().astype(np.float64),
        "Wd": la.mlp.down_proj.weight.detach().numpy().astype(np.float64),
    }
gamma_final = model.model.norm.weight.detach().numpy().astype(np.float64)
W_U = model.lm_head.weight.detach().numpy().astype(np.float64)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -60, 60)))


def rms_scale(X):
    return 1.0 / np.sqrt(np.mean(X ** 2, axis=1, keepdims=True) + EPS)


mid_capture = {}
last_capture = {}
handles = []
for l in range(L):
    def make_pre(idx):
        def hook(mod, args, kwargs):
            hs = args[0] if args else kwargs["hidden_states"]
            mid_capture[idx] = hs.detach()[0].numpy().astype(np.float64).copy()
        return hook
    handles.append(layers[l].post_attention_layernorm.register_forward_pre_hook(make_pre(l), with_kwargs=True))


def make_post29(mod, args, output):
    o = output[0] if isinstance(output, tuple) else output
    last_capture["x"] = o.detach()[0].numpy().astype(np.float64).copy()


handles.append(layers[L - 1].register_forward_hook(make_post29))


def freeze(text):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(ids, output_hidden_states=True, output_attentions=True)
    hs = [h.detach()[0].numpy().astype(np.float64) for h in out.hidden_states]
    attns = [a.detach()[0].numpy().astype(np.float64) for a in out.attentions]
    cap = {"E": hs[0].copy(), "tokens": tok.convert_ids_to_tokens(ids[0].tolist()), "layers": []}
    for l in range(L):
        Xin, Ymid = hs[l], mid_capture[l]
        c1, c2 = rms_scale(Xin), rms_scale(Ymid)
        Yn = Ymid * (c2 * W[l]["g2"][None, :])
        g = silu(Yn @ W[l]["Wg"].T)
        cap["layers"].append({"c1": c1, "c2": c2, "A": attns[l], "g": g})
    cap["cfinal"] = rms_scale(last_capture["x"])
    cap["logits_true"] = out.logits[0].detach().numpy().astype(np.float64)
    return cap


def fast_margin(layers_cap, cfinal, S, u_diff):
    """Margin (final token, direction u_diff) of frozen-Gamma transport applied to S."""
    X = S
    for l in range(L):
        lc = layers_cap[l]
        Xn = X * (lc["c1"] * W[l]["g1"][None, :])
        V = Xn @ W[l]["Wv"].T                                   # [T, KV*HD]
        V = V.reshape(X.shape[0], KV, HD)
        V = np.repeat(V, REP, axis=1).transpose(1, 0, 2)       # [H, T, HD]
        attn = np.matmul(lc["A"], V).transpose(1, 0, 2).reshape(X.shape[0], D)
        attn_out = attn @ W[l]["Wo"].T
        Y = X + attn_out
        Yn = Y * (lc["c2"] * W[l]["g2"][None, :])
        X = Y + ((Yn @ W[l]["Wu"].T) * lc["g"]) @ W[l]["Wd"].T
    vfinal = cfinal[-1, 0] * gamma_final * u_diff
    return float(vfinal @ X[-1])


COMPONENTS = [(l, t) for l in range(L) for t in ("c1", "A", "c2", "g")] + [("final", "cfinal")]


def hybrid_layers(cap1, cap2, switched):
    """layers list + cfinal with components in `switched` taken from cap2."""
    layers_cap = []
    for l in range(L):
        d = {}
        for t in ("c1", "A", "c2", "g"):
            d[t] = cap2["layers"][l][t] if (l, t) in switched else cap1["layers"][l][t]
        layers_cap.append(d)
    cfinal = cap2["cfinal"] if ("final", "cfinal") in switched else cap1["cfinal"]
    return layers_cap, cfinal


def telescope(cap1, cap2, S, u_diff):
    # F(T) = margin of T(S); control term = 0.5*(F2-F1); increments halved.
    results_orders = []
    for order in (COMPONENTS, list(reversed(COMPONENTS))):
        switched = set()
        lc_, cf_ = hybrid_layers(cap1, cap2, switched)
        prev = fast_margin(lc_, cf_, S, u_diff)
        inc = {}
        for comp in order:
            switched.add(comp)
            lc_, cf_ = hybrid_layers(cap1, cap2, switched)
            cur = fast_margin(lc_, cf_, S, u_diff)
            inc[comp] = cur - prev
            prev = cur
        results_orders.append(inc)
    contrib = {}
    for comp in COMPONENTS:
        contrib[comp] = 0.5 * 0.5 * (results_orders[0][comp] + results_orders[1][comp])
    return contrib


TOPICS = [
    {"name": "capital", "sentA": "The capital of France is Paris", "sentB": "The capital of France is Berlin",
     "tail": "Therefore, the capital of France is", "entA": "Paris", "entB": "Berlin"},
    {"name": "sky", "sentA": "The sky is blue on a clear day", "sentB": "The sky is green on a clear day",
     "tail": "Therefore, the sky is", "entA": "blue", "entB": "green"},
    {"name": "earth", "sentA": "The earth is round", "sentB": "The earth is flat",
     "tail": "Therefore, the earth is", "entA": "round", "entB": "flat"},
    {"name": "ice", "sentA": "Ice is cold to the touch", "sentB": "Ice is hot to the touch",
     "tail": "Therefore, ice is", "entA": "cold", "entB": "hot"},
    {"name": "cats", "sentA": "Cats are mammals", "sentB": "Cats are reptiles",
     "tail": "Therefore, cats are", "entA": "mammals", "entB": "reptiles"},
    {"name": "fire", "sentA": "Fire is hot", "sentB": "Fire is cold",
     "tail": "Therefore, fire is", "entA": "hot", "entB": "cold"},
    {"name": "sun", "sentA": "The sun rises in the east", "sentB": "The sun rises in the west",
     "tail": "Therefore, the sun rises in the", "entA": "east", "entB": "west"},
    {"name": "math", "sentA": "Two plus two equals four", "sentB": "Two plus two equals seven",
     "tail": "Therefore, two plus two equals", "entA": "four", "entB": "seven"},
]

results = {"topics": {}}
signatures = {}
t_start = time.perf_counter()
for t in TOPICS:
    P1 = f"{t['sentA']}. {t['sentA']}. {t['tail']}"
    P2 = f"{t['sentA']}. {t['sentB']}. {t['tail']}"
    cap1, cap2 = freeze(P1), freeze(P2)
    assert cap1["E"].shape == cap2["E"].shape, t["name"]
    idA = tok(" " + t["entA"], add_special_tokens=False).input_ids
    idB = tok(" " + t["entB"], add_special_tokens=False).input_ids
    assert len(idA) == len(idB) == 1, (t["name"], idA, idB)
    u_diff = (W_U[idB[0]] - W_U[idA[0]]).astype(np.float64)
    S = cap1["E"] + cap2["E"]
    D_ = cap2["E"] - cap1["E"]
    m1 = fast_margin(cap1["layers"], cap1["cfinal"], cap1["E"], u_diff)
    m2 = fast_margin(cap2["layers"], cap2["cfinal"], cap2["E"], u_diff)
    value = 0.5 * (fast_margin(cap1["layers"], cap1["cfinal"], D_, u_diff) +
                   fast_margin(cap2["layers"], cap2["cfinal"], D_, u_diff))
    F1 = fast_margin(cap1["layers"], cap1["cfinal"], S, u_diff)
    F2 = fast_margin(cap2["layers"], cap2["cfinal"], S, u_diff)
    control = 0.5 * (F2 - F1)
    tt = time.perf_counter()
    contrib = telescope(cap1, cap2, S, u_diff)
    tele_sum = float(sum(contrib.values()))
    per_layer = [float(sum(contrib[(l, ty)] for ty in ("c1", "A", "c2", "g"))) for l in range(L)]
    per_type = {ty: float(sum(contrib[(l, ty)] for l in range(L))) for ty in ("c1", "A", "c2", "g")}
    per_type["cfinal"] = float(contrib[("final", "cfinal")])
    top_comp = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:10]
    signatures[t["name"]] = per_layer
    results["topics"][t["name"]] = {
        "margin1": m1, "margin2": m2, "margin_change": m2 - m1,
        "value_term": value, "control_term": control,
        "telescope_sum": tele_sum, "telescope_residual": tele_sum - control,
        "control_fraction": control / (m2 - m1) if abs(m2 - m1) > 1e-9 else None,
        "per_layer_control": per_layer, "per_type_control": per_type,
        "top_components": [{"layer": str(c[0]), "type": c[1], "contrib": float(v)} for c, v in top_comp],
    }
    print(f"{t['name']:8s} dm={m2-m1:+.3f} value={value:+.3f} control={control:+.3f} "
          f"telescope_resid={tele_sum-control:+.2e} types=" +
          " ".join(f"{k}={v:+.3f}" for k, v in per_type.items()) +
          f" | telescope {time.perf_counter()-tt:.1f}s", flush=True)

print(f"\ntotal elapsed {time.perf_counter()-t_start:.1f}s", flush=True)

# signature comparisons
names = list(signatures.keys())
sig_mat = np.array([signatures[n] for n in names])
cos = sig_mat @ sig_mat.T / (np.linalg.norm(sig_mat, axis=1, keepdims=True) @
                             np.linalg.norm(sig_mat, axis=1, keepdims=True).T)
results["signature_cosine"] = {names[i]: {names[j]: float(cos[i, j]) for j in range(len(names))}
                               for i in range(len(names))}
print("\nper-layer control contributions (selected layers):", flush=True)
sel = [9, 14, 17, 18, 19, 21, 23, 25, 29]
for n in names:
    print(f"{n:8s} " + " ".join(f"L{l}={signatures[n][l]:+.3f}" for l in sel), flush=True)
i_cap, i_earth = names.index("capital"), names.index("earth")
print(f"\ncosine(capital, earth) = {cos[i_cap, i_earth]:.3f}", flush=True)
print(f"mean pairwise cosine (excl diag) = {float((cos.sum() - np.trace(cos)) / (len(names)*(len(names)-1))):.3f}", flush=True)
for n in ["capital", "earth"]:
    pl = signatures[n]
    top = np.argsort(-np.abs(pl))[:5]
    print(f"{n} top layers: " + ", ".join(f"L{int(x)}={pl[x]:+.3f}" for x in top), flush=True)
results["signature_summary"] = {"capital_earth_cosine": float(cos[i_cap, i_earth])}

for h in handles:
    h.remove()
with open("telescope_results.json", "w") as f:
    json.dump(results, f, indent=1)
print("\nSaved telescope_results.json", flush=True)
