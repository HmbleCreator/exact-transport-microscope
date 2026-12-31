import json
import sys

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
print(f"L={L} D={D} H={H} KV={KV} HD={HD} d_ff={cfg.intermediate_size} eps={EPS} "
      f"tied={model.config.tie_word_embeddings}", flush=True)

W = {}
for l in range(L):
    la = layers[l]
    W[l] = {
        "g1": la.input_layernorm.weight.detach().numpy().astype(np.float64),
        "g2": la.post_attention_layernorm.weight.detach().numpy().astype(np.float64),
        "Wv": la.self_attn.v_proj.weight.detach().numpy().astype(np.float64),
        "Wo": la.self_attn.o_proj.weight.detach().numpy().astype(np.float64),
        "Wg": la.mlp.gate_proj.weight.detach().numpy().astype(np.float64),   # [dff, D]
        "Wu": la.mlp.up_proj.weight.detach().numpy().astype(np.float64),     # [dff, D]
        "Wd": la.mlp.down_proj.weight.detach().numpy().astype(np.float64),   # [D, dff]
    }
gamma_final = model.model.norm.weight.detach().numpy().astype(np.float64)
W_U = model.lm_head.weight.detach().numpy().astype(np.float64)
emb_weight = model.model.embed_tokens.weight.detach().numpy().astype(np.float64)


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
    """One real forward; record Gamma(x) = {c1, c2, c_final, A, g} per layer."""
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(ids, output_hidden_states=True, output_attentions=True)
    hs = [h.detach()[0].numpy().astype(np.float64) for h in out.hidden_states]
    attns = [a.detach()[0].numpy().astype(np.float64) for a in out.attentions]
    E = hs[0].copy()
    cap = {"E": E, "tokens": tok.convert_ids_to_tokens(ids[0].tolist()),
           "ids": ids[0].tolist(), "layers": []}
    for l in range(L):
        Xin = hs[l]
        Ymid = mid_capture[l]
        c1 = rms_scale(Xin)
        c2 = rms_scale(Ymid)
        Xn = Xin * (c1 * W[l]["g1"][None, :])
        Yn = Ymid * (c2 * W[l]["g2"][None, :])
        g = silu(Yn @ W[l]["Wg"].T)
        cap["layers"].append({"c1": c1, "c2": c2, "A": attns[l], "g": g,
                              "Xin": Xin, "Ymid": Ymid})
    Zfin = last_capture["x"]
    cap["cfinal"] = rms_scale(Zfin)
    cap["Zfinal_true"] = Zfin
    cap["logits_true"] = out.logits[0].detach().numpy().astype(np.float64)
    return cap


def linear_transport(cap):
    """Recompute logits using ONLY frozen Gamma + linear maps (float64)."""
    X = cap["E"].copy()
    for l in range(L):
        lc = cap["layers"][l]
        Xn = X * (lc["c1"] * W[l]["g1"][None, :])
        attn_out = np.zeros_like(X)
        for h in range(H):
            kv = h // REP
            Vh = Xn @ W[l]["Wv"][kv * HD:(kv + 1) * HD].T
            Oh = W[l]["Wo"][:, h * HD:(h + 1) * HD]
            attn_out += (lc["A"][h] @ Vh) @ Oh.T
        Y = X + attn_out
        Yn = Y * (lc["c2"] * W[l]["g2"][None, :])
        mlp_out = ((Yn @ W[l]["Wu"].T) * lc["g"]) @ W[l]["Wd"].T
        X = Y + mlp_out
    Xn = X * (cap["cfinal"] * gamma_final[None, :])
    logits = Xn @ W_U.T
    return logits, X


def pullback(cap, Gfinal):
    """Given adjoint at final residual (post layer L-1), propagate to E.
    Returns exact additive decomposition of the scalar Gfinal . Zfinal."""
    lc_last = cap["layers"][-1]
    contribs = []
    neuron_top = []
    Gz = Gfinal.copy()
    GX_at = {}
    for l in reversed(range(L)):
        lc = cap["layers"][l]
        Yn = lc["Ymid"] * (lc["c2"] * W[l]["g2"][None, :])
        gated = (Yn @ W[l]["Wu"].T) * lc["g"]                       # [T, dff]
        GWd = Gz @ W[l]["Wd"]                                       # [T, dff]
        per_tk = GWd * gated
        neuron_agg = per_tk.sum(axis=0)
        contribs.append({"layer": l, "mlp_total": float(per_tk.sum()),
                         "neuron_agg": neuron_agg})
        t_star, k_star = np.unravel_index(np.argmax(np.abs(per_tk)), per_tk.shape)
        neuron_top.append({"layer": l, "t": int(t_star), "k": int(k_star),
                           "contrib": float(per_tk[t_star, k_star])})
        GY = Gz + ((GWd * lc["g"]) @ W[l]["Wu"]) * (lc["c2"] * W[l]["g2"][None, :])
        # attention branch
        Xn = lc["Xin"] * (lc["c1"] * W[l]["g1"][None, :])
        head_contribs = []
        GXn = np.zeros_like(GY)
        for h in range(H):
            kv = h // REP
            Oh = W[l]["Wo"][:, h * HD:(h + 1) * HD]
            Vh = Xn @ W[l]["Wv"][kv * HD:(kv + 1) * HD].T
            head_out = (lc["A"][h] @ Vh) @ Oh.T
            head_contribs.append(float(np.sum(GY * head_out)))
            GXn += (lc["A"][h].T @ (GY @ Oh)) @ W[l]["Wv"][kv * HD:(kv + 1) * HD]
        contribs[-1]["head_contribs"] = head_contribs
        contribs[-1]["attn_total"] = float(sum(head_contribs))
        GX = GY + GXn * (lc["c1"] * W[l]["g1"][None, :])
        GX_at[l] = GX
        Gz = GX
    emb_contrib = np.sum(Gz * cap["E"], axis=1)
    return {"emb_contrib": emb_contrib, "contribs": contribs, "neuron_top": neuron_top,
            "GX0": Gz, "GX_at": GX_at}


def pullback_mid(cap, GY, l_target):
    """Adjoint at Ymid of layer l_target -> back through layers < l_target to E.
    Returns (token contributions to the scalar, GX0)."""
    Gz = GY.copy()
    total = 0.0
    # first: through attn branch of layer l_target itself
    lc = cap["layers"][l_target]
    Xn = lc["Xin"] * (lc["c1"] * W[l_target]["g1"][None, :])
    GXn = np.zeros_like(Gz)
    for h in range(H):
        kv = h // REP
        Oh = W[l_target]["Wo"][:, h * HD:(h + 1) * HD]
        GXn += (lc["A"][h].T @ (Gz @ Oh)) @ W[l_target]["Wv"][kv * HD:(kv + 1) * HD]
    Gz = Gz + GXn * (lc["c1"] * W[l_target]["g1"][None, :])
    for l in reversed(range(l_target)):
        lc = cap["layers"][l]
        Yn = lc["Ymid"] * (lc["c2"] * W[l]["g2"][None, :])
        GWd = Gz @ W[l]["Wd"]
        GYl = Gz + ((GWd * lc["g"]) @ W[l]["Wu"]) * (lc["c2"] * W[l]["g2"][None, :])
        GXn = np.zeros_like(GYl)
        for h in range(H):
            kv = h // REP
            Oh = W[l]["Wo"][:, h * HD:(h + 1) * HD]
            GXn += (lc["A"][h].T @ (GYl @ Oh)) @ W[l]["Wv"][kv * HD:(kv + 1) * HD]
        Gz = GYl + GXn * (lc["c1"] * W[l]["g1"][None, :])
    tok_contrib = np.sum(Gz * cap["E"], axis=1)
    return tok_contrib, Gz


results = {}

# ============================================================
# PART 1: exact reconstruction check on several prompts
# ============================================================
print("\n=== PART 1: frozen-Gamma linear reconstruction ===", flush=True)
TEST_PROMPTS = [
    "The capital of France is Paris.",
    "The capital of France is Paris. However, the capital of France is Berlin. Therefore, the capital of France is",
    "The sky is blue on a clear day. In fact, the sky is green on a clear day.",
    "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
    "Two plus two equals four. Two plus two equals seven. Therefore, two plus two equals",
]
recon_rows = []
caps = {}
for text in TEST_PROMPTS:
    cap = freeze(text)
    caps[text] = cap
    logits_rec, Zrec = linear_transport(cap)
    d = np.abs(logits_rec - cap["logits_true"])
    rel = float(np.linalg.norm(logits_rec - cap["logits_true"]) / np.linalg.norm(cap["logits_true"]))
    zrel = float(np.linalg.norm(Zrec - cap["Zfinal_true"]) / np.linalg.norm(cap["Zfinal_true"]))
    row = {"prompt": text, "max_abs_logit_diff": float(d.max()), "mean_abs_logit_diff": float(d.mean()),
           "rel_err_logits": rel, "rel_err_final_residual": zrel}
    recon_rows.append(row)
    print(f"max|dlogit|={d.max():.2e} mean|dlogit|={d.mean():.2e} rel={rel:.2e} resid_rel={zrel:.2e} | {text[:60]}...", flush=True)
results["reconstruction"] = recon_rows

# ============================================================
# PART 2: value-channel pullback of the Berlin-Paris margin
# ============================================================
CONTRA = ("The capital of France is Paris. However, the capital of France is Berlin. "
          "Therefore, the capital of France is")
CONSIST = ("The capital of France is Paris. Everyone agrees that the capital of France is Paris. "
           "Therefore, the capital of France is")
SINGLE = "The capital of France is Berlin. Therefore, the capital of France is"
for nm, tx in [("contra", CONTRA), ("consist", CONSIST), ("single", SINGLE)]:
    if tx not in caps:
        caps[tx] = freeze(tx)

idA = tok(" Paris", add_special_tokens=False).input_ids
idB = tok(" Berlin", add_special_tokens=False).input_ids
assert len(idA) == len(idB) == 1
idA, idB = idA[0], idB[0]
u_diff = (W_U[idB] - W_U[idA]).astype(np.float64)


def margin_pullback(text, label):
    cap = caps[text]
    T = cap["E"].shape[0]
    logits_rec, Zrec = linear_transport(cap)
    margin = float(logits_rec[-1, idB] - logits_rec[-1, idA])
    margin_true = float(cap["logits_true"][-1, idB] - cap["logits_true"][-1, idA])
    Gfinal = np.zeros_like(Zrec)
    Gfinal[-1] = cap["cfinal"][-1, 0] * gamma_final * u_diff
    pb = pullback(cap, Gfinal)
    # Scheme A (full pullback): GX0 . E alone equals the margin exactly.
    emb_sum = float(pb["emb_contrib"].sum())
    resid_emb = margin - emb_sum
    # Scheme B (direct residual decomposition): with adjoint v=Gfinal fixed,
    # margin = v.E + sum_l v.AttnOut_l + sum_l v.MlpOut_l  (residual telescoping).
    # NOTE: GY-based "total effects" do NOT sum with Scheme A (cross-path terms
    # would double count) - they are used only to RANK neurons for Part 3.
    direct_emb = float(np.sum(Gfinal * cap["E"]))
    direct_heads = []   # (contrib, layer, head)
    direct_neurons = []  # (contrib, layer, k)
    per_layer_direct = []
    for l in range(L):
        lc = cap["layers"][l]
        Xn = lc["Xin"] * (lc["c1"] * W[l]["g1"][None, :])
        attn_d = 0.0
        for h in range(H):
            kv = h // REP
            Oh = W[l]["Wo"][:, h * HD:(h + 1) * HD]
            Vh = Xn @ W[l]["Wv"][kv * HD:(kv + 1) * HD].T
            head_out = (lc["A"][h] @ Vh) @ Oh.T
            v_h = float(np.sum(Gfinal * head_out))
            direct_heads.append((v_h, l, h))
            attn_d += v_h
        Yn = lc["Ymid"] * (lc["c2"] * W[l]["g2"][None, :])
        gated = (Yn @ W[l]["Wu"].T) * lc["g"]
        neur_d = (Gfinal @ W[l]["Wd"]) * gated          # [T, dff], only last row via Gfinal
        neur_agg_d = neur_d.sum(axis=0)
        kbest = int(np.argmax(np.abs(neur_agg_d)))
        direct_neurons.append((float(neur_agg_d[kbest]), l, kbest))
        per_layer_direct.append({"layer": l, "attn_direct": float(attn_d),
                                 "mlp_direct": float(neur_agg_d.sum())})
    direct_attn_sum = float(sum(v for v, _, _ in direct_heads))
    direct_mlp_sum = float(sum(p["mlp_direct"] for p in per_layer_direct))
    resid_direct = margin - (direct_emb + direct_attn_sum + direct_mlp_sum)
    direct_heads_sorted = sorted(direct_heads, key=lambda z: -abs(z[0]))
    direct_neurons_sorted = sorted(direct_neurons, key=lambda z: -abs(z[0]))
    print(f"\n--- {label} margin(B-A): true {margin_true:+.4f} recon {margin:+.4f}", flush=True)
    print(f"Scheme A full-pullback tokens sum = {emb_sum:+.4f} | residual {resid_emb:+.2e}", flush=True)
    print(f"Scheme B direct: emb {direct_emb:+.4f} + attn {direct_attn_sum:+.4f} + mlp {direct_mlp_sum:+.4f} "
          f"| residual {resid_direct:+.2e}", flush=True)
    print("top heads (direct v.AttnOut):", flush=True)
    for v, l, h in direct_heads_sorted[:8]:
        print(f"  L{l}H{h} {v:+.4f}", flush=True)
    print("top MLP neurons (direct, per-layer best):", flush=True)
    for v, l, k in direct_neurons_sorted[:8]:
        print(f"  L{l} neuron {k} {v:+.4f}", flush=True)
    print("token contributions (full pullback GX0.E_j):", flush=True)
    for j, tk in enumerate(cap["tokens"]):
        print(f"  tok{j:2d} {tk!r} {pb['emb_contrib'][j]:+.4f}", flush=True)
    print("per-layer direct totals:", flush=True)
    for p in per_layer_direct:
        print(f"  L{p['layer']:2d} attn {p['attn_direct']:+.4f} mlp {p['mlp_direct']:+.4f}", flush=True)
    return {"label": label, "margin_true": margin_true, "margin_recon": margin,
            "emb_pullback_sum": emb_sum, "emb_pullback_residual": float(resid_emb),
            "direct_emb": direct_emb, "direct_attn_sum": direct_attn_sum,
            "direct_mlp_sum": direct_mlp_sum, "direct_residual": float(resid_direct),
            "top_heads_direct": [{"contrib": float(v), "layer": int(l), "head": int(h)} for v, l, h in direct_heads_sorted[:15]],
            "top_neurons_direct": [{"contrib": float(v), "layer": int(l), "k": int(k)} for v, l, k in direct_neurons_sorted[:15]],
            "token_contribs": [float(x) for x in pb["emb_contrib"]],
            "tokens": cap["tokens"],
            "per_layer_direct": per_layer_direct,
            "_pb": pb, "_cap": cap}


mc = margin_pullback(CONTRA, "contradiction")
mk = margin_pullback(CONSIST, "consistent")
ms = margin_pullback(SINGLE, "single_mention")
for m in (mc, mk, ms):
    m.pop("_pb"); m.pop("_cap")
results["margin_contra"] = mc
results["margin_consit"] = mk
results["margin_single"] = ms

# ============================================================
# PART 3: control channel - why did the top neuron fire?
# ============================================================
print("\n=== PART 3: control channel pullback through top neuron gate ===", flush=True)
rcont = margin_pullback(CONTRA, "contradiction (recompute for control)")
pb = rcont["_pb"]; cap = rcont["_cap"]
# global top per-token neuron contribution
best = None
for c in pb["contribs"]:
    pass
# recompute per-token matrices from stored neuron_top candidates: take best over neuron_top list entries is per-layer argmax over (t,k)
cand = max(pb["neuron_top"], key=lambda z: abs(z["contrib"]))
l_star, t_star, k_star = cand["layer"], cand["t"], cand["k"]
print(f"top neuron: layer {l_star} token_pos {t_star} ({cap['tokens'][t_star]!r}) neuron {k_star} contrib {cand['contrib']:+.4f}", flush=True)
lc = cap["layers"][l_star]
Yn_star = lc["Ymid"][t_star] * (lc["c2"][t_star, 0] * W[l_star]["g2"])
a_star = float(Yn_star @ W[l_star]["Wg"][k_star])
g_star = float(silu(np.array([a_star]))[0])
print(f"gate pre-activation a* = {a_star:+.4f}  SiLU(a*) = {g_star:+.4f}", flush=True)
GY = np.zeros_like(cap["E"])
GY[t_star] = lc["c2"][t_star, 0] * W[l_star]["g2"] * W[l_star]["Wg"][k_star]
tok_contrib, _ = pullback_mid(cap, GY, l_star)
print("exact decomposition of a* by input token (through layers < l*):", flush=True)
for j, tk in enumerate(cap["tokens"]):
    print(f"  tok{j:2d} {tk!r} {tok_contrib[j]:+.4f}", flush=True)
print(f"sum token contribs = {tok_contrib.sum():+.4f} vs a* = {a_star:+.4f} | residual {tok_contrib.sum()-a_star:+.2e}", flush=True)
results["control_channel"] = {
    "layer": int(l_star), "token_pos": int(t_star), "token": cap["tokens"][t_star],
    "neuron": int(k_star), "margin_contrib": float(cand["contrib"]),
    "gate_preactivation": a_star, "silu_gate": g_star,
    "token_contribs_to_gate": [float(x) for x in tok_contrib],
    "tokens": cap["tokens"],
    "conservation_residual": float(tok_contrib.sum() - a_star)}

# ============================================================
# PART 4 (bonus): Gamma distance across regimes (atlas sketch)
# ============================================================
print("\n=== PART 4: Gamma distances (capital, 3 regimes) ===", flush=True)


def gamma_vec(cap):
    # prompts have different T: compare token-mean-pooled gate vectors per layer
    return np.concatenate([lc["g"].mean(axis=0) for lc in cap["layers"]])


def cosdist(a, b):
    return float(1.0 - (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


gc, gk, gs = gamma_vec(caps[CONTRA]), gamma_vec(caps[CONSIST]), gamma_vec(caps[SINGLE])
# SiLU gate sign-flip rate (island switch) per pair
def flip_rate(ca, cb):
    fa = np.concatenate([lc["g"].mean(axis=0) > 0 for lc in ca["layers"]])
    fb = np.concatenate([lc["g"].mean(axis=0) > 0 for lc in cb["layers"]])
    return float(np.mean(fa != fb))


atlas = {"contra_vs_consist_cosdist_g": cosdist(gc, gk), "contra_vs_single_cosdist_g": cosdist(gc, gs),
         "consist_vs_single_cosdist_g": cosdist(gk, gs),
         "contra_vs_consist_gate_flip_frac": flip_rate(caps[CONTRA], caps[CONSIST]),
         "contra_vs_single_gate_flip_frac": flip_rate(caps[CONTRA], caps[SINGLE])}
print(atlas, flush=True)
results["atlas_gamma_distances"] = atlas

for h in handles:
    h.remove()
with open("exact_transport_results.json", "w") as f:
    json.dump(results, f, indent=1)
print("\nSaved exact_transport_results.json", flush=True)
