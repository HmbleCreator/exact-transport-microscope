import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
torch.set_num_threads(4)
rng = np.random.default_rng(123)

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "transport"))
from probe_texts import TRAIN_TEXTS, TEST_TEXTS

MODEL_ID = "HuggingFaceTB/SmolLM-135M"
print(f"Loading {MODEL_ID} ...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, attn_implementation="eager")
model.eval()
cfg = model.config
L, D = cfg.num_hidden_layers, cfg.hidden_size
H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
HD = D // H
REP = H // KV
layers = model.model.layers
results = {"config": {"L": L, "D": D, "H": H, "KV": KV, "HD": HD}}


def unit_norm(X, eps=1e-6):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


def rel_err(Y, P):
    return float(np.linalg.norm(Y - P) / np.linalg.norm(Y))


def delta_rel_err(X_in, Y_true, Y_pred):
    return float(np.linalg.norm(Y_true - Y_pred) / (np.linalg.norm(Y_true - X_in) + 1e-12))


KEEP = [0, 4, 11, 15, 18, 29]


def collect_kept(texts):
    """h_in and hooked-free h_out(=next layer input, except use hs[l+1] only
    for l<29; for l=29 use a post-hook). Returns per-kept-layer arrays + offsets."""
    out29 = {}

    def post29(mod, args, output):
        o = output[0] if isinstance(output, tuple) else output
        out29["x"] = o.detach()[0].numpy().copy()

    handles = [layers[29].register_forward_hook(post29)]
    store = {l: {"in": [], "out": []} for l in KEEP}
    lens = []
    for text in texts:
        ids = tok(text, return_tensors="pt").input_ids
        lens.append(ids.shape[1])
        with torch.no_grad():
            out = model(ids, output_hidden_states=True)
        hs = out.hidden_states
        for l in KEEP:
            store[l]["in"].append(hs[l].detach()[0].numpy())
            store[l]["out"].append(hs[l + 1].detach()[0].numpy() if l + 1 < L else out29["x"])
    for h in handles:
        h.remove()
    data = {l: {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in d.items()}
            for l, d in store.items()}
    return data, lens


def fit_skro_eval(X, Y, Xte, Yte, M=400, dedup=False, lam=1e-4, seed=0):
    r = np.random.default_rng(seed)
    U = unit_norm(X)
    Delta = Y - X
    if dedup:
        _, uniq_idx = np.unique(U, axis=0, return_index=True)
        pool = uniq_idx
    else:
        pool = np.arange(len(X))
    idx = r.choice(pool, size=min(M, len(pool)), replace=False)
    C = U[idx]
    d2_cc = np.maximum(0.0, 2.0 * (1.0 - np.clip(C @ C.T, -1.0, 1.0)))
    pos = d2_cc[d2_cc > 0]
    denom = 2.0 * np.median(pos) if len(pos) else 1.0
    Kcc = np.exp(-d2_cc / denom)
    try:
        cond = float(np.linalg.cond(Kcc))
    except Exception:
        cond = float("inf")
    n_dup_rows = int(len(C) - len(np.unique(C, axis=0)))

    def kernel(Xq):
        Uq = unit_norm(Xq)
        d2 = np.maximum(0.0, 2.0 * (1.0 - np.clip(Uq @ C.T, -1.0, 1.0)))
        return np.exp(-d2 / denom)

    Phi = kernel(X)
    A = Phi.T @ Phi + lam * Kcc + 1e-8 * np.eye(len(C))
    W = np.linalg.solve(A, Phi.T @ Delta)
    P = Xte + kernel(Xte) @ W
    return {"delta_rel": delta_rel_err(Xte, Yte, P), "full_rel": rel_err(Yte, P),
            "cond_Kcc": cond, "n_centers": int(len(C)), "n_dup_center_rows": n_dup_rows,
            "n_train_tokens": int(len(X))}


# ============================================================
# PART A0: duplicate position-0 check (cond(Kcc) ~1e20 hypothesis)
# ============================================================
t0 = time.perf_counter()
orig_train, orig_lens = collect_kept(TRAIN_TEXTS)
orig_test, _ = collect_kept(TEST_TEXTS)
print(f"orig collected: {orig_train[0]['in'].shape[0]} train tokens in {time.perf_counter()-t0:.1f}s", flush=True)

offsets = np.concatenate([[0], np.cumsum(orig_lens)])
pos0_idx = offsets[:-1]
the_idx = [int(offsets[i]) for i, t in enumerate(TRAIN_TEXTS) if t.startswith("The")]
print(f"sentences starting with 'The': {len(the_idx)}/48", flush=True)
dup_rows = {}
for l in [0, 15, 29]:
    X0 = orig_train[l]["in"][pos0_idx]
    Xthe = orig_train[l]["in"][the_idx]
    maxdiff = float(np.abs(Xthe - Xthe[0]).max()) if len(Xthe) > 1 else 0.0
    nuniq = len(np.unique(X0, axis=0))
    dup_rows[l] = {"n_pos0": int(len(X0)), "n_unique_pos0": int(nuniq), "max_abs_diff_the_rows": maxdiff}
    print(f"L{l} pos0: {nuniq} unique / {len(X0)} rows; max|diff| among 'The' rows = {maxdiff:.3e}", flush=True)
results["pos0_duplicates"] = dup_rows

# ============================================================
# PART A: expanded corpus + dedup / sample-size learning curve
# ============================================================
CAPS = [("France","Paris"),("Japan","Tokyo"),("Germany","Berlin"),("Italy","Rome"),("Spain","Madrid"),
("Canada","Ottawa"),("Australia","Canberra"),("Brazil","Brasilia"),("Egypt","Cairo"),("India","New Delhi"),
("China","Beijing"),("Russia","Moscow"),("Mexico","Mexico City"),("Norway","Oslo"),("Sweden","Stockholm"),
("Finland","Helsinki"),("Denmark","Copenhagen"),("Poland","Warsaw"),("Greece","Athens"),("Turkey","Ankara"),
("Argentina","Buenos Aires"),("Chile","Santiago"),("Peru","Lima"),("Kenya","Nairobi"),("Nigeria","Abuja"),
("Thailand","Bangkok"),("Vietnam","Hanoi"),("Indonesia","Jakarta"),("Philippines","Manila"),("Pakistan","Islamabad"),
("Iran","Tehran"),("Iraq","Baghdad"),("Portugal","Lisbon"),("Netherlands","Amsterdam"),("Belgium","Brussels"),
("Switzerland","Bern"),("Austria","Vienna"),("Hungary","Budapest"),("Ukraine","Kyiv"),("Romania","Bucharest")]
ELEMENTS = [("hydrogen","H"),("helium","He"),("oxygen","O"),("carbon","C"),("nitrogen","N"),("iron","Fe"),
("gold","Au"),("silver","Ag"),("copper","Cu"),("zinc","Zn"),("sodium","Na"),("potassium","K"),("calcium","Ca"),
("lead","Pb"),("tin","Sn"),("mercury","Hg"),("sulfur","S"),("chlorine","Cl"),("aluminium","Al"),("silicon","Si"),
("phosphorus","P"),("magnesium","Mg"),("nickel","Ni"),("cobalt","Co"),("manganese","Mn"),("chromium","Cr")]
ANIMALS = [("dog","mammal"),("cat","mammal"),("whale","mammal"),("bat","mammal"),("horse","mammal"),
("eagle","bird"),("penguin","bird"),("owl","bird"),("duck","bird"),("shark","fish"),("salmon","fish"),
("trout","fish"),("frog","amphibian"),("toad","amphibian"),("snake","reptile"),("lizard","reptile"),
("turtle","reptile"),("crocodile","reptile"),("spider","arachnid"),("scorpion","arachnid"),
("bee","insect"),("ant","insect"),("butterfly","insect"),("beetle","insect"),("octopus","mollusc"),("squid","mollusc")]
NUMW = {0:"zero",1:"one",2:"two",3:"three",4:"four",5:"five",6:"six",7:"seven",8:"eight",9:"nine",10:"ten",
11:"eleven",12:"twelve",13:"thirteen",14:"fourteen",15:"fifteen",16:"sixteen",17:"seventeen",18:"eighteen",19:"nineteen",20:"twenty"}
extra = []
for ctry, cap in CAPS:
    extra.append(f"The capital of {ctry} is {cap}.")
    extra.append(f"{cap} is the capital city of {ctry}.")
for name, sym in ELEMENTS:
    extra.append(f"The chemical symbol for {name} is {sym}.")
    extra.append(f"{sym} is the chemical symbol for {name}.")
for animal, cls in ANIMALS:
    extra.append(f"A {animal} is a {cls}.")
    extra.append(f"The {animal} belongs to the group of animals called mammals and other vertebrates." if cls=="mammal"
                 else f"Biologists classify the {animal} as a {cls}.")
for a in range(2, 11):
    for b in range(1, 9):
        extra.append(f"{NUMW[a].capitalize()} plus {NUMW[b]} equals {NUMW[a+b]}.")
        extra.append(f"{NUMW[a+b].capitalize()} is the sum of {NUMW[a]} and {NUMW[b]}.")
PLANETS = [("Mercury","first"),("Venus","second"),("Earth","third"),("Mars","fourth"),
           ("Jupiter","fifth"),("Saturn","sixth"),("Uranus","seventh"),("Neptune","eighth")]
for p, o in PLANETS:
    extra.append(f"{p} is the {o} planet from the Sun.")
    extra.append(f"The {o} planet from the Sun is {p}.")
extra = list(dict.fromkeys(extra))
rng.shuffle(extra)
n_test_extra = max(20, len(extra) // 6)
extra_test_texts, extra_train_texts = extra[:n_test_extra], extra[n_test_extra:]
print(f"extra corpus: {len(extra)} sentences ({len(extra_train_texts)} train / {n_test_extra} test)", flush=True)

t0 = time.perf_counter()
extra_train, extra_lens = collect_kept(extra_train_texts)
extra_test, _ = collect_kept(extra_test_texts)
print(f"extra collected in {time.perf_counter()-t0:.1f}s; train tokens={extra_train[0]['in'].shape[0]}", flush=True)

partA = []
for l in [18, 11, 4]:
    Xin, Yout = orig_train[l]["in"], orig_train[l]["out"]
    Tin, Tout = orig_test[l]["in"], orig_test[l]["out"]
    Xall = np.concatenate([Xin, extra_train[l]["in"]], axis=0)
    Yall = np.concatenate([Yout, extra_train[l]["out"]], axis=0)
    cfgs = [
        ("orig677_random", Xin, Yout, 400, False),
        ("orig677_dedup", Xin, Yout, 400, True),
        ("combined_dedup_M400", Xall, Yall, 400, True),
        ("combined_dedup_M1000", Xall, Yall, 1000, True),
    ]
    for name, X, Y, M, dd in cfgs:
        res = fit_skro_eval(X, Y, Tin, Tout, M=M, dedup=dd, seed=0)
        res.update({"layer": l, "config": name})
        partA.append(res)
        print(f"L{l} {name:22s} n={res['n_train_tokens']:5d} M={res['n_centers']:4d} dup={res['n_dup_center_rows']:3d} "
              f"cond={res['cond_Kcc']:.2e} delta_rel={res['delta_rel']:.4f} full={res['full_rel']:.4f}", flush=True)
    # learning curve (combined pool, dedup, M=400)
    for n in [677, 1500, 3000]:
        if n > len(Xall):
            continue
        sub = rng.choice(len(Xall), size=n, replace=False)
        res = fit_skro_eval(Xall[sub], Yall[sub], Tin, Tout, M=400, dedup=True, seed=1)
        res.update({"layer": l, "config": f"curve_n{n}"})
        partA.append(res)
        print(f"L{l} curve n={n:5d}              M={res['n_centers']:4d} dup={res['n_dup_center_rows']:3d} "
              f"cond={res['cond_Kcc']:.2e} delta_rel={res['delta_rel']:.4f} full={res['full_rel']:.4f}", flush=True)
results["partA_scaling"] = partA
results["extra_corpus_tokens_combined_train"] = int(orig_train[0]["in"].shape[0] + extra_train[0]["in"].shape[0])

# ============================================================
# PART B: causal ablation, 4 groups x 3 regimes + downstream check
# ============================================================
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
ent_ids = {}
for t in TOPICS:
    for k in ("entA", "entB"):
        ids = tok(" " + t[k], add_special_tokens=False).input_ids
        ent_ids[t[k]] = ids
        print(f"entity '{t[k]}' -> tokens {ids} ({tok.convert_ids_to_tokens(ids)})", flush=True)

# corpus-mean pre-o_proj head activations, TRAIN_TEXTS only
CANDIDATE_HEADS = [(11, 1), (17, 1), (18, 8), (23, 0), (23, 1), (23, 2)]
pool = [(l, h) for l in range(17, 24) for h in range(H) if (l, h) not in CANDIDATE_HEADS]
rng_r = np.random.default_rng(7)
random_heads = [pool[i] for i in rng_r.choice(len(pool), size=3, replace=False)]
print(f"random control heads (seed 7): {random_heads}", flush=True)
NEEDED_LAYERS = sorted({l for l, _ in CANDIDATE_HEADS + random_heads})

mu_acc = {l: torch.zeros(H, HD, dtype=torch.float64) for l in NEEDED_LAYERS}
mu_cnt = {l: 0 for l in NEEDED_LAYERS}


def make_mu_hook(idx):
    def hook(mod, args):
        x = args[0].detach()
        v = x[0].reshape(x.shape[1], H, HD).sum(dim=0).double().cpu()
        mu_acc[idx] += v
        mu_cnt[idx] += x.shape[1]
    return hook


mu_handles = [layers[l].self_attn.o_proj.register_forward_pre_hook(make_mu_hook(l)) for l in NEEDED_LAYERS]
for text in TRAIN_TEXTS:
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        model(ids)
for h in mu_handles:
    h.remove()
mu_preO = {}
for (l, h) in CANDIDATE_HEADS + random_heads:
    mu_preO[(l, h)] = (mu_acc[l][h] / max(mu_cnt[l], 1)).float()
print(f"mu_preO computed over {mu_cnt[NEEDED_LAYERS[0]]} tokens/layer", flush=True)

ablation_state = {"active": {}}  # layer -> list[(head, mu_tensor)]


def make_abl_hook(idx):
    def hook(mod, args):
        acts = ablation_state["active"].get(idx)
        if not acts:
            return None
        x = args[0].clone()
        for h, mu in acts:
            x[..., h * HD:(h + 1) * HD] = mu.to(x.dtype)
        return (x,) + tuple(args[1:])
    return hook


abl_handles = [layers[l].self_attn.o_proj.register_forward_pre_hook(make_abl_hook(l)) for l in NEEDED_LAYERS]


def set_ablation(head_list):
    act = {}
    for (l, h) in head_list:
        act.setdefault(l, []).append((h, mu_preO[(l, h)]))
    ablation_state["active"] = act


def logit_gap(text, entA, entB):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    a, b = ent_ids[entA], ent_ids[entB]
    if len(a) == 1 and len(b) == 1:
        return float(logits[b[0]] - logits[a[0]])
    la = float(torch.logsumexp(logits[a], dim=0)) if len(a) > 1 else float(logits[a[0]])
    lb = float(torch.logsumexp(logits[b], dim=0)) if len(b) > 1 else float(logits[b[0]])
    return lb - la


GROUPS = {
    "intact": [],
    "A_sensors_L17H1_L18H8": [(17, 1), (18, 8)],
    "B_late_L23H0H1H2": [(23, 0), (23, 1), (23, 2)],
    "C_copy_L11H1": [(11, 1)],
    "D_random": random_heads,
    "AB_sensors_plus_late": [(17, 1), (18, 8), (23, 0), (23, 1), (23, 2)],
}
REGIMES = {
    "contradiction": lambda t: f"{t['sentA']}. {t['sentB']}. {t['tail']}",
    "single_mention_B": lambda t: f"{t['sentB']}. {t['tail']}",
    "consistent_A": lambda t: f"{t['sentA']}. {t['sentA']}. {t['tail']}",
}

ablation_rows = []
print("\n=== ABLATION: mean delta-logit(entB-entA) by group x regime ===", flush=True)
for gname, heads in GROUPS.items():
    set_ablation(heads)
    for rname, make_text in REGIMES.items():
        gaps = []
        for t in TOPICS:
            g = logit_gap(make_text(t), t["entA"], t["entB"])
            gaps.append(g)
            ablation_rows.append({"group": gname, "regime": rname, "topic": t["name"], "gap_B_minus_A": g})
        print(f"{gname:24s} {rname:18s} mean gap {np.mean(gaps):+.3f}  per-topic " +
              " ".join(f"{v:+.2f}" for v in gaps), flush=True)

# individual heads, contradiction regime only
indiv_rows = []
for (l, h) in CANDIDATE_HEADS:
    set_ablation([(l, h)])
    gaps = [logit_gap(REGIMES["contradiction"](t), t["entA"], t["entB"]) for t in TOPICS]
    indiv_rows.append({"layer": l, "head": h, "contra_mean_gap": float(np.mean(gaps))})
    print(f"individual L{l}H{h} contra mean gap {np.mean(gaps):+.3f}", flush=True)
set_ablation([])

def summarize_ablation():
    out = {}
    intact = {}
    for rname in REGIMES:
        vals = [r["gap_B_minus_A"] for r in ablation_rows if r["group"] == "intact" and r["regime"] == rname]
        intact[rname] = float(np.mean(vals))
    for gname in GROUPS:
        out[gname] = {}
        for rname in REGIMES:
            vals = [r["gap_B_minus_A"] for r in ablation_rows if r["group"] == gname and r["regime"] == rname]
            ivals = [r["gap_B_minus_A"] for r in ablation_rows if r["group"] == "intact" and r["regime"] == rname]
            paired = [v - iv for v, iv in zip(vals, ivals)]
            out[gname][rname] = {"mean_gap": float(np.mean(vals)),
                                 "effect_vs_intact": float(np.mean(vals) - intact[rname]),
                                 "mean_abs_paired_effect": float(np.mean(np.abs(paired)))}
    return out


ablation_table = summarize_ablation()
results["ablation_table"] = ablation_table
results["ablation_rows"] = ablation_rows
results["ablation_individual_contra"] = indiv_rows
print("\n--- Ablation effects vs intact (negative = ablation removes B preference) ---", flush=True)
for gname in GROUPS:
    cells = []
    for rname in REGIMES:
        e = ablation_table[gname][rname]
        cells.append(f"{rname}: gap {e['mean_gap']:+.3f} (effect {e['effect_vs_intact']:+.3f})")
    print(f"{gname:24s} " + " | ".join(cells), flush=True)

# ---------- downstream check: does ablating A shrink L23 defect/LOO? ----------
def head_value_updates(l, hs_in):
    with torch.no_grad():
        xn = layers[l].input_layernorm(torch.tensor(hs_in, dtype=torch.float32)).numpy().astype(np.float64)
    Wv = layers[l].self_attn.v_proj.weight.detach().numpy().astype(np.float64)
    Wo = layers[l].self_attn.o_proj.weight.detach().numpy().astype(np.float64)
    V = np.empty((H, xn.shape[0], D))
    for h in range(H):
        kv = h // REP
        Vh = Wv[kv * HD:(kv + 1) * HD]
        Oh = Wo[:, h * HD:(h + 1) * HD]
        V[h] = (xn @ Vh.T) @ Oh.T
    return V


def defect_metrics(v, a, drop_sink=False):
    if drop_sink:
        v, a = v[1:], a[1:]
    a = a / (a.sum() + 1e-12)
    defect = float(a @ np.sum(v ** 2, axis=1)) - float(np.sum((a @ v) ** 2))
    loo = np.zeros(len(v))
    for k in range(len(v)):
        mask = np.arange(len(v)) != k
        ak = a[mask] / a[mask].sum()
        vk = v[mask]
        loo[k] = defect - (float(ak @ np.sum(vk ** 2, axis=1)) - float(np.sum((ak @ vk) ** 2)))
    return defect, loo


with open("smol_probe_v3_results_partial.json", "w") as f:
    json.dump(results, f, indent=1)
print("checkpoint saved smol_probe_v3_results_partial.json (Part A + ablation)", flush=True)

print("\n=== DOWNSTREAM: L23 defect/LOO under upstream ablation (contradictory prompts) ===", flush=True)
down_rows = []
for cname, heads in [("intact", []), ("A_sensors", [(17, 1), (18, 8)]),
                     ("C_copy_L11H1", [(11, 1)]), ("D_random", random_heads)]:
    set_ablation(heads)
    for t in TOPICS:
        text = f"{t['sentA']}. {t['sentB']}."
        ids = tok(text, return_tensors="pt").input_ids
        toks = tok.convert_ids_to_tokens(ids[0].tolist())
        with torch.no_grad():
            out = model(ids, output_attentions=True, output_hidden_states=True)
        hs = [hh.detach()[0].numpy() for hh in out.hidden_states]
        attns = [a.detach()[0].numpy().astype(np.float64) for a in out.attentions]
        i = ids.shape[1] - 1
        flip_idx = [j for j, tk in enumerate(toks) if t["entB"] in tk]
        V23 = head_value_updates(23, hs[23])
        rec = {"condition": cname, "topic": t["name"]}
        for h in [0, 1, 2]:
            a = attns[23][h, i, :i + 1]
            d_ns, loo_ns = defect_metrics(V23[h, :i + 1], a, drop_sink=True)
            loo_idx = int(np.argmax(loo_ns)) + 1
            rec[f"L23H{h}_defect"] = float(d_ns)
            rec[f"L23H{h}_loo_drop"] = float(loo_ns[loo_idx - 1])
            rec[f"L23H{h}_loo_is_flip"] = bool(loo_idx in flip_idx)
        # L17H1 sensor readout for reference
        V17 = head_value_updates(17, hs[17])
        a17 = attns[17][1, i, :i + 1]
        d17, _ = defect_metrics(V17[1, :i + 1], a17, drop_sink=True)
        rec["L17H1_defect"] = float(d17)
        rec["L17H1_sink_mass"] = float(a17[0])
        down_rows.append(rec)
    sub = [r for r in down_rows if r["condition"] == cname]
    print(f"{cname:14s} L23 defects " +
          " ".join(f"H{h}={np.mean([r[f'L23H{h}_defect'] for r in sub]):.0f}(LOOflip {sum(r[f'L23H{h}_loo_is_flip'] for r in sub)}/8)"
                   for h in [0, 1, 2]) +
          f" | L17H1 defect {np.mean([r['L17H1_defect'] for r in sub]):.0f} sink {np.mean([r['L17H1_sink_mass'] for r in sub]):.3f}", flush=True)
set_ablation([])
for h in abl_handles:
    h.remove()
results["downstream_L23_under_ablation"] = down_rows
down_summary = {}
for cname in ["intact", "A_sensors", "C_copy_L11H1", "D_random"]:
    sub = [r for r in down_rows if r["condition"] == cname]
    down_summary[cname] = {f"L23H{h}_mean_defect": float(np.mean([r[f"L23H{h}_defect"] for r in sub]))
                           for h in [0, 1, 2]}
    down_summary[cname].update({f"L23H{h}_loo_flip_hits": int(sum(r[f"L23H{h}_loo_is_flip"] for r in sub))
                                for h in [0, 1, 2]})
results["downstream_summary"] = down_summary

with open("smol_probe_v3_results.json", "w") as f:
    json.dump(results, f, indent=1)
print("\nSaved smol_probe_v3_results.json", flush=True)
