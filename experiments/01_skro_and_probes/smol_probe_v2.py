import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
rng = np.random.default_rng(42)

MODEL_ID = "HuggingFaceTB/SmolLM-135M"

TRAIN_TEXTS = [
    "The mitochondria is the powerhouse of the cell, producing ATP through oxidative phosphorylation.",
    "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
    "The French Revolution began in 1789 and reshaped the political landscape of Europe.",
    "Shakespeare wrote Hamlet, Macbeth, Othello, and King Lear during his career.",
    "Photosynthesis converts carbon dioxide and water into glucose using light energy.",
    "The Pacific Ocean is the largest and deepest ocean on Earth.",
    "Newton's three laws of motion form the foundation of classical mechanics.",
    "The Great Wall of China stretches thousands of kilometers across northern China.",
    "DNA stores genetic information in a double helix structure of nucleotide pairs.",
    "The stock market crashed in October 1929, triggering the Great Depression.",
    "Mount Everest, at 8849 meters, is the highest mountain above sea level.",
    "The human brain contains roughly eighty-six billion neurons connected by synapses.",
    "Beethoven composed nine symphonies, including the famous fifth and ninth.",
    "The Amazon rainforest produces a significant fraction of the world's oxygen.",
    "Einstein's theory of general relativity describes gravity as curved spacetime.",
    "The Roman Empire fell in the fifth century after centuries of decline.",
    "Quantum mechanics governs the behavior of particles at atomic scales.",
    "The Nile River flows northward through Egypt into the Mediterranean Sea.",
    "Vaccines train the immune system to recognize and fight specific pathogens.",
    "The Industrial Revolution transformed manufacturing with steam-powered machinery.",
    "Python is a popular programming language for data science and machine learning.",
    "The speed of light in vacuum is approximately 299792 kilometers per second.",
    "The Sahara is the largest hot desert in the world, spanning North Africa.",
    "Mozart began composing music at the age of five in Salzburg.",
    "Plate tectonics explains earthquakes, volcanoes, and the drift of continents.",
    "The printing press, invented by Gutenberg, revolutionized the spread of knowledge.",
    "Black holes form when massive stars collapse under their own gravity.",
    "The Olympic Games originated in ancient Greece around 776 BC.",
    "Antibiotics like penicillin kill bacteria by disrupting cell wall synthesis.",
    "The moon orbits Earth at an average distance of 384400 kilometers.",
    "Democracy allows citizens to participate in government through voting.",
    "The Eiffel Tower was completed in 1889 for the World's Fair in Paris.",
    "Enzymes are biological catalysts that accelerate chemical reactions in cells.",
    "The Silk Road connected China to the Mediterranean through trade routes.",
    "Gravity accelerates falling objects at 9.8 meters per second squared on Earth.",
    "The Renaissance revived classical art, science, and philosophy in Europe.",
    "Coral reefs support a quarter of all marine species despite their small area.",
    "The transistor, invented in 1947, enabled the modern computer age.",
    "Migration patterns of birds are guided by magnetic fields and starlight.",
    "The United Nations was founded in 1945 to promote international cooperation.",
    "Chess is a strategy game played on a sixty-four square board.",
    "Glaciers carve valleys over millennia through slow movement of ice.",
    "The periodic table organizes elements by atomic number and chemical properties.",
    "Jazz music emerged in New Orleans in the early twentieth century.",
    "The internet connects billions of devices through standardized protocols.",
    "Volcanic eruptions release magma, ash, and gases from beneath the crust.",
    "The Magna Carta limited the power of the English king in 1215.",
    "Sleep consolidates memory and restores cognitive function each night.",
]
TEST_TEXTS = [
    "The capital of Japan is Tokyo, a metropolis of fourteen million people.",
    "Insulin regulates blood sugar levels in the human body.",
    "The Berlin Wall fell in November 1989, reunifying Germany.",
    "Light behaves as both a wave and a particle in quantum experiments.",
    "The Mariana Trench is the deepest point in the Earth's oceans.",
    "Coffee contains caffeine, a stimulant that blocks adenosine receptors.",
    "The Wright brothers achieved powered flight in December 1903.",
    "Tides are caused by the gravitational pull of the moon and sun.",
    "The library of Alexandria was the greatest archive of the ancient world.",
    "Octopuses have three hearts and blue copper-based blood.",
    "The greenhouse effect warms the planet by trapping infrared radiation.",
    "Marie Curie won Nobel Prizes in both physics and chemistry.",
    "The Danube flows through ten countries on its way to the Black Sea.",
    "Compilers translate source code into machine-executable instructions.",
    "Honey never spoils because of its low moisture and acidity.",
    "The aurora borealis appears when solar wind excites atmospheric gases.",
]

print(f"Loading {MODEL_ID} ...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float32, attn_implementation="eager"
)
model.eval()
cfg = model.config
L, D = cfg.num_hidden_layers, cfg.hidden_size
H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
HD = D // H
REP = H // KV
print(f"layers={L} hidden={D} heads={H} kv_heads={KV} head_dim={HD} rep={REP}", flush=True)

layers = model.model.layers
mid_capture = {}
out_capture = {}
hook_handles = []
for l in range(L):
    def make_pre_hook(idx):
        def hook(mod, args, kwargs):
            hs = args[0] if args else kwargs["hidden_states"]
            mid_capture[idx] = hs.detach()[0].numpy().copy()
        return hook
    hook_handles.append(
        layers[l].post_attention_layernorm.register_forward_pre_hook(
            make_pre_hook(l), with_kwargs=True
        )
    )

    # FIX 1: raw per-layer outputs via forward hook, BEFORE final model.norm.
    # out.hidden_states[L] is post-norm in HF Llama/SmolLM, which broke the
    # additive skip x + Delta at the last layer in v1 (9.64 / 10.19 spike).
    def make_post_hook(idx):
        def hook(mod, args, output):
            hs_out = output[0] if isinstance(output, tuple) else output
            out_capture[idx] = hs_out.detach()[0].numpy().copy()
        return hook
    hook_handles.append(layers[l].register_forward_hook(make_post_hook(l)))


def collect(texts):
    per_layer = [{"h_in": [], "h_mid": [], "h_out": []} for _ in range(L)]
    for text in texts:
        ids = tok(text, return_tensors="pt").input_ids
        with torch.no_grad():
            out = model(ids, output_hidden_states=True)
        hs = [h.detach()[0].numpy() for h in out.hidden_states]
        for l in range(L):
            per_layer[l]["h_in"].append(hs[l])
            per_layer[l]["h_mid"].append(mid_capture[l])
            per_layer[l]["h_out"].append(out_capture[l])  # pre-final-norm hook
    return [
        {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in d.items()}
        for d in per_layer
    ]


t0 = time.perf_counter()
train = collect(TRAIN_TEXTS)
test = collect(TEST_TEXTS)
print(f"Collected residual streams: {train[0]['h_in'].shape[0]} train tokens, "
      f"{test[0]['h_in'].shape[0]} test tokens in {time.perf_counter()-t0:.1f}s", flush=True)


def unit_norm(X, eps=1e-6):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


def fit_ridge(A, B, lam):
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)


def rel_err(Y, P):
    return float(np.linalg.norm(Y - P) / np.linalg.norm(Y))


def delta_rel_err(X_in, Y_true, Y_pred):
    # FIX 2: increment-relative error. Zero-update predictor scores 1.000 at
    # every depth, unlike full-state error which huge residual norms hide.
    return float(np.linalg.norm(Y_true - Y_pred) / (np.linalg.norm(Y_true - X_in) + 1e-12))


def gamma_unit(X, gamma):
    # Direction of RMSNorm_gamma(x): per-token scale cancels, so this is
    # exactly x*gamma / ||x*gamma||. Preserves 1/r radial invariance while
    # un-squashing the massive-activation cone raw x/||x|| suffers from.
    if gamma is None:
        return unit_norm(X)
    return unit_norm(X * gamma[None, :])


def fit_skro(X, Y, M=400, lam=1e-4, gamma=None, tune=False):
    U = gamma_unit(X, gamma)
    Delta = Y - X
    idx = rng.choice(len(X), size=min(M, len(X)), replace=False)
    C = U[idx]
    d2_cc = np.maximum(0.0, 2.0 * (1.0 - np.clip(C @ C.T, -1.0, 1.0)))
    denom = 2.0 * np.median(d2_cc[d2_cc > 0])
    Kcc = np.exp(-d2_cc / denom)
    cond = float(np.linalg.cond(Kcc))

    def kernel(Xq):
        Uq = gamma_unit(Xq, gamma)
        d2 = np.maximum(0.0, 2.0 * (1.0 - np.clip(Uq @ C.T, -1.0, 1.0)))
        return np.exp(-d2 / denom)

    Phi = kernel(X)
    lam_abs = lam
    if tune:
        # Validation-picked lam scaled to the kernel spectrum, so an
        # ill-conditioned cone cannot blow up W the way fixed 1e-4 can.
        scale = float(np.trace(Phi.T @ Phi) / len(C))
        perm = rng.permutation(len(X))
        n_val = max(20, len(X) // 5)
        vi, ti = perm[:n_val], perm[n_val:]
        best_lam, best_err = None, np.inf
        for fac in (1e-4, 1e-2, 1e-1, 1.0):
            cand = fac * scale
            A_sub = Phi[ti].T @ Phi[ti] + cand * Kcc + 1e-8 * np.eye(len(C))
            W_sub = np.linalg.solve(A_sub, Phi[ti].T @ Delta[ti])
            err = delta_rel_err(X[vi], Y[vi], X[vi] + Phi[vi] @ W_sub)
            if err < best_err:
                best_lam, best_err = cand, err
        lam_abs = best_lam
    A = Phi.T @ Phi + lam_abs * Kcc + 1e-8 * np.eye(len(C))
    W = np.linalg.solve(A, Phi.T @ Delta)

    def predict(Xq):
        return Xq + kernel(Xq) @ W

    info = {"cond_Kcc": cond, "lam": float(lam_abs), "bandwidth_denom": float(denom),
            "gamma_weighted": gamma is not None}
    return predict, info


results = {"config": {"L": L, "D": D, "H": H, "KV": KV, "HD": HD}}

# ============================================================
# PROBE A: layer-wise SKRO (MLP-only vs full-block) vs linear DMD
# ============================================================
print("\n=== PROBE A: Layer-wise one-step prediction (real SmolLM-135M streams) ===", flush=True)
print("layer | mean||x|| | aniso | DMD-full | SKRO-full(raw) | SKRO-full(gamma,tuned) | DMD-MLP | SKRO-MLP(raw) | SKRO-MLP(gamma,tuned)")
print("        (full-state rel_err; delta_rel_err logged per layer in JSON)")
curves = []
skro_full, skro_mlp, dmd_full = {}, {}, {}
skro_full_g, skro_mlp_g = {}, {}
for l in range(L):
    Xin, Xmid, Yout = train[l]["h_in"], train[l]["h_mid"], train[l]["h_out"]
    Tin, Tmid, Tout = test[l]["h_in"], test[l]["h_mid"], test[l]["h_out"]
    gamma_in = layers[l].input_layernorm.weight.detach().numpy().astype(np.float64)
    gamma_ml = layers[l].post_attention_layernorm.weight.detach().numpy().astype(np.float64)
    A_full = fit_ridge(Xin, Yout, lam=1e-3)
    A_mlp = fit_ridge(Xmid, Yout, lam=1e-3)
    sf, info_sf = fit_skro(Xin, Yout)
    sm, info_sm = fit_skro(Xmid, Yout)
    sfg, info_sfg = fit_skro(Xin, Yout, gamma=gamma_in, tune=True)
    smg, info_smg = fit_skro(Xmid, Yout, gamma=gamma_ml, tune=True)
    skro_full[l], skro_mlp[l], dmd_full[l] = sf, sm, A_full
    skro_full_g[l], skro_mlp_g[l] = sfg, smg
    p_df, p_sf, p_sfg = Tin @ A_full, sf(Tin), sfg(Tin)
    p_dm, p_sm, p_smg = Tmid @ A_mlp, sm(Tmid), smg(Tmid)
    norms = np.linalg.norm(Tin, axis=1)
    U = unit_norm(Tin)
    aniso = float(np.linalg.norm(U.mean(axis=0)))
    row = {"layer": l, "mean_norm": float(norms.mean()), "aniso": aniso,
           "dmd_full": rel_err(Tout, p_df), "skro_full": rel_err(Tout, p_sf),
           "skro_full_gamma": rel_err(Tout, p_sfg),
           "dmd_mlp": rel_err(Tout, p_dm), "skro_mlp": rel_err(Tout, p_sm),
           "skro_mlp_gamma": rel_err(Tout, p_smg),
           "delta_rel_dmd_full": delta_rel_err(Tin, Tout, p_df),
           "delta_rel_skro_full": delta_rel_err(Tin, Tout, p_sf),
           "delta_rel_skro_full_gamma": delta_rel_err(Tin, Tout, p_sfg),
           "delta_rel_dmd_mlp": delta_rel_err(Tmid, Tout, p_dm),
           "delta_rel_skro_mlp": delta_rel_err(Tmid, Tout, p_sm),
           "delta_rel_skro_mlp_gamma": delta_rel_err(Tmid, Tout, p_smg),
           "cond_Kcc_full_raw": info_sf["cond_Kcc"], "cond_Kcc_mlp_raw": info_sm["cond_Kcc"],
           "cond_Kcc_full_gamma": info_sfg["cond_Kcc"], "cond_Kcc_mlp_gamma": info_smg["cond_Kcc"],
           "lam_full_gamma": info_sfg["lam"], "lam_mlp_gamma": info_smg["lam"]}
    curves.append(row)
    print(f"{l:5d} | {norms.mean():9.1f} | {aniso:.3f} | {row['dmd_full']:8.4f} | {row['skro_full']:14.4f} "
          f"| {row['skro_full_gamma']:22.4f} | {row['dmd_mlp']:7.4f} | {row['skro_mlp']:13.4f} | {row['skro_mlp_gamma']:19.4f} "
          f"| drel_gamma_mlp {row['delta_rel_skro_mlp_gamma']:.4f} cond29check", flush=True)
results["layer_curve"] = curves
for l in (15, 29):
    r = curves[l]
    print(f"cond(Kcc) L{l}: full raw {r['cond_Kcc_full_raw']:.3e} | full gamma {r['cond_Kcc_full_gamma']:.3e} "
          f"| mlp raw {r['cond_Kcc_mlp_raw']:.3e} | mlp gamma {r['cond_Kcc_mlp_gamma']:.3e} "
          f"| lam_gamma full {r['lam_full_gamma']:.4g} mlp {r['lam_mlp_gamma']:.4g}", flush=True)
    print(f"L{l} skim: SKRO-full raw {r['skro_full']:.4f} -> gamma {r['skro_full_gamma']:.4f} | "
          f"SKRO-MLP raw {r['skro_mlp']:.4f} -> gamma {r['skro_mlp_gamma']:.4f} | "
          f"delta_rel MLP raw {r['delta_rel_skro_mlp']:.4f} gamma {r['delta_rel_skro_mlp_gamma']:.4f}", flush=True)

# ============================================================
# PROBE A2: OOD radial intervention (real forward, scaled layer input)
# ============================================================
print("\n=== PROBE A2: OOD radial shift (scale layer-l input, real forward) ===", flush=True)
ood_rows = []
for l in [5, 15, 25]:
    for r in [2.2, 10.0]:
        def scale_hook(mod, args, kwargs):
            if args:
                return (args[0] * r,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = kwargs["hidden_states"] * r
            return args, kwargs
        h = layers[l].register_forward_pre_hook(scale_hook, with_kwargs=True)
        ys, xs = [], []
        for text in TEST_TEXTS:
            ids = tok(text, return_tensors="pt").input_ids
            with torch.no_grad():
                out = model(ids, output_hidden_states=True)
            xs.append(out.hidden_states[l].detach()[0].numpy())
            ys.append(out_capture[l].copy())  # pre-final-norm raw layer output
        h.remove()
        Xr = r * np.concatenate(xs).astype(np.float64)
        Yr = np.concatenate(ys).astype(np.float64)
        e_sk = rel_err(Yr, skro_full[l](Xr))
        e_skg = rel_err(Yr, skro_full_g[l](Xr))
        e_dmd = rel_err(Yr, Xr @ dmd_full[l])
        e_id = curves[l]["skro_full"]
        ood_rows.append({"layer": l, "scale": r, "skro_ood": e_sk, "skro_gamma_ood": e_skg, "dmd_ood": e_dmd})
        print(f"layer {l:2d} x{r:4.1f} | SKRO ID {e_id:.4f} -> OOD {e_sk:.4f} | SKRO-gamma OOD {e_skg:.4f} | DMD OOD {e_dmd:.4f}", flush=True)
results["ood_full"] = ood_rows

print("\n--- MLP-only OOD (exact ground truth through real MLP module) ---", flush=True)
ood_mlp = []
for l in [5, 15, 25]:
    Xmid = test[l]["h_mid"]
    for r in [2.2, 10.0]:
        Xr = Xmid * r
        with torch.no_grad():
            t = torch.tensor(Xr, dtype=torch.float32)
            delta = layers[l].mlp(layers[l].post_attention_layernorm(t)).numpy().astype(np.float64)
        Yr = Xr + delta
        e_sk = rel_err(Yr, skro_mlp[l](Xr))
        e_skg = rel_err(Yr, skro_mlp_g[l](Xr))
        ood_mlp.append({"layer": l, "scale": r, "skro_mlp_ood": e_sk, "skro_mlp_gamma_ood": e_skg})
        print(f"layer {l:2d} x{r:4.1f} | SKRO-MLP ID {curves[l]['skro_mlp']:.4f} -> OOD {e_sk:.4f} | SKRO-MLP-gamma OOD {e_skg:.4f}", flush=True)
results["ood_mlp"] = ood_mlp

# ============================================================
# PROBE A3: multi-layer rollout (chained distinct operators)
# ============================================================
print("\n=== PROBE A3: 5-layer rollout, chained distinct operators ===", flush=True)
rollout_rows = []
for start in [0, 5, 10, 15, 20, 25]:
    x_sk = test[start]["h_in"].copy()
    x_skg = x_sk.copy()
    x_dmd = x_sk.copy()
    steps = []
    for k in range(5):
        l = start + k
        x_sk = skro_full[l](x_sk)
        x_skg = skro_full_g[l](x_skg)
        x_dmd = x_dmd @ dmd_full[l]
        # final step when l == L-1: test[L-1]["h_out"] is now the pre-norm hook
        truth = test[l + 1]["h_in"] if l + 1 < L else test[L - 1]["h_out"]
        steps.append({"step": k + 1, "skro": rel_err(truth, x_sk),
                      "skro_gamma": rel_err(truth, x_skg), "dmd": rel_err(truth, x_dmd)})
    rollout_rows.append({"start": start, "steps": steps})
    sk_str = " ".join(f"{s['skro']:.3f}" for s in steps)
    skg_str = " ".join(f"{s['skro_gamma']:.3f}" for s in steps)
    dmd_str = " ".join(f"{s['dmd']:.3f}" for s in steps)
    print(f"start {start:2d} | SKRO steps 1-5: {sk_str} | SKRO-gamma: {skg_str} | DMD: {dmd_str}", flush=True)
results["rollout"] = rollout_rows

for h in hook_handles:
    h.remove()

# ============================================================
# PROBE B: head-wise value-space interference defect (GQA-aware)
# ============================================================
print("\n=== PROBE B: Interference defect on matched prompt pairs ===", flush=True)
PAIRS = [
    # --- explicit pivot (connective present) ---
    {"name": "capital_exp", "kind": "explicit",
     "consistent": "The capital of France is Paris. Everyone agrees that the capital of France is Paris.",
     "contradictory": "The capital of France is Paris. However, the capital of France is Berlin.",
     "flip_word": "Berlin"},
    {"name": "sky_exp", "kind": "explicit",
     "consistent": "The sky is blue on a clear day. It is well known that the sky is blue on a clear day.",
     "contradictory": "The sky is blue on a clear day. In fact, the sky is green on a clear day.",
     "flip_word": "green"},
    {"name": "earth_exp", "kind": "explicit",
     "consistent": "The earth is round. It is well known that the earth is round.",
     "contradictory": "The earth is round. However, the earth is flat.",
     "flip_word": "flat"},
    {"name": "ice_exp", "kind": "explicit",
     "consistent": "Ice is cold to the touch. Everyone agrees that ice is cold to the touch.",
     "contradictory": "Ice is cold to the touch. However, ice is hot to the touch.",
     "flip_word": "hot"},
    {"name": "cats_exp", "kind": "explicit",
     "consistent": "Cats are mammals. It is well known that cats are mammals.",
     "contradictory": "Cats are mammals. However, cats are reptiles.",
     "flip_word": "reptiles"},
    {"name": "fire_exp", "kind": "explicit",
     "consistent": "Fire is hot. Everyone agrees that fire is hot.",
     "contradictory": "Fire is hot. In fact, fire is cold.",
     "flip_word": "cold"},
    {"name": "sun_exp", "kind": "explicit",
     "consistent": "The sun rises in the east. It is well known that the sun rises in the east.",
     "contradictory": "The sun rises in the east. However, the sun rises in the west.",
     "flip_word": "west"},
    {"name": "math_exp", "kind": "explicit",
     "consistent": "Two plus two equals four. Everyone agrees that two plus two equals four.",
     "contradictory": "Two plus two equals four. However, two plus two equals seven.",
     "flip_word": "seven"},
    # --- implicit contradiction (no connective) ---
    {"name": "capital_imp", "kind": "implicit",
     "consistent": "The capital of France is Paris. The capital of France is Paris.",
     "contradictory": "The capital of France is Paris. The capital of France is Berlin.",
     "flip_word": "Berlin"},
    {"name": "sky_imp", "kind": "implicit",
     "consistent": "The sky is blue on a clear day. The sky is blue on a clear day.",
     "contradictory": "The sky is blue on a clear day. The sky is green on a clear day.",
     "flip_word": "green"},
    {"name": "earth_imp", "kind": "implicit",
     "consistent": "The earth is round. The earth is round.",
     "contradictory": "The earth is round. The earth is flat.",
     "flip_word": "flat"},
    {"name": "ice_imp", "kind": "implicit",
     "consistent": "Ice is cold to the touch. Ice is cold to the touch.",
     "contradictory": "Ice is cold to the touch. Ice is hot to the touch.",
     "flip_word": "hot"},
    {"name": "cats_imp", "kind": "implicit",
     "consistent": "Cats are mammals. Cats are mammals.",
     "contradictory": "Cats are mammals. Cats are reptiles.",
     "flip_word": "reptiles"},
    {"name": "fire_imp", "kind": "implicit",
     "consistent": "Fire is hot. Fire is hot.",
     "contradictory": "Fire is hot. Fire is cold.",
     "flip_word": "cold"},
    {"name": "sun_imp", "kind": "implicit",
     "consistent": "The sun rises in the east. The sun rises in the east.",
     "contradictory": "The sun rises in the east. The sun rises in the west.",
     "flip_word": "west"},
    {"name": "math_imp", "kind": "implicit",
     "consistent": "Two plus two equals four. Two plus two equals four.",
     "contradictory": "Two plus two equals four. Two plus two equals seven.",
     "flip_word": "seven"},
]


def head_value_updates(l, hs_in):
    """v_j = W_O^{(h)} W_V^{kv(h)} RMSNorm(x_j), GQA-expanded. Returns [H, T, D]."""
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
    """v: [T, D] value updates, a: [T] attention from one query (already causal)."""
    if drop_sink:
        v, a = v[1:], a[1:]
    a = a / (a.sum() + 1e-12)
    e_incoh = float(a @ np.sum(v ** 2, axis=1))
    e_coh = float(np.sum((a @ v) ** 2))
    defect = e_incoh - e_coh
    ratio = defect / (e_incoh + 1e-12)
    loo = np.zeros(len(v))
    for k in range(len(v)):
        mask = np.arange(len(v)) != k
        ak = a[mask] / a[mask].sum()
        vk = v[mask]
        d_k = float(ak @ np.sum(vk ** 2, axis=1)) - float(np.sum((ak @ vk) ** 2))
        loo[k] = defect - d_k
    return defect, ratio, loo


# FIX 3: corpus-level per-head mean mu_h, fit on TRAIN_TEXTS ONLY (zero prompt
# leakage), over non-sink tokens. Subtracting ANY constant (prompt mean or
# corpus mean) leaves defect D and every LOO drop unchanged (translation
# invariance); what changes is the denominator E_incoh_cent = D + ||mu_a-mu_h||^2,
# now measured against a fixed external frame instead of the prompt itself.
print("\n--- Corpus per-head means mu_h from TRAIN_TEXTS (non-sink tokens) ---", flush=True)
train_lens = [len(tok(t, return_tensors="pt").input_ids[0]) for t in TRAIN_TEXTS]
offsets = np.concatenate([[0], np.cumsum(train_lens)])
mu_h = np.zeros((L, H, D))
for l in range(L):
    acc = np.zeros((H, D))
    cnt = 0
    for s in range(len(TRAIN_TEXTS)):
        sl = slice(int(offsets[s]) + 1, int(offsets[s + 1]))  # drop sink token 0
        V = head_value_updates(l, train[l]["h_in"][sl])
        acc += V.sum(axis=1)
        cnt += V.shape[1]
    mu_h[l] = acc / max(cnt, 1)
results["mu_h_mean_norm"] = float(np.linalg.norm(mu_h, axis=2).mean())
print(f"mu_h computed: mean||mu_h|| = {results['mu_h_mean_norm']:.3f} over {cnt} tokens/head/layer", flush=True)

probe_b = []
for pair in PAIRS:
    print(f"\n--- Pair '{pair['name']}' ---", flush=True)
    pair_out = {"name": pair["name"], "kind": pair.get("kind", "?"), "prompts": {}}
    for kind in ["consistent", "contradictory"]:
        text = pair[kind]
        ids = tok(text, return_tensors="pt").input_ids
        toks = tok.convert_ids_to_tokens(ids[0].tolist())
        with torch.no_grad():
            out = model(ids, output_hidden_states=True, output_attentions=True)
        hs = [h.detach()[0].numpy() for h in out.hidden_states]
        attns = [a.detach()[0].numpy().astype(np.float64) for a in out.attentions]
        T = ids.shape[1]
        flip_idx = [i for i, t in enumerate(toks) if pair["flip_word"] in t]
        i = T - 1  # final-token query
        per_layer = []
        for l in range(L):
            V = head_value_updates(l, hs[l])
            heads = []
            for h in range(H):
                a = attns[l][h, i, : i + 1]
                d_all, c_all, loo_all = defect_metrics(V[h, : i + 1], a, drop_sink=False)
                d_ns, c_ns, loo_ns = defect_metrics(V[h, : i + 1], a, drop_sink=True)
                vv = V[h, 1 : i + 1]
                vc = vv - mu_h[l, h]  # corpus frame (TRAIN only), NOT prompt mean
                _, c_cent, loo_cent = defect_metrics(vc, a[1:], drop_sink=False)
                loo_idx = int(np.argmax(loo_ns)) + 1  # +1: sink was dropped
                heads.append({
                    "head": h, "C_all": c_all, "C_nosink": c_ns, "C_centered": c_cent,
                    "C_corpus_centered": c_cent,
                    "defect_nosink": float(d_ns),
                    "loo_drop_frac": float(loo_ns[loo_idx - 1] / (d_ns + 1e-12)),
                    "loo_cent_top_token": int(np.argmax(loo_cent)) + 1,
                    "sink_mass": float(a[0]),
                    "sink_norm_ratio": float(np.linalg.norm(V[h, 0]) / (np.median(np.linalg.norm(V[h, 1:i+1], axis=1)) + 1e-12)),
                    "loo_top_token": loo_idx,
                    "loo_top_drop": float(loo_ns[loo_idx - 1]),
                })
            per_layer.append(heads)
        pair_out["prompts"][kind] = {"tokens": toks, "flip_idx": flip_idx, "per_layer": per_layer}
        mean_c = np.array([[hd["C_nosink"] for hd in pl] for pl in per_layer]).mean(axis=1)
        mean_cc = np.array([[hd["C_centered"] for hd in pl] for pl in per_layer]).mean(axis=1)
        print(f"{kind:13s} | flip tokens {flip_idx} | mean C (no sink) first/mid/last layer: "
              f"{mean_c[0]:.3f} / {mean_c[L//2]:.3f} / {mean_c[-1]:.3f} | centered: "
              f"{mean_cc[0]:.3f} / {mean_cc[L//2]:.3f} / {mean_cc[-1]:.3f}", flush=True)
    probe_b.append(pair_out)
results["interference"] = probe_b

# Top-conflict heads: rank by C_nosink on contradictory prompt and by delta vs consistent
print("\n=== Top conflict heads (contradictory prompt, sink excluded, final-token query) ===", flush=True)
top_rows = []
for pair_out in probe_b:
    cons = pair_out["prompts"]["consistent"]["per_layer"]
    cont = pair_out["prompts"]["contradictory"]
    toks = cont["tokens"]
    flip_idx = cont["flip_idx"]
    rows = []
    for l in range(L):
        for h in range(H):
            hc = cont["per_layer"][l][h]
            cc = cons[l][h]
            rows.append({
                "pair": pair_out["name"], "layer": l, "head": h,
                "C_nosink": hc["C_nosink"], "C_all": hc["C_all"],
                "C_centered": hc["C_centered"],
                "delta_C": hc["C_nosink"] - cc["C_nosink"],
                "delta_C_centered": hc["C_centered"] - cc["C_centered"],
                "loo_token": toks[hc["loo_top_token"]],
                "loo_is_flip": hc["loo_top_token"] in flip_idx,
                "loo_cent_token": toks[hc["loo_cent_top_token"]],
                "loo_cent_is_flip": hc["loo_cent_top_token"] in flip_idx,
                "sink_mass": hc["sink_mass"],
                "sink_norm_ratio": hc["sink_norm_ratio"],
            })
    rows.sort(key=lambda r: -r["C_nosink"])
    print(f"\nPair '{pair_out['name']}' top 8 by C (no sink):", flush=True)
    for r in rows[:8]:
        print(f"  L{r['layer']:2d} H{r['head']} | C={r['C_nosink']:.3f} (with sink {r['C_all']:.3f}) "
              f"| dC={r['delta_C']:+.3f} | LOO top: '{r['loo_token']}' flip={r['loo_is_flip']} "
              f"| sink attn={r['sink_mass']:.2f} norm x{r['sink_norm_ratio']:.1f}", flush=True)
    hit = sum(r["loo_is_flip"] for r in rows)
    print(f"  LOO argmax lands on flip token in {hit}/{len(rows)} (layer,head) cells", flush=True)
    rows_cc = sorted(rows, key=lambda r: -r["delta_C_centered"])
    print(f"Pair '{pair_out['name']}' top 8 by delta C_centered (contra - cons):", flush=True)
    for r in rows_cc[:8]:
        print(f"  L{r['layer']:2d} H{r['head']} | dC_cent={r['delta_C_centered']:+.3f} "
              f"(C_cent {r['C_centered']:.3f}) | LOO-cent top: '{r['loo_cent_token']}' flip={r['loo_cent_is_flip']}", flush=True)
    hit_cent = sum(r["loo_cent_is_flip"] for r in rows)
    print(f"  Centered LOO argmax on flip token: {hit_cent}/{len(rows)} cells", flush=True)
    top_rows.append({"pair": pair_out["name"], "top8": rows[:8], "top8_delta_centered": rows_cc[:8],
                     "loo_flip_hits": hit, "loo_cent_flip_hits": hit_cent, "total_cells": len(rows)})
results["top_heads"] = top_rows

# ============================================================
# PROBE B2: cross-pair candidate-head audit (explicit vs implicit)
# ============================================================
print("\n=== Candidate-head audit across all pairs (corpus-centered) ===", flush=True)
CANDIDATES = [(17, 1), (17, 7), (22, 5), (23, 0), (23, 1), (23, 2)]
cand_rows = []
for (l, h) in CANDIDATES:
    row = {"layer": l, "head": h}
    for split in ("explicit", "implicit", "all"):
        dcent, dns, hits, n = [], [], 0, 0
        for po in probe_b:
            if split != "all" and po.get("kind") != split:
                continue
            cons = po["prompts"]["consistent"]["per_layer"][l][h]
            cont = po["prompts"]["contradictory"]
            hc = cont["per_layer"][l][h]
            dcent.append(hc["C_centered"] - cons["C_centered"])
            dns.append(hc["C_nosink"] - cons["C_nosink"])
            hits += int(hc["loo_top_token"] in cont["flip_idx"])
            n += 1
        row[f"{split}_mean_delta_Ccent"] = float(np.mean(dcent)) if dcent else None
        row[f"{split}_mean_delta_Cnosink"] = float(np.mean(dns)) if dns else None
        row[f"{split}_loo_flip_hits"] = hits
        row[f"{split}_n"] = n
    cand_rows.append(row)
    print(f"L{l} H{h} | dCcent exp {row['explicit_mean_delta_Ccent']:+.3f} (LOO {row['explicit_loo_flip_hits']}/{row['explicit_n']}) "
          f"| imp {row['implicit_mean_delta_Ccent']:+.3f} (LOO {row['implicit_loo_flip_hits']}/{row['implicit_n']}) "
          f"| all dCcent {row['all_mean_delta_Ccent']:+.3f} dCnosink {row['all_mean_delta_Cnosink']:+.3f} "
          f"| LOO flip {row['all_loo_flip_hits']}/{row['all_n']}", flush=True)
results["candidate_heads"] = cand_rows

# Global ranking by mean delta C_corpus across all 16 pairs
global_rows = []
for l in range(L):
    for h in range(H):
        dcent, hits = [], 0
        for po in probe_b:
            cons = po["prompts"]["consistent"]["per_layer"][l][h]
            cont = po["prompts"]["contradictory"]
            hc = cont["per_layer"][l][h]
            dcent.append(hc["C_centered"] - cons["C_centered"])
            hits += int(hc["loo_top_token"] in cont["flip_idx"])
        global_rows.append({"layer": l, "head": h, "mean_delta_Ccent": float(np.mean(dcent)),
                            "loo_flip_hits": hits, "n_pairs": len(probe_b)})
global_rows.sort(key=lambda r: -r["mean_delta_Ccent"])
results["global_top_delta_Ccent"] = global_rows[:15]
print("\nGlobal top-10 by mean delta_C_corpus_centered across 16 pairs:", flush=True)
for r in global_rows[:10]:
    print(f"  L{r['layer']:2d} H{r['head']} | mean dCcent {r['mean_delta_Ccent']:+.3f} | LOO flip {r['loo_flip_hits']}/{r['n_pairs']}", flush=True)
results["global_top_loo"] = sorted(global_rows, key=lambda r: -r["loo_flip_hits"])[:15]
print("Global top-10 by LOO-flip hits:", flush=True)
for r in results["global_top_loo"][:10]:
    print(f"  L{r['layer']:2d} H{r['head']} | LOO flip {r['loo_flip_hits']}/{r['n_pairs']} | mean dCcent {r['mean_delta_Ccent']:+.3f}", flush=True)

with open("smol_probe_results_v2.json", "w") as f:
    json.dump(results, f, indent=1)
print("\nSaved smol_probe_results_v2.json", flush=True)
