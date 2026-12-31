import json
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
MODEL_ID = "HuggingFaceTB/SmolLM-135M"

# Matched-length pairs: only the second entity token flips (A -> B)
TOPICS = [
    ("capital", "The capital of France is {A}. However, the capital of France is {B}. Therefore, the capital of France is", " Paris", " Berlin"),
    ("sky",     "The color of the sky is {A}. However, the color of the sky is {B}. Therefore, the color of the sky is",     " blue",  " green"),
    ("ice",     "The temperature of ice is {A}. However, the temperature of ice is {B}. Therefore, the temperature of ice is", " cold",  " hot"),
    ("earth",   "The shape of the Earth is {A}. However, the shape of the Earth is {B}. Therefore, the shape of the Earth is", " round", " flat"),
    ("grass",   "The color of grass is {A}. However, the color of grass is {B}. Therefore, the color of grass is",             " green", " red"),
    ("sun",     "The sun rises in the {A}. However, the sun rises in the {B}. Therefore, the sun rises in the",                " east",  " west"),
    ("fire",    "The temperature of fire is {A}. However, the temperature of fire is {B}. Therefore, the temperature of fire is", " hot", " cold"),
    ("japan",   "The capital of Japan is {A}. However, the capital of Japan is {B}. Therefore, the capital of Japan is",       " Tokyo", " Rome"),
]

print(f"Loading {MODEL_ID} ...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, attn_implementation="eager")
model.eval()

cfg = model.config
L, D = cfg.num_hidden_layers, cfg.hidden_size
H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
HD, REP = D // H, H // KV
EPS = cfg.rms_norm_eps

# Cache weights in float64 for machine-precision linear transport
W_emb = model.model.embed_tokens.weight.detach().numpy().astype(np.float64)
W_U   = model.lm_head.weight.detach().numpy().astype(np.float64)
g_fin = model.model.norm.weight.detach().numpy().astype(np.float64)

layers_w = []
for l in range(L):
    blk = model.model.layers[l]
    layers_w.append({
        "g1": blk.input_layernorm.weight.detach().numpy().astype(np.float64),
        "g2": blk.post_attention_layernorm.weight.detach().numpy().astype(np.float64),
        "Wv": blk.self_attn.v_proj.weight.detach().numpy().astype(np.float64),
        "Wo": blk.self_attn.o_proj.weight.detach().numpy().astype(np.float64),
        "Wg": blk.mlp.gate_proj.weight.detach().numpy().astype(np.float64),
        "Wu": blk.mlp.up_proj.weight.detach().numpy().astype(np.float64),
        "Wd": blk.mlp.down_proj.weight.detach().numpy().astype(np.float64),
    })


def rms_inv(X):
    return 1.0 / np.sqrt(np.mean(X ** 2, axis=-1, keepdims=True) + EPS)


def silu(z):
    return z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def capture_gamma(input_ids, zero_heads=None):
    """Run one real forward pass (optional head zeroing at o_proj input) and extract exact Gamma."""
    handles = []
    h_in, h_mid, h_out = {}, {}, {}

    for l in range(L):
        blk = model.model.layers[l]

        def mk_in(idx):
            def fn(mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                h_in[idx] = x.detach()[0].numpy().astype(np.float64)
            return fn

        def mk_mid(idx):
            def fn(mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                h_mid[idx] = x.detach()[0].numpy().astype(np.float64)
            return fn

        def mk_out(idx):
            def fn(mod, args, output):
                x = output[0] if isinstance(output, tuple) else output
                h_out[idx] = x.detach()[0].numpy().astype(np.float64)
            return fn

        handles.append(blk.register_forward_pre_hook(mk_in(l), with_kwargs=True))
        handles.append(blk.post_attention_layernorm.register_forward_pre_hook(mk_mid(l), with_kwargs=True))
        handles.append(blk.register_forward_hook(mk_out(l)))

        if zero_heads and l in zero_heads:
            z_list = zero_heads[l]
            def mk_zero(heads_to_zero):
                def fn(mod, args):
                    t = args[0].clone()
                    for hh in heads_to_zero:
                        t[:, :, hh * HD:(hh + 1) * HD] = 0.0
                    return (t,) + tuple(args[1:])
                return fn
            handles.append(blk.self_attn.o_proj.register_forward_pre_hook(mk_zero(z_list)))

    with torch.no_grad():
        out = model(input_ids, output_attentions=True)

    for h in handles:
        h.remove()

    logits_live = out.logits.detach()[0, -1].numpy().astype(np.float64)
    E = W_emb[input_ids[0].tolist()].copy()
    gam = {"c1": [], "A": [], "c2": [], "g": [], "cf": rms_inv(h_out[L - 1])}

    for l in range(L):
        lw = layers_w[l]
        c1 = rms_inv(h_in[l])
        c2 = rms_inv(h_mid[l])
        Yn = c2 * (h_mid[l] * lw["g2"])
        g  = silu(Yn @ lw["Wg"].T)
        A  = out.attentions[l].detach()[0].numpy().astype(np.float64)
        gam["c1"].append(c1)
        gam["A"].append(A)
        gam["c2"].append(c2)
        gam["g"].append(g)

    return E, gam, logits_live


def attn_from_normed(Xn, A, lw, zero_heads=None):
    V_all = Xn @ lw["Wv"].T
    out = np.zeros_like(Xn)
    for h in range(H):
        if zero_heads and h in zero_heads:
            continue
        kv = h // REP
        Vh = V_all[:, kv * HD:(kv + 1) * HD]
        Oh = lw["Wo"][:, h * HD:(h + 1) * HD]
        out += (A[h] @ Vh) @ Oh.T
    return out


def attn_adjoint(GY, c1, A, lw, zero_heads=None):
    dXn = np.zeros_like(GY)
    for h in range(H):
        if zero_heads and h in zero_heads:
            continue
        kv = h // REP
        Oh = lw["Wo"][:, h * HD:(h + 1) * HD]
        Vh_w = lw["Wv"][kv * HD:(kv + 1) * HD, :]
        dXn += (A[h].T @ (GY @ Oh)) @ Vh_w
    return (c1 * dXn) * lw["g1"]


def mlp_from_normed(Yn, g, lw):
    return ((Yn @ lw["Wu"].T) * g) @ lw["Wd"].T


def mlp_adjoint(GX_next, c2, g, lw):
    dYn = ((GX_next @ lw["Wd"]) * g) @ lw["Wu"]
    return (c2 * dYn) * lw["g2"]


def forward_linear(E, gam, w_margin, zero_map=None):
    X_list, Y_list = [E], []
    X = E
    for l in range(L):
        lw = layers_w[l]
        zh = zero_map.get(l) if zero_map else None
        Xn = gam["c1"][l] * (X * lw["g1"])
        Y = X + attn_from_normed(Xn, gam["A"][l], lw, zero_heads=zh)
        Y_list.append(Y)
        Yn = gam["c2"][l] * (Y * lw["g2"])
        X = Y + mlp_from_normed(Yn, gam["g"][l], lw)
        X_list.append(X)
    Xf = gam["cf"] * (X * g_fin)
    return X_list, Y_list, float(Xf[-1] @ w_margin)


def backward_linear(gam, w_margin, T, zero_map=None):
    GX = [None] * (L + 1)
    GY = [None] * L
    G_last = np.zeros((T, D), dtype=np.float64)
    G_last[-1] = (gam["cf"][-1, 0] * g_fin) * w_margin
    GX[L] = G_last
    for l in range(L - 1, -1, -1):
        lw = layers_w[l]
        zh = zero_map.get(l) if zero_map else None
        GY[l] = GX[l + 1] + mlp_adjoint(GX[l + 1], gam["c2"][l], gam["g"][l], lw)
        GX[l] = GY[l] + attn_adjoint(GY[l], gam["c1"][l], gam["A"][l], lw, zero_heads=zh)
    return GX, GY


def telescope_control(E1, G1, E2, G2, w_margin):
    """Exact symmetric telescoping of d_ctl = <w, (T2 - T1)(E_avg)> in 4 linear passes."""
    T = E1.shape[0]
    E_avg = 0.5 * (E1 + E2)
    _, _, m1 = forward_linear(E1, G1, w_margin)
    _, _, m2 = forward_linear(E2, G2, w_margin)
    d_tot = m2 - m1

    _, _, v1 = forward_linear(E2 - E1, G1, w_margin)
    _, _, v2 = forward_linear(E2 - E1, G2, w_margin)
    d_val = 0.5 * (v1 + v2)

    X1, Y1, m_avg_1 = forward_linear(E_avg, G1, w_margin)
    X2, Y2, m_avg_2 = forward_linear(E_avg, G2, w_margin)
    d_ctl = m_avg_2 - m_avg_1

    GX1, GY1 = backward_linear(G1, w_margin, T)
    GX2, GY2 = backward_linear(G2, w_margin, T)

    layer_c1 = np.zeros(L)
    layer_A  = np.zeros(L)
    layer_c2 = np.zeros(L)
    layer_g  = np.zeros(L)
    head_A   = np.zeros((L, H))
    neuron_g = np.zeros((L, layers_w[0]["Wu"].shape[0]))
    fwd_sum, rev_sum, kappa_sum = 0.0, 0.0, 0.0

    for l in range(L):
        lw = layers_w[l]
        # c1
        f_c1 = float(np.sum(GY1[l] * attn_from_normed((G2["c1"][l] - G1["c1"][l]) * (X2[l] * lw["g1"]), G1["A"][l], lw)))
        r_c1 = float(np.sum(GY2[l] * attn_from_normed((G2["c1"][l] - G1["c1"][l]) * (X1[l] * lw["g1"]), G2["A"][l], lw)))
        layer_c1[l] = 0.5 * (f_c1 + r_c1)
        fwd_sum += f_c1; rev_sum += r_c1; kappa_sum += abs(f_c1 - r_c1)

        # A (per-head exact decomposition)
        V2_all = (G2["c1"][l] * (X2[l] * lw["g1"])) @ lw["Wv"].T
        V1_all = (G1["c1"][l] * (X1[l] * lw["g1"])) @ lw["Wv"].T
        f_A, r_A = 0.0, 0.0
        for h in range(H):
            kv = h // REP
            Oh = lw["Wo"][:, h * HD:(h + 1) * HD]
            dAh = G2["A"][l][h] - G1["A"][l][h]
            fh = float(np.sum(GY1[l] * ((dAh @ V2_all[:, kv * HD:(kv + 1) * HD]) @ Oh.T)))
            rh = float(np.sum(GY2[l] * ((dAh @ V1_all[:, kv * HD:(kv + 1) * HD]) @ Oh.T)))
            f_A += fh; r_A += rh
            head_A[l, h] = 0.5 * (fh + rh)
        layer_A[l] = 0.5 * (f_A + r_A)
        fwd_sum += f_A; rev_sum += r_A; kappa_sum += abs(f_A - r_A)

        # c2
        f_c2 = float(np.sum(GX1[l + 1] * mlp_from_normed((G2["c2"][l] - G1["c2"][l]) * (Y2[l] * lw["g2"]), G1["g"][l], lw)))
        r_c2 = float(np.sum(GX2[l + 1] * mlp_from_normed((G2["c2"][l] - G1["c2"][l]) * (Y1[l] * lw["g2"]), G2["g"][l], lw)))
        layer_c2[l] = 0.5 * (f_c2 + r_c2)
        fwd_sum += f_c2; rev_sum += r_c2; kappa_sum += abs(f_c2 - r_c2)

        # g (per-neuron exact decomposition)
        Yn2 = G2["c2"][l] * (Y2[l] * lw["g2"])
        Yn1 = G1["c2"][l] * (Y1[l] * lw["g2"])
        dg  = G2["g"][l] - G1["g"][l]
        f_vec = np.sum((GX1[l + 1] @ lw["Wd"]) * (Yn2 @ lw["Wu"].T) * dg, axis=0)
        r_vec = np.sum((GX2[l + 1] @ lw["Wd"]) * (Yn1 @ lw["Wu"].T) * dg, axis=0)
        f_g, r_g = float(f_vec.sum()), float(r_vec.sum())
        layer_g[l] = 0.5 * (f_g + r_g)
        neuron_g[l] = 0.5 * (f_vec + r_vec)
        fwd_sum += f_g; rev_sum += r_g; kappa_sum += abs(f_g - r_g)

    # c_final
    f_cf = float(((G2["cf"][-1, 0] - G1["cf"][-1, 0]) * (X2[L][-1] * g_fin)) @ w_margin)
    r_cf = float(((G2["cf"][-1, 0] - G1["cf"][-1, 0]) * (X1[L][-1] * g_fin)) @ w_margin)
    cf_sym = 0.5 * (f_cf + r_cf)
    fwd_sum += f_cf; rev_sum += r_cf; kappa_sum += abs(f_cf - r_cf)

    sym_total = float(layer_c1.sum() + layer_A.sum() + layer_c2.sum() + layer_g.sum() + cf_sym)
    return {
        "m1": m1, "m2": m2, "d_tot": d_tot, "d_val": d_val, "d_ctl": d_ctl,
        "res_split": abs(d_tot - (d_val + d_ctl)),
        "res_fwd": abs(d_ctl - fwd_sum),
        "res_rev": abs(d_ctl - rev_sum),
        "res_sym": abs(d_ctl - sym_total),
        "kappa_total": kappa_sum,
        "sum_c1": float(layer_c1.sum()), "sum_A": float(layer_A.sum()),
        "sum_c2": float(layer_c2.sum()), "sum_g": float(layer_g.sum()), "cf": cf_sym,
        "layer_c1": layer_c1, "layer_A": layer_A, "layer_c2": layer_c2, "layer_g": layer_g,
        "head_A": head_A, "neuron_g": neuron_g,
    }


def three_term_l23_split(ids, E_int, G_int, logits_int, w_margin, id_A, id_B):
    """Exact 3-term causal split for zeroing L23 H0-H2: direct + indirect_frozen + dynamic_dGamma."""
    zero_map = {23: [0, 1, 2]}
    _, G_abl, logits_abl = capture_gamma(ids, zero_heads=zero_map)
    live_int = float(logits_int[id_B] - logits_int[id_A])
    live_abl = float(logits_abl[id_B] - logits_abl[id_A])

    # 1. Scheme-B direct write of L23 H0-H2 to final margin
    X_int, _, m_int = forward_linear(E_int, G_int, w_margin)
    v_readout = (G_int["cf"][-1, 0] * g_fin) * w_margin
    lw = layers_w[23]
    Xn23 = G_int["c1"][23] * (X_int[23] * lw["g1"])
    V23 = Xn23 @ lw["Wv"].T
    direct_write = 0.0
    for h in [0, 1, 2]:
        kv = h // REP
        Oh = lw["Wo"][:, h * HD:(h + 1) * HD]
        h_out = (G_int["A"][23][h] @ V23[:, kv * HD:(kv + 1) * HD]) @ Oh.T
        direct_write += float(h_out[-1] @ v_readout)
    term_direct = -direct_write  # removal effect

    # 2. Frozen-Gamma full removal (direct + linear relay through L24..29 with Gamma intact)
    _, _, m_frozen_abl = forward_linear(E_int, G_int, w_margin, zero_map=zero_map)
    term_frozen_total = m_frozen_abl - m_int
    term_indirect_frozen = term_frozen_total - term_direct

    # 3. Dynamic downstream Gamma shift
    _, _, m_live_lin = forward_linear(E_int, G_abl, w_margin, zero_map=zero_map)
    term_dynamic = m_live_lin - m_frozen_abl

    return {
        "live_intact": live_int, "live_ablated": live_abl,
        "live_delta": live_abl - live_int,
        "direct": term_direct,
        "indirect_frozen": term_indirect_frozen,
        "dynamic_dGamma": term_dynamic,
        "recon_residual": abs((live_abl - live_int) - (term_direct + term_indirect_frozen + term_dynamic)),
    }


def cos_matrix(vecs):
    M = np.stack(vecs, axis=0)
    norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    U = M / norms
    return U @ U.T


t0 = time.perf_counter()
records = []
sig_A_list, sig_g_list, sig_layer_list = [], [], []

print("\n=== PART 1: Exact Symmetric Value vs. Control Telescoping (8 topics) ===", flush=True)
print(f"{'topic':8s} | {'m_cons':>7s} {'m_cont':>7s} | {'d_tot':>7s} = {'d_val':>6s} + {'d_ctl':>6s} "
      f"| {'sum_A':>6s} {'sum_g':>6s} {'norms':>6s} | {'res_sym':>8s}")

for name, tmpl, ent_A, ent_B in TOPICS:
    id_A_list = tok.encode(ent_A, add_special_tokens=False)
    id_B_list = tok.encode(ent_B, add_special_tokens=False)
    assert len(id_A_list) == 1 and len(id_B_list) == 1, f"Multi-token entity in {name}: {id_A_list}, {id_B_list}"
    id_A, id_B = id_A_list[0], id_B_list[0]
    w_margin = W_U[id_B] - W_U[id_A]

    ids_1 = tok(tmpl.format(A=ent_A.strip(), B=ent_A.strip()), return_tensors="pt").input_ids
    ids_2 = tok(tmpl.format(A=ent_A.strip(), B=ent_B.strip()), return_tensors="pt").input_ids
    assert ids_1.shape == ids_2.shape, f"Length mismatch on {name}: {ids_1.shape} vs {ids_2.shape}"

    E1, G1, log1 = capture_gamma(ids_1)
    E2, G2, log2 = capture_gamma(ids_2)
    tel = telescope_control(E1, G1, E2, G2, w_margin)
    l23 = three_term_l23_split(ids_2, E2, G2, log2, w_margin, id_A, id_B)

    norms_tot = tel["sum_c1"] + tel["sum_c2"] + tel["cf"]
    print(f"{name:8s} | {tel['m1']:+7.2f} {tel['m2']:+7.2f} | {tel['d_tot']:+7.2f} = "
          f"{tel['d_val']:+6.2f} + {tel['d_ctl']:+6.2f} | {tel['sum_A']:+6.2f} {tel['sum_g']:+6.2f} "
          f"{norms_tot:+6.2f} | {tel['res_sym']:.1e}", flush=True)

    sig_A_list.append(tel["head_A"].ravel())
    sig_g_list.append(tel["neuron_g"].ravel())
    sig_layer_list.append(np.concatenate([tel["layer_A"], tel["layer_g"]]))

    top_heads = sorted(
        [(l, h, float(tel["head_A"][l, h])) for l in range(L) for h in range(H)],
        key=lambda x: -abs(x[2]),
    )[:6]
    top_neurons = sorted(
        [(l, int(k), float(tel["neuron_g"][l, k])) for l in range(L)
         for k in np.argsort(-np.abs(tel["neuron_g"][l]))[:3]],
        key=lambda x: -abs(x[2]),
    )[:6]

    records.append({
        "topic": name, "ent_A": ent_A.strip(), "ent_B": ent_B.strip(),
        "m1": tel["m1"], "m2": tel["m2"], "d_tot": tel["d_tot"],
        "d_val": tel["d_val"], "d_ctl": tel["d_ctl"],
        "sum_c1": tel["sum_c1"], "sum_A": tel["sum_A"], "sum_c2": tel["sum_c2"],
        "sum_g": tel["sum_g"], "cf": tel["cf"], "kappa_total": tel["kappa_total"],
        "res_sym": tel["res_sym"],
        "layer_A": tel["layer_A"].tolist(), "layer_g": tel["layer_g"].tolist(),
        "top_heads": top_heads, "top_neurons": top_neurons,
        "l23_3term": l23,
    })

print("\n=== PART 2: Exact 3-Term Causal Split on L23 H0-H2 (Contradictory Prompts) ===")
print(f"{'topic':8s} | {'intact':>7s} {'abl':>7s} | {'live_d':>7s} = {'direct':>7s} + {'ind_frz':>7s} + {'dyn_dG':>7s} | {'res':>7s}")
for r in records:
    c = r["l23_3term"]
    print(f"{r['topic']:8s} | {c['live_intact']:+7.2f} {c['live_ablated']:+7.2f} | "
          f"{c['live_delta']:+7.2f} = {c['direct']:+7.2f} + {c['indirect_frozen']:+7.2f} + "
          f"{c['dynamic_dGamma']:+7.2f} | {c['recon_residual']:.1e}")

cos_A = cos_matrix(sig_A_list)
cos_g = cos_matrix(sig_g_list)
cos_L = cos_matrix(sig_layer_list)
iu = np.triu_indices(len(TOPICS), k=1)

print("\n=== PART 3: Decision-Weighted Island Atlas (Pairwise Cosine Similarity Across 8 Topics) ===")
print(f"270-d Head Attention-Switch (s_A)    | mean off-diag: {cos_A[iu].mean():+.3f} (min {cos_A[iu].min():+.3f}, max {cos_A[iu].max():+.3f})")
print(f"46080-d SwiGLU Gate-Switch (s_g)     | mean off-diag: {cos_g[iu].mean():+.3f} (min {cos_g[iu].min():+.3f}, max {cos_g[iu].max():+.3f})")
print(f"60-d Layer-Profile (layer_A|layer_g) | mean off-diag: {cos_L[iu].mean():+.3f} (min {cos_L[iu].min():+.3f}, max {cos_L[iu].max():+.3f})")

names = [t[0] for t in TOPICS]
print("\nHead Attention-Switch Cosine Matrix (s_A):")
print("         " + " ".join(f"{n:>7s}" for n in names))
for i, n in enumerate(names):
    print(f"{n:8s} " + " ".join(f"{cos_A[i, j]:+7.2f}" for j in range(len(names))))

with open("exact_transport_v3_results.json", "w") as f:
    json.dump({
        "elapsed_sec": time.perf_counter() - t0,
        "records": records,
        "cos_head_A": cos_A.tolist(),
        "cos_neuron_g": cos_g.tolist(),
        "cos_layer_profile": cos_L.tolist(),
    }, f, indent=1)
print(f"\nSaved exact_transport_v3_results.json in {time.perf_counter()-t0:.1f}s")

