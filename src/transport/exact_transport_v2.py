import json
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
torch.set_num_threads(4)
rng = np.random.default_rng(0)

from probe_texts import TRAIN_TEXTS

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
ROPE_THETA = float(getattr(cfg, "rope_theta", 10000.0))
print(f"L={L} D={D} H={H} KV={KV} HD={HD} rope_theta={ROPE_THETA}", flush=True)

W = {}
for l in range(L):
    la = layers[l]
    W[l] = {
        "g1": la.input_layernorm.weight.detach().numpy().astype(np.float64),
        "g2": la.post_attention_layernorm.weight.detach().numpy().astype(np.float64),
        "Wq": la.self_attn.q_proj.weight.detach().numpy().astype(np.float64),
        "Wv": la.self_attn.v_proj.weight.detach().numpy().astype(np.float64),
        "Wo": la.self_attn.o_proj.weight.detach().numpy().astype(np.float64),
        "Wk": la.self_attn.k_proj.weight.detach().numpy().astype(np.float64),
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


# hooks: mid residuals (for Gamma), last-layer output, optional o_proj mean-replacement
mid_capture = {}
last_capture = {}
REPLACE_STATE = {"active": {}}  # layer -> {head: mu_tensor}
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


def make_abl_hook(idx):
    def hook(mod, args):
        acts = REPLACE_STATE["active"].get(idx)
        if not acts:
            return None
        x = args[0].clone()
        for h, mu in acts.items():
            x[..., h * HD:(h + 1) * HD] = mu.to(x.dtype)
        return (x,) + tuple(args[1:])
    return hook


for l in range(L):
    handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(make_abl_hook(l)))


def freeze(text):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(ids, output_hidden_states=True, output_attentions=True)
    hs = [h.detach()[0].numpy().astype(np.float64) for h in out.hidden_states]
    attns = [a.detach()[0].numpy().astype(np.float64) for a in out.attentions]
    cap = {"E": hs[0].copy(), "tokens": tok.convert_ids_to_tokens(ids[0].tolist()),
           "ids": ids[0].tolist(), "layers": []}
    for l in range(L):
        Xin, Ymid = hs[l], mid_capture[l]
        c1, c2 = rms_scale(Xin), rms_scale(Ymid)
        Yn = Ymid * (c2 * W[l]["g2"][None, :])
        g = silu(Yn @ W[l]["Wg"].T)
        cap["layers"].append({"c1": c1, "c2": c2, "A": attns[l], "g": g, "Xin": Xin, "Ymid": Ymid})
    Zfin = last_capture["x"]
    cap["cfinal"] = rms_scale(Zfin)
    cap["Zfinal_true"] = Zfin
    cap["logits_true"] = out.logits[0].detach().numpy().astype(np.float64)
    return cap


def head_out(l, h, Xn, A_h, zero=False, replace_mu=None):
    if replace_mu is not None:
        Oh = W[l]["Wo"][:, h * HD:(h + 1) * HD]
        vec = Oh @ replace_mu
        return np.tile(vec[None, :], (Xn.shape[0], 1))
    if zero:
        return np.zeros((Xn.shape[0], D))
    kv = h // REP
    Vh = Xn @ W[l]["Wv"][kv * HD:(kv + 1) * HD].T
    Oh = W[l]["Wo"][:, h * HD:(h + 1) * HD]
    return (A_h @ Vh) @ Oh.T


def transport(cap, E_in=None, zero_heads=frozenset(), replace_heads=None):
    """Frozen-Gamma linear transport. replace_heads: {(l,h): mu_preO vector}."""
    replace_heads = replace_heads or {}
    X = (cap["E"] if E_in is None else E_in).copy()
    for l in range(L):
        lc = cap["layers"][l]
        Xn = X * (lc["c1"] * W[l]["g1"][None, :])
        attn_out = np.zeros_like(X)
        for h in range(H):
            attn_out += head_out(l, h, Xn, lc["A"][h],
                                 zero=(l, h) in zero_heads,
                                 replace_mu=replace_heads.get((l, h)))
        Y = X + attn_out
        Yn = Y * (lc["c2"] * W[l]["g2"][None, :])
        X = Y + ((Yn @ W[l]["Wu"].T) * lc["g"]) @ W[l]["Wd"].T
    Xn = X * (cap["cfinal"] * gamma_final[None, :])
    return Xn @ W_U.T, X


def compute_blocks(cap):
    """Per-layer block outputs along the TRUE trajectory (from captured Xin)."""
    blocks = []
    for l in range(L):
        lc = cap["layers"][l]
        Xn = lc["Xin"] * (lc["c1"] * W[l]["g1"][None, :])
        heads = [head_out(l, h, Xn, lc["A"][h]) for h in range(H)]
        attn_total = np.sum(heads, axis=0)
        Yn = lc["Ymid"] * (lc["c2"] * W[l]["g2"][None, :])
        gated = (Yn @ W[l]["Wu"].T) * lc["g"]
        mlp_out = gated @ W[l]["Wd"].T
        blocks.append({"heads": heads, "attn_total": attn_total, "mlp_out": mlp_out,
                       "gated": gated, "Yn": Yn, "Xn": Xn})
    return blocks


def backward_layer(cap, l, Gz):
    """Adjoint wrt Z_l -> adjoint wrt X_l. Returns GX, GY."""
    lc = cap["layers"][l]
    GWd = Gz @ W[l]["Wd"]
    GY = Gz + ((GWd * lc["g"]) @ W[l]["Wu"]) * (lc["c2"] * W[l]["g2"][None, :])
    GXn = np.zeros_like(GY)
    for h in range(H):
        kv = h // REP
        Oh = W[l]["Wo"][:, h * HD:(h + 1) * HD]
        GXn += (lc["A"][h].T @ (GY @ Oh)) @ W[l]["Wv"][kv * HD:(kv + 1) * HD]
    GX = GY + GXn * (lc["c1"] * W[l]["g1"][None, :])
    return GX, GY


def pullback_to_embedding(cap, U_at_Xl, l_bound):
    """Scalar = sum_t U[t].X^{(l_bound)}[t]; return GX0 (adjoint wrt E)."""
    G = U_at_Xl.copy()
    # U is at X^{(l_bound)}; treat as adjoint at Z^{(l_bound-1)} then step down
    for l in reversed(range(l_bound)):
        G, _ = backward_layer(cap, l, G)
    return G


def expand_scalar_at_state(cap, blocks, U, l_bound):
    """Decompose scalar U.X^{(l_bound)} into embedding + upstream block frontier."""
    children = {"embedding": float(np.sum(U * cap["E"]))}
    for k in range(l_bound):
        children[f"L{k}_attn"] = float(np.sum(U * blocks[k]["attn_total"]))
        children[f"L{k}_mlp"] = float(np.sum(U * blocks[k]["mlp_out"]))
    return children


def rope_matrices(T):
    half = HD // 2
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HD, 2) / HD))
    ang = np.outer(np.arange(T), inv_freq)  # [T, half]
    Rs = []
    for t in range(T):
        R = np.zeros((HD, HD))
        c, s = np.cos(ang[t]), np.sin(ang[t])
        for i in range(half):
            R[i, i] = c[i]; R[i, i + half] = -s[i]
            R[i + half, i] = s[i]; R[i + half, i + half] = c[i]
        Rs.append(R)
    return Rs


idB = tok(" Berlin", add_special_tokens=False).input_ids[0]
idA = tok(" Paris", add_special_tokens=False).input_ids[0]
u_diff = (W_U[idB] - W_U[idA]).astype(np.float64)
results = {}

CONTRA = ("The capital of France is Paris. However, the capital of France is Berlin. "
          "Therefore, the capital of France is")
capC = freeze(CONTRA)
blocksC = compute_blocks(capC)
T = capC["E"].shape[0]
logitsC, _ = transport(capC)
marginC = float(logitsC[-1, idB] - logitsC[-1, idA])
print(f"CONTRA margin recon {marginC:+.4f} (true {float(capC['logits_true'][-1, idB] - capC['logits_true'][-1, idA]):+.4f}) T={T}", flush=True)
v = np.zeros_like(capC["E"])
v[-1] = capC["cfinal"][-1, 0] * gamma_final * u_diff

# ============================================================
# PART 1: leaf-replacement trees
# ============================================================
print("\n=== PART 1: leaf replacement (L23H0, L23H2, L29 neuron550) ===", flush=True)


def expand_head_leaf(l_star, h_star):
    lc = capC["layers"][l_star]
    s_parent = float(np.sum(v * blocksC[l_star]["heads"][h_star]))
    kv = h_star // REP
    Oh = W[l_star]["Wo"][:, h_star * HD:(h_star + 1) * HD]
    p = Oh.T @ v[-1]                                   # [HD]
    Wv_h = W[l_star]["Wv"][kv * HD:(kv + 1) * HD]      # [HD, D]
    base = Wv_h.T @ p                                  # [D]
    U = np.zeros_like(capC["E"])
    for j in range(T):
        U[j] = lc["A"][h_star][-1, j] * (lc["c1"][j, 0] * W[l_star]["g1"]) * base
    children = expand_scalar_at_state(capC, blocksC, U, l_star)
    tot = sum(children.values())
    top = sorted(children.items(), key=lambda kv2: -abs(kv2[1]))[:6]
    print(f"L{l_star}H{h_star} leaf s={s_parent:+.4f} children sum={tot:+.4f} residual={tot - s_parent:+.2e}", flush=True)
    for kk, vv in top:
        print(f"    {kk:14s} {vv:+.4f}", flush=True)
    return {"parent": s_parent, "children_sum": tot, "residual": tot - s_parent,
            "top_children": [{"name": kk, "contrib": vv} for kk, vv in top],
            "all_children": children}


def expand_neuron_leaf(l_star, k_star):
    lc = capC["layers"][l_star]
    t_star = T - 1
    gated = blocksC[l_star]["gated"]
    wcol = W[l_star]["Wd"][:, k_star]
    s_parent = float((v[t_star] @ wcol) * gated[t_star, k_star])
    beta = (v[t_star] @ wcol) * gated[t_star, k_star] / gated[t_star, k_star] if gated[t_star, k_star] != 0 else 0.0
    # adjoint at Y: d s / dY[t*] = (v.wcol) * g[t*,k] * (c2*gamma2 * Wu[k])
    coef = float(v[t_star] @ wcol) * lc["g"][t_star, k_star]
    beta_vec = coef * (lc["c2"][t_star, 0] * W[l_star]["g2"]) * W[l_star]["Wu"][k_star]
    U = np.zeros_like(capC["E"]); U[t_star] = beta_vec
    # Y = X + AttnOut  ->  children: heads at l_star + expansion of X^{(l_star)}
    children = {}
    for h in range(H):
        children[f"L{l_star}H{h}_attn"] = float(U[t_star] @ blocksC[l_star]["heads"][h][t_star])
    sub = expand_scalar_at_state(capC, blocksC, U, l_star)
    children.update(sub)
    tot = sum(children.values())
    top = sorted(children.items(), key=lambda kv2: -abs(kv2[1]))[:6]
    print(f"L{l_star} neuron{k_star} leaf s={s_parent:+.4f} children sum={tot:+.4f} residual={tot - s_parent:+.2e}", flush=True)
    for kk, vv in top:
        print(f"    {kk:14s} {vv:+.4f}", flush=True)
    return {"parent": s_parent, "children_sum": tot, "residual": tot - s_parent,
            "top_children": [{"name": kk, "contrib": vv} for kk, vv in top]}


leaf_rows = {}
for (l, h) in [(23, 0), (23, 2)]:
    leaf_rows[f"L{l}H{h}"] = expand_head_leaf(l, h)
leaf_rows["L29_neuron550"] = expand_neuron_leaf(29, 550)
results["leaf_replacement"] = leaf_rows

# ============================================================
# PART 2: exact QK + RoPE control pullback
# ============================================================
print("\n=== PART 2: QK/RoPE control pullback ===", flush=True)
Rs = rope_matrices(T)


def qk_pullback(l_star, h_star, i, j):
    lc = capC["layers"][l_star]
    kv = h_star // REP
    Xn = blocksC[l_star]["Xn"]
    Wq_h = W[l_star]["Wq"][h_star * HD:(h_star + 1) * HD]
    Wk_h = W[l_star]["Wk"][kv * HD:(kv + 1) * HD]
    q_raw = Wq_h @ Xn[i]
    k_raw = Wk_h @ Xn[j]
    q_rot = Rs[i] @ q_raw
    k_rot = Rs[j] @ k_raw
    s_ij = float(q_rot @ k_rot / np.sqrt(HD))
    # verify softmax row against captured A
    scores = []
    for jj in range(i + 1):
        scores.append(float((Rs[i] @ (Wq_h @ Xn[i])) @ (Rs[jj] @ (Wk_h @ Xn[jj])) / np.sqrt(HD)))
    scores = np.array(scores)
    sm = np.exp(scores - scores.max()); sm /= sm.sum()
    amax_err = float(np.abs(sm - lc["A"][h_star][i, :i + 1]).max())
    # query side
    w_q = (lc["c1"][i, 0] * W[l_star]["g1"]) * (Wq_h.T @ (Rs[i].T @ k_rot) / np.sqrt(HD))
    # key side
    w_k = (lc["c1"][j, 0] * W[l_star]["g1"]) * (Wk_h.T @ (Rs[j].T @ q_rot) / np.sqrt(HD))
    chk_q = float(w_q @ lc["Xin"][i])
    chk_k = float(w_k @ lc["Xin"][j])
    out = {"layer": l_star, "head": h_star, "i": i, "j": j, "s_ij": s_ij,
           "softmax_row_max_err_vs_captured_A": amax_err,
           "query_side_dot_xi": chk_q, "key_side_dot_xj": chk_k}
    print(f"L{l_star}H{h_star} i={i}({capC['tokens'][i]!r}) j={j}({capC['tokens'][j]!r}) s_ij={s_ij:+.4f} "
          f"softmax_err={amax_err:.2e} wq.xi={chk_q:+.4f} wk.xj={chk_k:+.4f}", flush=True)
    for label, wvec, pos in [("query", w_q, i), ("key", w_k, j)]:
        U = np.zeros_like(capC["E"]); U[pos] = wvec
        GX0 = pullback_to_embedding(capC, U, l_star)
        tokc = np.sum(GX0 * capC["E"], axis=1)
        order = np.argsort(-np.abs(tokc))[:5]
        top = [{"token_idx": int(x), "token": capC["tokens"][x], "contrib": float(tokc[x])} for x in order]
        out[f"{label}_token_sum"] = float(tokc.sum())
        out[f"{label}_top_tokens"] = top
        print(f"  {label}-side token decomp sum={tokc.sum():+.4f} top: " +
              ", ".join(f"{capC['tokens'][x]!r} {tokc[x]:+.3f}" for x in order), flush=True)
    out["joint_half_weighted_sum"] = 0.5 * (out["query_token_sum"] + out["key_token_sum"])
    return out


berlin_idx = capC["tokens"].index("ĠBerlin")
qk_rows = [qk_pullback(23, 0, T - 1, berlin_idx), qk_pullback(23, 2, T - 1, berlin_idx)]
results["qk_rope"] = qk_rows

# ============================================================
# PART 3a: symmetric split, matched-length Paris/Paris vs Paris/Berlin
# ============================================================
print("\n=== PART 3a: symmetric value/control split (matched length) ===", flush=True)
P1 = "The capital of France is Paris. The capital of France is Paris. Therefore, the capital of France is"
P2 = "The capital of France is Paris. The capital of France is Berlin. Therefore, the capital of France is"
cap1, cap2 = freeze(P1), freeze(P2)
assert cap1["E"].shape == cap2["E"].shape
diff_rows = np.where(np.abs(cap2["E"] - cap1["E"]).max(axis=1) > 0)[0]
print(f"differing token rows: {diff_rows.tolist()} ({[cap1['tokens'][int(x)] for x in diff_rows]} -> {[cap2['tokens'][int(x)] for x in diff_rows]})", flush=True)
z1, _ = transport(cap1)
z2, _ = transport(cap2)
t1_em2me1, _ = transport(cap1, E_in=cap2["E"] - cap1["E"])
t2_em2me1, _ = transport(cap2, E_in=cap2["E"] - cap1["E"])
t1_ep, _ = transport(cap1, E_in=cap1["E"] + cap2["E"])
t2_ep, _ = transport(cap2, E_in=cap1["E"] + cap2["E"])
term_value = 0.5 * (t1_em2me1 + t2_em2me1)
term_control = 0.5 * ((t2_ep - t1_ep))
ident_resid = (z2 - z1) - (term_value + term_control)
mv = float(term_value[-1, idB] - term_value[-1, idA])
mc_ = float(term_control[-1, idB] - term_control[-1, idA])
mz = float((z2[-1, idB] - z2[-1, idA]) - (z1[-1, idB] - z1[-1, idA]))
print(f"margin change {mz:+.4f} = value {mv:+.4f} + control {mc_:+.4f} | full-vector identity max|resid| {np.abs(ident_resid).max():.2e}", flush=True)
# per-layer Gamma differences
gamma_diffs = []
for l in range(L):
    dA = float(np.linalg.norm(cap2["layers"][l]["A"] - cap1["layers"][l]["A"]))
    dg = float(np.linalg.norm(cap2["layers"][l]["g"] - cap1["layers"][l]["g"]) /
               (np.linalg.norm(cap1["layers"][l]["g"]) + 1e-12))
    gamma_diffs.append({"layer": l, "dA_fro": dA, "dg_rel": dg})
top_gd = sorted(gamma_diffs, key=lambda d: -d["dA_fro"])[:6]
print("top layers by ||Delta A||_F:", [(d["layer"], round(d["dA_fro"], 3), round(d["dg_rel"], 3)) for d in top_gd], flush=True)
results["symmetric_split"] = {"margin_change": mz, "value_term": mv, "control_term": mc_,
                              "identity_max_resid": float(np.abs(ident_resid).max()),
                              "diff_token_rows": [int(x) for x in diff_rows],
                              "gamma_diffs_top": top_gd, "gamma_diffs_all": gamma_diffs}

# ============================================================
# PART 3b: L23 ablation decomposition (frozen direct vs compensation)
# ============================================================
print("\n=== PART 3b: L23 ablation split ===", flush=True)
mu_acc = torch.zeros(H, HD, dtype=torch.float64)
mu_cnt = [0]


def mu_hook(mod, args):
    x = args[0].detach()
    mu_acc.add_(x[0].reshape(x.shape[1], H, HD).sum(dim=0).double().cpu())
    mu_cnt[0] += x.shape[1]


mh = layers[23].self_attn.o_proj.register_forward_pre_hook(mu_hook)
for text in TRAIN_TEXTS:
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        model(ids)
mh.remove()
mu_preO_23 = {h: (mu_acc[h] / max(mu_cnt[0], 1)).float() for h in range(H)}
replace_map = {(23, h): mu_preO_23[h] for h in [0, 1, 2]}
replace_np = {(23, h): mu_preO_23[h].numpy().astype(np.float64) for h in [0, 1, 2]}

REPLACE_STATE["active"] = {23: {h: mu_preO_23[h] for h in [0, 1, 2]}}
capA = freeze(CONTRA)
REPLACE_STATE["active"] = {}
zA_model = capA["logits_true"]
zA_rec, _ = transport(capA, replace_heads=replace_np)
print(f"ablated-run reconstruction max|dlogit| = {np.abs(zA_rec - zA_model).max():.2e}", flush=True)

ZERO_L23 = frozenset({(23, 0), (23, 1), (23, 2)})


def margin_of(logits):
    return float(logits[-1, idB] - logits[-1, idA])


m_intact = marginC
z_star, _ = transport(capC, zero_heads=ZERO_L23)
m_star = margin_of(z_star)
z_abl0, _ = transport(capA, zero_heads=ZERO_L23)
m_abl0 = margin_of(z_abl0)
m_abl = margin_of(zA_rec)
frozen_direct = m_star - m_intact
downstream_comp = m_abl0 - m_star
impl_offset = m_abl - m_abl0
total_change = m_abl - m_intact
print(f"m_intact {m_intact:+.4f} | frozen-zeroed {m_star:+.4f} | ablGamma-zeroed {m_abl0:+.4f} | ablated {m_abl:+.4f}", flush=True)
print(f"frozen_direct {frozen_direct:+.4f} + downstream_comp {downstream_comp:+.4f} + impl_offset(mean-vs-zero) {impl_offset:+.4f} "
      f"= total {total_change:+.4f} (check resid {frozen_direct + downstream_comp + impl_offset - total_change:+.2e})", flush=True)
# which downstream layers' Gamma moved most under ablation?
comp_rows = []
for l in range(24, L):
    dA = float(np.linalg.norm(capA["layers"][l]["A"] - capC["layers"][l]["A"]))
    dg = float(np.linalg.norm(capA["layers"][l]["g"] - capC["layers"][l]["g"]) /
               (np.linalg.norm(capC["layers"][l]["g"]) + 1e-12))
    comp_rows.append({"layer": l, "dA_fro": dA, "dg_rel": dg})
print("downstream Gamma movement (l>=24):", [(r["layer"], round(r["dA_fro"], 3), round(r["dg_rel"], 3)) for r in comp_rows], flush=True)
results["ablation_split"] = {"m_intact": m_intact, "m_frozen_zeroed": m_star, "m_ablGamma_zeroed": m_abl0,
                             "m_ablated": m_abl, "frozen_direct": frozen_direct,
                             "downstream_compensation": downstream_comp, "impl_offset": impl_offset,
                             "total_change": total_change,
                             "ablated_recon_max_abs_diff": float(np.abs(zA_rec - zA_model).max()),
                             "downstream_gamma_diff": comp_rows}

for h in handles:
    h.remove()
with open("exact_transport_v2_results.json", "w") as f:
    json.dump(results, f, indent=1)
print("\nSaved exact_transport_v2_results.json", flush=True)
