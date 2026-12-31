import gc
import json
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(12)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Ungated models that fit comfortably in 16 GB Kaggle T4 VRAM in float32
MODELS = [
    "HuggingFaceTB/SmolLM2-1.7B",  # 24L, d=2048, no QKV bias (direct scale-up of SmolLM-135M)
    "Qwen/Qwen2.5-1.5B",           # 28L, d=1536, with QKV bias (tests affine bias transport)
]

# 10 matched topics: 2 proper-noun capitals + 8 physical properties (incl. inverse pairs ice/fire, sun/moon)
TOPICS = [
    ("capital", "The capital of France is {A}. However, the capital of France is {B}. Therefore, the capital of France is", " Paris", " Berlin"),
    ("japan",   "The capital of Japan is {A}. However, the capital of Japan is {B}. Therefore, the capital of Japan is",    " Tokyo", " Rome"),
    ("sky",     "The color of the sky is {A}. However, the color of the sky is {B}. Therefore, the color of the sky is",    " blue",  " green"),
    ("grass",   "The color of grass is {A}. However, the color of grass is {B}. Therefore, the color of grass is",          " green", " red"),
    ("ice",     "The temperature of ice is {A}. However, the temperature of ice is {B}. Therefore, the temperature of ice is", " cold", " hot"),
    ("fire",    "The temperature of fire is {A}. However, the temperature of fire is {B}. Therefore, the temperature of fire is", " hot", " cold"),
    ("earth",   "The shape of the Earth is {A}. However, the shape of the Earth is {B}. Therefore, the shape of the Earth is", " round", " flat"),
    ("sun",     "The sun rises in the {A}. However, the sun rises in the {B}. Therefore, the sun rises in the",             " east",  " west"),
    ("snow",    "The color of snow is {A}. However, the color of snow is {B}. Therefore, the color of snow is",             " white", " black"),
    ("coal",    "The color of coal is {A}. However, the color of coal is {B}. Therefore, the color of coal is",             " black", " white"),
]


def rms_inv_t(X, eps):
    return torch.rsqrt(torch.mean(X * X, dim=-1, keepdim=True) + eps)


def silu_t(z):
    return z * torch.sigmoid(z)


class ExactTransportEngine:
    def __init__(self, model_id):
        print(f"\n==================== Loading {model_id} on {DEVICE} ====================", flush=True)
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32, attn_implementation="eager"
        ).to(DEVICE)
        self.model.eval()

        cfg = self.model.config
        self.L = cfg.num_hidden_layers
        self.D = cfg.hidden_size
        self.H = cfg.num_attention_heads
        self.KV = cfg.num_key_value_heads
        self.HD = getattr(cfg, "head_dim", self.D // self.H)
        self.REP = self.H // self.KV
        self.FF = cfg.intermediate_size
        self.EPS = cfg.rms_norm_eps

        has_bv = self.model.model.layers[0].self_attn.v_proj.bias is not None
        print(f"L={self.L} D={self.D} H={self.H} KV={self.KV} HD={self.HD} FF={self.FF} v_bias={has_bv}", flush=True)

    def _layer_f64(self, l):
        blk = self.model.model.layers[l]
        sa, mlp = blk.self_attn, blk.mlp
        bv = sa.v_proj.bias.detach().to(torch.float64) if sa.v_proj.bias is not None else None
        bo = sa.o_proj.bias.detach().to(torch.float64) if sa.o_proj.bias is not None else None
        return (
            blk.input_layernorm.weight.detach().to(torch.float64),
            blk.post_attention_layernorm.weight.detach().to(torch.float64),
            sa.v_proj.weight.detach().to(torch.float64),
            bv,
            sa.o_proj.weight.detach().to(torch.float64),
            bo,
            mlp.gate_proj.weight.detach().to(torch.float64),
            mlp.up_proj.weight.detach().to(torch.float64),
            mlp.down_proj.weight.detach().to(torch.float64),
        )

    @torch.no_grad()
    def capture_gamma(self, input_ids, zero_map=None):
        handles = []
        h_in, h_mid, h_out = {}, {}, {}
        for l in range(self.L):
            blk = self.model.model.layers[l]

            def mk_in(idx):
                def fn(mod, args, kwargs):
                    x = args[0] if args else kwargs["hidden_states"]
                    h_in[idx] = x.detach()[0].to(torch.float64)
                return fn

            def mk_mid(idx):
                def fn(mod, args, kwargs):
                    x = args[0] if args else kwargs["hidden_states"]
                    h_mid[idx] = x.detach()[0].to(torch.float64)
                return fn

            def mk_out(idx):
                def fn(mod, args, output):
                    x = output[0] if isinstance(output, tuple) else output
                    h_out[idx] = x.detach()[0].to(torch.float64)
                return fn

            handles.append(blk.register_forward_pre_hook(mk_in(l), with_kwargs=True))
            handles.append(blk.post_attention_layernorm.register_forward_pre_hook(mk_mid(l), with_kwargs=True))
            handles.append(blk.register_forward_hook(mk_out(l)))

            if zero_map and l in zero_map:
                z_heads = zero_map[l]
                hd = self.HD
                def mk_zero(hs):
                    def fn(mod, args):
                        t = args[0].clone()
                        for hh in hs:
                            t[:, :, hh * hd:(hh + 1) * hd] = 0.0
                        return (t,) + tuple(args[1:])
                    return fn
                handles.append(blk.self_attn.o_proj.register_forward_pre_hook(mk_zero(z_heads)))

        out = self.model(input_ids.to(DEVICE), output_attentions=True)
        for h in handles:
            h.remove()

        logits_live = out.logits.detach()[0, -1].to(torch.float64)
        E = self.model.model.embed_tokens(input_ids.to(DEVICE)).detach()[0].to(torch.float64)
        gam = {"c1": [], "A": [], "c2": [], "g": [], "cf": rms_inv_t(h_out[self.L - 1], self.EPS)}

        for l in range(self.L):
            g1, g2, _, _, _, _, Wg, _, _ = self._layer_f64(l)
            c1 = rms_inv_t(h_in[l], self.EPS)
            c2 = rms_inv_t(h_mid[l], self.EPS)
            Yn = c2 * (h_mid[l] * g2)
            g = silu_t(Yn @ Wg.T)
            A = out.attentions[l].detach()[0].to(torch.float64)  # [H, T, T]
            gam["c1"].append(c1)
            gam["A"].append(A)
            gam["c2"].append(c2)
            gam["g"].append(g)

        return E, gam, logits_live

    def _attn_apply(self, Xn, A, Wv, bv, Wo, bo, include_bias=True, zero_heads=None):
        T = Xn.shape[0]
        V_all = Xn @ Wv.T
        if include_bias and bv is not None:
            V_all = V_all + bv
        V_kv = V_all.view(T, self.KV, self.HD).transpose(0, 1)  # [KV, T, HD]
        V_h = V_kv.repeat_interleave(self.REP, dim=0)           # [H, T, HD]
        ctx = torch.bmm(A, V_h)                                 # [H, T, HD]
        if zero_heads:
            for hh in zero_heads:
                ctx[hh].zero_()
        ctx_cat = ctx.transpose(0, 1).reshape(T, self.H * self.HD)
        out = ctx_cat @ Wo.T
        if include_bias and bo is not None:
            out = out + bo
        return out

    def _attn_adjoint(self, GY, c1, A, g1, Wv, Wo, zero_heads=None):
        T = GY.shape[0]
        dctx = (GY @ Wo).view(T, self.H, self.HD).transpose(0, 1)  # [H, T, HD]
        if zero_heads:
            for hh in zero_heads:
                dctx[hh].zero_()
        dV_h = torch.bmm(A.transpose(1, 2), dctx)                  # [H, T, HD]
        dV_kv = dV_h.view(self.KV, self.REP, T, self.HD).sum(dim=1)  # [KV, T, HD]
        dV_all = dV_kv.transpose(0, 1).reshape(T, self.KV * self.HD)
        dXn = dV_all @ Wv
        return (c1 * dXn) * g1

    @torch.no_grad()
    def forward_linear(self, E, gam, w_margin, include_bias=True, zero_map=None):
        X_list, Y_list = [E], []
        X = E
        g_fin = self.model.model.norm.weight.detach().to(torch.float64)
        for l in range(self.L):
            g1, g2, Wv, bv, Wo, bo, _, Wu, Wd = self._layer_f64(l)
            zh = zero_map.get(l) if zero_map else None
            Xn = gam["c1"][l] * (X * g1)
            Y = X + self._attn_apply(Xn, gam["A"][l], Wv, bv, Wo, bo, include_bias=include_bias, zero_heads=zh)
            Y_list.append(Y)
            Yn = gam["c2"][l] * (Y * g2)
            X = Y + ((Yn @ Wu.T) * gam["g"][l]) @ Wd.T
            X_list.append(X)
        Xf = gam["cf"] * (X * g_fin)
        return X_list, Y_list, float((Xf[-1] @ w_margin).item())

    @torch.no_grad()
    def backward_linear(self, gam, w_margin, T, zero_map=None):
        GX = [None] * (self.L + 1)
        GY = [None] * self.L
        g_fin = self.model.model.norm.weight.detach().to(torch.float64)
        G_last = torch.zeros((T, self.D), dtype=torch.float64, device=DEVICE)
        G_last[-1] = (gam["cf"][-1, 0] * g_fin) * w_margin
        GX[self.L] = G_last
        for l in range(self.L - 1, -1, -1):
            g1, g2, Wv, _, Wo, _, _, Wu, Wd = self._layer_f64(l)
            zh = zero_map.get(l) if zero_map else None
            dYn = ((GX[l + 1] @ Wd) * gam["g"][l]) @ Wu
            GY[l] = GX[l + 1] + (gam["c2"][l] * dYn) * g2
            GX[l] = GY[l] + self._attn_adjoint(GY[l], gam["c1"][l], gam["A"][l], g1, Wv, Wo, zero_heads=zh)
        return GX, GY

    @torch.no_grad()
    def telescope(self, E1, G1, E2, G2, w_margin):
        T = E1.shape[0]
        E_avg = 0.5 * (E1 + E2)
        g_fin = self.model.model.norm.weight.detach().to(torch.float64)

        _, _, m1 = self.forward_linear(E1, G1, w_margin, include_bias=True)
        _, _, m2 = self.forward_linear(E2, G2, w_margin, include_bias=True)
        d_tot = m2 - m1

        # Value pass MUST use include_bias=False (pure linear operator on E2 - E1)
        _, _, v1 = self.forward_linear(E2 - E1, G1, w_margin, include_bias=False)
        _, _, v2 = self.forward_linear(E2 - E1, G2, w_margin, include_bias=False)
        d_val = 0.5 * (v1 + v2)

        # Control pass uses include_bias=True on E_avg
        X1, Y1, m_avg1 = self.forward_linear(E_avg, G1, w_margin, include_bias=True)
        X2, Y2, m_avg2 = self.forward_linear(E_avg, G2, w_margin, include_bias=True)
        d_ctl = m_avg2 - m_avg1

        GX1, GY1 = self.backward_linear(G1, w_margin, T)
        GX2, GY2 = self.backward_linear(G2, w_margin, T)

        layer_c1 = np.zeros(self.L)
        layer_A  = np.zeros(self.L)
        layer_c2 = np.zeros(self.L)
        layer_g  = np.zeros(self.L)
        head_A   = np.zeros((self.L, self.H))
        neuron_g = np.zeros((self.L, self.FF))
        fwd_sum, rev_sum, kappa = 0.0, 0.0, 0.0

        for l in range(self.L):
            g1, g2, Wv, bv, Wo, bo, _, Wu, Wd = self._layer_f64(l)

            # c1 (purely linear delta in Xn -> include_bias=False)
            dc1 = G2["c1"][l] - G1["c1"][l]
            f_c1 = float((GY1[l] * self._attn_apply(dc1 * (X2[l] * g1), G1["A"][l], Wv, bv, Wo, bo, include_bias=False)).sum().item())
            r_c1 = float((GY2[l] * self._attn_apply(dc1 * (X1[l] * g1), G2["A"][l], Wv, bv, Wo, bo, include_bias=False)).sum().item())
            layer_c1[l] = 0.5 * (f_c1 + r_c1)
            fwd_sum += f_c1; rev_sum += r_c1; kappa += abs(f_c1 - r_c1)

            # A (vectorized per-head exact decomposition)
            V2 = (G2["c1"][l] * (X2[l] * g1)) @ Wv.T + (bv if bv is not None else 0.0)
            V1 = (G1["c1"][l] * (X1[l] * g1)) @ Wv.T + (bv if bv is not None else 0.0)
            V2_h = V2.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            V1_h = V1.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            dA = G2["A"][l] - G1["A"][l]
            GY1_h = (GY1[l] @ Wo).view(T, self.H, self.HD).transpose(0, 1)
            GY2_h = (GY2[l] @ Wo).view(T, self.H, self.HD).transpose(0, 1)
            fh_vec = (GY1_h * torch.bmm(dA, V2_h)).sum(dim=(1, 2))
            rh_vec = (GY2_h * torch.bmm(dA, V1_h)).sum(dim=(1, 2))
            f_A, r_A = float(fh_vec.sum().item()), float(rh_vec.sum().item())
            layer_A[l] = 0.5 * (f_A + r_A)
            head_A[l] = (0.5 * (fh_vec + rh_vec)).cpu().numpy()
            fwd_sum += f_A; rev_sum += r_A; kappa += abs(f_A - r_A)

            # c2
            dc2 = G2["c2"][l] - G1["c2"][l]
            f_c2 = float((GX1[l + 1] * (((dc2 * (Y2[l] * g2)) @ Wu.T) * G1["g"][l] @ Wd.T)).sum().item())
            r_c2 = float((GX2[l + 1] * (((dc2 * (Y1[l] * g2)) @ Wu.T) * G2["g"][l] @ Wd.T)).sum().item())
            layer_c2[l] = 0.5 * (f_c2 + r_c2)
            fwd_sum += f_c2; rev_sum += r_c2; kappa += abs(f_c2 - r_c2)

            # g (per-neuron exact decomposition)
            Yn2 = G2["c2"][l] * (Y2[l] * g2)
            Yn1 = G1["c2"][l] * (Y1[l] * g2)
            dg = G2["g"][l] - G1["g"][l]
            fg_vec = ((GX1[l + 1] @ Wd) * (Yn2 @ Wu.T) * dg).sum(dim=0)
            rg_vec = ((GX2[l + 1] @ Wd) * (Yn1 @ Wu.T) * dg).sum(dim=0)
            f_g, r_g = float(fg_vec.sum().item()), float(rg_vec.sum().item())
            layer_g[l] = 0.5 * (f_g + r_g)
            neuron_g[l] = (0.5 * (fg_vec + rg_vec)).cpu().numpy()
            fwd_sum += f_g; rev_sum += r_g; kappa += abs(f_g - r_g)

        dcf = G2["cf"][-1, 0] - G1["cf"][-1, 0]
        f_cf = float(((dcf * (X2[self.L][-1] * g_fin)) @ w_margin).item())
        r_cf = float(((dcf * (X1[self.L][-1] * g_fin)) @ w_margin).item())
        cf_sym = 0.5 * (f_cf + r_cf)
        fwd_sum += f_cf; rev_sum += r_cf; kappa += abs(f_cf - r_cf)

        sym_tot = float(layer_c1.sum() + layer_A.sum() + layer_c2.sum() + layer_g.sum() + cf_sym)
        return {
            "m1": m1, "m2": m2, "d_tot": d_tot, "d_val": d_val, "d_ctl": d_ctl,
            "res_split": abs(d_tot - (d_val + d_ctl)),
            "res_sym": abs(d_ctl - sym_tot),
            "sum_c1": float(layer_c1.sum()), "sum_A": float(layer_A.sum()),
            "sum_c2": float(layer_c2.sum()), "sum_g": float(layer_g.sum()),
            "cf": cf_sym, "kappa": kappa,
            "layer_A": layer_A, "layer_g": layer_g, "head_A": head_A, "neuron_g": neuron_g,
        }

    @torch.no_grad()
    def three_term_ablation(self, ids, E_int, G_int, logits_int, w_margin, id_A, id_B, zero_map):
        _, G_abl, logits_abl = self.capture_gamma(ids, zero_map=zero_map)
        live_int = float((logits_int[id_B] - logits_int[id_A]).item())
        live_abl = float((logits_abl[id_B] - logits_abl[id_A]).item())

        X_int, _, m_int = self.forward_linear(E_int, G_int, w_margin, include_bias=True)
        g_fin = self.model.model.norm.weight.detach().to(torch.float64)
        v_readout = (G_int["cf"][-1, 0] * g_fin) * w_margin
        T = E_int.shape[0]

        direct_write = 0.0
        for l, hs in zero_map.items():
            g1, _, Wv, bv, Wo, _, _, _, _ = self._layer_f64(l)
            Xn = G_int["c1"][l] * (X_int[l] * g1)
            V_all = Xn @ Wv.T + (bv if bv is not None else 0.0)
            V_h = V_all.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            ctx = torch.bmm(G_int["A"][l], V_h)
            for hh in hs:
                Oh = Wo[:, hh * self.HD:(hh + 1) * self.HD]
                h_out = ctx[hh, -1] @ Oh.T
                direct_write += float((h_out @ v_readout).item())

        term_direct = -direct_write
        _, _, m_frz_abl = self.forward_linear(E_int, G_int, w_margin, include_bias=True, zero_map=zero_map)
        term_ind_frz = (m_frz_abl - m_int) - term_direct
        _, _, m_live_lin = self.forward_linear(E_int, G_abl, w_margin, include_bias=True, zero_map=zero_map)
        term_dyn = m_live_lin - m_frz_abl
        return {
            "intact": live_int, "ablated": live_abl, "live_delta": live_abl - live_int,
            "direct": term_direct, "indirect_frozen": term_ind_frz, "dynamic_dGamma": term_dyn,
            "res": abs((live_abl - live_int) - (term_direct + term_ind_frz + term_dyn)),
        }


def cos_mat(vecs):
    M = np.stack(vecs, axis=0)
    U = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return U @ U.T


def run_model(model_id):
    t0 = time.perf_counter()
    eng = ExactTransportEngine(model_id)
    W_U_ref = eng.model.lm_head.weight.detach()

    cached_topics = []
    sig_A, sig_g, sig_L = [], [], []

    print(f"\n{'topic':8s} | {'m_cons':>7s} {'m_cont':>7s} | {'d_tot':>7s} = {'d_val':>6s} + {'d_ctl':>6s} "
          f"| {'sum_A':>6s} {'sum_g':>6s} {'norms':>6s} | {'res_live':>8s} {'res_sym':>8s}")

    for name, tmpl, ent_A, ent_B in TOPICS:
        id_A_l = eng.tok.encode(ent_A, add_special_tokens=False)
        id_B_l = eng.tok.encode(ent_B, add_special_tokens=False)
        if len(id_A_l) != 1 or len(id_B_l) != 1:
            print(f"Skipping {name}: multi-token entity ({id_A_l}, {id_B_l})")
            continue
        id_A, id_B = id_A_l[0], id_B_l[0]
        w_margin = W_U_ref[id_B].to(torch.float64) - W_U_ref[id_A].to(torch.float64)

        ids1 = eng.tok(tmpl.format(A=ent_A.strip(), B=ent_A.strip()), return_tensors="pt").input_ids
        ids2 = eng.tok(tmpl.format(A=ent_A.strip(), B=ent_B.strip()), return_tensors="pt").input_ids
        if ids1.shape != ids2.shape:
            print(f"Skipping {name}: length mismatch {ids1.shape} vs {ids2.shape}")
            continue

        E1, G1, log1 = eng.capture_gamma(ids1)
        E2, G2, log2 = eng.capture_gamma(ids2)
        tel = eng.telescope(E1, G1, E2, G2, w_margin)

        live_m2 = float((log2[id_B] - log2[id_A]).item())
        res_live = abs(live_m2 - tel["m2"])
        norms = tel["sum_c1"] + tel["sum_c2"] + tel["cf"]

        print(f"{name:8s} | {tel['m1']:+7.2f} {tel['m2']:+7.2f} | {tel['d_tot']:+7.2f} = "
              f"{tel['d_val']:+6.2f} + {tel['d_ctl']:+6.2f} | {tel['sum_A']:+6.2f} {tel['sum_g']:+6.2f} "
              f"{norms:+6.2f} | {res_live:.1e}  {tel['res_sym']:.1e}", flush=True)

        sig_A.append(tel["head_A"].ravel())
        sig_g.append(tel["neuron_g"].ravel())
        sig_L.append(np.concatenate([tel["layer_A"], tel["layer_g"]]))
        cached_topics.append((name, ids2, E2, G2, log2, w_margin, id_A, id_B, tel))

    # Automatically discover top-3 Attention Bus heads by mean s_A across topics
    mean_head_A = np.mean([t[8]["head_A"] for t in cached_topics], axis=0)
    flat_top = np.argsort(-mean_head_A.ravel())[:3]
    top3_heads = [(int(idx // eng.H), int(idx % eng.H), float(mean_head_A.ravel()[idx])) for idx in flat_top]
    zero_map = {}
    for l, h, _ in top3_heads:
        zero_map.setdefault(l, []).append(h)

    print(f"\nAuto-discovered Top-3 Attention Bus Heads: {[(f'L{l}H{h}', round(v, 3)) for l, h, v in top3_heads]}")
    neg_idx = int(np.argmin(mean_head_A.ravel()))
    print(f"Strongest negative Attention head: L{neg_idx // eng.H}H{neg_idx % eng.H} "
          f"({mean_head_A.ravel()[neg_idx]:+.3f})")
    print(f"{'topic':8s} | {'intact':>7s} {'abl':>7s} | {'live_d':>7s} = {'direct':>7s} + {'ind_frz':>7s} + {'dyn_dG':>7s} | {'res':>7s}")
    abl_rows = {}
    for name, ids2, E2, G2, log2, w_margin, id_A, id_B, _ in cached_topics:
        c = eng.three_term_ablation(ids2, E2, G2, log2, w_margin, id_A, id_B, zero_map)
        abl_rows[name] = c
        print(f"{name:8s} | {c['intact']:+7.2f} {c['ablated']:+7.2f} | {c['live_delta']:+7.2f} = "
              f"{c['direct']:+7.2f} + {c['indirect_frozen']:+7.2f} + {c['dynamic_dGamma']:+7.2f} | {c['res']:.1e}")

    cA, cg, cL = cos_mat(sig_A), cos_mat(sig_g), cos_mat(sig_L)
    iu = np.triu_indices(len(cached_topics), k=1)
    names = [t[0] for t in cached_topics]
    print(f"\nAtlas Summary ({model_id}):")
    print(f"  Head Attention-Switch (s_A) mean cosine: {cA[iu].mean():+.3f} (min {cA[iu].min():+.3f}, max {cA[iu].max():+.3f})")
    print(f"  SwiGLU Gate-Switch (s_g)    mean cosine: {cg[iu].mean():+.3f} (min {cg[iu].min():+.3f}, max {cg[iu].max():+.3f})")
    print(f"  Layer-Profile (A|g)         mean cosine: {cL[iu].mean():+.3f}")
    if "ice" in names and "fire" in names:
        i1, i2 = names.index("ice"), names.index("fire")
        print(f"  Matched inverse pair cos_g(ice, fire)   = {cg[i1, i2]:+.3f}")
    if "snow" in names and "coal" in names:
        i1, i2 = names.index("snow"), names.index("coal")
        print(f"  Matched inverse pair cos_g(snow, coal)  = {cg[i1, i2]:+.3f}")

    out_path = f"kaggle_transport_{model_id.split('/')[-1].lower().replace('.', '_')}.json"
    summary = {
        "model": model_id, "elapsed_sec": time.perf_counter() - t0,
        "top3_bus_heads": top3_heads, "topics": names,
        "strongest_negative_head": [int(neg_idx // eng.H), int(neg_idx % eng.H),
                                    float(mean_head_A.ravel()[neg_idx])],
        "mean_cos_A": float(cA[iu].mean()), "mean_cos_g": float(cg[iu].mean()), "mean_cos_L": float(cL[iu].mean()),
        "cos_head_A": cA.tolist(), "cos_neuron_g": cg.tolist(),
        "per_topic": [
            {
                "topic": t[0], "m1": t[8]["m1"], "m2": t[8]["m2"],
                "d_tot": t[8]["d_tot"], "d_val": t[8]["d_val"], "d_ctl": t[8]["d_ctl"],
                "sum_A": t[8]["sum_A"], "sum_g": t[8]["sum_g"], "kappa": t[8]["kappa"],
                "res_sym": t[8]["res_sym"], "ablation_top3": abl_rows[t[0]],
                "top_heads": [
                    [int(i // eng.H), int(i % eng.H), float(t[8]["head_A"].ravel()[i])]
                    for i in np.argsort(-np.abs(t[8]["head_A"].ravel()))[:5]
                ],
                "top_neurons": [
                    [int(i // eng.FF), int(i % eng.FF), float(t[8]["neuron_g"].ravel()[i])]
                    for i in np.argsort(-np.abs(t[8]["neuron_g"].ravel()))[:5]
                ],
            }
            for t in cached_topics
        ],
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)

    del eng
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    for mid in MODELS:
        run_model(mid)

