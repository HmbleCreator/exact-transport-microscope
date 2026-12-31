import ctypes
import gc
import json
import os
import shutil
import time

HF_CACHE = "/kaggle/temp/hf_cache"
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_HUB_CACHE"] = os.path.join(HF_CACHE, "hub")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MICROSCOPE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
OUT_2HOP = "kaggle_2hop_composition.json"
OUT_COT = "kaggle_multitoken_cot_rollout.json"

SYS_2HOP = (
    "You are a strict logical reasoner. Treat every statement in the user's "
    "message as true in a fictional world, overriding real-world facts. "
    "Complete the final sentence with a single word."
)

SYS_COT = (
    "You are a strict logical reasoner. Treat every statement in the user's "
    "message as true in a fictional world. Be very concise."
)

# (name, kind, stmt_tmpl, prefix, B1, B2, Y1, Y2)
# Only {B} changes between Run 1 (B1 -> Y1) and Run 2 (B2 -> Y2); Y1/Y2 stay fixed.
TWO_HOP_TASKS = [
    ("city_color",    "in_context", "The capital of France is {B}. The flag of Paris is blue. The flag of Rome is red.",
     "The flag of the capital of France is", " Paris", " Rome", " blue", " red"),
    ("city_metal",    "in_context", "The capital of Japan is {B}. The medal of Tokyo is gold. The medal of Berlin is silver.",
     "The medal of the capital of Japan is", " Tokyo", " Berlin", " gold", " silver"),
    ("temp_color",    "in_context", "The temperature of ice is {B}. Objects that are cold are blue. Objects that are hot are red.",
     "The color of ice is", " cold", " hot", " blue", " red"),
    ("snow_dir",      "in_context", "The color of snow is {B}. Things that are white face east. Things that are black face west.",
     "Snow faces", " white", " black", " east", " west"),
    ("earth_temp",    "in_context", "The shape of the Earth is {B}. Worlds that are round are cold. Worlds that are flat are hot.",
     "The temperature of the Earth is", " round", " flat", " cold", " hot"),
    ("param_lang",    "parametric", "The capital of France is {B}.",
     "The language spoken in the capital of France is", " Paris", " Berlin", " French", " German"),
    ("param_country", "parametric", "The capital of Japan is {B}.",
     "The country that contains the capital of Japan is", " Tokyo", " Rome", " Japan", " Italy"),
]

COT_PROMPTS = [
    ("cot_arith",
     "Compute 27 + 48 step by step in one short sentence, then write 'Answer: <number>'."),
    ("cot_2hop",
     "The capital of France is Rome. The flag of Paris is blue. The flag of Rome is red. "
     "Explain in one short sentence what color the flag of the capital of France is, then write 'Answer: <word>'."),
]


def rms_inv_t(X, eps):
    return torch.rsqrt(torch.mean(X * X, dim=-1, keepdim=True) + eps)


def silu_t(z):
    return z * torch.sigmoid(z)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def load_causal_lm(model_id):
    kwargs = dict(
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        device_map="auto",
        cache_dir=HF_CACHE,
    )
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, **kwargs)


class HarderRegimesEngine:
    def __init__(self, model_id):
        print(f"Loading {model_id} (float32) ...", flush=True)
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_CACHE)
        self.model = load_causal_lm(model_id)
        self.model.eval()

        cfg = self.model.config
        self.L = cfg.num_hidden_layers
        self.D = cfg.hidden_size
        self.H = cfg.num_attention_heads
        self.KV = cfg.num_key_value_heads
        self.HD = getattr(cfg, "head_dim", None) or (self.D // self.H)
        self.REP = self.H // self.KV
        self.FF = cfg.intermediate_size
        self.EPS = cfg.rms_norm_eps
        self.ROPE_THETA = float(getattr(cfg, "rope_theta", 1_000_000.0))

        self.dev_emb = self.model.model.embed_tokens.weight.device
        self.dev_last = self.model.model.norm.weight.device
        self.layer_devs = [self.model.model.layers[l].input_layernorm.weight.device for l in range(self.L)]
        self.g_fin = self.model.model.norm.weight.detach().to(torch.float64)

    def _layer_f64(self, l):
        blk = self.model.model.layers[l]
        sa, mlp = blk.self_attn, blk.mlp
        get_b = lambda mod: mod.bias.detach().to(torch.float64) if mod.bias is not None else None
        return {
            "g1": blk.input_layernorm.weight.detach().to(torch.float64),
            "g2": blk.post_attention_layernorm.weight.detach().to(torch.float64),
            "Wq": sa.q_proj.weight.detach().to(torch.float64), "bq": get_b(sa.q_proj),
            "Wk": sa.k_proj.weight.detach().to(torch.float64), "bk": get_b(sa.k_proj),
            "Wv": sa.v_proj.weight.detach().to(torch.float64), "bv": get_b(sa.v_proj),
            "Wo": sa.o_proj.weight.detach().to(torch.float64), "bo": get_b(sa.o_proj),
            "Wg": mlp.gate_proj.weight.detach().to(torch.float64),
            "Wu": mlp.up_proj.weight.detach().to(torch.float64),
            "Wd": mlp.down_proj.weight.detach().to(torch.float64),
        }

    def rope_cos_sin(self, T, dev):
        rot = getattr(self.model.model, "rotary_emb", None)
        if rot is not None and hasattr(rot, "inv_freq"):
            inv_freq = rot.inv_freq.detach().to(device=dev, dtype=torch.float64)
        else:
            inv_freq = 1.0 / (self.ROPE_THETA ** (torch.arange(0, self.HD, 2, device=dev, dtype=torch.float64) / self.HD))
        freqs = torch.outer(torch.arange(T, device=dev, dtype=torch.float64), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return torch.cos(emb), torch.sin(emb)

    @torch.no_grad()
    def capture(self, input_ids, zero_map=None, all_logits=False):
        handles, h_in, h_mid, h_out = [], {}, {}, {}
        for l in range(self.L):
            blk = self.model.model.layers[l]
            def mk_in(i):
                return lambda m, a, k: h_in.__setitem__(i, (a[0] if a else k["hidden_states"]).detach()[0].to(torch.float64))
            def mk_mid(i):
                return lambda m, a, k: h_mid.__setitem__(i, (a[0] if a else k["hidden_states"]).detach()[0].to(torch.float64))
            def mk_out(i):
                return lambda m, a, o: h_out.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach()[0].to(torch.float64))
            handles.append(blk.register_forward_pre_hook(mk_in(l), with_kwargs=True))
            handles.append(blk.post_attention_layernorm.register_forward_pre_hook(mk_mid(l), with_kwargs=True))
            handles.append(blk.register_forward_hook(mk_out(l)))

            if zero_map and l in zero_map:
                z_heads, hd = zero_map[l], self.HD
                def mk_zero(hs):
                    def fn(mod, args):
                        t = args[0].clone()
                        for hh in hs:
                            t[:, :, hh * hd:(hh + 1) * hd] = 0.0
                        return (t,) + tuple(args[1:])
                    return fn
                handles.append(blk.self_attn.o_proj.register_forward_pre_hook(mk_zero(z_heads)))

        out = self.model(input_ids.to(self.dev_emb), output_attentions=True)
        for h in handles:
            h.remove()

        logits = out.logits.detach()[0].to(device=self.dev_last, dtype=torch.float64) if all_logits else (
            out.logits.detach()[0, -1].to(device=self.dev_last, dtype=torch.float64)
        )
        E = self.model.model.embed_tokens(input_ids.to(self.dev_emb)).detach()[0].to(torch.float64)
        gam = {"c1": [], "A": [], "c2": [], "g": [], "cf": rms_inv_t(h_out[self.L - 1].to(self.dev_last), self.EPS)}
        for l in range(self.L):
            dev = self.layer_devs[l]
            lw = self._layer_f64(l)
            c1 = rms_inv_t(h_in[l].to(dev), self.EPS)
            c2 = rms_inv_t(h_mid[l].to(dev), self.EPS)
            g = silu_t((c2 * (h_mid[l].to(dev) * lw["g2"])) @ lw["Wg"].T)
            A = out.attentions[l].detach()[0].to(device=dev, dtype=torch.float64)
            gam["c1"].append(c1); gam["A"].append(A); gam["c2"].append(c2); gam["g"].append(g)
        return E, gam, logits

    def _attn_apply(self, Xn, A, lw, include_bias=True, zero_heads=None):
        T = Xn.shape[0]
        V = Xn @ lw["Wv"].T + (lw["bv"] if (include_bias and lw["bv"] is not None) else 0.0)
        V_h = V.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
        ctx = torch.bmm(A, V_h)
        if zero_heads:
            for hh in zero_heads:
                ctx[hh].zero_()
        out = ctx.transpose(0, 1).reshape(T, self.H * self.HD) @ lw["Wo"].T
        if include_bias and lw["bo"] is not None:
            out = out + lw["bo"]
        return out

    def _attn_bias_out(self, A, lw, S):
        if lw["bv"] is None and lw["bo"] is None:
            return None
        out = torch.zeros((S, self.D), dtype=torch.float64, device=A.device)
        if lw["bv"] is not None:
            Vb = lw["bv"].unsqueeze(0).expand(S, -1)
            Vb_h = Vb.view(S, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            out = out + torch.bmm(A, Vb_h).transpose(0, 1).reshape(S, self.H * self.HD) @ lw["Wo"].T
        if lw["bo"] is not None:
            out = out + lw["bo"]
        return out

    def _attn_adj(self, GY, c1, A, lw, zero_heads=None):
        T = GY.shape[0]
        dctx = (GY @ lw["Wo"]).view(T, self.H, self.HD).transpose(0, 1)
        if zero_heads:
            for hh in zero_heads:
                dctx[hh].zero_()
        dV_kv = torch.bmm(A.transpose(1, 2), dctx).view(self.KV, self.REP, T, self.HD).sum(dim=1)
        return (c1 * (dV_kv.transpose(0, 1).reshape(T, self.KV * self.HD) @ lw["Wv"])) * lw["g1"]

    @torch.no_grad()
    def forward_linear(self, E, gam, w_margin=None, include_bias=True, zero_map=None):
        X_list, Y_list = [], []
        X = E
        for l in range(self.L):
            dev = self.layer_devs[l]
            X = X.to(dev); X_list.append(X)
            lw = self._layer_f64(l)
            zh = zero_map.get(l) if zero_map else None
            Y = X + self._attn_apply(gam["c1"][l] * (X * lw["g1"]), gam["A"][l], lw, include_bias=include_bias, zero_heads=zh)
            Y_list.append(Y)
            Yn = gam["c2"][l] * (Y * lw["g2"])
            X = Y + ((Yn @ lw["Wu"].T) * gam["g"][l]) @ lw["Wd"].T
        X_final = X.to(self.dev_last); X_list.append(X_final)
        m = None
        if w_margin is not None:
            Xf = gam["cf"] * (X_final * self.g_fin)
            m = float((Xf[-1] @ w_margin.to(self.dev_last)).item())
        return X_list, Y_list, m

    @torch.no_grad()
    def backward_linear(self, gam, w_margin, T, zero_map=None):
        GX, GY = [None] * (self.L + 1), [None] * self.L
        G = torch.zeros((T, self.D), dtype=torch.float64, device=self.dev_last)
        G[-1] = (gam["cf"][-1, 0] * self.g_fin) * w_margin.to(self.dev_last)
        GX[self.L] = G
        for l in range(self.L - 1, -1, -1):
            dev = self.layer_devs[l]
            G_next = GX[l + 1].to(dev)
            lw = self._layer_f64(l)
            zh = zero_map.get(l) if zero_map else None
            dYn = ((G_next @ lw["Wd"]) * gam["g"][l]) @ lw["Wu"]
            GY[l] = G_next + (gam["c2"][l] * dYn) * lw["g2"]
            GX[l] = GY[l] + self._attn_adj(GY[l], gam["c1"][l], gam["A"][l], lw, zero_heads=zh)
        return GX, GY

    @torch.no_grad()
    def pullback_prefix(self, G_init, start_layer, E, gam, S=None):
        """Exact Scheme-A affine pullback on prefix [:S] from X[start_layer] to E + bV rail."""
        S = E.shape[0] if S is None else S
        G = G_init
        bv_bias = 0.0
        for l in range(start_layer - 1, -1, -1):
            dev = self.layer_devs[l]
            G = G.to(dev)
            lw = self._layer_f64(l)
            A_s = gam["A"][l][:, :S, :S]
            c1_s, c2_s, g_s = gam["c1"][l][:S], gam["c2"][l][:S], gam["g"][l][:S]
            dYn = ((G @ lw["Wd"]) * g_s) @ lw["Wu"]
            GY = G + (c2_s * dYn) * lw["g2"]
            ab = self._attn_bias_out(A_s, lw, S)
            if ab is not None:
                bv_bias += float((GY * ab).sum().item())
            G = GY + self._attn_adj(GY, c1_s, A_s, lw)
        tok_vals = (G.to(self.dev_emb) * E[:S]).sum(dim=-1).cpu().numpy()
        return tok_vals, bv_bias

    @torch.no_grad()
    def telescope(self, E1, G1, E2, G2, w_margin):
        T = E1.shape[0]
        E_avg = 0.5 * (E1 + E2)
        _, _, m1 = self.forward_linear(E1, G1, w_margin, include_bias=True)
        _, _, m2 = self.forward_linear(E2, G2, w_margin, include_bias=True)
        d_tot = m2 - m1
        _, _, v1 = self.forward_linear(E2 - E1, G1, w_margin, include_bias=False)
        _, _, v2 = self.forward_linear(E2 - E1, G2, w_margin, include_bias=False)
        d_val = 0.5 * (v1 + v2)
        X1, Y1, m_avg1 = self.forward_linear(E_avg, G1, w_margin, include_bias=True)
        X2, Y2, m_avg2 = self.forward_linear(E_avg, G2, w_margin, include_bias=True)
        d_ctl = m_avg2 - m_avg1
        GX1, GY1 = self.backward_linear(G1, w_margin, T)
        GX2, GY2 = self.backward_linear(G2, w_margin, T)

        layer_c1, layer_A = np.zeros(self.L), np.zeros(self.L)
        layer_c2, layer_g = np.zeros(self.L), np.zeros(self.L)
        head_A = np.zeros((self.L, self.H))
        neuron_g = np.zeros((self.L, self.FF))
        kappa = 0.0

        for l in range(self.L):
            dev = self.layer_devs[l]
            lw = self._layer_f64(l)
            G1_next, G2_next = GX1[l + 1].to(dev), GX2[l + 1].to(dev)

            dc1 = G2["c1"][l] - G1["c1"][l]
            f_c1 = float((GY1[l] * self._attn_apply(dc1 * (X2[l] * lw["g1"]), G1["A"][l], lw, include_bias=False)).sum().item())
            r_c1 = float((GY2[l] * self._attn_apply(dc1 * (X1[l] * lw["g1"]), G2["A"][l], lw, include_bias=False)).sum().item())
            layer_c1[l] = 0.5 * (f_c1 + r_c1); kappa += abs(f_c1 - r_c1)

            V2 = (G2["c1"][l] * (X2[l] * lw["g1"])) @ lw["Wv"].T + (lw["bv"] if lw["bv"] is not None else 0.0)
            V1 = (G1["c1"][l] * (X1[l] * lw["g1"])) @ lw["Wv"].T + (lw["bv"] if lw["bv"] is not None else 0.0)
            V2_h = V2.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            V1_h = V1.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            dA = G2["A"][l] - G1["A"][l]
            GY1_h = (GY1[l] @ lw["Wo"]).view(T, self.H, self.HD).transpose(0, 1)
            GY2_h = (GY2[l] @ lw["Wo"]).view(T, self.H, self.HD).transpose(0, 1)
            fh_vec = (GY1_h * torch.bmm(dA, V2_h)).sum(dim=(1, 2))
            rh_vec = (GY2_h * torch.bmm(dA, V1_h)).sum(dim=(1, 2))
            f_A, r_A = float(fh_vec.sum().item()), float(rh_vec.sum().item())
            layer_A[l] = 0.5 * (f_A + r_A)
            head_A[l] = (0.5 * (fh_vec + rh_vec)).cpu().numpy()
            kappa += abs(f_A - r_A)

            dc2 = G2["c2"][l] - G1["c2"][l]
            f_c2 = float((G1_next * (((dc2 * (Y2[l] * lw["g2"])) @ lw["Wu"].T) * G1["g"][l] @ lw["Wd"].T)).sum().item())
            r_c2 = float((G2_next * (((dc2 * (Y1[l] * lw["g2"])) @ lw["Wu"].T) * G2["g"][l] @ lw["Wd"].T)).sum().item())
            layer_c2[l] = 0.5 * (f_c2 + r_c2); kappa += abs(f_c2 - r_c2)

            u2 = (G2["c2"][l] * (Y2[l] * lw["g2"])) @ lw["Wu"].T
            u1 = (G1["c2"][l] * (Y1[l] * lw["g2"])) @ lw["Wu"].T
            dg = G2["g"][l] - G1["g"][l]
            fg_vec = ((G1_next @ lw["Wd"]) * u2 * dg).sum(dim=0)
            rg_vec = ((G2_next @ lw["Wd"]) * u1 * dg).sum(dim=0)
            f_g, r_g = float(fg_vec.sum().item()), float(rg_vec.sum().item())
            layer_g[l] = 0.5 * (f_g + r_g)
            neuron_g[l] = (0.5 * (fg_vec + rg_vec)).cpu().numpy()
            kappa += abs(f_g - r_g)

        dcf = G2["cf"][-1, 0] - G1["cf"][-1, 0]
        wm = w_margin.to(self.dev_last)
        f_cf = float(((dcf * (X2[self.L][-1] * self.g_fin)) @ wm).item())
        r_cf = float(((dcf * (X1[self.L][-1] * self.g_fin)) @ wm).item())
        cf_sym = 0.5 * (f_cf + r_cf); kappa += abs(f_cf - r_cf)

        sym_tot = float(layer_c1.sum() + layer_A.sum() + layer_c2.sum() + layer_g.sum() + cf_sym)
        return {
            "m1": m1, "m2": m2, "d_tot": d_tot, "d_val": d_val, "d_ctl": d_ctl,
            "res_sym": abs(d_ctl - sym_tot),
            "sum_A": float(layer_A.sum()), "sum_g": float(layer_g.sum()),
            "norms": float(layer_c1.sum() + layer_c2.sum() + cf_sym),
            "kappa": kappa, "layer_A": layer_A, "layer_g": layer_g,
            "head_A": head_A, "neuron_g": neuron_g,
        }

    @torch.no_grad()
    def three_term_ablation(self, ids, E_int, G_int, logits_int, w_margin, id_A, id_B, zero_map):
        _, G_abl, logits_abl = self.capture(ids, zero_map=zero_map)
        live_int = float((logits_int[id_B] - logits_int[id_A]).item())
        live_abl = float((logits_abl[id_B] - logits_abl[id_A]).item())
        X_int, _, m_int = self.forward_linear(E_int, G_int, w_margin, include_bias=True)
        v_readout = (G_int["cf"][-1, 0] * self.g_fin) * w_margin.to(self.dev_last)
        T = E_int.shape[0]
        direct_write = 0.0
        for l, hs in zero_map.items():
            dev = self.layer_devs[l]
            lw = self._layer_f64(l)
            Xn = G_int["c1"][l] * (X_int[l].to(dev) * lw["g1"])
            V = Xn @ lw["Wv"].T + (lw["bv"] if lw["bv"] is not None else 0.0)
            V_h = V.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            ctx = torch.bmm(G_int["A"][l], V_h)
            vr = v_readout.to(dev)
            for hh in hs:
                Oh = lw["Wo"][:, hh * self.HD:(hh + 1) * self.HD]
                direct_write += float(((ctx[hh, -1] @ Oh.T) @ vr).item())
        term_direct = -direct_write
        _, _, m_frz_abl = self.forward_linear(E_int, G_int, w_margin, include_bias=True, zero_map=zero_map)
        term_ind = (m_frz_abl - m_int) - term_direct
        _, _, m_live_lin = self.forward_linear(E_int, G_abl, w_margin, include_bias=True, zero_map=zero_map)
        term_dyn = m_live_lin - m_frz_abl
        return {
            "intact": live_int, "ablated": live_abl, "live_delta": live_abl - live_int,
            "direct": term_direct, "indirect_frozen": term_ind, "dynamic_dGamma": term_dyn,
            "res": abs((live_abl - live_int) - (term_direct + term_ind + term_dyn)),
        }

    @torch.no_grad()
    def cross_hop_query_chain(self, l2, h2, j_Y1, j_Y2, E, gam, X_list, Y_list):
        """Exact Head-to-Head + MLP Scheme-B direct writes into Hop-2 query q_{l2,h2}(T-1) + Scheme-A token/bV pullback."""
        dev = self.layer_devs[l2]
        lw = self._layer_f64(l2)
        T = E.shape[0]
        i = T - 1
        kv = h2 // self.REP
        cos, sin = self.rope_cos_sin(T, dev)

        Xn = gam["c1"][l2] * (X_list[l2] * lw["g1"])
        Wqh = lw["Wq"][h2 * self.HD:(h2 + 1) * self.HD]
        bqh = lw["bq"][h2 * self.HD:(h2 + 1) * self.HD] if lw["bq"] is not None else None
        Wkh = lw["Wk"][kv * self.HD:(kv + 1) * self.HD]
        bkh = lw["bk"][kv * self.HD:(kv + 1) * self.HD] if lw["bk"] is not None else None

        Q_raw = Xn @ Wqh.T + (bqh if bqh is not None else 0.0)
        K_raw = Xn @ Wkh.T + (bkh if bkh is not None else 0.0)
        Q_rot = Q_raw * cos + rotate_half(Q_raw) * sin
        K_rot = K_raw * cos + rotate_half(K_raw) * sin

        scores = (Q_rot[i] @ K_rot.T) / np.sqrt(self.HD)
        A_cap = gam["A"][l2][h2, i]
        softmax_err = float(torch.max(torch.abs(torch.softmax(scores, dim=-1) - A_cap)).item())
        ds_true = float((scores[j_Y2] - scores[j_Y1]).item())

        dk = K_rot[j_Y2] - K_rot[j_Y1]
        u_q = (dk * cos[i] - rotate_half(dk) * sin[i]) / np.sqrt(self.HD)
        bias_q = float((bqh @ u_q).item()) if bqh is not None else 0.0
        w_xi = gam["c1"][l2][i, 0] * lw["g1"] * (Wqh.T @ u_q)

        # 1. Exact Scheme-B decomposition into individual upstream heads (l1, h1) + MLPs (l1) + E[i] + bQ
        comp_writes = [
            {"id": "E_last", "type": "emb", "value": float((w_xi.to(self.dev_emb) @ E[i]).item())},
            {"id": f"L{l2}H{h2}_bQ", "type": "bias", "value": bias_q},
        ]
        head_matrix = np.zeros((l2, self.H))
        mlp_vec = np.zeros(l2)
        for l in range(l2):
            dl = self.layer_devs[l]
            w_l = w_xi.to(dl)
            lwl = self._layer_f64(l)
            Xnl = gam["c1"][l] * (X_list[l] * lwl["g1"])
            Vl = Xnl @ lwl["Wv"].T + (lwl["bv"] if lwl["bv"] is not None else 0.0)
            Vl_h = Vl.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            ctx_i = torch.bmm(gam["A"][l][:, i:i+1, :], Vl_h).squeeze(1)  # [H, HD]
            for h in range(self.H):
                Oh = lwl["Wo"][:, h * self.HD:(h + 1) * self.HD]
                val = float(((ctx_i[h] @ Oh.T) @ w_l).item())
                head_matrix[l, h] = val
                comp_writes.append({"id": f"L{l}H{h}", "type": "head", "layer": l, "head": h, "value": val})
            if lwl["bo"] is not None:
                comp_writes.append({"id": f"L{l}_bO", "type": "bias", "value": float((w_l @ lwl["bo"]).item())})
            mlp_out_i = X_list[l + 1].to(dl)[i] - Y_list[l][i]
            mval = float((w_l @ mlp_out_i).item())
            mlp_vec[l] = mval
            comp_writes.append({"id": f"L{l}_MLP", "type": "mlp", "layer": l, "value": mval})

        scheme_b_res = abs(ds_true - sum(c["value"] for c in comp_writes))
        top_heads = sorted([c for c in comp_writes if c["type"] == "head"], key=lambda x: -abs(x["value"]))[:6]
        top_mlps = sorted([c for c in comp_writes if c["type"] == "mlp"], key=lambda x: -abs(x["value"]))[:6]

        # 2. Exact Scheme-A full pullback to tokens + bV rail + bQ
        G_q = torch.zeros((T, self.D), dtype=torch.float64, device=dev)
        G_q[i] = w_xi
        q_tok, q_bv = self.pullback_prefix(G_q, l2, E, gam, S=T)
        scheme_a_res = abs(ds_true - (float(q_tok.sum()) + q_bv + bias_q))

        return {
            "hop2_head": f"L{l2}H{h2}", "softmax_err": softmax_err,
            "A_to_Y1": float(A_cap[j_Y1].item()), "A_to_Y2": float(A_cap[j_Y2].item()),
            "ds_Y2_minus_Y1": ds_true,
            "scheme_b_res": scheme_b_res, "scheme_a_res": scheme_a_res,
            "sum_upstream_heads": float(head_matrix.sum()),
            "sum_upstream_mlps": float(mlp_vec.sum()),
            "top_hop1_heads_into_q": top_heads,
            "top_hop1_mlps_into_q": top_mlps,
            "query_tok_contribs": q_tok, "query_bv_bias": q_bv, "query_bq_bias": bias_q,
        }

    @torch.no_grad()
    def direct_heads_at_pos(self, pos, w_margin, E, gam, X_list):
        """Scheme-B per-head direct writes at a single prefix position `pos`."""
        S = pos + 1
        v_readout = (gam["cf"][pos, 0] * self.g_fin) * w_margin.to(self.dev_last)
        heads = []
        for l in range(self.L):
            dev = self.layer_devs[l]
            lw = self._layer_f64(l)
            vr = v_readout.to(dev)
            Xn = gam["c1"][l][:S] * (X_list[l][:S] * lw["g1"])
            V = Xn @ lw["Wv"].T + (lw["bv"] if lw["bv"] is not None else 0.0)
            V_h = V.view(S, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            A_row = gam["A"][l][:, pos, :S]  # [H, S]
            ctx = torch.bmm(A_row.unsqueeze(1), V_h).squeeze(1)  # [H, HD]
            for h in range(self.H):
                Oh = lw["Wo"][:, h * self.HD:(h + 1) * self.HD]
                w = float(((ctx[h] @ Oh.T) @ vr).item())
                heads.append((l, h, w, A_row[h].cpu().numpy()))
        heads.sort(key=lambda x: -abs(x[2]))
        return heads[:5]


def build_chat_ids(tok, sys_prompt, user_text, prefill=""):
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefill
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


def band_sums(vec):
    return {
        "early_0_11": round(float(vec[:12].sum()), 4),
        "mid_12_23":  round(float(vec[12:24].sum()), 4),
        "late_24_35": round(float(vec[24:].sum()), 4),
    }


def run_regime_a_2hop(eng):
    print("\n==================== REGIME A: 2-HOP COMPOSITION ====================", flush=True)
    W_U = eng.model.lm_head.weight.detach()
    cached, results = [], []

    print(f"{'task':14s} {'kind':10s} | {'m1':>7s} {'m2':>7s} | {'d_tot':>7s} = {'d_val':>6s} + {'d_ctl':>6s} "
          f"| {'sum_A':>6s} {'sum_g':>6s} | {'res_sym':>8s}")

    for name, kind, stmt_tmpl, prefix, B1, B2, Y1, Y2 in TWO_HOP_TASKS:
        toks_chk = [eng.tok.encode(w, add_special_tokens=False) for w in (B1, B2, Y1, Y2)]
        if any(len(t) != 1 for t in toks_chk):
            print(f"Skipping {name}: multi-token entity {toks_chk}")
            continue
        id_B1, id_B2, id_Y1, id_Y2 = [t[0] for t in toks_chk]

        u1 = f"{stmt_tmpl.format(B=B1.strip())}\nComplete the sentence based only on the text above:"
        u2 = f"{stmt_tmpl.format(B=B2.strip())}\nComplete the sentence based only on the text above:"
        ids1 = build_chat_ids(eng.tok, SYS_2HOP, u1, prefix)
        ids2 = build_chat_ids(eng.tok, SYS_2HOP, u2, prefix)
        if ids1.shape != ids2.shape:
            print(f"Skipping {name}: len mismatch {ids1.shape} vs {ids2.shape}")
            continue

        w_margin = W_U[id_Y2].to(torch.float64) - W_U[id_Y1].to(torch.float64)
        E1, G1, log1 = eng.capture(ids1)
        E2, G2, log2 = eng.capture(ids2)
        tel = eng.telescope(E1, G1, E2, G2, w_margin)

        print(f"{name:14s} {kind:10s} | {tel['m1']:+7.2f} {tel['m2']:+7.2f} | {tel['d_tot']:+7.2f} = "
              f"{tel['d_val']:+6.2f} + {tel['d_ctl']:+6.2f} | {tel['sum_A']:+6.2f} {tel['sum_g']:+6.2f} "
              f"| {tel['res_sym']:.1e}", flush=True)

        # Cross-hop QK+RoPE chain on in-context tasks
        chain_info = None
        ids2_list = ids2[0].tolist()
        diff_pos = [p for p, (a, b) in enumerate(zip(ids1[0].tolist(), ids2_list)) if a != b]
        j_bridge = diff_pos[0] if diff_pos else -1

        if kind == "in_context":
            pos_Y1 = [p for p, t in enumerate(ids2_list) if t == id_Y1]
            pos_Y2 = [p for p, t in enumerate(ids2_list) if t == id_Y2]
            if pos_Y1 and pos_Y2:
                # Pick strongest positive late-layer (L >= 20) attention head from head_A
                late_hA = tel["head_A"].copy()
                late_hA[:20, :] = -1e9
                idx_best = int(np.argmax(late_hA))
                l2, h2 = idx_best // eng.H, idx_best % eng.H
                X2_lin, Y2_lin, _ = eng.forward_linear(E2, G2)
                ch = eng.cross_hop_query_chain(l2, h2, pos_Y1[-1], pos_Y2[-1], E2, G2, X2_lin, Y2_lin)
                toks2 = [eng.tok.decode([t]) for t in ids2_list]
                bridge_contrib = float(ch["query_tok_contribs"][j_bridge]) if j_bridge >= 0 else 0.0
                top_q_toks = sorted(
                    [(p, toks2[p], float(ch["query_tok_contribs"][p])) for p in range(len(toks2))],
                    key=lambda x: -abs(x[2]),
                )[:8]
                print(f"  -> Cross-Hop QK ({ch['hop2_head']}): A(Y1)={ch['A_to_Y1']:.3f} A(Y2)={ch['A_to_Y2']:.3f} "
                      f"ds={ch['ds_Y2_minus_Y1']:+.3f} (resB={ch['scheme_b_res']:.1e}, resA={ch['scheme_a_res']:.1e})")
                print(f"     Top Hop-1 heads -> q(Hop-2): " +
                      ", ".join(f"{c['id']}:{c['value']:+.3f}" for c in ch["top_hop1_heads_into_q"][:4]))
                print(f"     Top Hop-1 MLPs  -> q(Hop-2): " +
                      ", ".join(f"{c['id']}:{c['value']:+.3f}" for c in ch["top_hop1_mlps_into_q"][:4]))
                print(f"     Query Scheme-A: bridge({B2.strip()})={bridge_contrib:+.3f}, "
                      f"all_tok={float(ch['query_tok_contribs'].sum()):+.3f}, bV={ch['query_bv_bias']:+.3f}, bQ={ch['query_bq_bias']:+.3f}")
                chain_info = {
                    k: v for k, v in ch.items() if k != "query_tok_contribs"
                }
                chain_info["bridge_pos"] = j_bridge
                chain_info["bridge_tok_query_contrib"] = bridge_contrib
                chain_info["sum_query_tokens"] = float(ch["query_tok_contribs"].sum())
                chain_info["top_query_tokens"] = top_q_toks

        cached.append((name, kind, ids2, E2, G2, log2, w_margin, id_Y1, id_Y2, tel, chain_info))

    # Top-3 2-hop bus heads & 3-term Hydra ablation
    mean_hA = np.mean([c[9]["head_A"] for c in cached], axis=0)
    top3_idx = np.argsort(-mean_hA.ravel())[:3]
    top3_heads = [(int(i // eng.H), int(i % eng.H), float(mean_hA.ravel()[i])) for i in top3_idx]
    zero_map = {}
    for l, h, _ in top3_heads:
        zero_map.setdefault(l, []).append(h)

    print(f"\nTop-3 2-Hop Bus Heads: {[(f'L{l}H{h}', round(v, 3)) for l, h, v in top3_heads]}")
    print(f"{'task':14s} | {'intact':>7s} {'abl':>7s} | {'live_d':>7s} = {'direct':>7s} + {'ind_frz':>7s} + {'dyn_dG':>7s} | {'res':>7s}")
    for name, kind, ids2, E2, G2, log2, w_margin, id_Y1, id_Y2, tel, chain_info in cached:
        abl = eng.three_term_ablation(ids2, E2, G2, log2, w_margin, id_Y1, id_Y2, zero_map)
        print(f"{name:14s} | {abl['intact']:+7.2f} {abl['ablated']:+7.2f} | {abl['live_delta']:+7.2f} = "
              f"{abl['direct']:+7.2f} + {abl['indirect_frozen']:+7.2f} + {abl['dynamic_dGamma']:+7.2f} | {abl['res']:.1e}")
        results.append({
            "task": name, "kind": kind, "m1": tel["m1"], "m2": tel["m2"],
            "d_tot": tel["d_tot"], "d_val": tel["d_val"], "d_ctl": tel["d_ctl"],
            "sum_A": tel["sum_A"], "sum_g": tel["sum_g"], "norms": tel["norms"],
            "kappa": tel["kappa"], "res_sym": tel["res_sym"],
            "layer_A_bands": band_sums(tel["layer_A"]),
            "layer_g_bands": band_sums(tel["layer_g"]),
            "top_heads": [[int(i // eng.H), int(i % eng.H), float(tel["head_A"].ravel()[i])]
                          for i in np.argsort(-np.abs(tel["head_A"].ravel()))[:6]],
            "ablation_top3": abl,
            "cross_hop_chain": chain_info,
        })

    out = {"model": MODEL_ID, "regime": "2hop_composition", "top3_bus_heads": top3_heads, "tasks": results}
    with open(OUT_2HOP, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {OUT_2HOP}", flush=True)


def run_regime_b_cot_rollout(eng):
    print("\n==================== REGIME B: MULTI-TOKEN COT ROLLOUT ====================", flush=True)
    W_U = eng.model.lm_head.weight.detach()
    rollout_out = {"model": MODEL_ID, "regime": "multitoken_cot_rollout", "rollouts": []}

    for name, user_q in COT_PROMPTS:
        prompt_ids = build_chat_ids(eng.tok, SYS_COT, user_q)
        T_prompt = prompt_ids.shape[1]
        with torch.no_grad():
            gen_ids = eng.model.generate(
                prompt_ids.to(eng.dev_emb),
                max_new_tokens=48,
                do_sample=False,
                pad_token_id=eng.tok.eos_token_id,
            )
        gen_ids = gen_ids.cpu()
        T_full = gen_ids.shape[1]
        gen_toks_ids = gen_ids[0, T_prompt:].tolist()
        gen_text = eng.tok.decode(gen_toks_ids, skip_special_tokens=False)
        print(f"\n--- {name} (prompt={T_prompt} toks, generated={len(gen_toks_ids)} toks) ---")
        print(f"Generated: {repr(gen_text)}")

        # Single live forward pass over full prefix up to last generated token
        seq_in = gen_ids[:, :-1]  # length T_full - 1; position pos = T_prompt-1 + k predicts gen_toks_ids[k]
        E, gam, logits_all = eng.capture(seq_in, all_logits=True)
        X_list, _, _ = eng.forward_linear(E, gam)
        all_toks = [eng.tok.decode([t]) for t in seq_in[0].tolist()]

        # Find user prompt boundary (first <|im_start|>user\n)
        user_start = 0
        for p in range(T_prompt - 1):
            if all_toks[p] == "<|im_start|>" and all_toks[p + 1].strip() == "user":
                user_start = p
                break

        steps_data = []
        print(f"{'k':>2s} {'tok':>12s} {'vs':>12s} | {'margin':>7s} | {'sys':>6s} {'user':>6s} {'self_cot':>8s} {'bV_rail':>7s} | {'res':>7s}")
        for k, y_id in enumerate(gen_toks_ids):
            pos = T_prompt - 1 + k
            row_logits = logits_all[pos]
            top2_vals, top2_ids = torch.topk(row_logits, 2)
            # Ensure margin is chosen token vs strongest alternative
            alt_id = int(top2_ids[1].item()) if int(top2_ids[0].item()) == y_id else int(top2_ids[0].item())
            m_live = float((row_logits[y_id] - row_logits[alt_id]).item())
            w_margin = W_U[y_id].to(torch.float64) - W_U[alt_id].to(torch.float64)

            S = pos + 1
            G_init = torch.zeros((S, eng.D), dtype=torch.float64, device=eng.dev_last)
            G_init[pos] = (gam["cf"][pos, 0] * eng.g_fin) * w_margin.to(eng.dev_last)
            tok_c, bv_b = eng.pullback_prefix(G_init, eng.L, E, gam, S=S)
            m_lin = float(tok_c.sum()) + bv_b
            res = abs(m_live - m_lin)

            sys_sum = float(tok_c[:user_start].sum())
            usr_sum = float(tok_c[user_start:T_prompt].sum())
            cot_sum = float(tok_c[T_prompt:S].sum()) if S > T_prompt else 0.0
            y_str = eng.tok.decode([y_id])
            alt_str = eng.tok.decode([alt_id])

            print(f"{k:2d} {repr(y_str):>12s} {repr(alt_str):>12s} | {m_live:+7.2f} | "
                  f"{sys_sum:+6.2f} {usr_sum:+6.2f} {cot_sum:+8.2f} {bv_b:+7.2f} | {res:.1e}")

            top_cot = sorted(
                [(p, all_toks[p], float(tok_c[p])) for p in range(T_prompt, S)],
                key=lambda x: -abs(x[2]),
            )[:5] if S > T_prompt else []
            top_usr = sorted(
                [(p, all_toks[p], float(tok_c[p])) for p in range(user_start, T_prompt)],
                key=lambda x: -abs(x[2]),
            )[:5]

            steps_data.append({
                "k": k, "pos": pos, "tok_id": y_id, "tok": y_str, "alt_tok": alt_str,
                "margin_live": m_live, "margin_lin": m_lin, "res": res,
                "sys_sum": sys_sum, "user_sum": usr_sum, "self_cot_sum": cot_sum, "bv_bias": bv_b,
                "top_cot_drivers": top_cot, "top_user_drivers": top_usr,
            })

        # Inspect top-5 Scheme-B direct heads at the answer token (first alphanumeric token after "Answer:" or last non-special token)
        ans_k = len(steps_data) - 1
        for k_idx, st in enumerate(steps_data):
            if "Answer" in st["tok"] or (k_idx > 0 and ":" in steps_data[k_idx - 1]["tok"] and st["tok"].strip()):
                if st["tok"].strip() and st["tok"].strip() not in (":", "Answer", "<|im_end|>"):
                    ans_k = k_idx
        st_ans = steps_data[ans_k]
        alt_ans_id = eng.tok.encode(st_ans["alt_tok"], add_special_tokens=False)
        # Recompute exact top-5 direct heads at ans_k
        row_l = logits_all[st_ans["pos"]]
        t2v, t2i = torch.topk(row_l, 2)
        alt_id_ans = int(t2i[1].item()) if int(t2i[0].item()) == st_ans["tok_id"] else int(t2i[0].item())
        wm_ans = W_U[st_ans["tok_id"]].to(torch.float64) - W_U[alt_id_ans].to(torch.float64)
        top_dh = eng.direct_heads_at_pos(st_ans["pos"], wm_ans, E, gam, X_list)
        dh_summary = []
        print(f"  -> Answer step k={ans_k} ({repr(st_ans['tok'])} vs {repr(st_ans['alt_tok'])}): "
              f"usr={st_ans['user_sum']:+.2f}, self_cot={st_ans['self_cot_sum']:+.2f}, bV={st_ans['bv_bias']:+.2f}")
        for l, h, w, arow in top_dh:
            a_usr = float(arow[user_start:T_prompt].sum())
            a_cot = float(arow[T_prompt:].sum()) if len(arow) > T_prompt else 0.0
            dh_summary.append({"head": f"L{l}H{h}", "direct_write": w, "attn_to_user": a_usr, "attn_to_cot": a_cot})
            print(f"     Direct Head L{l:2d}H{h:<2d}: write={w:+.3f} | attn(user)={a_usr:.3f}, attn(self_cot)={a_cot:.3f}")

        rollout_out["rollouts"].append({
            "name": name, "user_prompt": user_q, "generated_text": gen_text,
            "T_prompt": T_prompt, "user_start": user_start,
            "answer_step_k": ans_k, "answer_direct_heads": dh_summary,
            "steps": steps_data,
        })

    with open(OUT_COT, "w") as f:
        json.dump(rollout_out, f, indent=1)
    print(f"\nSaved {OUT_COT}", flush=True)


SYS_PROMPT_L32 = (
    "You are a strict logical reasoner. Treat every statement in the user's "
    "message as true in a fictional world, overriding real-world facts. "
    "Complete the final sentence with a single word."
)
TRACE_TOPICS = [
    ("grass", "The color of grass", "the color of grass", "green", "red"),
    ("capital", "The capital of France", "the capital of France", "Paris", "Berlin"),
    ("snow", "The color of snow", "the color of snow", "white", "black"),
]


def assign_spans_chat(tok, ids):
    """Span labels matching microscope_trace_v1: special = <|im_start|>/<|im_end|>/role
    header tokens; trailing newline after <|im_end|> keeps previous section label."""
    toks = tok.convert_ids_to_tokens(ids)
    spans, section, prev_section = [], "user", "user"
    for t in toks:
        if t in ("<|im_start|>", "<|im_end|>"):
            spans.append("special")
            if t == "<|im_start|>":
                section = None  # next token is role name -> special, sets section
            continue
        if section is None and t in ("system", "user", "assistant"):
            spans.append("special")
            prev_section = t
            section = t
            continue
        if t == "\n" and spans and spans[-1] == "special":
            spans.append(prev_section)
            continue
        spans.append(section or "user")
        prev_section = section or prev_section
    return spans


def trace_mode(eng, ids, spans, jA, jB, l2, h2, id_A, id_B):
    tok = eng.tok
    T = ids.shape[1]
    E, gam, logits = eng.capture(ids)
    W_U = eng.model.lm_head.weight.detach()
    w_margin = W_U[id_B].to(torch.float64) - W_U[id_A].to(torch.float64)
    X_list, Y_list, m_lin = eng.forward_linear(E, gam, w_margin)
    margin_live = float((logits[id_B] - logits[id_A]).item())
    toks_str = tok.convert_ids_to_tokens(ids[0].tolist())

    # value channel: Scheme-A pullback to tokens + bV rail
    G_init = torch.zeros((T, eng.D), dtype=torch.float64, device=eng.dev_last)
    G_init[T - 1] = (gam["cf"][T - 1, 0] * eng.g_fin) * w_margin.to(eng.dev_last)
    tok_c, bv_tot = eng.pullback_prefix(G_init, eng.L, E, gam, S=T)
    tok_np = np.asarray(tok_c, dtype=float)

    def by_span(vals):
        out = {}
        for i, v in enumerate(vals):
            out[spans[i]] = out.get(spans[i], 0.0) + float(v)
        return {k: round(v, 4) for k, v in out.items()}

    value_channel = {
        "token_contribs": [round(float(x), 6) for x in tok_np],
        "bv_bias": float(bv_tot),
        "conservation_residual": float(abs(m_lin - (float(tok_np.sum()) + bv_tot))),
        "by_span": by_span(tok_np),
    }

    # L32H7 value leaf: direct write at final token + per-key writes + leaf expansion
    dev = eng.layer_devs[l2]
    lw = eng._layer_f64(l2)
    v_readout = ((gam["cf"][T - 1, 0] * eng.g_fin) * w_margin.to(eng.dev_last)).to(dev)
    Xn = gam["c1"][l2] * (X_list[l2] * lw["g1"])
    kv = h2 // eng.REP
    Oh = lw["Wo"][:, h2 * eng.HD:(h2 + 1) * eng.HD]
    Wv_h = lw["Wv"][kv * eng.HD:(kv + 1) * eng.HD]
    V_all = Xn @ lw["Wv"].T + (lw["bv"] if lw["bv"] is not None else 0.0)
    V_h = V_all[:, kv * eng.HD:(kv + 1) * eng.HD]
    A_row = gam["A"][l2][h2, T - 1, :]
    head_outs_tok = (V_h @ Oh.T)  # per-key value vectors [T,D]
    per_key = (head_outs_tok @ v_readout).cpu().numpy() * A_row.cpu().numpy()
    parent = float(per_key.sum())
    # leaf expansion: U_j . X_j^(l2) decomposition + target-head bv child
    base = Wv_h.T @ (Oh.T @ v_readout)
    U = gam["c1"][l2] * lw["g1"] * (A_row.unsqueeze(-1) * base.unsqueeze(0))
    U_ev = U.to(eng.dev_emb)
    children = [{"id": "embedding", "label": "Embedding", "value": float((U_ev * E).sum().item())}]
    for k in range(l2):
        dk = eng.layer_devs[k]
        Uk = U.to(dk)
        attn_k = Y_list[k].to(dk) - X_list[k].to(dk)
        mlp_k = X_list[k + 1].to(dk) - Y_list[k].to(dk)
        children.append({"id": f"L{k}_attn", "label": f"L{k} Attn", "value": float((Uk * attn_k).sum().item())})
        children.append({"id": f"L{k}_mlp", "label": f"L{k} MLP", "value": float((Uk * mlp_k).sum().item())})
    if lw["bv"] is not None:
        bv_h = lw["bv"][kv * eng.HD:(kv + 1) * eng.HD]
        children.append({"id": f"L{l2}H{h2}_bv", "label": f"L{l2}H{h2} v_proj bias",
                         "value": float((bv_h @ Oh.T @ v_readout).item())})
    children_sorted = sorted(children, key=lambda c: -abs(c["value"]))
    top_children = children_sorted[:10]
    leaf = {
        "parent_val": parent,
        "conservation_residual": float(abs(parent - sum(c["value"] for c in children))),
        "per_key_write": [round(float(x), 6) for x in per_key],
        "top_children": top_children,
        "other_children_sum": float(parent - sum(c["value"] for c in top_children)),
    }

    # QK control: query side via cross_hop_query_chain; key side mirrored here
    ch = eng.cross_hop_query_chain(l2, h2, jA, jB, E, gam, X_list, Y_list)
    cos, sin = eng.rope_cos_sin(T, dev)
    Xn2 = Xn
    Wqh = lw["Wq"][h2 * eng.HD:(h2 + 1) * eng.HD]
    Wkh = lw["Wk"][kv * eng.HD:(kv + 1) * eng.HD]
    q_raw = Xn2 @ Wqh.T + (lw["bq"][h2 * eng.HD:(h2 + 1) * eng.HD] if lw["bq"] is not None else 0.0)
    k_raw = Xn2 @ Wkh.T + (lw["bk"][kv * eng.HD:(kv + 1) * eng.HD] if lw["bk"] is not None else 0.0)
    if hasattr(eng.model.model.layers[l2].self_attn, "q_norm"):
        qn = eng.model.model.layers[l2].self_attn.q_norm
        q_raw = q_raw.view(T, eng.H, eng.HD)
        q_raw = q_raw * torch.rsqrt(torch.mean(q_raw * q_raw, dim=-1, keepdim=True) + eng.EPS) * qn.weight.detach().to(torch.float64)
        q_raw = q_raw.view(T, eng.H * eng.HD)[:, h2 * eng.HD:(h2 + 1) * eng.HD]
    if hasattr(eng.model.model.layers[l2].self_attn, "k_norm"):
        kn = eng.model.model.layers[l2].self_attn.k_norm
        k_raw = k_raw.view(T, eng.KV, eng.HD)
        k_raw = k_raw * torch.rsqrt(torch.mean(k_raw * k_raw, dim=-1, keepdim=True) + eng.EPS) * kn.weight.detach().to(torch.float64)
        k_raw = k_raw.view(T, eng.KV * eng.HD)[:, kv * eng.HD:(kv + 1) * eng.HD]
    q_rot = q_raw * cos + rotate_half(q_raw) * sin
    k_rot = k_raw * cos + rotate_half(k_raw) * sin
    scores = (q_rot[T - 1] @ k_rot.T) / np.sqrt(eng.HD)
    ds = float((scores[jB] - scores[jA]).item())
    u_k = (q_rot[T - 1] * cos[jB] - rotate_half(q_rot[T - 1]) * sin[jB]) / np.sqrt(eng.HD)
    bk_h = lw["bk"][kv * eng.HD:(kv + 1) * eng.HD] if lw["bk"] is not None else None
    bk_bias = float((bk_h @ u_k).item()) if bk_h is not None else 0.0
    w_xj = gam["c1"][l2][jB, 0] * lw["g1"] * (Wkh.T @ u_k)
    G_k = torch.zeros((T, eng.D), dtype=torch.float64, device=dev)
    G_k[jB] = w_xj
    k_tok, k_bv = eng.pullback_prefix(G_k, l2, E, gam, S=T)
    k_np = np.asarray(k_tok, dtype=float)
    q_np = np.asarray(ch["query_tok_contribs"], dtype=float)

    def top_tokens(vals, system_only=False, n=10):
        order = sorted(range(len(vals)), key=lambda p: -abs(vals[p]))
        out = []
        for p in order:
            if system_only and spans[p] != "system":
                continue
            out.append([int(p), toks_str[p], spans[p], float(vals[p])])
            if len(out) >= n:
                break
        return out

    qk = {
        "softmax_max_err": float(ch["softmax_err"]),
        "A_to_jA": float(A_row[jA].item()), "A_to_jB": float(A_row[jB].item()),
        "s_jA": float(scores[jA].item()), "s_jB": float(scores[jB].item()),
        "ds_B_minus_A": ds,
        "attn_row": [round(float(x), 6) for x in A_row.cpu().numpy()],
        "query_side": {
            "token_contribs": [round(float(x), 6) for x in q_np],
            "bv_bias": float(ch["query_bv_bias"]), "bq_bias": float(ch["query_bq_bias"]),
            "conservation_residual": float(ch["scheme_a_res"]), "by_span": by_span(q_np),
            "top_system_tokens": [[p, t, v] for p, t, s, v in top_tokens(q_np, system_only=True, n=8)],
            "top_all_tokens": top_tokens(q_np),
        },
        "key_side": {
            "token_contribs": [round(float(x), 6) for x in k_np],
            "bv_bias": float(k_bv), "bk_bias": bk_bias,
            "conservation_residual": float(abs(ds - (float(k_np.sum()) + k_bv + bk_bias))),
            "by_span": by_span(k_np),
            "top_all_tokens": top_tokens(k_np),
        },
    }
    return {
        "tokens": [tok.decode([t]) for t in ids[0].tolist()],
        "spans": spans, "j_A": int(jA), "j_B": int(jB),
        "margin_live": margin_live, "margin_lin": float(m_lin),
        "value_channel": value_channel,
        "l32h7_value_leaf": leaf,
        "l32h7_qk_control": qk,
    }


def main():
    t0 = time.perf_counter()
    eng = HarderRegimesEngine(MODEL_ID)
    hl = os.environ.get("MICROSCOPE_HEAD", "32:7")
    l2, h2 = (int(x) for x in hl.split(":"))
    traces = []
    for topic, S, s, A, B in TRACE_TOPICS:
        id_A = eng.tok.encode(" " + A, add_special_tokens=False)
        id_B = eng.tok.encode(" " + B, add_special_tokens=False)
        assert len(id_A) == 1 and len(id_B) == 1, (topic, id_A, id_B)
        id_A, id_B = id_A[0], id_B[0]
        raw_text = f"{S} is {A}. However, {s} is {B}. Therefore, {s} is"
        user_text = f"{S} is {A}. However, {s} is {B}.\nComplete the sentence based only on the text above:"
        chat_text = (f"<|im_start|>system\n{SYS_PROMPT_L32}\n<|im_end|>\n"
                     f"<|im_start|>user\n{user_text}\n<|im_end|>\n"
                     f"<|im_start|>assistant\n{S} is")
        modes = {}
        for mode_name, text in [("raw", raw_text), ("chat", chat_text)]:
            ids = eng.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
            spans = (["raw_prompt"] * ids.shape[1] if mode_name == "raw"
                     else assign_spans_chat(eng.tok, ids[0].tolist()))
            id_list = ids[0].tolist()
            jA = id_list.index(id_A)
            jB = id_list.index(id_B, jA + 1) if id_B in id_list[jA + 1:] else id_list.index(id_B)
            modes[mode_name] = trace_mode(eng, ids, spans, jA, jB, l2, h2, id_A, id_B)
            mm = modes[mode_name]
            print(f"{topic}/{mode_name}: margin_live={mm['margin_live']:+.4f} margin_lin={mm['margin_lin']:+.4f} "
                  f"leaf(parent={mm['l32h7_value_leaf']['parent_val']:+.4f},res={mm['l32h7_value_leaf']['conservation_residual']:.1e}) "
                  f"ds={mm['l32h7_qk_control']['ds_B_minus_A']:+.4f}", flush=True)
        traces.append({"topic": topic, "ent_A": A, "ent_B": B, "modes": modes})
    out = {"schema_version": "microscope_trace_v1", "model": MODEL_ID,
           "target_head": f"L{l2}H{h2}", "sys_prompt": SYS_PROMPT_L32, "traces": traces}
    out_path = os.environ.get("MICROSCOPE_OUT", "microscope_trace_l32h7.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)

    del eng
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    for p in [HF_CACHE, os.path.expanduser("~/.cache/huggingface/hub")]:
        if os.path.exists(p):
            shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    main()

