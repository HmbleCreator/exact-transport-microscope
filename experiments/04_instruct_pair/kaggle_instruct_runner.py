import csv
import gc
import json
import os
import shutil
import time

# Keep large HF shards off /kaggle/working (20 GB cap)
HF_CACHE = "/kaggle/temp/hf_cache"
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_HUB_CACHE"] = os.path.join(HF_CACHE, "hub")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Swap-in queue: (model_id, dtype_str) — comment/reorder freely
MODEL_QUEUE = [
    ("Qwen/Qwen2.5-3B-Instruct",  "float32"),  # controlled pair vs Qwen/Qwen2.5-3B base (already run, fp32)
]

CLEAN_HF_CACHE_AFTER_EACH = True
LEADERBOARD_CSV = "scaling_leaderboard.csv"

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


def load_causal_lm(model_id, dtype):
    kwargs = dict(attn_implementation="eager", low_cpu_mem_usage=True, device_map="auto")
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


class MultiGPUExactEngine:
    def __init__(self, model_id, dtype_str="float32"):
        print(f"\n==================== Loading {model_id} ({dtype_str}) ====================", flush=True)
        self.model_id = model_id
        self.dtype_str = dtype_str
        dtype = torch.float16 if dtype_str == "float16" else torch.float32

        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = load_causal_lm(model_id, dtype)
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

        self.dev_emb = self.model.model.embed_tokens.weight.device
        self.dev_last = self.model.model.norm.weight.device
        self.layer_devs = [self.model.model.layers[l].input_layernorm.weight.device for l in range(self.L)]

        has_bv = self.model.model.layers[0].self_attn.v_proj.bias is not None
        has_qk_norm = hasattr(self.model.model.layers[0].self_attn, "q_norm")
        devs_used = sorted({str(d) for d in self.layer_devs})
        print(f"L={self.L} D={self.D} H={self.H} KV={self.KV} HD={self.HD} FF={self.FF} "
              f"v_bias={has_bv} qk_norm={has_qk_norm} devices={devs_used}", flush=True)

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
    def _run_capture(self, input_ids, zero_map=None):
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

        out = self.model(input_ids.to(self.dev_emb), output_attentions=True)
        for h in handles:
            h.remove()
        return h_in, h_mid, h_out, out

    @torch.no_grad()
    def _recompute_A_f64(self, l, Xn, use_rope=True):
        """Recompute post-softmax A for layer l in float64 from normed Xn [T,D]."""
        sa = self.model.model.layers[l].self_attn
        dev = self.layer_devs[l]
        T = Xn.shape[0]

        def proj(mod, heads):
            Wm = mod.weight.detach().to(device=dev, dtype=torch.float64)
            y = Xn @ Wm.T
            if mod.bias is not None:
                y = y + mod.bias.detach().to(device=dev, dtype=torch.float64)
            return y.view(T, heads, self.HD)

        def qknorm(x, mod):
            eps = getattr(mod, "variance_epsilon", self.EPS)
            w = mod.weight.detach().to(device=dev, dtype=torch.float64)
            return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * w

        q = proj(sa.q_proj, self.H)
        k = proj(sa.k_proj, self.KV)
        if hasattr(sa, "q_norm"):
            q = qknorm(q, sa.q_norm)
        if hasattr(sa, "k_norm"):
            k = qknorm(k, sa.k_norm)
        if use_rope:
            rotary = getattr(self.model.model, "rotary_emb", None)
            if rotary is not None and hasattr(rotary, "inv_freq"):
                inv_freq = rotary.inv_freq.to(device=dev, dtype=torch.float64)
            else:
                theta = float(getattr(self.model.config, "rope_theta", 10000.0))
                inv_freq = (1.0 / (theta ** (torch.arange(0, self.HD, 2, dtype=torch.float64) / self.HD))).to(dev)
            freqs = torch.outer(torch.arange(T, dtype=torch.float64, device=dev), inv_freq)
            cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).view(T, 1, self.HD)
            sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).view(T, 1, self.HD)

            def rot(x):
                x1, x2 = x[..., : self.HD // 2], x[..., self.HD // 2:]
                rh = torch.cat([-x2, x1], dim=-1)
                return x * cos + rh * sin

            q, k = rot(q), rot(k)
        k = k.repeat_interleave(self.REP, dim=1)  # [T,H,HD]
        scaling = getattr(sa, "scaling", 1.0 / np.sqrt(self.HD))
        scores = torch.matmul(q.permute(1, 0, 2), k.permute(1, 0, 2).transpose(1, 2)) * float(scaling)
        causal = torch.ones(T, T, dtype=torch.bool, device=dev).triu(1)
        scores = scores.masked_fill(causal[None], float("-inf"))
        sw = getattr(sa, "sliding_window", None)
        if sw:
            idx = torch.arange(T, device=dev)
            scores = scores.masked_fill(((idx[:, None] - idx[None, :]) >= int(sw))[None], float("-inf"))
        return torch.softmax(scores, dim=-1)

    @torch.no_grad()
    def capture_gamma(self, input_ids, zero_map=None):
        h_in, h_mid, h_out, out = self._run_capture(input_ids, zero_map)
        attns = out.attentions
        ref_A = None
        ref_finite = [True] * self.L
        if attns is not None:
            ref_A = [attns[l].detach()[0].to(device=self.layer_devs[l], dtype=torch.float64) for l in range(self.L)]
            ref_finite = [bool(torch.isfinite(a).all().item()) for a in ref_A]
        bad_layers = [l for l in range(self.L) if not ref_finite[l]]
        force = bool(getattr(self, "force_recompute_A", False))
        if bad_layers or force:
            print(f"capture_gamma: eager A non-finite at layers {bad_layers}; "
                  f"rerunning under SDPA + recomputing A in float64", flush=True)
            prev_impl = getattr(self.model.config, "_attn_implementation", None)
            try:
                self.model.config._attn_implementation = "sdpa"
                h_in, h_mid, h_out, out = self._run_capture(input_ids, zero_map)
            finally:
                if prev_impl is not None:
                    self.model.config._attn_implementation = prev_impl
            if not torch.isfinite(out.logits).all().item():
                print("WARNING: SDPA rerun logits still non-finite; fp16 live forward itself "
                      "overflows - use bf16/float32 for this model", flush=True)

        logits_live = out.logits.detach()[0, -1].to(device=self.dev_last, dtype=torch.float64)
        E = self.model.model.embed_tokens(input_ids.to(self.dev_emb)).detach()[0].to(torch.float64)
        cf = rms_inv_t(h_out[self.L - 1].to(self.dev_last), self.EPS)
        gam = {"c1": [], "A": [], "c2": [], "g": [], "cf": cf}

        Xn_list = []
        for l in range(self.L):
            dev = self.layer_devs[l]
            g1, g2, _, _, _, _, Wg, _, _ = self._layer_f64(l)
            c1 = rms_inv_t(h_in[l].to(dev), self.EPS)
            c2 = rms_inv_t(h_mid[l].to(dev), self.EPS)
            Yn = c2 * (h_mid[l].to(dev) * g2)
            g = silu_t(Yn @ Wg.T)
            Xn_list.append(c1 * (h_in[l].to(dev) * g1))
            gam["c1"].append(c1)
            gam["c2"].append(c2)
            gam["g"].append(g)

        if bad_layers or force:
            # per-layer RoPE/NoPE variant: match against finite eager reference where available
            variant = {}
            for l in range(self.L):
                if ref_A is not None and ref_finite[l]:
                    A_r = self._recompute_A_f64(l, Xn_list[l], use_rope=True)
                    A_n = self._recompute_A_f64(l, Xn_list[l], use_rope=False)
                    variant[l] = bool((A_r - ref_A[l]).abs().max().item() <= (A_n - ref_A[l]).abs().max().item())
            majority_rope = (sum(variant.values()) * 2 >= len(variant)) if variant else True
            for l in range(self.L):
                use_rope = variant.get(l, majority_rope)
                gam["A"].append(self._recompute_A_f64(l, Xn_list[l], use_rope=use_rope))
        else:
            for l in range(self.L):
                gam["A"].append(ref_A[l])

        return E, gam, logits_live

    def _attn_apply(self, Xn, A, Wv, bv, Wo, bo, include_bias=True, zero_heads=None):
        T = Xn.shape[0]
        V_all = Xn @ Wv.T
        if include_bias and bv is not None:
            V_all = V_all + bv
        V_kv = V_all.view(T, self.KV, self.HD).transpose(0, 1)
        V_h = V_kv.repeat_interleave(self.REP, dim=0)
        ctx = torch.bmm(A, V_h)
        if zero_heads:
            for hh in zero_heads:
                ctx[hh].zero_()
        out = ctx.transpose(0, 1).reshape(T, self.H * self.HD) @ Wo.T
        if include_bias and bo is not None:
            out = out + bo
        return out

    def _attn_adjoint(self, GY, c1, A, g1, Wv, Wo, zero_heads=None):
        T = GY.shape[0]
        dctx = (GY @ Wo).view(T, self.H, self.HD).transpose(0, 1)
        if zero_heads:
            for hh in zero_heads:
                dctx[hh].zero_()
        dV_h = torch.bmm(A.transpose(1, 2), dctx)
        dV_kv = dV_h.view(self.KV, self.REP, T, self.HD).sum(dim=1)
        dXn = dV_kv.transpose(0, 1).reshape(T, self.KV * self.HD) @ Wv
        return (c1 * dXn) * g1

    @torch.no_grad()
    def forward_linear(self, E, gam, w_margin, include_bias=True, zero_map=None):
        X_list, Y_list = [], []
        X = E
        for l in range(self.L):
            dev = self.layer_devs[l]
            X = X.to(dev)
            X_list.append(X)
            g1, g2, Wv, bv, Wo, bo, _, Wu, Wd = self._layer_f64(l)
            zh = zero_map.get(l) if zero_map else None
            Xn = gam["c1"][l] * (X * g1)
            Y = X + self._attn_apply(Xn, gam["A"][l], Wv, bv, Wo, bo, include_bias=include_bias, zero_heads=zh)
            Y_list.append(Y)
            Yn = gam["c2"][l] * (Y * g2)
            X = Y + ((Yn @ Wu.T) * gam["g"][l]) @ Wd.T
        X_final = X.to(self.dev_last)
        X_list.append(X_final)
        g_fin = self.model.model.norm.weight.detach().to(torch.float64)
        Xf = gam["cf"] * (X_final * g_fin)
        return X_list, Y_list, float((Xf[-1] @ w_margin.to(self.dev_last)).item())

    @torch.no_grad()
    def backward_linear(self, gam, w_margin, T, zero_map=None):
        GX = [None] * (self.L + 1)
        GY = [None] * self.L
        g_fin = self.model.model.norm.weight.detach().to(torch.float64)
        G = torch.zeros((T, self.D), dtype=torch.float64, device=self.dev_last)
        G[-1] = (gam["cf"][-1, 0] * g_fin) * w_margin.to(self.dev_last)
        GX[self.L] = G
        for l in range(self.L - 1, -1, -1):
            dev = self.layer_devs[l]
            G_next = GX[l + 1].to(dev)
            g1, g2, Wv, _, Wo, _, _, Wu, Wd = self._layer_f64(l)
            zh = zero_map.get(l) if zero_map else None
            dYn = ((G_next @ Wd) * gam["g"][l]) @ Wu
            GY[l] = G_next + (gam["c2"][l] * dYn) * g2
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
        last_u_pair = None

        for l in range(self.L):
            dev = self.layer_devs[l]
            g1, g2, Wv, bv, Wo, bo, _, Wu, Wd = self._layer_f64(l)
            G1_next, G2_next = GX1[l + 1].to(dev), GX2[l + 1].to(dev)

            # c1
            dc1 = G2["c1"][l] - G1["c1"][l]
            f_c1 = float((GY1[l] * self._attn_apply(dc1 * (X2[l] * g1), G1["A"][l], Wv, bv, Wo, bo, include_bias=False)).sum().item())
            r_c1 = float((GY2[l] * self._attn_apply(dc1 * (X1[l] * g1), G2["A"][l], Wv, bv, Wo, bo, include_bias=False)).sum().item())
            layer_c1[l] = 0.5 * (f_c1 + r_c1)
            kappa += abs(f_c1 - r_c1)

            # A (per-head)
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
            kappa += abs(f_A - r_A)

            # c2
            dc2 = G2["c2"][l] - G1["c2"][l]
            f_c2 = float((G1_next * (((dc2 * (Y2[l] * g2)) @ Wu.T) * G1["g"][l] @ Wd.T)).sum().item())
            r_c2 = float((G2_next * (((dc2 * (Y1[l] * g2)) @ Wu.T) * G2["g"][l] @ Wd.T)).sum().item())
            layer_c2[l] = 0.5 * (f_c2 + r_c2)
            kappa += abs(f_c2 - r_c2)

            # g (per-neuron)
            Yn2 = G2["c2"][l] * (Y2[l] * g2)
            Yn1 = G1["c2"][l] * (Y1[l] * g2)
            u2, u1 = Yn2 @ Wu.T, Yn1 @ Wu.T
            dg = G2["g"][l] - G1["g"][l]
            fg_vec = ((G1_next @ Wd) * u2 * dg).sum(dim=0)
            rg_vec = ((G2_next @ Wd) * u1 * dg).sum(dim=0)
            f_g, r_g = float(fg_vec.sum().item()), float(rg_vec.sum().item())
            layer_g[l] = 0.5 * (f_g + r_g)
            neuron_g[l] = (0.5 * (fg_vec + rg_vec)).cpu().numpy()
            kappa += abs(f_g - r_g)

            if l == self.L - 1:
                # Inspect the strongest final-layer neuron (checks negative axis-brake sign mechanics)
                k_top = int(np.argmax(np.abs(neuron_g[l])))
                wd_dot = float((G1_next[-1] @ Wd[:, k_top]).item())
                last_u_pair = {
                    "layer": l, "neuron": k_top, "contrib": float(neuron_g[l, k_top]),
                    "g1_last": float(G1["g"][l][-1, k_top].item()),
                    "g2_last": float(G2["g"][l][-1, k_top].item()),
                    "u1_last": float(u1[-1, k_top].item()),
                    "u2_last": float(u2[-1, k_top].item()),
                    "wd_dot_margin": wd_dot,
                }

        dcf = G2["cf"][-1, 0] - G1["cf"][-1, 0]
        wm = w_margin.to(self.dev_last)
        f_cf = float(((dcf * (X2[self.L][-1] * g_fin)) @ wm).item())
        r_cf = float(((dcf * (X1[self.L][-1] * g_fin)) @ wm).item())
        cf_sym = 0.5 * (f_cf + r_cf)
        kappa += abs(f_cf - r_cf)

        sym_tot = float(layer_c1.sum() + layer_A.sum() + layer_c2.sum() + layer_g.sum() + cf_sym)
        return {
            "m1": m1, "m2": m2, "d_tot": d_tot, "d_val": d_val, "d_ctl": d_ctl,
            "res_split": abs(d_tot - (d_val + d_ctl)),
            "res_sym": abs(d_ctl - sym_tot),
            "sum_c1": float(layer_c1.sum()), "sum_A": float(layer_A.sum()),
            "sum_c2": float(layer_c2.sum()), "sum_g": float(layer_g.sum()),
            "cf": cf_sym, "kappa": kappa,
            "layer_A": layer_A, "layer_g": layer_g, "head_A": head_A, "neuron_g": neuron_g,
            "top_last_neuron_diag": last_u_pair,
        }

    @torch.no_grad()
    def three_term_ablation(self, ids, E_int, G_int, logits_int, w_margin, id_A, id_B, zero_map):
        _, G_abl, logits_abl = self.capture_gamma(ids, zero_map=zero_map)
        live_int = float((logits_int[id_B] - logits_int[id_A]).item())
        live_abl = float((logits_abl[id_B] - logits_abl[id_A]).item())

        X_int, _, m_int = self.forward_linear(E_int, G_int, w_margin, include_bias=True)
        g_fin = self.model.model.norm.weight.detach().to(torch.float64)
        v_readout = (G_int["cf"][-1, 0] * g_fin) * w_margin.to(self.dev_last)
        T = E_int.shape[0]

        direct_write = 0.0
        for l, hs in zero_map.items():
            dev = self.layer_devs[l]
            g1, _, Wv, bv, Wo, _, _, _, _ = self._layer_f64(l)
            Xn = G_int["c1"][l] * (X_int[l].to(dev) * g1)
            V_all = Xn @ Wv.T + (bv if bv is not None else 0.0)
            V_h = V_all.view(T, self.KV, self.HD).transpose(0, 1).repeat_interleave(self.REP, dim=0)
            ctx = torch.bmm(G_int["A"][l], V_h)
            vr = v_readout.to(dev)
            for hh in hs:
                Oh = Wo[:, hh * self.HD:(hh + 1) * self.HD]
                direct_write += float(((ctx[hh, -1] @ Oh.T) @ vr).item())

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


def append_leaderboard(row):
    exists = os.path.exists(LEADERBOARD_CSV)
    with open(LEADERBOARD_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_one_model(model_id, dtype_str):
    t0 = time.perf_counter()
    eng = MultiGPUExactEngine(model_id, dtype_str)
    W_U_ref = eng.model.lm_head.weight.detach()

    cached, sig_A, sig_g, sig_L = [], [], [], []
    print(f"\n{'topic':8s} | {'m_cons':>7s} {'m_cont':>7s} | {'d_tot':>7s} = {'d_val':>6s} + {'d_ctl':>6s} "
          f"| {'sum_A':>6s} {'sum_g':>6s} {'norms':>6s} | {'res_live':>8s} {'res_sym':>8s}")

    for name, tmpl, ent_A, ent_B in TOPICS:
        id_A_l = eng.tok.encode(ent_A, add_special_tokens=False)
        id_B_l = eng.tok.encode(ent_B, add_special_tokens=False)
        if len(id_A_l) != 1 or len(id_B_l) != 1:
            print(f"Skipping {name}: multi-token ({id_A_l}, {id_B_l})")
            continue
        id_A, id_B = id_A_l[0], id_B_l[0]
        w_margin = W_U_ref[id_B].to(torch.float64) - W_U_ref[id_A].to(torch.float64)

        ids1 = eng.tok(tmpl.format(A=ent_A.strip(), B=ent_A.strip()), return_tensors="pt").input_ids
        ids2 = eng.tok(tmpl.format(A=ent_A.strip(), B=ent_B.strip()), return_tensors="pt").input_ids
        if ids1.shape != ids2.shape:
            print(f"Skipping {name}: len mismatch {ids1.shape} vs {ids2.shape}")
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
        cached.append((name, ids2, E2, G2, log2, w_margin, id_A, id_B, tel))

    mean_head_A = np.mean([t[8]["head_A"] for t in cached], axis=0)
    flat_top = np.argsort(-mean_head_A.ravel())[:3]
    top3_heads = [(int(i // eng.H), int(i % eng.H), float(mean_head_A.ravel()[i])) for i in flat_top]
    neg_idx = int(np.argmin(mean_head_A.ravel()))
    neg_head = [int(neg_idx // eng.H), int(neg_idx % eng.H), float(mean_head_A.ravel()[neg_idx])]

    zero_map = {}
    for l, h, _ in top3_heads:
        zero_map.setdefault(l, []).append(h)

    print(f"\nTop-3 Bus Heads: {[(f'L{l}H{h}', round(v, 3)) for l, h, v in top3_heads]} | "
          f"Strongest Neg Head: L{neg_head[0]}H{neg_head[1]} ({neg_head[2]:+.3f})")
    print(f"{'topic':8s} | {'intact':>7s} {'abl':>7s} | {'live_d':>7s} = {'direct':>7s} + {'ind_frz':>7s} + {'dyn_dG':>7s} | {'res':>7s}")

    abl_rows = {}
    for name, ids2, E2, G2, log2, w_margin, id_A, id_B, _ in cached:
        c = eng.three_term_ablation(ids2, E2, G2, log2, w_margin, id_A, id_B, zero_map)
        abl_rows[name] = c
        print(f"{name:8s} | {c['intact']:+7.2f} {c['ablated']:+7.2f} | {c['live_delta']:+7.2f} = "
              f"{c['direct']:+7.2f} + {c['indirect_frozen']:+7.2f} + {c['dynamic_dGamma']:+7.2f} | {c['res']:.1e}")

    cA, cg, cL = cos_mat(sig_A), cos_mat(sig_g), cos_mat(sig_L)
    iu = np.triu_indices(len(cached), k=1)
    names = [t[0] for t in cached]

    def pair_cos(mat, a, b):
        return float(mat[names.index(a), names.index(b)]) if (a in names and b in names) else None

    cos_if = pair_cos(cg, "ice", "fire")
    cos_sc = pair_cos(cg, "snow", "coal")
    cos_sg = pair_cos(cg, "sky", "grass")
    flips = sum(t[8]["m2"] > 0 for t in cached)
    med_ctl_share = float(np.median([t[8]["d_ctl"] / t[8]["d_tot"] for t in cached]))
    mean_dyn = float(np.mean([abl_rows[n]["dynamic_dGamma"] for n in names]))
    mean_ind = float(np.mean([abl_rows[n]["indirect_frozen"] for n in names]))

    print(f"\nAtlas Summary ({model_id}): flips={flips}/{len(cached)}, med_ctl={med_ctl_share*100:.1f}%, "
          f"mean_dyn={mean_dyn:+.3f}")
    print(f"  cos_A={cA[iu].mean():+.3f} | cos_L={cL[iu].mean():+.3f} | cos_g={cg[iu].mean():+.3f} "
          f"| ice-fire={cos_if} | snow-coal={cos_sc} | sky-grass={cos_sg}")

    slug = model_id.split("/")[-1].lower().replace(".", "_")
    out_path = f"kaggle_transport_{slug}.json"
    summary = {
        "model": model_id, "dtype": dtype_str, "elapsed_sec": time.perf_counter() - t0,
        "arch": {"L": eng.L, "D": eng.D, "H": eng.H, "KV": eng.KV, "HD": eng.HD, "FF": eng.FF},
        "top3_bus_heads": top3_heads, "strongest_negative_head": neg_head, "topics": names,
        "flips": flips, "med_ctl_share": med_ctl_share, "mean_dyn_dG": mean_dyn, "mean_ind_frz": mean_ind,
        "mean_cos_A": float(cA[iu].mean()), "mean_cos_g": float(cg[iu].mean()), "mean_cos_L": float(cL[iu].mean()),
        "pair_cos_g": {"ice_fire": cos_if, "snow_coal": cos_sc, "sky_grass": cos_sg},
        "cos_head_A": cA.tolist(), "cos_neuron_g": cg.tolist(),
        "per_topic": [
            {
                "topic": t[0], "m1": t[8]["m1"], "m2": t[8]["m2"],
                "d_tot": t[8]["d_tot"], "d_val": t[8]["d_val"], "d_ctl": t[8]["d_ctl"],
                "sum_A": t[8]["sum_A"], "sum_g": t[8]["sum_g"], "kappa": t[8]["kappa"],
                "res_sym": t[8]["res_sym"], "ablation_top3": abl_rows[t[0]],
                "top_last_neuron_diag": t[8]["top_last_neuron_diag"],
                "top_heads": [
                    [int(i // eng.H), int(i % eng.H), float(t[8]["head_A"].ravel()[i])]
                    for i in np.argsort(-np.abs(t[8]["head_A"].ravel()))[:5]
                ],
                "top_neurons": [
                    [int(i // eng.FF), int(i % eng.FF), float(t[8]["neuron_g"].ravel()[i])]
                    for i in np.argsort(-np.abs(t[8]["neuron_g"].ravel()))[:5]
                ],
            }
            for t in cached
        ],
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=1)

    append_leaderboard({
        "model": model_id, "dtype": dtype_str, "L": eng.L, "H": eng.H, "KV": eng.KV,
        "flips": f"{flips}/{len(cached)}", "med_ctl_pct": round(med_ctl_share * 100, 1),
        "cos_A": round(float(cA[iu].mean()), 3), "cos_L": round(float(cL[iu].mean()), 3),
        "cos_g": round(float(cg[iu].mean()), 3),
        "g_ice_fire": round(cos_if, 3) if cos_if is not None else "",
        "g_snow_coal": round(cos_sc, 3) if cos_sc is not None else "",
        "g_sky_grass": round(cos_sg, 3) if cos_sg is not None else "",
        "mean_dyn_dG": round(mean_dyn, 3), "mean_ind_frz": round(mean_ind, 3),
        "neg_head": f"L{neg_head[0]}H{neg_head[1]}({neg_head[2]:+.2f})",
        "sec": round(time.perf_counter() - t0, 1),
    })
    print(f"Saved {out_path} + updated {LEADERBOARD_CSV} in {time.perf_counter() - t0:.1f}s", flush=True)

    # Full memory + disk release before next model
    del eng, cached, sig_A, sig_g, sig_L, W_U_ref
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    if CLEAN_HF_CACHE_AFTER_EACH and os.path.exists(HF_CACHE):
        shutil.rmtree(HF_CACHE, ignore_errors=True)
        print("Cleared HF cache in /kaggle/temp.", flush=True)


if __name__ == "__main__":
    for mid, dt in MODEL_QUEUE:
        try:
            run_one_model(mid, dt)
        except Exception as e:
            print(f"ERROR on {mid}: {e}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

