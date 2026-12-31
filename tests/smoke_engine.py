import json
import sys

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import kaggle_scaling_transport as K

eng = K.ExactTransportEngine("HuggingFaceTB/SmolLM-135M")
W_U = eng.model.lm_head.weight.detach().to(torch.float64)
name, tmpl, ent_A, ent_B = K.TOPICS[0]
print("topic:", name, tmpl)
id_A = eng.tok.encode(ent_A, add_special_tokens=False)
id_B = eng.tok.encode(ent_B, add_special_tokens=False)
print("entity tokens:", id_A, id_B)
w_margin = W_U[id_B[0]] - W_U[id_A[0]]
ids1 = eng.tok(tmpl.format(A=ent_A.strip(), B=ent_A.strip()), return_tensors="pt").input_ids
ids2 = eng.tok(tmpl.format(A=ent_A.strip(), B=ent_B.strip()), return_tensors="pt").input_ids
print("shapes:", ids1.shape, ids2.shape)

E1, G1, log1 = eng.capture_gamma(ids1)
E2, G2, log2 = eng.capture_gamma(ids2)
tel = eng.telescope(E1, G1, E2, G2, w_margin)
live_m2 = float((log2[id_B[0]] - log2[id_A[0]]).item())
print(f"telescope: m1={tel['m1']:+.4f} m2={tel['m2']:+.4f} live_m2={live_m2:+.4f} "
      f"res_live={abs(live_m2-tel['m2']):.2e} res_split={tel['res_split']:.2e} res_sym={tel['res_sym']:.2e}")
print(f"d_tot={tel['d_tot']:+.4f} d_val={tel['d_val']:+.4f} d_ctl={tel['d_ctl']:+.4f} "
      f"sum_A={tel['sum_A']:+.4f} sum_g={tel['sum_g']:+.4f} kappa={tel['kappa']:.3f}")

ref = json.load(open("results/exact_transport_v3_results.json"))
rec = [r for r in ref["records"] if r["topic"] == "capital"][0]
print("reference (numpy v3): d_tot=%.4f d_val=%.4f d_ctl=%.4f sum_A=%.4f sum_g=%.4f" %
      (rec["d_tot"], rec["d_val"], rec["d_ctl"], rec["sum_A"], rec["sum_g"]))
print("abs diffs:", {k: abs(tel[k] - rec[k]) for k in ("d_tot", "d_val", "d_ctl", "sum_A", "sum_g")})

c = eng.three_term_ablation(ids2, E2, G2, log2, w_margin, id_A[0], id_B[0], {23: [0, 1, 2]})
print("3term engine:", {k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()})
print("3term reference:", {k: round(v, 4) if isinstance(v, float) else v for k, v in rec["l23_3term"].items()})

# --- artificial Qwen-style bias smoke test ---
print("\n--- artificial v_proj/o_proj bias test ---")
g = torch.Generator().manual_seed(0)
has_bv = []
for l in range(eng.L):
    sa = eng.model.model.layers[l].self_attn
    sa.v_proj.bias = torch.nn.Parameter(torch.randn(sa.v_proj.weight.shape[0], generator=g) * 0.05)
    has_bv.append(sa.v_proj.bias is not None)
sa5 = eng.model.model.layers[5].self_attn
sa5.o_proj.bias = torch.nn.Parameter(torch.randn(sa5.o_proj.weight.shape[0], generator=g) * 0.02)
print("v_bias present all layers:", all(has_bv), "| o_bias layer5:", sa5.o_proj.bias is not None)
E1b, G1b, log1b = eng.capture_gamma(ids1)
E2b, G2b, log2b = eng.capture_gamma(ids2)
telb = eng.telescope(E1b, G1b, E2b, G2b, w_margin)
live_m2b = float((log2b[id_B[0]] - log2b[id_A[0]]).item())
print(f"biased telescope: m2={telb['m2']:+.4f} live={live_m2b:+.4f} res_live={abs(live_m2b-telb['m2']):.2e}")
print(f"res_split={telb['res_split']:.2e} res_sym={telb['res_sym']:.2e} d_tot={telb['d_tot']:+.4f} "
      f"d_val={telb['d_val']:+.4f} d_ctl={telb['d_ctl']:+.4f}")
cb = eng.three_term_ablation(ids2, E2b, G2b, log2b, w_margin, id_A[0], id_B[0], {23: [0, 1, 2]})
print("biased 3term:", {k: round(v, 4) if isinstance(v, float) else v for k, v in cb.items()})
print("SMOKE_DONE")
