import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["HF_HOME"] = r"C:\Users\amiku\.cache\huggingface"
import transformers  # noqa
import torch

import importlib.util

spec = importlib.util.spec_from_file_location(
    "harder", r"C:\Users\amiku\Downloads\NewVisualMethod\experiments\05_harder_regimes\kaggle_harder_regimes.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
K.HF_CACHE = r"C:\Users\amiku\.cache\huggingface\hub"

eng = K.HarderRegimesEngine("HuggingFaceTB/SmolLM-135M")
ids = eng.tok("The capital of France is Paris. However, the capital of France is Berlin. "
              "Therefore, the capital of France is", return_tensors="pt").input_ids
E, gam, logits = eng.capture(ids)
W_U = eng.model.lm_head.weight.detach()
idA = eng.tok.encode(" Paris", add_special_tokens=False)[0]
idB = eng.tok.encode(" Berlin", add_special_tokens=False)[0]
w_margin = W_U[idB].to(torch.float64) - W_U[idA].to(torch.float64)
X_list, Y_list, m = eng.forward_linear(E, gam, w_margin)
live = float((logits[idB] - logits[idA]).item())
print(f"forward margin {m:+.6f} live {live:+.6f} diff {abs(m-live):.2e}")

ch = eng.cross_hop_query_chain(11, 0, 5, 14, E, gam, X_list, Y_list)
print(f"cross-hop L11H0: ds={ch['ds_Y2_minus_Y1']:+.4f} schemeB_res={ch['scheme_b_res']:.2e} "
      f"schemeA_res={ch['scheme_a_res']:.2e} softmax_err={ch['softmax_err']:.2e}")

T = E.shape[0]
G_init = torch.zeros((T, eng.D), dtype=torch.float64, device=eng.dev_last)
G_init[T - 1] = (gam["cf"][T - 1, 0] * eng.g_fin) * w_margin.to(eng.dev_last)
tok_c, bv_b = eng.pullback_prefix(G_init, eng.L, E, gam, S=T)
print(f"pullback: tok_sum+bv={float(tok_c.sum())+bv_b:+.6f} vs margin {m:+.6f} diff {abs(float(tok_c.sum())+bv_b-m):.2e}")
print("HARDER_SMOKE_DONE")
