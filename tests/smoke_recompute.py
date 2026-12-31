import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["HF_HOME"] = r"C:\Users\amiku\.cache\huggingface"
import transformers  # noqa
import torch

import kaggle_sweep_runner as K

eng = K.MultiGPUExactEngine("HuggingFaceTB/SmolLM-135M", "float32")
name, tmpl, ent_A, ent_B = K.TOPICS[0]
id_A = eng.tok.encode(ent_A, add_special_tokens=False)[0]
id_B = eng.tok.encode(ent_B, add_special_tokens=False)[0]
w_margin = eng.model.lm_head.weight.detach()[id_B].to(torch.float64) - \
    eng.model.lm_head.weight.detach()[id_A].to(torch.float64)
ids = eng.tok(tmpl.format(A=ent_A.strip(), B=ent_B.strip()), return_tensors="pt").input_ids

E, G, logits = eng.capture_gamma(ids)
A_ref = [a.cpu().clone() for a in G["A"]]
_, _, m_ref = eng.forward_linear(E, G, w_margin)
live = float((logits[id_B] - logits[id_A]).item())
print(f"normal path: recon margin {m_ref:+.6f} live {live:+.6f} diff {abs(m_ref-live):.2e}")

eng.force_recompute_A = True
E2, G2, logits2 = eng.capture_gamma(ids)
maxdiff = max(float((G2["A"][l].cpu() - A_ref[l]).abs().max().item()) for l in range(eng.L))
print(f"forced-recompute path: max|A_recomputed - A_eager| = {maxdiff:.2e}")
_, _, m2 = eng.forward_linear(E2, G2, w_margin)
live2 = float((logits2[id_B] - logits2[id_A]).item())
print(f"recomputed: recon margin {m2:+.6f} live(sdpa rerun) {live2:+.6f} diff {abs(m2-live2):.2e}")
print("RECOMPUTE_SMOKE_DONE")
