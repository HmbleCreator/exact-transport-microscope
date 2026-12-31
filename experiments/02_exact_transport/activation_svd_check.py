import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(8)
LOCAL = r"C:\Users\amiku\Downloads\NewArch\gpt2_local"
tok = AutoTokenizer.from_pretrained(LOCAL)
model = AutoModelForCausalLM.from_pretrained(LOCAL, dtype=torch.float32)
model.eval()
L, H, D = model.config.n_layer, model.config.n_head, model.config.n_embd
HD = D // H
print(f"GPT2 L={L} H={H} D={D} HD={HD}", flush=True)

PROMPTS = [
    "The capital of France is Paris. However, the capital of France is Berlin.",
    "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
]
rng = np.random.default_rng(0)


def last_token_states(ids):
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    # hidden_states[0]=embedding, [l+1]=output of block l
    return [h[0, -1].numpy().copy() for h in out.hidden_states[1:]]


all_deltas = []          # (prompt, src_layer, tgt_layer, vec)
final_by_prompt = []
for pi, text in enumerate(PROMPTS):
    ids = tok(text, return_tensors="pt").input_ids
    intact = last_token_states(ids)
    for lu in range(L):
        for hu in range(H):
            blk = model.transformer.h[lu]

            def zero_hook(mod, args, _hu=hu):
                t = args[0].clone()
                t[..., _hu * HD:(_hu + 1) * HD] = 0.0
                return (t,) + tuple(args[1:])

            hnd = blk.attn.c_proj.register_forward_pre_hook(zero_hook)
            try:
                abl = last_token_states(ids)
            finally:
                hnd.remove()
            for lt in range(lu + 1, L):
                all_deltas.append((pi, lu, lt, abl[lt] - intact[lt]))
    print(f"prompt {pi} done", flush=True)

M = np.stack([d[3] for d in all_deltas])
print(f"stacked Delta matrices: {M.shape} (rows=(prompt,src,tgt) triples)")


def stats(X, label):
    s = np.linalg.svd(X, compute_uv=False)
    var = s ** 2
    pr = (var.sum() ** 2) / (var ** 2).sum()
    print(f"{label:28s} n={len(X):5d} s1_var_share={var[0]/var.sum():.3f} PR_eff={pr:.2f} s1={s[0]:.3f}")
    return pr


stats(M, "ALL deltas")
# per target layer (last token), combined prompts
for lt in [2, 6, 11]:
    X = np.stack([d[3] for d in all_deltas if d[2] == lt])
    stats(X, f"target layer {lt}")
# final-layer only
Xf = np.stack([d[3] for d in all_deltas if d[2] == L - 1])
stats(Xf, "final layer only")
# null: independent per-row coordinate permutation (preserves each vector's norm/marginals)
Mn = M.copy()
for i in range(len(Mn)):
    rng.shuffle(Mn[i])
stats(Mn, "null per-row-shuffled")
np.save("activation_delta_stack.npy", M)
print("saved activation_delta_stack.npy")
