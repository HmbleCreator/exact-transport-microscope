import numpy as np

# Verify exact Head-to-Head Cross-Hop Query Decomposition (Scheme B into Query q_{l*, h*})
rng = np.random.default_rng(7)
L, T, D, H, KV, HD, FF = 6, 12, 48, 4, 2, 12, 96
REP = H // KV
TARGET_L, TARGET_H = 4, 2

layers_w = []
for _ in range(L):
    layers_w.append({
        "g1": rng.normal(1.0, 0.05, D),
        "g2": rng.normal(1.0, 0.05, D),
        "Wq": rng.normal(0, 0.08, (H * HD, D)),
        "bq": rng.normal(0, 0.2, (H * HD,)),
        "Wk": rng.normal(0, 0.08, (KV * HD, D)),
        "bk": rng.normal(0, 0.2, (KV * HD,)),
        "Wv": rng.normal(0, 0.08, (KV * HD, D)),
        "bv": rng.normal(0, 0.2, (KV * HD,)),
        "Wo": rng.normal(0, 0.08, (D, H * HD)),
        "Wu": rng.normal(0, 0.08, (FF, D)),
        "Wd": rng.normal(0, 0.08, (D, FF)),
    })

def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)

inv_freq = 1.0 / (1_000_000.0 ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
emb = np.concatenate([np.outer(np.arange(T), inv_freq)] * 2, axis=-1)
COS, SIN = np.cos(emb), np.sin(emb)
rope = lambda v, p: v * COS[p] + rotate_half(v) * SIN[p]
rope_T = lambda u, p: u * COS[p] - rotate_half(u) * SIN[p]

gam = {
    "c1": [rng.uniform(0.7, 1.3, (T, 1)) for _ in range(L)],
    "A": [],
    "c2": [rng.uniform(0.7, 1.3, (T, 1)) for _ in range(L)],
    "g": [rng.normal(0, 0.6, (T, FF)) for _ in range(L)],
}
for _ in range(L):
    A_l = np.zeros((H, T, T))
    for h in range(H):
        for i in range(T):
            w = rng.uniform(0.1, 1.0, i + 1)
            A_l[h, i, :i + 1] = w / w.sum()
    gam["A"].append(A_l)

E = rng.normal(size=(T, D))
X_list, head_outs, mlp_outs = [E], [], []
X = E
for l in range(L):
    lw = layers_w[l]
    Xn = gam["c1"][l] * (X * lw["g1"])
    V = Xn @ lw["Wv"].T + lw["bv"]
    h_outs_l = []
    attn_sum = np.zeros_like(X)
    for h in range(H):
        kv = h // REP
        Vh = V[:, kv*HD:(kv+1)*HD]
        Oh = lw["Wo"][:, h*HD:(h+1)*HD]
        ho = (gam["A"][l][h] @ Vh) @ Oh.T
        h_outs_l.append(ho)
        attn_sum += ho
    head_outs.append(h_outs_l)
    Y = X + attn_sum
    Yn = gam["c2"][l] * (Y * lw["g2"])
    mo = ((Yn @ lw["Wu"].T) * gam["g"][l]) @ lw["Wd"].T
    mlp_outs.append(mo)
    X = Y + mo
    X_list.append(X)

# Target Hop-2 score contrast ds = s[i, jY2] - s[i, jY1]
i, jY1, jY2 = T - 1, 4, 8
lw = layers_w[TARGET_L]
Xn = gam["c1"][TARGET_L] * (X_list[TARGET_L] * lw["g1"])
kv = TARGET_H // REP
q_i = rope(Xn[i] @ lw["Wq"][TARGET_H*HD:(TARGET_H+1)*HD].T + lw["bq"][TARGET_H*HD:(TARGET_H+1)*HD], i)
k1 = rope(Xn[jY1] @ lw["Wk"][kv*HD:(kv+1)*HD].T + lw["bk"][kv*HD:(kv+1)*HD], jY1)
k2 = rope(Xn[jY2] @ lw["Wk"][kv*HD:(kv+1)*HD].T + lw["bk"][kv*HD:(kv+1)*HD], jY2)
ds_true = float(np.dot(q_i, k2 - k1) / np.sqrt(HD))

# Decompose ds_true into EXACT per-head (l, h) and per-MLP (l) direct writes into q_i!
u_q = rope_T(k2 - k1, i) / np.sqrt(HD)
Wqh = lw["Wq"][TARGET_H*HD:(TARGET_H+1)*HD]
bqh = lw["bq"][TARGET_H*HD:(TARGET_H+1)*HD]
w_xi = gam["c1"][TARGET_L][i, 0] * lw["g1"] * (Wqh.T @ u_q)

total = float(np.dot(w_xi, E[i])) + float(np.dot(bqh, u_q))
for l in range(TARGET_L):
    for h in range(H):
        total += float(np.dot(w_xi, head_outs[l][h][i]))
    total += float(np.dot(w_xi, mlp_outs[l][i]))

print(f"Cross-hop ds_true = {ds_true:+.12f}")
print(f"Head+MLP+E+bQ sum = {total:+.12f}")
print(f"Conservation res  = {abs(ds_true - total):.2e}")

