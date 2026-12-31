import numpy as np

# Verify single-pass full-sequence capture produces exact per-step margins & pullbacks for every step k
rng = np.random.default_rng(99)
L, T_total, D, H, KV, HD, FF = 4, 15, 32, 4, 2, 8, 64
REP = H // KV
T_prompt = 9

layers_w = [{
    "g1": rng.normal(1.0, 0.05, D), "g2": rng.normal(1.0, 0.05, D),
    "Wv": rng.normal(0, 0.1, (KV*HD, D)), "bv": rng.normal(0, 0.2, (KV*HD,)),
    "Wo": rng.normal(0, 0.1, (D, H*HD)),
    "Wu": rng.normal(0, 0.1, (FF, D)), "Wd": rng.normal(0, 0.1, (D, FF)),
} for _ in range(L)]
g_fin = rng.normal(1.0, 0.05, D)

gam = {
    "c1": [rng.uniform(0.7, 1.3, (T_total, 1)) for _ in range(L)],
    "A": [],
    "c2": [rng.uniform(0.7, 1.3, (T_total, 1)) for _ in range(L)],
    "g": [rng.normal(0, 0.6, (T_total, FF)) for _ in range(L)],
    "cf": rng.uniform(0.7, 1.3, (T_total, 1)),
}
for _ in range(L):
    A_l = np.zeros((H, T_total, T_total))
    for h in range(H):
        for i in range(T_total):
            w = rng.uniform(0.1, 1.0, i + 1)
            A_l[h, i, :i+1] = w / w.sum()
    gam["A"].append(A_l)

E = rng.normal(size=(T_total, D))

# Forward on full sequence
X = E.copy()
for l in range(L):
    lw = layers_w[l]
    Xn = gam["c1"][l] * (X * lw["g1"])
    V = Xn @ lw["Wv"].T + lw["bv"]
    attn = np.zeros_like(X)
    for h in range(H):
        kv = h // REP
        attn += (gam["A"][l][h] @ V[:, kv*HD:(kv+1)*HD]) @ lw["Wo"][:, h*HD:(h+1)*HD].T
    Y = X + attn
    Yn = gam["c2"][l] * (Y * lw["g2"])
    X = Y + ((Yn @ lw["Wu"].T) * gam["g"][l]) @ lw["Wd"].T
Xf = gam["cf"] * (X * g_fin)

# Now test pullback at every generated step pos = T_prompt-1 .. T_total-1 using sliced prefix [:pos+1]
max_err = 0.0
for pos in range(T_prompt - 1, T_total):
    w_margin = rng.normal(size=D)
    m_true = float(Xf[pos] @ w_margin)
    S = pos + 1
    G = np.zeros((S, D))
    G[pos] = (gam["cf"][pos, 0] * g_fin) * w_margin
    bv_tot = 0.0
    for l in range(L - 1, -1, -1):
        lw = layers_w[l]
        dYn = ((G @ lw["Wd"]) * gam["g"][l][:S]) @ lw["Wu"]
        GY = G + (gam["c2"][l][:S] * dYn) * lw["g2"]
        # bias out
        Vb = np.broadcast_to(lw["bv"], (S, KV*HD))
        ab = np.zeros((S, D))
        dXn = np.zeros((S, D))
        for h in range(H):
            kv = h // REP
            Oh = lw["Wo"][:, h*HD:(h+1)*HD]
            Wvh = lw["Wv"][kv*HD:(kv+1)*HD]
            Ah = gam["A"][l][h, :S, :S]
            ab += (Ah @ Vb[:, kv*HD:(kv+1)*HD]) @ Oh.T
            dXn += (Ah.T @ (GY @ Oh)) @ Wvh
        bv_tot += float((GY * ab).sum())
        G = GY + (gam["c1"][l][:S] * dXn) * lw["g1"]
    tok_c = (G * E[:S]).sum(axis=-1)
    m_rec = float(tok_c.sum()) + bv_tot
    max_err = max(max_err, abs(m_true - m_rec))

print(f"Max conservation error across all {T_total - T_prompt + 1} rollout steps: {max_err:.2e}")


