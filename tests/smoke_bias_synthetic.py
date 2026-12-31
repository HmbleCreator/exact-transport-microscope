import numpy as np

# Verify exact 4-pass adjoint telescoping when v_proj has bias (like Qwen2.5-1.5B / 3B)
rng = np.random.default_rng(7)
L, T, D, H, KV, HD, FF = 6, 12, 64, 4, 2, 16, 128
REP = H // KV

layers_w = []
for _ in range(L):
    layers_w.append({
        "g1": rng.normal(1.0, 0.05, D),
        "g2": rng.normal(1.0, 0.05, D),
        "Wv": rng.normal(0, 0.05, (KV * HD, D)),
        "bv": rng.normal(0, 0.2, (KV * HD,)),  # Qwen2.5-style v_proj bias!
        "Wo": rng.normal(0, 0.05, (D, D)),
        "Wu": rng.normal(0, 0.05, (FF, D)),
        "Wd": rng.normal(0, 0.05, (D, FF)),
    })
g_fin = rng.normal(1.0, 0.05, D)
w_m = rng.normal(0, 0.2, D)

def make_gam():
    return {
        "c1": [rng.uniform(0.5, 1.5, (T, 1)) for _ in range(L)],
        "A":  [rng.dirichlet(np.ones(T), size=(H, T)) for _ in range(L)],
        "c2": [rng.uniform(0.5, 1.5, (T, 1)) for _ in range(L)],
        "g":  [rng.normal(0, 0.5, (T, FF)) for _ in range(L)],
        "cf": rng.uniform(0.5, 1.5, (T, 1)),
    }

def attn_affine(Xn, A, lw, include_bias=True):
    V_all = Xn @ lw["Wv"].T
    if include_bias:
        V_all = V_all + lw["bv"]
    out = np.zeros_like(Xn)
    for h in range(H):
        kv = h // REP
        Vh = V_all[:, kv*HD:(kv+1)*HD]
        Oh = lw["Wo"][:, h*HD:(h+1)*HD]
        out += (A[h] @ Vh) @ Oh.T
    return out

def attn_adjoint(GY, c1, A, lw):
    dXn = np.zeros_like(GY)
    for h in range(H):
        kv = h // REP
        Oh = lw["Wo"][:, h*HD:(h+1)*HD]
        Vh_w = lw["Wv"][kv*HD:(kv+1)*HD, :]
        dXn += (A[h].T @ (GY @ Oh)) @ Vh_w
    return (c1 * dXn) * lw["g1"]

def mlp_lin(Yn, g, lw):
    return ((Yn @ lw["Wu"].T) * g) @ lw["Wd"].T

def mlp_adjoint(GX_next, c2, g, lw):
    dYn = ((GX_next @ lw["Wd"]) * g) @ lw["Wu"]
    return (c2 * dYn) * lw["g2"]

def fwd(E, gam, include_bias=True):
    X_list, Y_list = [E], []
    X = E
    for l in range(L):
        lw = layers_w[l]
        Xn = gam["c1"][l] * (X * lw["g1"])
        Y = X + attn_affine(Xn, gam["A"][l], lw, include_bias=include_bias)
        Y_list.append(Y)
        Yn = gam["c2"][l] * (Y * lw["g2"])
        X = Y + mlp_lin(Yn, gam["g"][l], lw)
        X_list.append(X)
    Xf = gam["cf"] * (X * g_fin)
    return X_list, Y_list, float(Xf[-1] @ w_m)

def bwd(gam):
    GX, GY = [None]*(L+1), [None]*L
    G = np.zeros((T, D))
    G[-1] = (gam["cf"][-1, 0] * g_fin) * w_m
    GX[L] = G
    for l in range(L-1, -1, -1):
        lw = layers_w[l]
        GY[l] = GX[l+1] + mlp_adjoint(GX[l+1], gam["c2"][l], gam["g"][l], lw)
        GX[l] = GY[l] + attn_adjoint(GY[l], gam["c1"][l], gam["A"][l], lw)
    return GX, GY

E1, E2 = rng.normal(size=(T, D)), rng.normal(size=(T, D))
G1, G2 = make_gam(), make_gam()
E_avg = 0.5 * (E1 + E2)

_, _, m1 = fwd(E1, G1, include_bias=True)
_, _, m2 = fwd(E2, G2, include_bias=True)
d_tot = m2 - m1

# Pure linear value transport: include_bias=False because L_i(E2 - E1) has no bias!
_, _, v1 = fwd(E2 - E1, G1, include_bias=False)
_, _, v2 = fwd(E2 - E1, G2, include_bias=False)
d_val = 0.5 * (v1 + v2)

# Affine control jump: T2(E_avg) - T1(E_avg) WITH bias!
X1, Y1, m_avg1 = fwd(E_avg, G1, include_bias=True)
X2, Y2, m_avg2 = fwd(E_avg, G2, include_bias=True)
d_ctl = m_avg2 - m_avg1

GX1, GY1 = bwd(G1)
GX2, GY2 = bwd(G2)

fwd_sum, rev_sum = 0.0, 0.0
for l in range(L):
    lw = layers_w[l]
    # c1: purely linear delta in Xn (no bias)
    fwd_sum += float(np.sum(GY1[l] * attn_affine((G2["c1"][l]-G1["c1"][l])*(X2[l]*lw["g1"]), G1["A"][l], lw, include_bias=False)))
    rev_sum += float(np.sum(GY2[l] * attn_affine((G2["c1"][l]-G1["c1"][l])*(X1[l]*lw["g1"]), G2["A"][l], lw, include_bias=False)))
    # A: V includes bias (though (A2-A1)@1 = 0, keeping +bv is exact even if rows weren't normalized)
    V2 = (G2["c1"][l]*(X2[l]*lw["g1"])) @ lw["Wv"].T + lw["bv"]
    V1 = (G1["c1"][l]*(X1[l]*lw["g1"])) @ lw["Wv"].T + lw["bv"]
    for h in range(H):
        kv = h // REP
        Oh = lw["Wo"][:, h*HD:(h+1)*HD]
        dAh = G2["A"][l][h] - G1["A"][l][h]
        fwd_sum += float(np.sum(GY1[l] * ((dAh @ V2[:, kv*HD:(kv+1)*HD]) @ Oh.T)))
        rev_sum += float(np.sum(GY2[l] * ((dAh @ V1[:, kv*HD:(kv+1)*HD]) @ Oh.T)))
    # c2
    fwd_sum += float(np.sum(GX1[l+1] * mlp_lin((G2["c2"][l]-G1["c2"][l])*(Y2[l]*lw["g2"]), G1["g"][l], lw)))
    rev_sum += float(np.sum(GX2[l+1] * mlp_lin((G2["c2"][l]-G1["c2"][l])*(Y1[l]*lw["g2"]), G2["g"][l], lw)))
    # g
    Yn2 = G2["c2"][l]*(Y2[l]*lw["g2"])
    Yn1 = G1["c2"][l]*(Y1[l]*lw["g2"])
    dg = G2["g"][l] - G1["g"][l]
    fwd_sum += float(np.sum(GX1[l+1] * mlp_lin(Yn2, dg, lw)))
    rev_sum += float(np.sum(GX2[l+1] * mlp_lin(Yn1, dg, lw)))

fwd_sum += float(((G2["cf"][-1, 0]-G1["cf"][-1, 0])*(X2[L][-1]*g_fin)) @ w_m)
rev_sum += float(((G2["cf"][-1, 0]-G1["cf"][-1, 0])*(X1[L][-1]*g_fin)) @ w_m)

print("Affine split residual:", abs(d_tot - (d_val + d_ctl)))
print("Fwd telescope residual:", abs(d_ctl - fwd_sum))
print("Rev telescope residual:", abs(d_ctl - rev_sum))
print("Sym telescope residual:", abs(d_ctl - 0.5*(fwd_sum + rev_sum)))

