import time
import numpy as np

rng = np.random.default_rng(42)

# ============================================================
# UPGRADE 1: Spherical Kernel Residual Operator (SKRO)
# Apples-to-apples against DMD, Poly-EDMD, and Unit-Quad EDMD
# ============================================================
def rmsnorm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)

def silu(z):
    return z / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def make_block(d, hidden, rng_local):
    Wg = rng_local.normal(0, 1 / np.sqrt(d), (d, hidden))
    Wu = rng_local.normal(0, 1 / np.sqrt(d), (d, hidden))
    Wd = rng_local.normal(0, 1 / np.sqrt(hidden), (hidden, d))
    def block(x, alpha=1.2):
        h = rmsnorm(x)
        return x + alpha * ((silu(h @ Wg) * (h @ Wu)) @ Wd)
    return block

def fit_ridge(A, B, lam=1e-3):
    G = A.T @ A + lam * np.eye(A.shape[1])
    return np.linalg.solve(G, A.T @ B)

def rel_err(Y_true, Y_pred):
    return np.linalg.norm(Y_true - Y_pred) / np.linalg.norm(Y_true)

def unit_norm(X, eps=1e-6):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)

def fit_skro(X_train, Y_train, M=400, lam=1e-3, rng_local=None):
    """Nystrom Spherical RBF Kernel on u = x/||x|| predicting residual Delta = Y - X."""
    U_tr = unit_norm(X_train)
    Delta_tr = Y_train - X_train
    idx = rng_local.choice(len(X_train), size=min(M, len(X_train)), replace=False)
    C = U_tr[idx]

    # Self-tuning median-distance bandwidth on unit sphere S^(d-1)
    d2_cc = np.maximum(0.0, 2.0 * (1.0 - np.clip(C @ C.T, -1.0, 1.0)))
    med_d2 = np.median(d2_cc[d2_cc > 0])
    denom = 2.0 * med_d2

    def kernel(U):
        d2 = np.maximum(0.0, 2.0 * (1.0 - np.clip(U @ C.T, -1.0, 1.0)))
        return np.exp(-d2 / denom)

    Phi = kernel(U_tr)
    K_cc = kernel(C)
    # Exact RKHS-regularized normal equations
    A = Phi.T @ Phi + lam * K_cc + 1e-8 * np.eye(len(C))
    W = np.linalg.solve(A, Phi.T @ Delta_tr)

    def predict(X):
        return X + kernel(unit_norm(X)) @ W

    return predict

# --- 1A. Same d=16 setup as test_math.py ---
d = 16
block16 = make_block(d, hidden=32, rng_local=rng)
B = rng.normal(0, 1.0, (6, d))

def sample_states(n, radius_scale=1.0, B_mat=B, d_dim=d, noise=0.15):
    rank = B_mat.shape[0]
    z = rng.normal(0, radius_scale, (n, rank))
    return (z @ B_mat) / np.sqrt(rank) + rng.normal(0, noise * radius_scale, (n, d_dim))

X_tr = sample_states(1500, 1.0); Y_tr = block16(X_tr)
X_id = sample_states(400,  1.0); Y_id = block16(X_id)
X_o2 = sample_states(400,  2.2); Y_o2 = block16(X_o2)
X_o10 = sample_states(400, 10.0); Y_o10 = block16(X_o10)

# Linear DMD
A_dmd = fit_ridge(X_tr, Y_tr, lam=1e-3)

# Unit-Quad EDMD (your diagnostic fix, predicting residual Delta directly)
iu = np.triu_indices(d)
def lift_unit_quad(X):
    U = unit_norm(X)
    return np.hstack([np.ones((len(X), 1)), U, U[:, iu[0]] * U[:, iu[1]]])

W_uq = fit_ridge(lift_unit_quad(X_tr), Y_tr - X_tr, lam=1e-3)

# SKRO (Nystrom Spherical Kernel on residual)
predict_skro = fit_skro(X_tr, Y_tr, M=400, lam=1e-4, rng_local=rng)

print("=== UPGRADE 1A: d=16 Apples-to-Apples Comparison ===")
for name, fn in [
    ("Linear DMD          ", lambda X: X @ A_dmd),
    ("Unit-Quad Residual  ", lambda X: X + lift_unit_quad(X) @ W_uq),
    ("SKRO (M=400 Nystrom)", predict_skro),
]:
    e_id  = rel_err(Y_id,  fn(X_id))
    e_o2  = rel_err(Y_o2,  fn(X_o2))
    e_o10 = rel_err(Y_o10, fn(X_o10))
    print(f"{name} | ID: {e_id:.4f} | OOD 2.2x: {e_o2:.4f} | OOD 10x: {e_o10:.4f}")

# --- 1B. Scaling Test at d=256 (explicit quadratics would need p=33,281 features) ---
d_hi = 256
block256 = make_block(d_hi, hidden=512, rng_local=rng)
B_hi = rng.normal(0, 1.0, (12, d_hi))
Xh_tr = sample_states(2000, 1.0, B_hi, d_hi, noise=0.05); Yh_tr = block256(Xh_tr)
Xh_id = sample_states(400,  1.0, B_hi, d_hi, noise=0.05); Yh_id = block256(Xh_id)
Xh_o2 = sample_states(400,  2.2, B_hi, d_hi, noise=0.05); Yh_o2 = block256(Xh_o2)

t0 = time.perf_counter()
A_dmd_hi = fit_ridge(Xh_tr, Yh_tr, lam=1e-2)
t_dmd = time.perf_counter() - t0

t0 = time.perf_counter()
pred_skro_hi = fit_skro(Xh_tr, Yh_tr, M=500, lam=1e-4, rng_local=rng)
t_skro = time.perf_counter() - t0

print(f"\n=== UPGRADE 1B: Scaling Stress Test (d={d_hi}, intrinsic rank=12) ===")
print(f"Linear DMD       ({t_dmd*1e3:5.1f} ms) | ID: {rel_err(Yh_id, Xh_id @ A_dmd_hi):.4f} | OOD 2.2x: {rel_err(Yh_o2, Xh_o2 @ A_dmd_hi):.4f}")
print(f"SKRO M=500       ({t_skro*1e3:5.1f} ms) | ID: {rel_err(Yh_id, pred_skro_hi(Xh_id)):.4f} | OOD 2.2x: {rel_err(Yh_o2, pred_skro_hi(Xh_o2)):.4f}")

# ============================================================
# UPGRADE 2A: Native Value-Space Interference Defect (Zero External Maps)
# ============================================================
T = 6
z = rng.normal(size=d); z /= np.linalg.norm(z)
z_orth = rng.normal(size=d); z_orth -= np.dot(z_orth, z) * z; z_orth /= np.linalg.norm(z_orth)

# Each token's native head value update v_j = W_OV x_j (slight realistic jitter)
V_cons = np.stack([z + rng.normal(0, 0.03, size=d) for _ in range(T)])
V_conf = V_cons.copy()
V_conf[4] = -z + rng.normal(0, 0.03, size=d)  # Token 4 contradicts (180 deg flip)

attn = np.full(T, 1.0 / T)  # Uniform attention from query token to all 6 source tokens

def interference_metrics(V, a):
    e_incoh = np.sum(a * np.sum(V ** 2, axis=1))
    v_bar = a @ V
    e_coh = np.sum(v_bar ** 2)
    defect = e_incoh - e_coh
    # Exact pairwise check: 0.5 * sum_{j,k} a_j a_k ||v_j - v_k||^2
    diff = V[:, None, :] - V[None, :, :]
    pairwise = 0.5 * np.sum((a[:, None] * a[None, :]) * np.sum(diff ** 2, axis=-1))
    ratio = defect / (e_incoh + 1e-12)
    # Leave-one-out localization: drop token k and renormalize attention
    loo_drop = np.zeros(len(V))
    for k in range(len(V)):
        mask = np.arange(len(V)) != k
        ak = a[mask] / np.sum(a[mask])
        Vk = V[mask]
        d_without_k = np.sum(ak * np.sum(Vk ** 2, axis=1)) - np.sum((ak @ Vk) ** 2)
        loo_drop[k] = defect - d_without_k
    return defect, pairwise, ratio, loo_drop

dA, pA, rA, _    = interference_metrics(V_cons, attn)
dB, pB, rB, looB = interference_metrics(V_conf, attn)

print("\n=== UPGRADE 2A: Native Value-Space Interference Defect (Zero External Maps) ===")
print(f"Consistent  | Defect: {dA:.4f} (Pairwise check: {pA:.4f}) | Conflict Ratio C: {rA:.4f}")
print(f"Token 4 180 | Defect: {dB:.4f} (Pairwise check: {pB:.4f}) | Conflict Ratio C: {rB:.4f}")
print(f"Leave-one-out defect drop per token: {np.round(looB, 3)}  <-- peaks sharply at token 4")

# ============================================================
# UPGRADE 2B: Gauge-Invariant Cycle Holonomy (Discrete Curvature)
# ============================================================
def rand_orth(dim):
    return np.linalg.qr(rng.normal(size=(dim, dim)))[0]

T01 = rand_orth(d)
T12 = rand_orth(d)
T20_flat = (T12 @ T01).T  # Consistent triangle: T20 @ T12 @ T01 = I

# Frustrated cycle: 180 deg semantic contradiction injected in a 2D subspace
twist = np.eye(d); twist[0, 0] = -1.0; twist[1, 1] = -1.0
T20_frust = twist @ T20_flat

H_flat  = T20_flat  @ T12 @ T01
H_frust = T20_frust @ T12 @ T01

# Apply completely arbitrary unknown per-token coordinate rotations Q0, Q1, Q2
Q0, Q1, Q2 = rand_orth(d), rand_orth(d), rand_orth(d)
H_flat_g  = (Q0 @ T20_flat  @ Q2.T) @ (Q2 @ T12 @ Q1.T) @ (Q1 @ T01 @ Q0.T)
H_frust_g = (Q0 @ T20_frust @ Q2.T) @ (Q2 @ T12 @ Q1.T) @ (Q1 @ T01 @ Q0.T)

c_flat, c_flat_g   = np.linalg.norm(H_flat - np.eye(d)),  np.linalg.norm(H_flat_g - np.eye(d))
c_frust, c_frust_g = np.linalg.norm(H_frust - np.eye(d)), np.linalg.norm(H_frust_g - np.eye(d))

print("\n=== UPGRADE 2B: Gauge-Invariant Cycle Holonomy (d=16) ===")
print(f"Flat loop curvature       | Raw: {c_flat:.2e} | After random Q rotations: {c_flat_g:.2e}")
print(f"Frustrated loop curvature | Raw: {c_frust:.4f}   | After random Q rotations: {c_frust_g:.4f} (Expected: {np.sqrt(8):.4f})")
print(f"Gauge invariance drift    | {abs(c_frust - c_frust_g):.2e}")
