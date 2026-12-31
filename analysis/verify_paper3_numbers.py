import numpy as np
from scipy import stats

table4 = [
    ("GPT-2 Small", 144, 0.0589, 0.2422, 0.2419, 5.10e-6),
    ("OPT-125M",    144, 0.0943, 0.6857, 1.8820, 1.20e-12),
    ("Pythia-160M", 144, 0.0748, 0.8336, 4.5600, 2.40e-15),
]
print("=== Table 4 ===")
for name, N, r2_a, r2_b, f2_rep, p_rep in table4:
    df1, df2 = 4, N - 5 - 1
    f2 = (r2_b - r2_a) / (1 - r2_b)
    F = ((r2_b - r2_a) / df1) / ((1 - r2_b) / df2)
    print(f"{name:12s} f2={f2:.4f} (rep {f2_rep}) F={F:.2f} p={stats.f.sf(F, df1, df2):.3e} (rep {p_rep:.2e})")

print("\n=== Sec 5.2 ===")
for name, N, p_prev, r2_a, r2_b, f2_rep, p_rep in [
    ("OPT +Recv", 144, 1, 0.6343, 0.6468, 0.0353, 0.0274),
    ("Pythia +Inj", 144, 2, 0.7957, 0.8020, 0.0315, 0.0377)]:
    df2 = N - (p_prev + 1) - 1
    f2 = (r2_b - r2_a) / (1 - r2_b); F = ((r2_b - r2_a) / 1) / ((1 - r2_b) / df2)
    print(f"{name:12s} f2={f2:.4f} (rep {f2_rep}) F={F:.2f} p={stats.f.sf(F, 1, df2):.4f} (rep {p_rep})")

D = np.array([[0., 1., 1.], [0., 0., 1.], [0., 0., 0.]])
d, N = 0.85, 3
out_deg, in_deg = D.sum(axis=1), D.sum(axis=0)
P_fwd = np.zeros_like(D); P_rev = np.zeros_like(D)
for v in range(N):
    P_fwd[:, v] = D[v, :] / out_deg[v] if out_deg[v] > 0 else 1.0 / N
    P_rev[:, v] = D[:, v] / in_deg[v] if in_deg[v] > 0 else 1.0 / N
r_fwd = np.linalg.solve(np.eye(N) - d * P_fwd, np.full(N, (1 - d) / N))
r_rev = np.linalg.solve(np.eye(N) - d * P_rev, np.full(N, (1 - d) / N))
print("\nPageRank DAG: Eq3-type ->", np.round(r_fwd, 4), "| Eq4-type ->", np.round(r_rev, 4))
print("Ratios: GPT2Med %.2fx OPTsimp %.2fx OPTfull %.2fx Pythia %.2fx latency %.2fx" % (
    1594.18/51.28, 854.15/86.42, 854.15/97.51, 80.60/96.79, 2038.90/51.26))
