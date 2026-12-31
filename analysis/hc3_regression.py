import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import networkx as nx
from scipy import stats

sys.path.insert(0, r"C:\Users\amiku\Downloads\NewArch\src\flood")
from layout import get_model_layout


def standardize(x):
    s = np.std(x)
    return (x - np.mean(x)) / s if s > 1e-8 else x - np.mean(x)


def ols_hc3(y, X):
    """X includes constant. Returns beta, p_ols, p_hc3, ci_hc3, r2, adjr2."""
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    adjr2 = 1 - (1 - r2) * (n - 1) / (n - p)
    dof = n - p
    s2 = ss_res / dof
    cov_ols = s2 * XtX_inv
    se_ols = np.sqrt(np.diag(cov_ols))
    # HC3
    H = X @ XtX_inv @ X.T
    h = np.diag(H)
    u = resid / (1 - h)
    meat = X.T @ (X * (u ** 2)[:, None])
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se_hc3 = np.sqrt(np.diag(cov_hc3))
    tcrit = stats.t.ppf(0.975, dof)
    p_ols = 2 * stats.t.sf(np.abs(beta / se_ols), dof)
    p_hc3 = 2 * stats.t.sf(np.abs(beta / se_hc3), dof)
    ci_hc3 = np.stack([beta - tcrit * se_hc3, beta + tcrit * se_hc3], axis=1)
    return beta, p_ols, p_hc3, ci_hc3, r2, adjr2


def vif(X):
    out = []
    for j in range(X.shape[1]):
        y = X[:, j]
        Xo = np.delete(X, j, axis=1)
        Xo = np.column_stack([np.ones(len(y)), Xo])
        b, *_ = np.linalg.lstsq(Xo, y, rcond=None)
        r2 = 1 - float(((y - Xo @ b) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
        out.append(1.0 / max(1 - r2, 1e-12))
    return out


def features(prefix):
    dmg = np.load(f"{prefix}causal_damage.npy")
    pr_rev = np.load(f"{prefix}pagerank_rev.npy", allow_pickle=True).item()
    pr_fwd = np.load(f"{prefix}pagerank.npy", allow_pickle=True).item()
    inj = np.load(f"{prefix}injector_scores.npy")
    dep = np.load(f"{prefix}dependency_matrix.npy")
    layout = get_model_layout(len(dmg))
    L, H = layout["layers"], layout["heads"]
    labels = [f"L{l:02d}H{h:02d}" for l in range(L) for h in range(H)]
    bcast = np.array([pr_rev[k] for k in labels])
    recv = np.array([pr_fwd[k] for k in labels])
    G = nx.DiGraph()
    ii, jj = np.where(dep > 1e-5)
    for a, b in zip(ii, jj):
        G.add_edge(labels[a], labels[b], weight=float(dep[a, b]))
    betd = nx.betweenness_centrality(G, weight="weight")
    bet = np.array([betd.get(k, 0.0) for k in labels])
    X = np.stack([standardize(bcast), standardize(recv), standardize(inj), standardize(bet)], axis=1)
    return dmg, X, bcast


FEATS = ["bcast", "recv", "inj", "bet"]
for name, prefix in [("GPT-2 Small", "gpt2_"), ("OPT-125M", "facebook_opt_125m_"),
                     ("Pythia-160M", "eleutherai_pythia_160m_"), ("GPT-2 Medium", "gpt2_medium_")]:
    dmg, X, bcast = features(prefix)
    print(f"\n===== {name} N={len(dmg)} dmg min={dmg.min():.3f} max={dmg.max():.2f} neg={(dmg<0).sum()}")
    Xc = np.column_stack([np.ones(len(dmg)), X])
    vifs = vif(X)
    for label, y_raw in [("raw-std", dmg), ("log1p-std", np.log1p(np.clip(dmg, 0, None)))]:
        beta, p_ols, p_hc3, ci, r2, adj = ols_hc3(standardize(y_raw), Xc)
        print(f"[{label}] R2={r2:.4f} adj={adj:.4f}")
        for i, f in enumerate(FEATS):
            print(f"  {f:6s} beta={beta[i+1]:+.4f} p_ols={p_ols[i+1]:.3e} p_HC3={p_hc3[i+1]:.3e} "
                  f"HC3CI=[{ci[i+1][0]:+.3f},{ci[i+1][1]:+.3f}] VIF={vifs[i]:.2f}")
    rho, p_rho = stats.spearmanr(bcast, dmg)
    print(f"  Spearman(bcast, damage) rho={rho:+.4f} p={p_rho:.3e}")
