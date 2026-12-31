import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

rng = np.random.default_rng(0)
BASE = r"C:\Users\amiku\Downloads\NewArch\\"


def align_pair(D, L, H, l1, l2, center=False, shuffle=False):
    # overlapping target space: heads in layers > l2
    c0 = (l2 + 1) * H
    A = D[l1 * H:(l1 + 1) * H, c0:].copy()
    B = D[l2 * H:(l2 + 1) * H, c0:].copy()
    if shuffle:
        for M in (A, B):
            for j in range(M.shape[1]):
                rng.shuffle(M[:, j])
    if center:
        A = A - A.mean(axis=0, keepdims=True)
        B = B - B.mean(axis=0, keepdims=True)
    va = np.linalg.svd(A, full_matrices=False)[2][0]
    vb = np.linalg.svd(B, full_matrices=False)[2][0]
    if va.sum() < 0: va = -va
    if vb.sum() < 0: vb = -vb
    return abs(float(va @ vb))


def report(name, Dfile, L, H, alignfile=None):
    D = np.load(BASE + Dfile)
    pairs = [(a, b) for a in range(L - 1) for b in range(a + 1, L - 1)]
    print(f"\n{name}: D{D.shape}")
    if alignfile:
        C = np.load(BASE + alignfile)
        off = C[np.triu_indices_from(C, k=1)]
        print(f" cached alignment file: mean offdiag {off.mean():.3f} min {off.min():.3f}")
    for center in (False, True):
        vals = np.array([align_pair(D, L, H, a, b, center) for a, b in pairs])
        shuf = np.array([[align_pair(D, L, H, a, b, center, shuffle=True) for a, b in pairs] for _ in range(20)])
        print(f" center={center}: overlap mean|A|={vals.mean():.3f} min={vals.min():.3f} max={vals.max():.3f} "
              f"| col-shuffle null mean={shuf.mean():.3f} (trial-means max {shuf.mean(axis=1).max():.3f})")


report("GPT2-small", "gpt2_dependency_matrix.npy", 12, 12, "gpt2_global_subspace_alignment.npy")
report("GPT2-medium", "gpt2_medium_dependency_matrix.npy", 24, 16, "gpt2_medium_global_subspace_alignment.npy")
report("Pythia-160M", "eleutherai_pythia_160m_dependency_matrix.npy", 12, 12)
report("OPT-125M", "facebook_opt_125m_dependency_matrix.npy", 12, 12)
