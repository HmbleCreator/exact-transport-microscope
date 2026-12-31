import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

rng = np.random.default_rng(0)
BASE = r"C:\Users\amiku\Downloads\NewArch\\"


def layer_blocks(D, L, H):
    # v1 lives in common R^{L*H} target space (zeros on upstream/self columns), as in Paper 2
    blocks = {}
    for l in range(L - 1):
        rows = slice(l * H, (l + 1) * H)
        blocks[l] = D[rows, :]
    return blocks


def v1_alignments(blocks, center=False, shuffle=False):
    vecs = {}
    for l, I in blocks.items():
        M = I.copy()
        if center:
            M = M - M.mean(axis=0, keepdims=True)
        if shuffle:
            # shuffle entries within each column: preserves non-negativity + column marginals
            for j in range(M.shape[1]):
                rng.shuffle(M[:, j])
            if center:
                M = M - M.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        v = Vt[0]
        if v.sum() < 0:
            v = -v
        vecs[l] = v
    layers = sorted(vecs)
    vals = []
    for i, l1 in enumerate(layers):
        for l2 in layers[i + 1:]:
            a, b = vecs[l1], vecs[l2]
            if len(a) != len(b):
                continue
            vals.append(abs(float(a @ b)))
    return vals


def report(name, Dfile, L, H):
    D = np.load(BASE + Dfile)
    blocks = layer_blocks(D, L, H)
    cached = None
    print(f"\n{name}: D{D.shape} layers={sorted(blocks)}")
    for center in (False, True):
        vals = v1_alignments(blocks, center=center)
        shuf_trials = [v1_alignments(blocks, center=center, shuffle=True) for _ in range(20)]
        shuf_mean = np.mean([np.mean(t) for t in shuf_trials])
        shuf_max = np.max([np.max(t) for t in shuf_trials])
        print(f" center={center}: mean|A|={np.mean(vals):.3f} min={np.min(vals):.3f} max={np.max(vals):.3f} "
              f"| column-shuffle null mean|A|={shuf_mean:.3f} max-over-trials={shuf_max:.3f}")
    # analytic uniform[0,1] cosine expectation
    print(" analytic E[cos] for iid Uniform[0,1] vectors = 0.75; |N(0,1)| = 0.637")


report("GPT2-small", "gpt2_dependency_matrix.npy", 12, 12)
report("GPT2-medium", "gpt2_medium_dependency_matrix.npy", 24, 16)
report("Pythia-160M", "eleutherai_pythia_160m_dependency_matrix.npy", 12, 12)
report("OPT-125M", "facebook_opt_125m_dependency_matrix.npy", 12, 12)
