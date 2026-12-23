import numpy as np
def rrf(rank_lists, k=60):
    """rank_lists: list of lists of doc idx (best first). Returns dict idx->score."""
    out = {}
    for rl in rank_lists:
        for r, i in enumerate(rl, 1): out[i] = out.get(i, 0) + 1.0 / (k + r)
    return out
def minmax(x):
    x = np.asarray(x, float); lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
def weighted(dense, sparse, alpha):
    return alpha * minmax(dense) + (1 - alpha) * minmax(sparse)
