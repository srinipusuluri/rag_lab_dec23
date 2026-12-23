import numpy as np
from math import comb
def bootstrap_ci(x, n=5000, seed=1234, alpha=0.05):
    x = np.asarray(x, float)
    if len(x) == 0: return (float("nan"),) * 3
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(x), (n, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))
def paired_permutation(a, b, n=5000, seed=1234):
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) == 0 or not d.any(): return 1.0
    rng = np.random.default_rng(seed); signs = rng.choice([-1, 1], (n, len(d)))
    obs = abs(d.mean()); return float((((np.abs((signs * d).mean(1)) >= obs - 1e-12).sum()) + 1) / (n + 1))
def mcnemar(a, b):
    a, b = np.asarray(a) > 0.5, np.asarray(b) > 0.5
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum()); n = n10 + n01
    if n == 0: return 1.0
    k = min(n10, n01); p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(p, 1.0))
def paired_test(a, b, binary=False, seed=1234): return mcnemar(a, b) if binary else paired_permutation(a, b, seed=seed)
def holm(ps):
    m = len(ps); order = np.argsort(ps); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(order): run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj
def delta_ci(a, b, n=5000, seed=1234): return bootstrap_ci(np.asarray(a, float) - np.asarray(b, float), n, seed)
