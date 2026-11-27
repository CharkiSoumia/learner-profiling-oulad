"""Metrics and statistical machinery: alert-budget metrics, calibration, decision curves,
student-level cluster bootstrap (paired), effect sizes and multiple-comparison correction."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def topk_mask(score, frac):
    n = len(score); k = max(1, int(round(frac * n)))
    idx = np.argpartition(-score, k - 1)[:k]
    m = np.zeros(n, bool); m[idx] = True
    return m


def precision_at(y, s, frac=0.2):
    return float(y[topk_mask(s, frac)].mean())


def recall_at(y, s, frac=0.2):
    return float(y[topk_mask(s, frac)].sum() / max(y.sum(), 1))


def ece(y, p, bins=10):
    q = np.clip((p * bins).astype(int), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = q == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def net_benefit(y, p, thr):
    n = len(y); out = []
    for t in thr:
        a = p >= t
        tp = (a & (y == 1)).sum(); fp = (a & (y == 0)).sum()
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def safe_auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def safe_ap(y, s):
    return average_precision_score(y, s) if y.sum() > 0 else np.nan


METRICS = {
    "auc": safe_auc,
    "ap": safe_ap,
    "p@10": lambda y, s: precision_at(y, s, 0.10),
    "p@20": lambda y, s: precision_at(y, s, 0.20),
    "r@20": lambda y, s: recall_at(y, s, 0.20),
    "r@30": lambda y, s: recall_at(y, s, 0.30),
    "p@40": lambda y, s: precision_at(y, s, 0.40),
    "r@40": lambda y, s: recall_at(y, s, 0.40),
}


def cluster_indices(groups, rng):
    """One student-level bootstrap resample -> row indices (students drawn with replacement)."""
    u, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv); starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pick = rng.integers(0, len(u), len(u))
    lens = counts[pick]
    tot = lens.sum()
    offs = np.repeat(starts[pick] - (np.cumsum(lens) - lens), lens) + np.arange(tot)
    return order[offs]


def paired_bootstrap(y, scores, groups, metrics=("auc", "ap", "p@20", "r@20", "p@40", "r@40"), B=300, seed=0):
    """scores: dict name -> array. Returns point estimates and bootstrap draws, resampling STUDENTS (paired)."""
    rng = np.random.default_rng(seed)
    point = {(n, m): METRICS[m](y, s) for n, s in scores.items() for m in metrics}
    draws = {k: [] for k in point}
    for _ in range(B):
        ix = cluster_indices(groups, rng)
        yb = y[ix]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        for n, s in scores.items():
            sb = s[ix]
            for m in metrics:
                draws[(n, m)].append(METRICS[m](yb, sb))
    return point, {k: np.array(v) for k, v in draws.items()}


def ci(draws, a=0.05):
    return float(np.nanpercentile(draws, 100 * a / 2)), float(np.nanpercentile(draws, 100 * (1 - a / 2)))


def diff_ci(d1, d2, a=0.05):
    n = min(len(d1), len(d2)); d = d1[:n] - d2[:n]
    sd = np.nanstd(d)
    # two-sided p from the bootstrap standard error (continuous, not capped at 1/(B+1)), conservative floor 1e-12
    p = 2 * stats.norm.sf(abs(np.nanmean(d)) / sd) if sd > 0 else 1.0
    return float(np.nanmean(d)), *ci(d, a), float(max(p, 1e-12))


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cramers_v(a, b):
    ct = pd.crosstab(a, b).to_numpy()
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan, np.nan
    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    n = ct.sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))), float(p)


def epsilon_sq(groups, values):
    """Kruskal-Wallis epsilon^2 effect size."""
    gs = [values[groups == g] for g in np.unique(groups) if (groups == g).sum() > 1]
    if len(gs) < 2:
        return np.nan, np.nan
    H, p = stats.kruskal(*gs)
    n = sum(len(g) for g in gs)
    return float(H / ((n ** 2 - 1) / (n + 1))), float(p)
