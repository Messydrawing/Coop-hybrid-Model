import numpy as np
from scipy import stats
from typing import Dict, List


def wilcoxon_holm(data: Dict[str, List[float]]) -> Dict[str, float]:
    """Pairwise Wilcoxon tests with Holm correction.

    ``data`` maps algorithm names to metric lists of equal length. The first
    key is treated as the baseline.
    """
    algos = list(data.keys())
    if len(algos) < 2:
        return {}
    baseline = algos[0]
    pvals = []
    labels = []
    for algo in algos[1:]:
        stat, p = stats.wilcoxon(data[baseline], data[algo])
        pvals.append(p)
        labels.append(algo)
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = {}
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[idx])
        adjusted[labels[idx]] = adj
    return adjusted


def friedman_nemenyi(data: Dict[str, List[float]]) -> Dict[str, float]:
    """Friedman test followed by simplified Nemenyi pairwise comparison."""
    algos = list(data.keys())
    if len(algos) < 2:
        return {}
    arrays = [data[a] for a in algos]
    stats.friedmanchisquare(*arrays)
    n = len(arrays[0])
    k = len(arrays)
    ranks = np.array([stats.rankdata([-v for v in row]) for row in zip(*arrays)])
    avg_ranks = ranks.mean(axis=0)
    cd = stats.t.ppf(0.95, np.inf) * np.sqrt(k * (k + 1) / (6.0 * n))
    results = {}
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(avg_ranks[i] - avg_ranks[j])
            results[f"{algos[i]} vs {algos[j]}"] = float(diff > cd)
    return results
