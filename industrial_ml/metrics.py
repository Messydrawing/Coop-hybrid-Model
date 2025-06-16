from typing import List, Set, Dict
import math


def precision_at_k(recommended: List[int], truth: Set[int], k: int) -> float:
    hit = sum(1 for item in recommended[:k] if item in truth)
    return hit / k if k else 0.0


def recall_at_k(recommended: List[int], truth: Set[int], k: int) -> float:
    if not truth:
        return 0.0
    hit = sum(1 for item in recommended[:k] if item in truth)
    return hit / len(truth)


def ndcg_at_k(recommended: List[int], truth: Set[int], k: int) -> float:
    dcg = 0.0
    for i, item in enumerate(recommended[:k]):
        if item in truth:
            dcg += 1.0 / math.log2(i + 2)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(truth), k)))
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate(recommended: List[int], truth: Set[int], k: int) -> float:
    return 1.0 if any(item in truth for item in recommended[:k]) else 0.0


def coverage(recommendations_all_users: List[List[int]], item_universe: Set[int]) -> float:
    recommended_items = set(i for rec in recommendations_all_users for i in rec)
    return len(recommended_items) / len(item_universe) if item_universe else 0.0


def novelty(recommended: List[int], popularity: Dict[int, int]) -> float:
    if not recommended:
        return 0.0
    scores = [1.0 / (1 + popularity.get(i, 0)) for i in recommended]
    return sum(scores) / len(scores)


def hypervolume(points: List[List[float]]) -> float:
    """Compute hypervolume given a set of multi-objective points.

    Each point is assumed to represent metrics to **maximize**.
    The calculation internally converts them to a minimization
    problem before applying the dominated hypervolume algorithm
    used by ``EvolutionaryOptimizer``.
    """
    if not points:
        return 0.0

    # Convert to minimization by negating objective values
    pts = [[-float(x) for x in p] for p in points]
    dim = len(pts[0])

    ref = []
    for i in range(dim):
        max_val = max(p[i] for p in pts)
        if max_val < 0:
            ref.append(max_val + abs(max_val) * 0.1)
        else:
            ref.append(max_val * 1.1)

    def remove_dominated(pts: List[List[float]]) -> List[List[float]]:
        non_dominated = []
        for p in pts:
            dominated = False
            for q in pts:
                if all(q[i] <= p[i] for i in range(dim)) and any(
                    q[i] < p[i] for i in range(dim)
                ):
                    dominated = True
                    break
            if not dominated:
                non_dominated.append(p)
        return non_dominated

    def hv_recursive(pts: List[List[float]], ref_vec: List[float], d: int) -> float:
        if not pts:
            return 0.0
        if d == 1:
            return max(0.0, ref_vec[0] - min(p[0] for p in pts))
        pts.sort(key=lambda x: x[d - 1])
        h = 0.0
        while pts:
            bound = pts[-1][d - 1]
            h += hv_recursive([p[: d - 1] for p in pts], ref_vec[:-1], d - 1) * (
                ref_vec[d - 1] - bound
            )
            ref_vec = ref_vec[:-1] + [bound]
            while pts and pts[-1][d - 1] == bound:
                pts.pop()
        return h

    nd_points = remove_dominated(pts)
    return hv_recursive(nd_points, ref, dim)


def diversity(points: List[List[float]]) -> float:
    """Compute Deb's spread metric for a set of points."""
    if len(points) < 2:
        return 0.0

    pts = sorted(points, key=lambda x: x[0])

    def dist(a: List[float], b: List[float]) -> float:
        return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

    df = dist(pts[0], pts[1])
    dl = dist(pts[-1], pts[-2])

    dists = [dist(pts[i], pts[i - 1]) for i in range(1, len(pts))]
    mean = sum(dists) / len(dists)
    if mean == 0:
        return 0.0

    numer = df + dl + sum(abs(d - mean) for d in dists)
    denom = df + dl + (len(pts) - 1) * mean
    return numer / denom if denom != 0 else 0.0
