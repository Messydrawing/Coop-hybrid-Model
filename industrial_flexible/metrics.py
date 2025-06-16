from __future__ import annotations
from typing import List
import math


def hypervolume(points: List[List[float]]) -> float:
    """Compute dominated hypervolume for **minimization** objectives.

    Points are expected to already represent objectives to minimize. The
    reference point for each dimension is chosen as ``1.1 * max(points[i][j])``.
    The implementation provides an efficient two dimensional routine and falls
    back to a recursive variant for higher dimensions.
    """

    if not points:
        return 0.0

    dim = len(points[0])

    ref = [max(p[i] for p in points) * 1.1 for i in range(dim)]

    def remove_dominated(ps: List[List[float]]) -> List[List[float]]:
        nd = []
        for p in ps:
            dominated = False
            for q in ps:
                if all(q[i] <= p[i] for i in range(dim)) and any(q[i] < p[i] for i in range(dim)):
                    dominated = True
                    break
            if not dominated:
                nd.append(p)
        return nd

    def hv_2d(ps: List[List[float]]) -> float:
        ps = sorted(ps, key=lambda x: x[0])
        area = 0.0
        prev_y = ref[1]
        for x, y in ps:
            width = ref[0] - x
            height = prev_y - y
            if width > 0 and height > 0:
                area += width * height
            prev_y = y
        return area

    def hv_recursive(ps: List[List[float]], ref_vec: List[float], d: int) -> float:
        if not ps:
            return 0.0
        if d == 1:
            return max(0.0, ref_vec[0] - min(p[0] for p in ps))
        ps.sort(key=lambda x: x[d - 1])
        h = 0.0
        while ps:
            bound = ps[-1][d - 1]
            h += hv_recursive([p[: d - 1] for p in ps], ref_vec[:-1], d - 1) * max(0.0, ref_vec[d - 1] - bound)
            ref_vec = ref_vec[:-1] + [bound]
            while ps and ps[-1][d - 1] == bound:
                ps.pop()
        return h

    nd_points = remove_dominated(points)

    if dim == 2:
        return hv_2d(nd_points)
    else:
        return hv_recursive(nd_points, ref, dim)


def diversity(points: List[List[float]]) -> float:
    """Compute Deb's spread metric for a Pareto front."""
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
