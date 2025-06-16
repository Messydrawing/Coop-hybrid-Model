import os
import sys
import math

sys.path.append(os.path.abspath('.'))
from industrial_flexible.metrics import hypervolume


def test_hypervolume_simple_pareto():
    pts = [[1, 2], [2, 1]]
    hv = hypervolume(pts)
    # reference point is (2.2, 2.2)
    assert math.isclose(hv, 0.44, rel_tol=1e-6)


def test_hypervolume_single_point():
    pts = [[1, 1]]
    hv = hypervolume(pts)
    assert math.isclose(hv, 0.01, rel_tol=1e-6)
