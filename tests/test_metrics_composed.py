import os
import sys
import math

sys.path.append(os.path.abspath('.'))
from industrial_flexible.metrics import hypervolume as flex_hv, diversity as flex_div
from industrial_ml.metrics import hypervolume as ml_hv, diversity as ml_div


def test_hv_and_diversity_known_points():
    pts = [[1, 2], [2, 1], [1.5, 1.5]]
    assert math.isclose(flex_hv(pts), 0.69, rel_tol=1e-6)
    assert math.isclose(ml_hv(pts), 0.46, rel_tol=1e-6)
    expected_div = 0.5
    assert math.isclose(flex_div(pts), expected_div, rel_tol=1e-6)
    assert math.isclose(ml_div(pts), expected_div, rel_tol=1e-6)
