import os
import sys
import math

sys.path.append(os.path.abspath('.'))
from industrial_flexible.metrics import diversity as flex_diversity
from industrial_ml.metrics import diversity as ml_diversity


def test_diversity_uniform_front():
    pts = [[0, 0], [1, 0], [2, 0]]
    expected = 0.5
    for func in (flex_diversity, ml_diversity):
        val = func(pts)
        assert math.isclose(val, expected, rel_tol=1e-6)


def test_diversity_two_points():
    pts = [[0, 0], [1, 0]]
    expected = 2 / 3
    for func in (flex_diversity, ml_diversity):
        val = func(pts)
        assert math.isclose(val, expected, rel_tol=1e-6)


def test_diversity_single_point():
    pts = [[0, 0]]
    for func in (flex_diversity, ml_diversity):
        assert func(pts) == 0.0


def test_diversity_non_uniform_front():
    pts = [[0, 0], [2, 0], [3, 0]]
    expected = 4 / 6
    for func in (flex_diversity, ml_diversity):
        val = func(pts)
        assert math.isclose(val, expected, rel_tol=1e-6)

