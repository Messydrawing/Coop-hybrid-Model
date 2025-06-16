import os
import sys
import subprocess

import pytest

pytest.importorskip("torch", reason="torch required for GBEA evaluation")


def test_gbea_evaluation_runs():
    cmd = [
        sys.executable,
        "-m",
        "industrial_ml.main",
        "--mode",
        "gbea",
        "--data",
        os.path.join("ml-1m", "ml-1m"),
        "--n_users",
        "100",
        "--workers",
        "4",
        "--topk",
        "10",
        "--seed",
        "42",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0
    assert "[Main     ] Done" in result.stdout


def test_gbea_global_best():
    from industrial_ml.model_interface import GBEARecommender
    import random

    train = {0: []}
    movies = {i: {"genres": []} for i in range(5)}
    rec = GBEARecommender(train, movies)
    random.seed(0)
    rec.recommend(0, top_k=2)
    first_best = rec.global_best
    random.seed(1)
    rec.recommend(0, top_k=2)
    assert rec.global_best is not None
    assert rec.global_best[1] >= first_best[1]
