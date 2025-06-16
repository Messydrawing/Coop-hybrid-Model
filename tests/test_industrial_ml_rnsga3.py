import os
import sys
import subprocess

import pytest

pytest.importorskip("torch", reason="torch required for RNSGAIII evaluation")


def test_rnsga3_evaluation_runs():
    cmd = [
        sys.executable,
        "-m",
        "industrial_ml.main",
        "--mode",
        "rnsga3",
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
    assert "IGD:" in result.stdout
    assert "±" in result.stdout


def test_rnsga3_reference_points():
    from industrial_ml.model_interface import RNSGAIIIRecommender, PreferenceManager
    import random

    train = {0: []}
    movies = {i: {"genres": []} for i in range(5)}
    pm = PreferenceManager()
    rec = RNSGAIIIRecommender(train, movies, pref_manager=pm)
    random.seed(0)
    recs = rec.recommend(0, top_k=3)
    assert len(rec.reference_points) > 0
    assert len(recs) == 3
    for r in recs:
        assert r in movies
