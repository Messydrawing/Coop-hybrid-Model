import os
import sys

import pytest

torch = pytest.importorskip("torch", reason="torch required for RLRecommender")

sys.path.append(os.path.abspath('.'))

from industrial_ml.model_interface import RLRecommender
from industrial_music.gnn import GraphRecGNN


def _dummy_data():
    train = {
        0: [(0, 0, 1.0, 0), (0, 1, 1.0, 1)],
        1: [(1, 1, 1.0, 0), (1, 2, 1.0, 1)],
    }
    artists = {
        0: {'genres': ['rock']},
        1: {'genres': ['pop']},
        2: {'genres': ['jazz']},
    }
    return train, artists


def test_gnn_feature_flow():
    train, artists = _dummy_data()
    rec = RLRecommender(train, artists, feature_dim=8, use_gnn=True)
    assert isinstance(rec.gnn_model, GraphRecGNN)
    assert rec.gnn_embeddings.shape == (len(artists), rec.feature_dim)
    idx = rec._movie_id_map[0]
    assert torch.allclose(rec._feature(0), rec.gnn_embeddings[idx])
    assert rec.policy.net[0].in_features == rec.feature_dim


def test_fallback_feature():
    train, artists = _dummy_data()
    rec = RLRecommender(train, artists, feature_dim=8, use_gnn=False)
    feat = rec._feature(0)
    assert feat.size(0) == rec.feature_dim
    assert set(feat.tolist()).issubset({0.0, 1.0})
