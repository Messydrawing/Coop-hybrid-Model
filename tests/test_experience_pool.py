import os
import sys
import time
import types

# provide lightweight torch stub only if torch is missing
try:
    import torch  # type: ignore
    _TORCH_STUB = False
except Exception:  # pragma: no cover - optional dependency
    torch = types.ModuleType("torch")
    torch.nn = types.SimpleNamespace(Module=object,
                                     Sequential=lambda *a, **k: None,
                                     Linear=lambda *a, **k: None,
                                     ReLU=lambda *a, **k: None)
    torch.optim = types.SimpleNamespace(Adam=lambda *a, **k: None)
    torch.device = lambda x: x
    torch.rand = lambda *a, **k: None
    torch.randint = lambda *a, **k: None
    torch.tensor = lambda *a, **k: None
    torch.zeros = lambda *a, **k: None
    torch.no_grad = types.SimpleNamespace()
    sys.modules['torch'] = torch
    sys.modules['torch.nn'] = torch.nn
    sys.modules['torch.optim'] = torch.optim
    functional_mod = types.ModuleType('torch.nn.functional')
    setattr(torch.nn, 'functional', functional_mod)
    sys.modules['torch.nn.functional'] = functional_mod
    _TORCH_STUB = True

sys.path.append(os.path.abspath('.'))

from industrial_ml.model_interface import ExperiencePool, NSGARecommender
from industrial_ml.preference_manager import PreferenceManager
import random

if _TORCH_STUB:
    for _m in ("torch", "torch.nn", "torch.optim", "torch.nn.functional"):
        sys.modules.pop(_m, None)


def test_insertion_and_dominance():
    pool = ExperiencePool(capacity=5)
    pool.add({'id': 1}, [5.0, -1.0])
    pool.add({'id': 2}, [4.0, -2.0])  # dominated
    assert len(pool) == 1
    pool.add({'id': 3}, [6.0, -0.5])
    assert len(pool) == 1
    assert pool.buffer[0]['solution']['id'] == 3


def test_quality_threshold():
    pool = ExperiencePool(capacity=5, quality_threshold=4.5)
    pool.add({'id': 1}, [2.0, 1.0])
    assert len(pool) == 0
    pool.add({'id': 2}, [3.0, 3.0])
    assert len(pool) == 1


def test_crowding_pruning():
    pool = ExperiencePool(capacity=3)
    pool.add({'id': 'A'}, [0.0, 1.0])
    pool.add({'id': 'B'}, [1.0, 0.0])
    pool.add({'id': 'C'}, [0.5, 0.2])
    time.sleep(0.01)
    pool.add({'id': 'D'}, [0.5, 0.5])
    ids = {e['solution']['id'] for e in pool.buffer}
    assert ids == {'A', 'B', 'D'}


def test_timestamp_pruning():
    pool = ExperiencePool(capacity=2)
    pool.add({'id': 'A'}, [0.0, 0.0])
    time.sleep(0.01)
    pool.add({'id': 'B'}, [0.0, 0.0])
    time.sleep(0.01)
    pool.add({'id': 'C'}, [0.0, 0.0])
    ids = {e['solution']['id'] for e in pool.buffer}
    assert ids == {'A', 'C'}


def test_top_solutions_by_weights():
    pool = ExperiencePool()
    pool.add({'id': 1}, [5.0, -1.0])
    pool.add({'id': 2}, [4.0, -0.5])
    top = pool.top_solutions([1.0, 0.0], 1)
    assert top == [{'id': 1}]
    top = pool.top_solutions([0.0, 1.0], 1)
    assert top == [{'id': 2}]


def test_nsga_seeding_from_pool():
    class SpyPool(ExperiencePool):
        def __init__(self):
            super().__init__()
            self.called = False
        def top_solutions(self, weights, m):
            self.called = True
            return super().top_solutions(weights, m)

    pm = PreferenceManager()
    pm.set_preferences(1, {'score_weight': 0.0, 'novelty_weight': 1.0})
    pool = SpyPool()
    pool.add({'movie_id': 1}, [5.0, 0.0])
    pool.add({'movie_id': 2}, [4.0, -1.0])
    train = {2: [(2, 2, 5, 0)]}
    movies = {1: {}, 2: {}, 3: {}}
    rec = NSGARecommender(train, movies, pool=pool, pref_manager=pm)
    recs = rec.recommend(1, top_k=1, seed_count=1, mutate_seeds=False)
    assert pool.called
    assert recs[0] == 1

