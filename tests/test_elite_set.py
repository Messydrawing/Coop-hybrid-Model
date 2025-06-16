import os
import sys
import random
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

from industrial_ml.model_interface import NSGARecommender, PreferenceManager

if _TORCH_STUB:
    for _m in ("torch", "torch.nn", "torch.optim", "torch.nn.functional"):
        sys.modules.pop(_m, None)


def _dummy_data():
    train = {0: []}
    movies = {i: {} for i in range(5)}
    return train, movies


def test_elite_persistence_and_stability():
    train, movies = _dummy_data()
    pm = PreferenceManager()
    rec = NSGARecommender(train, movies, pref_manager=pm, elite_capacity=3)
    random.seed(0)
    recs1 = rec.recommend(0, top_k=3)
    size1 = len(rec.elite_set)
    random.seed(1)
    recs2 = rec.recommend(0, top_k=3)
    assert len(rec.elite_set) >= size1
    assert len(rec.elite_set) <= rec.elite_capacity
    assert any(m in recs2 for m in recs1)
