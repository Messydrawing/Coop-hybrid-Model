import os
import sys
import random
import pytest

torch = pytest.importorskip('torch', reason='torch required for RLRecommender')

sys.path.append(os.path.abspath('.'))

from industrial_ml.model_interface import RLRecommender, PreferenceManager

class DummyEnv:
    def reset(self, user_id):
        self.step_count = 0
        return {"movie_id": 0}
    def step(self, action):
        self.step_count += 1
        done = self.step_count >= 5
        return ({"movie_id": 0} if not done else None, (1.0, 1.0), done, {})

def test_weights_change_over_time():
    random.seed(123)
    torch.manual_seed(123)
    train = {0: [(0, 0, 5.0, 0)]}
    movies = {0: {'genres': []}}
    pm = PreferenceManager()
    pm.set_preferences(0, {'rating_weight': 1.0, 'novelty_weight': 0.5})
    env = DummyEnv()
    rec = RLRecommender(train, movies, weight_perturb_interval=1,
                        perturb_amount=0.05, recovery_rate=0.2)
    rec.train_user(0, env, pm)
    assert pytest.approx(rec.rating_weight, rel=1e-3) != rec.base_rating_weight or \
           pytest.approx(rec.novelty_weight, rel=1e-3) != rec.base_novelty_weight
