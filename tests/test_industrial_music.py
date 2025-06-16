import os
import random
import sys

import pytest

torch = pytest.importorskip('torch', reason='torch required for CoopHybrid')

sys.path.append(os.path.abspath('.'))

from industrial_music.data_loader import LastFMDataLoader
from industrial_music.preprocessing import encode_ids, filter_data, split_train_test
from industrial_music.environment import MusicEnvironment
from industrial_music.model_interface import CoopHybridRecommender
from industrial_music.metrics import hypervolume, diversity


def test_music_coop_hybrid_runs():
    random.seed(42)
    torch.manual_seed(42)
    loader = LastFMDataLoader('industrial-music')
    ratings, users, artists = loader.load()
    ratings, users, artists, user_map, art_map = encode_ids(ratings, users, artists)
    ratings = filter_data(ratings, min_ratings=5)
    train, test = split_train_test(ratings, test_ratio=0.2)
    env = MusicEnvironment(train=train, test=test, artists=artists)
    model = CoopHybridRecommender(train, artists)
    user_ids = list(test.keys())[:2]
    for uid in user_ids:
        uid, recs, truth = env.run_experiment(uid, model)
        assert isinstance(recs, list)
    hv = hypervolume([[1, 1], [0.5, 0.5]])
    div = diversity([[1, 1], [0.5, 0.5]])
    assert hv > 0 and div > 0
