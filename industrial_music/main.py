import argparse
import os
import random
import time

from industrial_music.data_loader import LastFMDataLoader
from industrial_music.preprocessing import (
    encode_ids,
    filter_data,
    split_train_test,
)
from industrial_music.environment import MusicEnvironment
from industrial_ml.preference_manager import PreferenceManager
from industrial_music.model_interface import (
    NSGARecommender,
    RLRecommender,
    HybridRecommender,
    CoopHybridRecommender,
    BPRRecommender,
    MOEADRecommender,
)
from industrial_ml.parallel_runner import ParallelRunner
from industrial_music.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate,
    hypervolume,
    diversity,
)
from cooperative_scheduler import CooperativeScheduler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='industrial-music', help='Path to LastFM folder')
    parser.add_argument(
        '--algo',
        default='coop',
        choices=['coop', 'nsga2', 'rl', 'moead']
    )
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--n_users', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use-gnn', action='store_true',
                        help='Enable GraphRecGNN for feature extraction')
    args = parser.parse_args()

    random.seed(args.seed)
    print(f"[Main     ] Loading data from {args.data}")
    loader = LastFMDataLoader(args.data)
    ratings, users, artists = loader.load()
    ratings, users, artists, user_map, art_map = encode_ids(ratings, users, artists)
    ratings = filter_data(ratings)
    train, test = split_train_test(ratings)
    print(f"[Main     ] Train users {len(train)}, Test users {len(test)}")

    pref_manager = PreferenceManager()
    env = MusicEnvironment(train=train, test=test, artists=artists, pref_manager=pref_manager)

    scheduler = CooperativeScheduler(pref_manager)

    if args.algo == 'nsga2':
        model = NSGARecommender(train, artists, pref_manager=pref_manager)
        scheduler.register_ga_module(model)
    elif args.algo == 'rl':
        model = RLRecommender(
            train,
            artists,
            pref_manager=pref_manager,
            use_gnn=args.use_gnn,
        )
        scheduler.register_rl_module(model)
    elif args.algo == 'moead':
        model = MOEADRecommender(train, artists)
        scheduler.register_ga_module(model)
    else:
        model = CoopHybridRecommender(
            train,
            artists,
            pref_manager=pref_manager,
            use_gnn=args.use_gnn,
        )
        scheduler.register_rl_module(model)

    runner = ParallelRunner(env, num_workers=1)
    user_ids = list(test.keys())
    if args.n_users:
        user_ids = random.sample(user_ids, min(len(user_ids), args.n_users))

    for uid in user_ids:
        scheduler.synchronize_preferences(uid)
    scheduler.synchronize_population(getattr(model, 'population', []))

    start_time = time.time()
    results = runner.run_experiments(user_ids, model)
    elapsed = time.time() - start_time

    precisions, recalls, ndcgs = [], [], []
    for uid, recs, truth in results:
        precisions.append(precision_at_k(recs, truth, args.topk))
        recalls.append(recall_at_k(recs, truth, args.topk))
        ndcgs.append(ndcg_at_k(recs, truth, args.topk))

    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    avg_n = sum(ndcgs) / len(ndcgs)

    hv = hypervolume([[p, r, n] for p, r, n in zip(precisions, recalls, ndcgs)])
    div = diversity([[p, r, n] for p, r, n in zip(precisions, recalls, ndcgs)])

    print(f"Precision@K: {avg_p:.4f}")
    print(f"Recall@K: {avg_r:.4f}")
    print(f"NDCG@K: {avg_n:.4f}")
    print(f"Hypervolume: {hv:.4f}")
    print(f"Diversity: {div:.4f}")
    print(f"Time: {elapsed:.2f}s")


if __name__ == '__main__':
    main()
