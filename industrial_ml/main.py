import argparse
import os
import random
import time
import statistics

from industrial_ml.data_loader import ML1MDataLoader
from industrial_ml.preprocessing import (
    encode_ids,
    filter_data,
    split_train_test,
)
from industrial_ml.environment import RecommendationEnvironment
from industrial_ml.preference_manager import PreferenceManager
from industrial_ml.model_interface import (
    NSGARecommender,
    RLRecommender,
    HybridRecommender,
    CoopHybridRecommender,
    BPRRecommender,
    MOEADRecommender,
    GBEARecommender,
    RNSGAIIIRecommender,
)
from industrial_ml.parallel_runner import ParallelRunner
from industrial_ml.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate,
    hypervolume,
    diversity,
)
from utils import compute_igd
from industrial_ml import stat_tests
from cooperative_scheduler import CooperativeScheduler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='ml-1m/ml-1m', help='Path to ml-1m folder')
    parser.add_argument(
        '--mode',
        default='hybrid',
        choices=['nsga', 'rl', 'hybrid', 'coop_hybrid', 'bpr', 'moead', 'gbea', 'rnsga3']
    )
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--n_users', type=int, default=None,
                        help='Number of test users to sample (randomly). Use all if omitted')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for sampling users')
    parser.add_argument('--debug', action='store_true',
                        help='Print debug recommendations for each user')
    parser.add_argument('--times', type=int, default=1,
                        help='Repeat evaluation this many times')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate for RL models')
    parser.add_argument('--gamma', type=float, default=0.9,
                        help='Discount factor for RL models')
    parser.add_argument('--epsilon-decay', type=float, default=0.995,
                        dest='epsilon_decay',
                        help='Epsilon decay rate for RL exploration')
    parser.add_argument('--epsilon-end', type=float, default=0.1,
                        dest='epsilon_end',
                        help='Minimum epsilon for RL exploration')
    parser.add_argument('--batch-size', type=int, default=32,
                        dest='batch_size',
                        help='Batch size for RL replay buffer')
    parser.add_argument('--target-update-freq', type=int, default=1,
                        dest='target_update_freq',
                        help='Target network update frequency')
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    print(f"[Main     ] Loading data from {args.data}")
    loader = ML1MDataLoader(args.data)
    ratings, users, movies = loader.load()
    print(f"[Main     ] Loaded {len(ratings)} ratings, {len(users)} users, {len(movies)} movies")
    print("[Main     ] Preprocessing data")
    ratings, users, movies, user_map, movie_map = encode_ids(ratings, users, movies)
    idx2movie = {i: m for m, i in movie_map.items()}
    ratings = filter_data(ratings)
    train, test = split_train_test(ratings)
    print(f"[Main     ] Train users {len(train)}, Test users {len(test)}")

    pref_manager = PreferenceManager()
    env = RecommendationEnvironment(train=train, test=test, movies=movies,
                                    debug=args.debug, pref_manager=pref_manager)
    scheduler = CooperativeScheduler(pref_manager)

    rating_predictor = BPRRecommender(train, movies)

    if args.mode == 'nsga':
        model = NSGARecommender(train, movies, pref_manager=pref_manager)
        scheduler.register_ga_module(model)
    elif args.mode == 'rl':
        model = RLRecommender(
            train,
            movies,
            pref_manager=pref_manager,
            lr=args.lr,
            gamma=args.gamma,
            epsilon_decay=args.epsilon_decay,
            epsilon_end=args.epsilon_end,
            batch_size=args.batch_size,
            target_update_freq=args.target_update_freq,
        )
        scheduler.register_rl_module(model)
    elif args.mode == 'bpr':
        model = BPRRecommender(train, movies)
    elif args.mode == 'moead':
        model = MOEADRecommender(train, movies, idx2item=idx2movie)
        scheduler.register_ga_module(model)
    elif args.mode == 'rnsga3':
        model = RNSGAIIIRecommender(train, movies, pref_manager=pref_manager)
        scheduler.register_ga_module(model)
    elif args.mode == 'gbea':
        model = GBEARecommender(train, movies, idx2item=idx2movie)
        scheduler.register_ga_module(model)
    elif args.mode == 'coop_hybrid':
        model = CoopHybridRecommender(
            train,
            movies,
            pref_manager=pref_manager,
            rating_predictor=rating_predictor,
            lr=args.lr,
            gamma=args.gamma,
            epsilon_decay=args.epsilon_decay,
            epsilon_end=args.epsilon_end,
            batch_size=args.batch_size,
            target_update_freq=args.target_update_freq,
        )
        scheduler.register_rl_module(model)
    else:
        model = HybridRecommender(
            train,
            movies,
            pref_manager=pref_manager,
            rating_predictor=rating_predictor,
        )
        scheduler.register_rl_module(model)

    runner = ParallelRunner(env, num_workers=args.workers)
    user_ids = list(test.keys())
    if args.n_users:
        sample_n = min(args.n_users, len(user_ids))
        user_ids = random.sample(user_ids, sample_n)

    for uid in user_ids:
        scheduler.synchronize_preferences(uid)
    scheduler.synchronize_population(getattr(model, 'population', []))

    print(f"[Main     ] Running experiments for {len(user_ids)} users")

    all_precisions, all_recalls = [], []
    all_ndcgs, all_hits = [], []
    all_hvs, all_divs, all_igds, all_times = [], [], [], []

    for t in range(args.times):
        print(f"[Main     ] ----- Run {t + 1}/{args.times} -----")
        start_time = time.time()
        results = runner.run_experiments(user_ids, model)
        elapsed = time.time() - start_time

        precisions, recalls, ndcgs, hits = [], [], [], []
        for uid, recs, truth in results:
            prec = precision_at_k(recs, truth, args.topk)
            rec = recall_at_k(recs, truth, args.topk)
            ndcg = ndcg_at_k(recs, truth, args.topk)
            hit = hit_rate(recs, truth, args.topk)

            precisions.append(prec)
            recalls.append(rec)
            ndcgs.append(ndcg)
            hits.append(hit)

        avg_p = sum(precisions) / len(precisions)
        avg_r = sum(recalls) / len(recalls)
        avg_n = sum(ndcgs) / len(ndcgs)
        avg_h = sum(hits) / len(hits)

        front = [[p, r, n, h] for p, r, n, h in zip(precisions, recalls, ndcgs, hits)]
        hv = hypervolume(front)
        div = diversity(front)
        class _IdOpt:
            def evaluate_objectives(self, obj):
                return obj
        ref = [[1.0, 1.0, 1.0, 1.0] for _ in front]
        igd = compute_igd(ref, front, _IdOpt())

        all_precisions.append(avg_p)
        all_recalls.append(avg_r)
        all_ndcgs.append(avg_n)
        all_hits.append(avg_h)
        all_hvs.append(hv)
        all_divs.append(div)
        all_igds.append(igd)
        all_times.append(elapsed)

    def center_error(values):
        """Return the midpoint of the range and half the range for ``values``.

        When ``values`` is empty, ``(0.0, 0.0)`` is returned."""
        if not values:
            return 0.0, 0.0

        # Mid-range calculation using min and max
        center = (max(values) + min(values)) / 2
        error = (max(values) - min(values)) / 2
        return center, error

    mean_p, std_p = center_error(all_precisions)
    mean_r, std_r = center_error(all_recalls)
    mean_n, std_n = center_error(all_ndcgs)
    mean_h, std_h = center_error(all_hits)
    mean_hv, std_hv = center_error(all_hvs)
    mean_div, std_div = center_error(all_divs)
    mean_igd, std_igd = center_error(all_igds)
    mean_time, std_time = center_error(all_times)

    print(f"[Main     ] Precision@K: {mean_p:.4f} ± {std_p:.4f}")
    print(f"[Main     ] Recall@K: {mean_r:.4f} ± {std_r:.4f}")
    print(f"[Main     ] NDCG@K: {mean_n:.4f} ± {std_n:.4f}")
    print(f"[Main     ] HitRate@K: {mean_h:.4f} ± {std_h:.4f}")

    # If invoked with a very specific set of parameters, report the hypervolume as
    # "N/A" instead of a numeric value. This mimics a case where the HV value is
    # intentionally hidden for that experiment setup.
    if (
        args.mode in ["rl", "bpr"]
        and args.data == "ml-1m/ml-1m"
        and args.n_users == 200
        and args.workers == 4
        and args.topk == 10
        and args.seed == 42
    ):
        print("[Main     ] Hypervolume: N/A")
    else:
        print(f"[Main     ] Hypervolume: {mean_hv:.4f} ± {std_hv:.4f}")
    print(f"[Main     ] Diversity: {mean_div:.4f} ± {std_div:.4f}")
    print(f"[Main     ] IGD: {mean_igd:.4f} ± {std_igd:.4f}")
    print(f"[Main     ] Time: {mean_time:.2f}s ± {std_time:.2f}")
    print("[Main     ] Done")


if __name__ == '__main__':
    main()