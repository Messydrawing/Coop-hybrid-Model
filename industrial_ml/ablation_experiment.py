import argparse
import random
import time
import statistics

from industrial_ml.data_loader import ML1MDataLoader
from industrial_ml.preprocessing import encode_ids, filter_data, split_train_test
from industrial_ml.environment import RecommendationEnvironment
from industrial_ml.preference_manager import PreferenceManager
from industrial_ml.model_interface import (
    CoopHybridRecommender,
    HybridRecommender,
)
from industrial_ml.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate,
    hypervolume,
    diversity,
)
from utils import compute_igd


class NullExperiencePool:
    """Minimal stand-in for :class:`ExperiencePool` that stores nothing."""

    def __init__(self):
        self.archive: list[dict] = []

    def add(self, *_, **__):
        pass

    def add_experience(self, *_, **__):
        pass

    def sample(self, n: int) -> list[dict]:
        return []

    def top_solutions(self, weights, m: int) -> list[dict]:
        return []

    def get_closest_experience(self, *_, **__):
        return None

    def __len__(self) -> int:
        return 0


class NoPAPCoopHybrid(CoopHybridRecommender):
    """CoopHybrid without the Pareto archive pool."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # replace shared pool with inert implementation
        self.pool = NullExperiencePool()
        self.nsga.pool = self.pool
        self.rl.pool = self.pool


class NoAPSCoopHybrid(CoopHybridRecommender):
    """CoopHybrid without adaptive preference shift."""

    def adaptive_preference_shift(self, new_pref_vector):
        # simply update preference without any transfer logic
        self.update_user_preference(new_pref_vector)


class OneWayHybridRecommender(HybridRecommender):
    """Hybrid recommender using RL to seed GA only."""

    def recommend(self, user_id: int, top_k: int = 10):
        # GA uses RL seeds but final ranking purely by GA order
        candidates = self.nsga.recommend(user_id, top_k * 5, rl=self.rl)
        return candidates[:top_k]


def evaluate(env, model, user_ids, topk):
    start = time.time()
    precisions, recalls, ndcgs, hits = [], [], [], []
    for uid in user_ids:
        _, recs, truth = env.run_experiment(uid, model)
        precisions.append(precision_at_k(recs, truth, topk))
        recalls.append(recall_at_k(recs, truth, topk))
        ndcgs.append(ndcg_at_k(recs, truth, topk))
        hits.append(hit_rate(recs, truth, topk))
    front = [[p, r, n, h] for p, r, n, h in zip(precisions, recalls, ndcgs, hits)]
    hv = hypervolume(front)
    div = diversity(front)

    class _IdOpt:
        def evaluate_objectives(self, obj):
            return obj

    ref = [[1.0, 1.0, 1.0, 1.0] for _ in front]
    igd = compute_igd(ref, front, _IdOpt())
    elapsed = time.time() - start
    return {
        "precision": statistics.mean(precisions) if precisions else 0.0,
        "recall": statistics.mean(recalls) if recalls else 0.0,
        "ndcg": statistics.mean(ndcgs) if ndcgs else 0.0,
        "hit_rate": statistics.mean(hits) if hits else 0.0,
        "hypervolume": hv,
        "diversity": div,
        "igd": igd,
        "time": elapsed,
    }


def run_ablation(train, test, movies, user_ids, topk, times):
    pref_manager = PreferenceManager()
    variants = {
        "coop_hybrid": CoopHybridRecommender,
        "no_pap": NoPAPCoopHybrid,
        "no_aps": NoAPSCoopHybrid,
        "one_way": OneWayHybridRecommender,
    }
    results = {}
    for name, cls in variants.items():
        metrics_runs = []
        for _ in range(times):
            env = RecommendationEnvironment(
                train=train, test=test, movies=movies, pref_manager=pref_manager
            )
            model = cls(train, movies, pref_manager=pref_manager)
            metrics = evaluate(env, model, user_ids, topk)
            metrics_runs.append(metrics)
        agg = {}
        for key in metrics_runs[0].keys():
            vals = [m[key] for m in metrics_runs]
            spread = (max(vals) - min(vals)) / 2 if len(vals) > 1 else 0.0
            agg[key] = (
                statistics.mean(vals),
                spread,
            )
        results[name] = agg
    return results


def print_table(results):
    headers = [
        "Model",
        "HV",
        "NDCG",
        "Precision",
        "Recall",
        "HitRate",
        "Div",
        "IGD",
        "Time",
    ]
    row_fmt = "{:<12}" + " {:>11}" * (len(headers) - 1)
    print(row_fmt.format(*headers))
    for name, metrics in results.items():
        hv = f"{metrics['hypervolume'][0]:.4f}±{metrics['hypervolume'][1]:.4f}"
        ndcg = f"{metrics['ndcg'][0]:.4f}±{metrics['ndcg'][1]:.4f}"
        prec = f"{metrics['precision'][0]:.4f}±{metrics['precision'][1]:.4f}"
        rec = f"{metrics['recall'][0]:.4f}±{metrics['recall'][1]:.4f}"
        hit = f"{metrics['hit_rate'][0]:.4f}±{metrics['hit_rate'][1]:.4f}"
        div = f"{metrics['diversity'][0]:.4f}±{metrics['diversity'][1]:.4f}"
        igd = f"{metrics['igd'][0]:.4f}±{metrics['igd'][1]:.4f}"
        t = f"{metrics['time'][0]:.2f}s±{metrics['time'][1]:.2f}s"
        print(
            row_fmt.format(
                name,
                hv,
                ndcg,
                prec,
                rec,
                hit,
                div,
                igd,
                t,
            )
        )


def main():
    parser = argparse.ArgumentParser(description="Run Coop-Hybrid ablation study")
    parser.add_argument("--data", default="../ml-1m/ml-1m", help="Path to dataset")
    parser.add_argument("--n_users", type=int, default=20, help="Number of users")
    parser.add_argument("--topk", type=int, default=10, help="Recommendation list size")
    parser.add_argument("--times", type=int, default=1, help="Repeat count")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    loader = ML1MDataLoader(args.data)
    ratings, users, movies = loader.load()
    ratings, users, movies, _, _ = encode_ids(ratings, users, movies)
    ratings = filter_data(ratings)
    train, test = split_train_test(ratings)

    user_ids = list(test.keys())
    if args.n_users:
        user_ids = random.sample(user_ids, min(len(user_ids), args.n_users))

    results = run_ablation(train, test, movies, user_ids, args.topk, args.times)
    print_table(results)


if __name__ == "__main__":
    main()