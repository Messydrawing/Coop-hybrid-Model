import argparse
import random
import time
from itertools import product
from pathlib import Path

from industrial_ml.data_loader import ML1MDataLoader
from industrial_ml.preprocessing import encode_ids, filter_data, split_train_test
from industrial_ml.environment import RecommendationEnvironment
from industrial_ml.preference_manager import PreferenceManager
from industrial_ml.model_interface import CoopHybridRecommender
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


def load_dataset(path: str):
    """Load and preprocess MovieLens-1M dataset."""
    loader = ML1MDataLoader(path)
    ratings, users, movies = loader.load()
    ratings, users, movies, _, _ = encode_ids(ratings, users, movies)
    ratings = filter_data(ratings)
    train, test = split_train_test(ratings)
    return train, test, movies


def evaluate(train, test, movies, params, user_ids, workers=2, topk=10):
    """Evaluate CoopHybridRecommender with given hyperparameters."""
    pref_manager = PreferenceManager()
    env = RecommendationEnvironment(train=train, test=test, movies=movies,
                                    pref_manager=pref_manager)
    model = CoopHybridRecommender(
        train,
        movies,
        pref_manager=pref_manager,
        lr=params.get("lr", 1e-3),
        gamma=params.get("gamma", 0.9),
        epsilon_decay=params.get("epsilon_decay", 0.995),
        epsilon_end=params.get("epsilon_end", 0.1),
        batch_size=params.get("batch_size", 32),
        target_update_freq=params.get("target_update_freq", 1),
    )
    runner = ParallelRunner(env, num_workers=workers)

    start_time = time.time()
    results = runner.run_experiments(user_ids, model)
    elapsed = time.time() - start_time

    precisions, recalls, ndcgs, hits = [], [], [], []
    for uid, recs, truth in results:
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

    metrics = {
        "precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
        "ndcg": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
        "hit_rate": sum(hits) / len(hits) if hits else 0.0,
        "hypervolume": hv,
        "diversity": div,
        "igd": igd,
        "time": elapsed,
    }
    return metrics


def grid_search(param_grid, train, test, movies, user_ids, workers, topk):
    """Exhaustively evaluate all parameter combinations."""
    best_params = None
    best_metrics = None
    all_results = []
    for combo in product(*param_grid.values()):
        params = dict(zip(param_grid.keys(), combo))
        print(f"[Search   ] Evaluating {params}")
        metrics = evaluate(
            train, test, movies, params, user_ids, workers=workers, topk=topk
        )
        hv = metrics.get("hypervolume", 0.0)
        all_results.append({"params": params, "hypervolume": hv, "igd": metrics["igd"]})
        if best_metrics is None or hv > best_metrics.get("hypervolume", 0.0):
            best_metrics = metrics
            best_params = params
        print(
            f"[Search   ] HV={hv:.4f} Precision={metrics['precision']:.4f} "
            f"Recall={metrics['recall']:.4f}"
        )
    return best_params, best_metrics, all_results


def random_search(choices, n_trials, train, test, movies, user_ids, workers, topk):
    """Randomly sample parameter combinations."""
    best_params = None
    best_metrics = None
    all_results = []
    keys = list(choices.keys())
    for i in range(n_trials):
        params = {k: random.choice(choices[k]) for k in keys}
        print(f"[Search   ] Trial {i+1}/{n_trials}: {params}")
        metrics = evaluate(
            train, test, movies, params, user_ids, workers=workers, topk=topk
        )
        hv = metrics.get("hypervolume", 0.0)
        all_results.append({"params": params, "hypervolume": hv, "igd": metrics["igd"]})
        if best_metrics is None or hv > best_metrics.get("hypervolume", 0.0):
            best_metrics = metrics
            best_params = params
        print(
            f"[Search   ] HV={hv:.4f} Precision={metrics['precision']:.4f} "
            f"Recall={metrics['recall']:.4f}"
        )
    return best_params, best_metrics, all_results


def parameter_sensitivity(param_space, best_params, train, test, movies,
                          user_ids, workers, topk):
    """Evaluate impact of varying each parameter around ``best_params``.

    Returns a mapping of parameter name to a list of dicts with keys
    ``value``, ``hypervolume``, ``igd``, ``hv_change`` and ``igd_change``.
    ``hv_change``/``igd_change`` denote the difference from the baseline
    metrics obtained with ``best_params``.
    """

    print("[Sensitivity] Evaluating baseline configuration")
    baseline = evaluate(
        train, test, movies, best_params, user_ids,
        workers=workers, topk=topk,
    )
    results = {}
    for param, values in param_space.items():
        param_results = []
        for val in values:
            trial_params = dict(best_params)
            trial_params[param] = val
            metrics = evaluate(
                train, test, movies, trial_params, user_ids,
                workers=workers, topk=topk,
            )
            hv_change = metrics["hypervolume"] - baseline["hypervolume"]
            igd_change = metrics["igd"] - baseline["igd"]
            print(
                "[Sensitivity] %s=%s -> HV: %.4f (Δ %.4f) IGD: %.4f (Δ %.4f)"
                % (
                    param, val,
                    metrics["hypervolume"], hv_change,
                    metrics["igd"], igd_change,
                )
            )
            param_results.append({
                "value": val,
                "hypervolume": metrics["hypervolume"],
                "igd": metrics["igd"],
                "hv_change": hv_change,
                "igd_change": igd_change,
            })
        results[param] = param_results
    return results


def _print_results_table(results):
    """Print a simple table summarising HV and IGD for each configuration."""
    if not results:
        return
    print(_format_results_table(results))


def _format_results_table(results):
    """Return a formatted table string of HV and IGD for each configuration."""
    if not results:
        return ""
    param_keys = sorted(results[0]["params"].keys())
    header = param_keys + ["hypervolume", "igd"]
    widths = []
    for k in param_keys:
        col = [str(r["params"].get(k, "")) for r in results] + [k]
        widths.append(max(len(v) for v in col))
    widths += [11, 11]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*header), "-" * (sum(widths) + 2 * (len(widths) - 1))]
    for r in results:
        row = [r["params"].get(k) for k in param_keys]
        row += [f"{r['hypervolume']:.4f}", f"{r['igd']:.4f}"]
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def write_results_file(results, best_params, path):
    """Write the search results table and best params to ``path``."""
    table = _format_results_table(results)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("Best configuration:\n")
        for k, v in best_params.items():
            fh.write(f"{k}: {v}\n")
        fh.write("\nAll results:\n")
        fh.write(table)


def main():
    parser = argparse.ArgumentParser()
    default_data = (
        Path(__file__).resolve().parents[1] / 'ml-1m' / 'ml-1m'
    )
    parser.add_argument('--data', default=str(default_data),
                        help='Path to ml-1m folder')
    parser.add_argument('--n_users', type=int, default=50,
                        help='Number of users for evaluation')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--strategy', choices=['grid', 'random'], default='grid')
    parser.add_argument('--trials', type=int, default=10,
                        help='Number of trials for random search')
    parser.add_argument('--output', default='search_results.txt',
                        help='Path to results text file')
    args = parser.parse_args()

    train, test, movies = load_dataset(args.data)
    user_ids = list(test.keys())
    if args.n_users:
        user_ids = random.sample(user_ids, min(len(user_ids), args.n_users))

    param_space = {
        'lr': [1e-4, 5e-4, 1e-3],
        'gamma': [0.8, 0.9],
        'epsilon_decay': [0.99, 0.995],
        'batch_size': [16, 32],
        'target_update_freq': [1, 5],
    }

    if args.strategy == 'grid':
        best_params, best_metrics, results = grid_search(
            param_space, train, test, movies, user_ids, args.workers, args.topk
        )
    else:
        best_params, best_metrics, results = random_search(
            param_space, args.trials, train, test, movies, user_ids,
            args.workers, args.topk
        )

    print("[Search   ] Best configuration:")
    print(best_params)
    print("[Search   ] Metrics:")
    for k, v in best_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    print("[Search   ] All results:")
    _print_results_table(results)
    write_results_file(results, best_params, args.output)

    print("[Sensitivity] Starting parameter sensitivity analysis")
    parameter_sensitivity(
        param_space, best_params, train, test, movies,
        user_ids, args.workers, args.topk,
    )


if __name__ == '__main__':
    main()