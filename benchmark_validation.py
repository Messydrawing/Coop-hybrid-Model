import os
import csv
import random
import math
import logging
import matplotlib.pyplot as plt

from cooperative_hybrid import optimize_with_cooperative_hybrid
from evolutionary_optimizer import EvolutionaryOptimizer
from utils import compute_igd
from dtlz2 import DTLZ2Adapter
from knapsack250 import Knapsack250Adapter

logger = logging.getLogger(__name__)


def compute_spread(front, optimizer):
    if len(front) < 2:
        return 0.0
    pts = [optimizer.evaluate_objectives(h) for h in front]
    pts.sort(key=lambda x: x[0])
    dists = [math.dist(pts[i], pts[i - 1]) for i in range(1, len(pts))]
    mean = sum(dists) / len(dists)
    if mean == 0:
        return 0.0
    return sum(abs(d - mean) for d in dists) / (len(dists) * mean)


def run_algorithm(pop, criteria, adapter, algo):
    evo = EvolutionaryOptimizer(criteria)
    evo.objective_keys = adapter.objective_keys
    logger.info("Starting %s", algo)
    if algo == "nsga2":
        front = evo.optimize_nsga2(pop, generations=50, population_size=50)
    elif algo == "moead":
        front = evo.optimize_moead(pop, population_size=50)
    else:
        front, _ = optimize_with_cooperative_hybrid(
            pop,
            criteria,
            {"weights": {}, "hv_weight": 1.0},
            generations=10,
            population_size=50,
            rl_episodes=10,
            multi_objective=True,
            adapter=adapter,
        )
    hv = evo.compute_hypervolume(front)
    spread = compute_spread(front, evo)
    igd = compute_igd(pop, front, evo)
    logger.info("%s -> HV: %.4f Spread: %.4f IGD: %.4f", algo, hv, spread, igd)
    return front, {"hv": hv, "spread": spread, "igd": igd}


def plot_front(front, adapter, path):
    if not front:
        return
    objs = [[h[k] for k in adapter.objective_keys] for h in front]
    xs = [o[0] for o in objs]
    ys = [o[1] for o in objs]
    plt.figure()
    plt.scatter(xs, ys)
    plt.xlabel(adapter.objective_keys[0])
    plt.ylabel(adapter.objective_keys[1])
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def run_benchmark(name, adapter, seeds, out_dir="plots"):
    results = []
    os.makedirs(out_dir, exist_ok=True)
    for sd in seeds:
        logger.info("Running %s benchmark with seed %s", name, sd)
        random.seed(sd)
        pop = adapter.random_population(100)
        criteria = {k: None for k in adapter.objective_keys}
        res_row = {"seed": sd}
        ref_set = pop[:]
        for algo in ["nsga2", "moead", "coop"]:
            front, metrics = run_algorithm([p.copy() for p in pop], criteria, adapter, algo)
            res_row.update({f"{algo}_hv": metrics["hv"], f"{algo}_spread": metrics["spread"], f"{algo}_igd": metrics["igd"]})
            plot_front(front, adapter, os.path.join(out_dir, f"{name}_{algo}_{sd}.png"))
            ref_set.extend(front)
        results.append(res_row)
    csv_path = os.path.join(out_dir, f"{name}_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    logger.info("Results for %s written to %s", name, csv_path)


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    seeds = [0, 1, 2]
    run_benchmark("dtlz2", DTLZ2Adapter(), seeds)
    run_benchmark("knapsack", Knapsack250Adapter(), seeds)
    logger.info("Benchmark validation completed")


if __name__ == "__main__":
    main()
