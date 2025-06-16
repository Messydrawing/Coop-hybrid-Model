import argparse
import csv
import os

import logging
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

from cooperative_hybrid import CooperativeHybridOptimizer
from data_loader import load_data
from evaluation import prepare_simple_embeddings
from evolutionary_optimizer import EvolutionaryOptimizer
from utils import compute_igd, set_random_seed


def run_optimizer(houses, criteria, prefs, generations=10, population=20,
                  episodes=20, mutation=None, crossover=None,
                  lr=None, gamma=None):
    state_dim = len(houses[0].get("embedding", []))
    opt = CooperativeHybridOptimizer(
        criteria, prefs, state_dim,
        population_size=population,
        rl_episodes=episodes,
    )
    if mutation is not None:
        opt.mutation_rate = mutation
    if crossover is not None:
        opt.crossover_rate = crossover
    for ag in opt.agents:
        base = getattr(ag, "agent", ag)
        if lr is not None:
            for g in base.optimizer.param_groups:
                g["lr"] = lr
        if gamma is not None:
            base.gamma = gamma
    front, _, _ = opt.run(houses, generations)
    hv = opt.optimizer.compute_hypervolume(front)
    return front, hv


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    parser = argparse.ArgumentParser(description="Parameter sensitivity test")
    parser.add_argument("--out-dir", default="plots",
                        help="Directory to save csv and plots")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_random_seed(args.seed)
    logger.info("Starting parameter sensitivity analysis")

    houses, _, _, prefs, criteria = load_data(
        "updated_houses_with_price_history.json",
        "facilities.geojson",
        "user_preferences.json",
        "updated_criteria.json",
    )
    prepare_simple_embeddings(houses)

    evo = EvolutionaryOptimizer(criteria)
    ref_front = evo.find_pareto_front(houses)

    param_values = {
        "mutation_rate": [0.1, 0.2, 0.4, 0.6],
        "crossover_rate": [0.4, 0.6, 0.8, 0.9],
        "lr": [1e-4, 5e-4, 1e-3],
        "gamma": [0.9, 0.95, 0.99],
    }

    results = []
    for param, values in param_values.items():
        for val in values:
            logger.info("Testing %s=%s", param, val)
            kwargs = {
                "mutation": val if param == "mutation_rate" else None,
                "crossover": val if param == "crossover_rate" else None,
                "lr": val if param == "lr" else None,
                "gamma": val if param == "gamma" else None,
            }
            front, hv = run_optimizer(houses, criteria, prefs, **kwargs)
            igd = compute_igd(ref_front, front, evo)
            logger.info("%s=%s -> HV: %.4f IGD: %.4f", param, val, hv, igd)
            results.append({
                "parameter": param,
                "value": val,
                "hypervolume": hv,
                "igd": igd,
            })

    csv_path = os.path.join(args.out_dir, "sensitivity_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["parameter", "value",
                                               "hypervolume", "igd"])
        writer.writeheader()
        writer.writerows(results)
    logger.info("Results written to %s", csv_path)

    df = pd.DataFrame(results)
    for metric in ["hypervolume", "igd"]:
        for param in df["parameter"].unique():
            sub = df[df["parameter"] == param]
            plt.figure()
            sns.lineplot(x="value", y=metric, data=sub, marker="o")
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir,
                                     f"{param}_{metric}_line.png"))
            plt.close()

            plt.figure()
            sns.boxplot(x="value", y=metric, data=sub)
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir,
                                     f"{param}_{metric}_box.png"))
            plt.close()

    logger.info("Plots saved to %s", args.out_dir)
    logger.info("Parameter sensitivity analysis completed")

if __name__ == "__main__":
    main()

