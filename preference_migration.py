import argparse
import json
import logging

from cooperative_hybrid import CooperativeHybridOptimizer
from data_loader import load_data
from evaluation import prepare_simple_embeddings
from utils import set_random_seed

PHASE_PREFERENCES = [
    {"weights": {"price": 2, "school_nearby": 1, "area": 1}},
    {"weights": {"price": 1, "school_nearby": 2, "area": 1}},
    {"weights": {"price": 1, "school_nearby": 1, "area": 2}},
]

logger = logging.getLogger(__name__)


def run(out_path: str = "migration_metrics.json", seed: int = 42,
        generations: int = 5):
    set_random_seed(seed)
    houses, schools, hospitals, prefs, criteria = load_data(
        "updated_houses_with_price_history.json",
        "facilities.geojson",
        "user_preferences.json",
        "updated_criteria.json",
    )
    prepare_simple_embeddings(houses)
    state_dim = len(houses[0].get("embedding", []))

    optimizer = CooperativeHybridOptimizer(criteria, PHASE_PREFERENCES[0],
                                           state_dim)
    population = None
    hv_history: list[float] = []
    rl_scores: dict[str, list[float]] = {}

    for idx, pref in enumerate(PHASE_PREFERENCES):
        if idx > 0:
            for ag in optimizer.agents:
                ag.update_weights(pref["weights"])
        front, hist, population = optimizer.run(
            houses,
            generations,
            population=population,
            resume=idx > 0,
        )
        hv_history.extend(hist)
        stage_key = f"stage_{idx + 1}"
        scores = [ag.train(front, episodes=20, verbose=False)[-1]
                  for ag in optimizer.agents]
        rl_scores[stage_key] = scores
        logger.info("Stage %s completed", idx + 1)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"hypervolume": hv_history, "rl_scores": rl_scores},
                  f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preference migration demo")
    parser.add_argument("--out", default="migration_metrics.json",
                        help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--gens", type=int, default=5,
                        help="Generations per stage")
    parser.add_argument("--log-level", default="INFO",
                        help="Logging level")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    run(args.out, seed=args.seed, generations=args.gens)
