import argparse
import json
import logging
from pprint import pprint, pformat
import os
import torch

torch.set_num_threads(8)
os.environ.setdefault("OMP_NUM_THREADS", "8")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

logger = logging.getLogger(__name__)

from data_loader import load_data, load_user_preferences, load_criteria
from graph_builder import build_graph
from gnn_model import train_gnn
from evolutionary_optimizer import optimize_with_hybrid
from cooperative_hybrid import optimize_with_cooperative_hybrid
from rl_agent import RLRanker
from morl_agent import MORLRanker
from utils import (parse_natural_language, apply_adjustments,
                   calculate_score, set_random_seed)
from cooperative_scheduler import CooperativeScheduler
from industrial_ml.preference_manager import PreferenceManager
from cooperative_scheduler import CooperativeScheduler


def main():
    parser = argparse.ArgumentParser(description="Train real estate recommender")
    parser.add_argument('--nl', type=str, help='\u81ea\u7136\u8bed\u8a00\u504f\u597d\u63cf\u8ff0')
    parser.add_argument('--mode', choices=['hybrid', 'coop_hybrid'], default='hybrid')
    parser.add_argument('--algorithm', choices=['dqn', 'ppo'], default='dqn',
                        help='RL algorithm for ranking')
    parser.add_argument('--max-select', type=int, default=None,
                        help='Maximum number of houses a user will accept')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--log-level', default='INFO', help='Logging level')
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    logger.info('Using device: %s', device)
    set_random_seed(args.seed)

    if args.nl:
        prefs = load_user_preferences('user_preferences.json')
        crit = load_criteria('updated_criteria.json')
        adj = parse_natural_language(args.nl)
        apply_adjustments(crit, prefs, adj)

    houses, schools, hospitals, preferences, criteria = load_data(
        'updated_houses_with_price_history.json',
        'facilities.geojson',
        'user_preferences.json',
        'updated_criteria.json'
    )
    pref_manager = PreferenceManager()
    pref_manager.set_preferences(0, preferences.get('weights', {}))
    scheduler = CooperativeScheduler(pref_manager)
    if not houses:
        logger.info('No houses after filtering.')
        return

    if args.mode == 'coop_hybrid':
        candidate_houses, _ = optimize_with_cooperative_hybrid(
            houses, criteria, preferences, multi_objective=True)
        ranker_cls = MORLRanker
        scheduler.register_ga_module(None)
    else:
        candidate_houses = optimize_with_hybrid(houses, criteria)
        ranker_cls = RLRanker
    if not candidate_houses:
        candidate_houses = houses

    graph = build_graph(candidate_houses, schools, hospitals)
    embeddings = train_gnn(graph, embedding_dim=32, epochs=100, device=device)
    for h in candidate_houses:
        hid = h['id']
        if hid < len(embeddings):
            h['embedding'] = embeddings[hid]
        else:
            h['embedding'] = [0.0] * 36

    if ranker_cls is RLRanker:
        ranker = ranker_cls(criteria, preferences, state_dim=36,
                            algorithm=args.algorithm, max_select=args.max_select)
    else:
        ranker = ranker_cls(criteria, preferences, state_dim=36,
                            max_select=args.max_select)
    scheduler.register_rl_module(ranker)
    scheduler.synchronize_population(candidate_houses)
    scheduler.synchronize_preferences(0)
    ranker.train(candidate_houses, episodes=100)
    ranked = ranker.rank(candidate_houses)

    scored = []
    for h in ranked:
        score = calculate_score(h, criteria, preferences.get("weights", {}))
        scored.append({"address": h.get("address"), "score": score})
    logger.info(pformat(scored[:10]))

if __name__ == '__main__':
    main()

