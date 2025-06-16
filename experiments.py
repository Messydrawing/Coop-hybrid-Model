import argparse
import logging
import torch
from data_loader import load_data
from graph_builder import build_graph
from gnn_model import train_gnn
from evolutionary_optimizer import EvolutionaryOptimizer, optimize_with_hybrid
from cooperative_hybrid import optimize_with_cooperative_hybrid
from rl_agent import RLRanker
from morl_agent import MORLRanker
from utils import rank_properties, calculate_score, set_random_seed

logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def prepare_embeddings(houses, schools, hospitals, state_dim=32, device=device):
    graph = build_graph(houses, schools, hospitals)
    embeddings = train_gnn(graph, embedding_dim=state_dim, epochs=100, device=device)
    for h in houses:
        hid = h['id']
        if hid < len(embeddings):
            h['embedding'] = embeddings[hid]
        else:
            h['embedding'] = [0.0] * state_dim


def weighted_only():
    houses, schools, hospitals, prefs, criteria = load_data(
        'updated_houses_with_price_history.json',
        'facilities.geojson',
        'user_preferences.json',
        'updated_criteria.json'
    )
    scored = rank_properties(houses, criteria, prefs.get('weights', {}), top_n=10)
    logger.info('Top results (weighted sort):')
    for h, s in scored:
        logger.info('%s %s', h.get('address'), s)


def evolution_only():
    houses, schools, hospitals, prefs, criteria = load_data(
        'updated_houses_with_price_history.json',
        'facilities.geojson',
        'user_preferences.json',
        'updated_criteria.json'
    )
    optimizer = EvolutionaryOptimizer(criteria)
    front = optimizer.optimize_nsga2(houses)
    scored = rank_properties(front, criteria, prefs.get('weights', {}), top_n=10)
    optimizer.export_front_points(front, 'evolution_pareto.json')
    logger.info('Top results (evolution only):')
    for h, s in scored:
        logger.info('%s %s', h.get('address'), s)


def rl_only(max_select=None):
    houses, schools, hospitals, prefs, criteria = load_data(
        'updated_houses_with_price_history.json',
        'facilities.geojson',
        'user_preferences.json',
        'updated_criteria.json'
    )
    prepare_embeddings(houses, schools, hospitals, device=device)
    ranker = RLRanker(criteria, prefs, state_dim=32, max_select=max_select)
    ranker.train(houses, episodes=100, verbose=True)
    ranked = ranker.rank(houses)[:10]
    logger.info('Top results (RL only):')
    for h in ranked:
        score = calculate_score(h, criteria, prefs.get('weights', {}))
        logger.info('%s %s', h.get('address'), score)


def hybrid(max_select=None):
    houses, schools, hospitals, prefs, criteria = load_data(
        'updated_houses_with_price_history.json',
        'facilities.geojson',
        'user_preferences.json',
        'updated_criteria.json'
    )
    candidates = optimize_with_hybrid(houses, criteria, save_pareto_path='hybrid_pareto.json')
    if not candidates:
        candidates = houses
    prepare_embeddings(candidates, schools, hospitals, device=device)
    ranker = RLRanker(criteria, prefs, state_dim=32, max_select=max_select)
    ranker.train(candidates, episodes=100, verbose=True)
    ranked = ranker.rank(candidates)[:10]
    logger.info('Top results (hybrid):')
    for h in ranked:
        score = calculate_score(h, criteria, prefs.get('weights', {}))
        logger.info('%s %s', h.get('address'), score)


def coop_hybrid(max_select=None):
    houses, schools, hospitals, prefs, criteria = load_data(
        'updated_houses_with_price_history.json',
        'facilities.geojson',
        'user_preferences.json',
        'updated_criteria.json',
    )
    prepare_embeddings(houses, schools, hospitals, device=device)
    front, _ = optimize_with_cooperative_hybrid(
        houses, criteria, prefs, save_pareto_path='coop_hybrid_pareto.json',
        multi_objective=True
    )
    if not front:
        front = houses
    ranker = MORLRanker(criteria, prefs, state_dim=32, max_select=max_select)
    ranker.train(front, episodes=100, verbose=True)
    ranked = ranker.rank(front)[:10]
    logger.info('Top results (coop_hybrid):')
    for h in ranked:
        score = calculate_score(h, criteria, prefs.get('weights', {}))
        logger.info('%s %s', h.get('address'), score)


def main():
    parser = argparse.ArgumentParser(description='Run comparison experiments')
    parser.add_argument('mode', choices=['weighted', 'evolution', 'rl', 'hybrid', 'coop_hybrid'])
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--max-select', type=int, default=None,
                        help='Maximum houses accepted during training')
    parser.add_argument('--log-level', default='INFO', help='Logging level')
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    logger.info('Using device: %s', device)
    set_random_seed(args.seed)

    if args.mode == 'weighted':
        weighted_only()
    elif args.mode == 'evolution':
        evolution_only()
    elif args.mode == 'rl':
        rl_only(max_select=args.max_select)
    elif args.mode == 'coop_hybrid':
        coop_hybrid(max_select=args.max_select)
    else:
        hybrid(max_select=args.max_select)


if __name__ == '__main__':
    main()
