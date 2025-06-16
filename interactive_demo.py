import argparse
import json
import logging
from data_loader import load_user_preferences, load_criteria, load_data
from utils import (
    parse_natural_language,
    apply_adjustments,
    calculate_score,
    rerank_candidates,
    set_random_seed,
)

logger = logging.getLogger(__name__)
from evolutionary_optimizer import optimize_with_hybrid
from graph_builder import build_graph
from gnn_model import train_gnn


def run_pipeline(strategy: str = 'weighted'):
    houses, schools, hospitals, prefs, criteria = load_data(
        'updated_houses_with_price_history.json',
        'facilities.geojson',
        'user_preferences.json',
        'updated_criteria.json'
    )
    candidates = optimize_with_hybrid(houses, criteria)
    if not candidates:
        candidates = houses
    graph = build_graph(candidates, schools, hospitals)
    embeddings = train_gnn(graph, embedding_dim=32, epochs=100)
    for h in candidates:
        hid = h['id']
        h['embedding'] = embeddings[hid] if hid < len(embeddings) else [0.0] * 36
    ranked = rerank_candidates(candidates, criteria, prefs.get('weights', {}),
                              strategy)[:5]
    for h in ranked:
        score = calculate_score(h, criteria, prefs.get('weights', {}))
        logger.info('%s %s', h.get('address'), score)


def main():
    parser = argparse.ArgumentParser(description='Interactive preference update')
    parser.add_argument('--file', default='adjust_order.json',
                        help='JSON file containing natural language description or adjustment dict')
    parser.add_argument('--nl', type=str, help='Natural language text directly')
    parser.add_argument('--strategy', default='weighted', choices=['weighted', 'round_robin', 'mmr'],
                        help='Ranking strategy to apply')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--log-level', default='INFO',
                        help='Logging level')
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    set_random_seed(args.seed)

    if args.nl:
        text = args.nl
        adjust = parse_natural_language(text)
    else:
        with open(args.file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if 'text' in data:
                text = data['text']
                adjust = parse_natural_language(text)
            else:
                adjust = data

    prefs = load_user_preferences('user_preferences.json')
    crit = load_criteria('updated_criteria.json')
    apply_adjustments(crit, prefs, adjust)

    run_pipeline(args.strategy)


if __name__ == '__main__':
    main()
