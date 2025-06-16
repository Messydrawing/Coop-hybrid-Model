import os
import json
import math
import argparse
import random
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import torch

torch.set_num_threads(8)
os.environ.setdefault("OMP_NUM_THREADS", "8")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

logger = logging.getLogger(__name__)

from data_loader import load_data, load_houses, load_facilities
from utils import (calculate_score, rank_properties, compute_statistics,
                   set_random_seed)
from evolutionary_optimizer import EvolutionaryOptimizer, optimize_with_hybrid
from cooperative_hybrid import optimize_with_cooperative_hybrid
from rl_agent import RLRanker
from morl_agent import MORLRanker
from graph_builder import build_graph
from gnn_model import train_gnn
from cooperative_scheduler import CooperativeScheduler
from industrial_ml.preference_manager import PreferenceManager


def ndcg_at_k(scores, k):
    dcg = sum((2 ** s - 1) / math.log2(i + 2) for i, s in enumerate(scores[:k]))
    ideal = sorted(scores, reverse=True)
    idcg = sum((2 ** s - 1) / math.log2(i + 2) for i, s in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def map_at_k(ranked, relevant, k):
    hits = 0
    ap = 0.0
    for i, h in enumerate(ranked[:k], 1):
        if h['id'] in relevant:
            hits += 1
            ap += hits / i
    denom = min(k, len(relevant))
    return ap / denom if denom > 0 else 0.0


def evaluate_ranking(ranked, all_houses, criteria, weights, k=10):
    scores = {h['id']: calculate_score(h, criteria, weights) for h in all_houses}
    rel_scores = []
    for h in ranked:
        hid = h.get('id')
        if hid in scores:
            rel_scores.append(scores[hid])
        else:
            rel_scores.append(calculate_score(h, criteria, weights))
    best_score = max(scores.values()) if scores else 0.0
    threshold = best_score * 0.95
    relevant = {hid for hid, s in scores.items() if s >= threshold}
    ndcg = ndcg_at_k(rel_scores, k)
    m_ap = map_at_k(ranked, relevant, k)
    return ndcg, m_ap


def prepare_embeddings(houses, schools, hospitals, state_dim=32, device=device):
    graph = build_graph(houses, schools, hospitals)
    embeddings = train_gnn(graph, embedding_dim=state_dim, epochs=100, device=device)
    for h in houses:
        hid = h['id']
        h['embedding'] = embeddings[hid] if hid < len(embeddings) else [0.0] * state_dim


def prepare_simple_embeddings(houses):
    for h in houses:
        h['embedding'] = [h.get('price_norm', 0.0), h.get('bedrooms_norm', 0.0),
                          h.get('bathrooms_norm', 0.0), h.get('area_norm', 0.0)]


def pareto_coverage(ref, cand, criteria):
    """Coverage of cand by ref (ratio of solutions in cand dominated by ref)."""
    opt = EvolutionaryOptimizer(criteria)
    if not cand:
        return 0.0
    covered = 0
    for b in cand:
        for a in ref:
            if opt.dominates(a, b) or opt.evaluate_objectives(a) == opt.evaluate_objectives(b):
                covered += 1
                break
    return covered / len(cand)


def attribute_scores(house, criteria):
    keys = ['price', 'bedrooms', 'bathrooms', 'area']
    if 'house_type' in criteria:
        keys.append('house_type')
    if criteria.get('hospital_nearby'):
        keys.append('hospital_nearby')
    if criteria.get('school_nearby'):
        keys.append('school_nearby')
    scores = {}
    for k in keys:
        score = calculate_score(house, {k: criteria.get(k)}, {k: 1.0})
        scores[k] = score
    return scores


def plot_radar(scores, path):
    labels = list(scores.keys())
    values = list(scores.values())
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]
    fig = plt.figure()
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, values, 'o-', linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    ax.set_thetagrids([a * 180 / np.pi for a in angles[:-1]], labels)
    ax.set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_metric_bars(metrics, metric_key, path):
    names = list(metrics.keys())
    vals = [metrics[n][metric_key] for n in names]
    plt.figure()
    plt.bar(names, vals)
    plt.ylabel(metric_key.upper())
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_pareto_3d(front, obj_keys, path):
    if len(obj_keys) < 3 or not front:
        return
    xs = [h.get(obj_keys[0], 0.0) for h in front]
    ys = [h.get(obj_keys[1], 0.0) for h in front]
    zs = [h.get(obj_keys[2], 0.0) for h in front]
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(xs, ys, zs)
    ax.set_xlabel(obj_keys[0])
    ax.set_ylabel(obj_keys[1])
    ax.set_zlabel(obj_keys[2])
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def generate_random_prefs(stats, house_types):
    weights = {
        'price': random.random(),
        'bedrooms': random.random(),
        'bathrooms': random.random(),
        'area': random.random(),
        'house_type': random.random(),
        'hospital_nearby': random.random(),
        'school_nearby': random.random()
    }
    criteria = {
        'price': sorted(random.sample([stats['price'][0], stats['price'][1],
                                      random.uniform(stats['price'][0], stats['price'][1])], 2)),
        'bedrooms': sorted(random.sample([stats['bedrooms'][0], stats['bedrooms'][1],
                                         random.uniform(stats['bedrooms'][0], stats['bedrooms'][1])], 2)),
        'bathrooms': sorted(random.sample([stats['bathrooms'][0], stats['bathrooms'][1],
                                          random.uniform(stats['bathrooms'][0], stats['bathrooms'][1])], 2)),
    }
    if 'area' in stats:
        criteria['area'] = sorted(random.sample([stats['area'][0], stats['area'][1],
                                                 random.uniform(stats['area'][0], stats['area'][1])], 2))
    criteria['house_type'] = random.choice(list(house_types)) if house_types else ''
    criteria['hospital_nearby'] = random.choice([True, False])
    criteria['school_nearby'] = random.choice([True, False])
    return weights, criteria


def run_evaluation(output_dir, weights_override=None, criteria_override=None,
                   prefs_override=None, algorithm='dqn', multi_objective=False,
                   max_select=None, seed=None):
    if seed is not None:
        set_random_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    houses, schools, hospitals, prefs, criteria = load_data(
        'updated_houses_with_price_history.json',
        'facilities.geojson',
        'user_preferences.json',
        'updated_criteria.json'
    )
    if prefs_override:
        prefs.update(prefs_override)
    if weights_override is not None:
        prefs['weights'] = weights_override
    if criteria_override:
        criteria.update(criteria_override)
    weights = prefs.get('weights', {})

    pref_manager = PreferenceManager()
    pref_manager.set_preferences(0, weights)
    scheduler = CooperativeScheduler(pref_manager)

    # Weighted baseline
    weighted_ranked = [h for h, _ in rank_properties(houses, criteria, weights)]
    ndcg_w, map_w = evaluate_ranking(weighted_ranked, houses, criteria, weights)

    # RL without GNN
    prepare_simple_embeddings(houses)
    prefs_rl = dict(prefs)
    prefs_rl['epsilon_decay'] = 0.9995
    rl_agent = RLRanker(criteria, prefs_rl, state_dim=4, algorithm=algorithm,
                        max_select=max_select)
    scheduler.register_rl_module(rl_agent)
    scheduler.register_ga_module(None)
    scheduler.synchronize_population(houses)
    scheduler.synchronize_preferences(0)
    rewards_rl = rl_agent.train(houses, episodes=100, verbose=True)
    rl_ranked = rl_agent.rank(houses)
    ndcg_rl, map_rl = evaluate_ranking(rl_ranked, houses, criteria, weights)

    plt.figure()
    plt.plot(rewards_rl)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rl_rewards.png'))

    # NSGA-II
    evo = EvolutionaryOptimizer(criteria)
    scheduler.register_ga_module(evo)
    scheduler.synchronize_population(houses)
    scheduler.synchronize_preferences(0)
    nsga_front, hv_hist_nsga = evo.optimize_nsga2(houses, track=True)
    ndcg_nsga, map_nsga = evaluate_ranking(nsga_front, houses, criteria, weights)
    plt.figure()
    plt.plot(hv_hist_nsga)
    plt.xlabel('Generation')
    plt.ylabel('Hypervolume')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'nsga_hv.png'))

    # Hybrid
    hybrid_front, hv_hist_hybrid = optimize_with_hybrid(
        houses, criteria, save_pareto_path=os.path.join(output_dir, 'hybrid_pareto.json'), track=True)
    prepare_embeddings(houses, schools, hospitals, device=device)
    prefs_hybrid = dict(prefs)
    prefs_hybrid['epsilon_decay'] = 0.9995
    hybrid_agent = RLRanker(criteria, prefs_hybrid, state_dim=36, algorithm=algorithm,
                            max_select=max_select)
    scheduler.register_rl_module(hybrid_agent)
    scheduler.synchronize_population(hybrid_front)
    scheduler.synchronize_preferences(0)
    rewards_hybrid = hybrid_agent.train(houses, episodes=100, verbose=True)
    hybrid_ranked = hybrid_agent.rank(houses)
    ndcg_hybrid, map_hybrid = evaluate_ranking(hybrid_ranked, houses, criteria, weights)

    plt.figure()
    plt.plot(hv_hist_hybrid)
    plt.xlabel('Generation')
    plt.ylabel('Hypervolume')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hybrid_hv.png'))

    # Cooperative Hybrid
    coop_front, hv_hist_coop = optimize_with_cooperative_hybrid(
        houses, criteria, prefs_hybrid,
        save_pareto_path=os.path.join(output_dir, 'coop_hybrid_pareto.json'),
        multi_objective=multi_objective,
        algorithm=algorithm
    )
    if multi_objective:
        coop_agent = MORLRanker(criteria, prefs_hybrid, state_dim=36,
                                max_select=max_select)
    else:
        coop_agent = RLRanker(criteria, prefs_hybrid, state_dim=36, algorithm=algorithm,
                             max_select=max_select)
    scheduler.register_rl_module(coop_agent)
    scheduler.synchronize_population(coop_front)
    scheduler.synchronize_preferences(0)
    rewards_coop = coop_agent.train(coop_front, episodes=100, verbose=True)
    coop_ranked = coop_agent.rank(houses)
    ndcg_coop, map_coop = evaluate_ranking(coop_ranked, houses, criteria, weights)

    plt.figure()
    plt.plot(hv_hist_coop)
    plt.xlabel('Generation')
    plt.ylabel('Hypervolume')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'coop_hybrid_hv.png'))

    # Additional metrics
    hv_w = evo.compute_hypervolume(weighted_ranked[:20])
    hv_rl = evo.compute_hypervolume(rl_ranked[:20])
    hv_nsga = evo.compute_hypervolume(nsga_front)
    hv_hybrid = evo.compute_hypervolume(hybrid_front)
    hv_coop = evo.compute_hypervolume(coop_front)

    coverage_hybrid = pareto_coverage(hybrid_front, nsga_front, criteria)
    coverage_nsga = pareto_coverage(nsga_front, hybrid_front, criteria)
    coverage_coop = pareto_coverage(coop_front, nsga_front, criteria)
    coverage_nsga_coop = pareto_coverage(nsga_front, coop_front, criteria)

    plot_pareto_3d(nsga_front, evo.objective_keys,
                   os.path.join(output_dir, 'nsga_pareto3d.png'))
    plot_pareto_3d(hybrid_front, evo.objective_keys,
                   os.path.join(output_dir, 'hybrid_pareto3d.png'))
    plot_pareto_3d(coop_front, evo.objective_keys,
                   os.path.join(output_dir, 'coop_hybrid_pareto3d.png'))

    for name, ranked in [('weighted', weighted_ranked),
                         ('rl_no_gnn', rl_ranked),
                         ('nsga2', nsga_front),
                         ('hybrid', hybrid_front),
                         ('coop_hybrid', coop_front)]:
        if ranked:
            scores = attribute_scores(ranked[0], criteria)
            plot_radar(scores, os.path.join(output_dir, f'{name}_radar.png'))

    plt.figure()
    plt.plot(rewards_hybrid)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hybrid_rewards.png'))

    plt.figure()
    plt.plot(rewards_coop)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'coop_hybrid_rewards.png'))

    metrics = {
        'weighted': {'ndcg': ndcg_w, 'map': map_w, 'hv': hv_w},
        'rl_no_gnn': {'ndcg': ndcg_rl, 'map': map_rl, 'hv': hv_rl},
        'nsga2': {'ndcg': ndcg_nsga, 'map': map_nsga, 'hv': hv_nsga},
        'hybrid': {'ndcg': ndcg_hybrid, 'map': map_hybrid, 'hv': hv_hybrid},
        'coop_hybrid': {'ndcg': ndcg_coop, 'map': map_coop, 'hv': hv_coop}
    }
    plot_metric_bars(metrics, 'ndcg', os.path.join(output_dir, 'ndcg_bar.png'))
    plot_metric_bars(metrics, 'map', os.path.join(output_dir, 'map_bar.png'))
    plot_metric_bars(metrics, 'hv', os.path.join(output_dir, 'hv_bar.png'))

    with open(os.path.join(output_dir, 'coverage.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'hybrid_vs_nsga': coverage_hybrid,
            'nsga_vs_hybrid': coverage_nsga,
            'coop_vs_nsga': coverage_coop,
            'nsga_vs_coop': coverage_nsga_coop
        }, f, ensure_ascii=False, indent=4)
    with open(os.path.join(output_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)

    # Save detailed logs for NSGA-II and cooperative hybrid
    details = {
        'nsga2': {
            'hypervolume_history': hv_hist_nsga,
            'pareto_front_ids': [h.get('id') for h in nsga_front],
            'metrics': metrics['nsga2']
        },
        'coop_hybrid': {
            'hypervolume_history': hv_hist_coop,
            'reward_history': rewards_coop,
            'pareto_front_ids': [h.get('id') for h in coop_front],
            'metrics': metrics['coop_hybrid']
        }
    }
    with open(os.path.join(output_dir, 'detailed_results.json'), 'w', encoding='utf-8') as f:
        json.dump(details, f, ensure_ascii=False, indent=4)

    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate all methods')
    parser.add_argument('--out', default='eval_plots', help='Output directory')
    parser.add_argument('--num-runs', type=int, default=1,
                        help='Number of random preference runs')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of parallel workers for multi-run mode')
    parser.add_argument('--algorithm', choices=['dqn', 'ppo'], default='dqn',
                        help='RL algorithm for ranking')
    parser.add_argument('--max-select', type=int, default=None,
                        help='Maximum number of houses accepted during training')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--multi-objective', action='store_true',
                        help='Use multi-objective RL ranker for cooperative hybrid')
    parser.add_argument('--log-level', default='INFO', help='Logging level')
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    logger.info('Using device: %s', device)
    set_random_seed(args.seed)
    if args.num_runs <= 1:
        run_evaluation(args.out, algorithm=args.algorithm,
                       multi_objective=args.multi_objective,
                       max_select=args.max_select,
                       seed=args.seed)
    else:
        all_houses = load_houses('updated_houses_with_price_history.json')
        stats_all = compute_statistics(all_houses)
        house_types = set(h.get('house_type', '') for h in all_houses
                          if h.get('house_type'))
        metrics_list = []
        tasks = []
        for i in range(args.num_runs):
            w, c = generate_random_prefs(stats_all, house_types)
            tasks.append((os.path.join(args.out, f'run_{i+1}'), w, c,
                          {'weights': w}, args.algorithm,
                          args.multi_objective, args.max_select,
                          args.seed + i))
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as exe:
                futures = [exe.submit(run_evaluation, t[0], t[1], t[2], t[3],
                                       t[4], t[5], t[6], t[7]) for t in tasks]
                for fut in as_completed(futures):
                    metrics_list.append(fut.result())
        else:
            for t in tasks:
                m = run_evaluation(*t)
                metrics_list.append(m)
        methods = metrics_list[0].keys() if metrics_list else []
        avg = {}
        for m in methods:
            avg[m] = {
                'ndcg': float(np.mean([r[m]['ndcg'] for r in metrics_list])),
                'map': float(np.mean([r[m]['map'] for r in metrics_list])),
                'hv': float(np.mean([r[m]['hv'] for r in metrics_list]))
            }
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, 'average_metrics.json'), 'w',
                  encoding='utf-8') as f:
            json.dump({'metrics': avg, 'runs': len(metrics_list)}, f,
                      ensure_ascii=False, indent=4)
        plot_metric_bars(avg, 'ndcg', os.path.join(args.out, 'avg_ndcg_bar.png'))
        plot_metric_bars(avg, 'map', os.path.join(args.out, 'avg_map_bar.png'))
        plot_metric_bars(avg, 'hv', os.path.join(args.out, 'avg_hv_bar.png'))


if __name__ == '__main__':
    main()
