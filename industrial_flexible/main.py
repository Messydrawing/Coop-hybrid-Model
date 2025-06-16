import argparse
import random
import time
from typing import List, Tuple

from industrial_flexible.data_loader import load_instance
from industrial_flexible.environment import ScheduleEnvironment
from industrial_flexible.model_interface import NSGAII, MOEAD, CoopHybrid
from industrial_flexible.metrics import hypervolume, diversity


def sample_weights(n: int) -> List[Tuple[float, float]]:
    ws = []
    for _ in range(n):
        a = random.random()
        ws.append((a, 1 - a))
    return ws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instance', required=True, help='Path to FJS CSV')
    parser.add_argument('--mode', default='hybrid', choices=['nsga', 'moead', 'hybrid'])
    parser.add_argument('--weights', type=int, default=5, help='Number of weight sets')
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed used for all stochastic components (default: 0)'
    )
    args = parser.parse_args()

    random.seed(args.seed)
    jobs = load_instance(args.instance)
    env = ScheduleEnvironment(jobs)
    weight_sets = sample_weights(args.weights)

    start = time.time()
    if args.mode == 'nsga':
        opt = NSGAII(env)
        results = opt.optimize(jobs)
    elif args.mode == 'moead':
        opt = MOEAD(env, weight_sets)
        results = opt.optimize(jobs)
    else:
        opt = CoopHybrid(env, weight_sets)
        results = opt.optimize(jobs)
    elapsed = time.time() - start

    hv = hypervolume([list(r) for r in results])
    div = diversity([list(r) for r in results])

    print('Makespan,LoadImbalance')
    for r in results:
        print(f'{r[0]},{r[1]}')
    print(f'Hypervolume: {hv:.4f}')
    print(f'Diversity: {div:.4f}')
    print(f'Time: {elapsed:.2f}s')


if __name__ == '__main__':
    main()
