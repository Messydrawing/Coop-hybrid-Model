import random
import json
import logging

from utils import rank_properties, calculate_score

import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)



class EvolutionaryOptimizer:
    """多目标进化优化，用于逼近帕累托前沿"""

    def __init__(self, criteria: dict, preferences_path: str = 'user_preferences.json'):
        self.criteria = criteria
        self.weights: dict = {}
        try:
            with open(preferences_path, 'r', encoding='utf-8') as f:
                prefs = json.load(f)
                self.weights = prefs.get('weights', {})
        except FileNotFoundError:
            self.weights = {}
        self.objective_keys = ['price', 'bedrooms', 'bathrooms', 'area']
        if criteria.get('school_nearby', False):
            self.objective_keys.append('distance_to_nearest_school')
        if criteria.get('hospital_nearby', False):
            self.objective_keys.append('distance_to_nearest_hospital')
        # archive stores all non-dominated individuals encountered
        self.archive: list[dict] = []
        # optional hypervolume history for analysis
        self.hv_history: list[float] = []

    def evaluate_objectives(self, house: dict) -> list:
        values = []
        for key in self.objective_keys:
            if house.get(key) is None:
                values.append(float('inf'))
                continue
            val = house[key]
            if key in ['bedrooms', 'bathrooms', 'area']:
                values.append(-float(val))
            else:
                values.append(float(val))
        return values

    def dominates(self, a: dict, b: dict) -> bool:
        va = self.evaluate_objectives(a)
        vb = self.evaluate_objectives(b)
        better_or_equal = all(x <= y for x, y in zip(va, vb))
        strictly_better = any(x < y for x, y in zip(va, vb))
        return better_or_equal and strictly_better

    def find_pareto_front(self, houses: list) -> list:
        front = []
        for h in houses:
            dominated = False
            for other in houses:
                if other is h:
                    continue
                if self.dominates(other, h):
                    dominated = True
                    break
            if not dominated:
                front.append(h)
        return front

    def compute_hypervolume(self, houses: list) -> float:
        """Compute dominated hypervolume for arbitrary dimensions."""
        points = []
        for h in houses:
            if any(h.get(k) is None for k in self.objective_keys):
                continue
            points.append(self.evaluate_objectives(h))
        if not points:
            return 0.0
        dim = len(self.objective_keys)
        ref = []
        for i in range(dim):
            max_val = max(p[i] for p in points)
            if max_val < 0:
                ref.append(max_val + abs(max_val) * 0.1)
            else:
                ref.append(max_val * 1.1)

        def remove_dominated(pts: list[list[float]]) -> list[list[float]]:
            non_dominated = []
            for p in pts:
                dominated = False
                for q in pts:
                    if all(q[i] <= p[i] for i in range(dim)) and any(
                        q[i] < p[i] for i in range(dim)
                    ):
                        dominated = True
                        break
                if not dominated:
                    non_dominated.append(p)
            return non_dominated

        def hv_recursive(pts: list[list[float]], ref_vec: list[float], d: int) -> float:
            if not pts:
                return 0.0
            if d == 1:
                return max(0.0, ref_vec[0] - min(p[0] for p in pts))
            pts.sort(key=lambda x: x[d - 1])
            h = 0.0
            while pts:
                bound = pts[-1][d - 1]
                h += hv_recursive([p[: d - 1] for p in pts], ref_vec[:-1], d - 1) * (
                    ref_vec[d - 1] - bound
                )
                ref_vec = ref_vec[:-1] + [bound]
                while pts and pts[-1][d - 1] == bound:
                    pts.pop()
            return h

        nd_points = remove_dominated(points)
        return hv_recursive(nd_points, ref, dim)

    def nondominated_sort(self, population: list) -> list:
        """Return individuals grouped into Pareto fronts (NSGA-II style)."""
        fronts = []
        S = {}
        n = {}
        rank_map = {}
        for p in population:
            S[id(p)] = []
            n[id(p)] = 0
            for q in population:
                if p is q:
                    continue
                if self.dominates(p, q):
                    S[id(p)].append(q)
                elif self.dominates(q, p):
                    n[id(p)] += 1
            if n[id(p)] == 0:
                rank_map[id(p)] = 0
                if not fronts:
                    fronts.append([])
                fronts[0].append(p)
        i = 0
        while i < len(fronts):
            next_front = []
            for p in fronts[i]:
                for q in S[id(p)]:
                    n[id(q)] -= 1
                    if n[id(q)] == 0:
                        rank_map[id(q)] = i + 1
                        next_front.append(q)
            if next_front:
                fronts.append(next_front)
            i += 1
        return fronts

    def top_two_fronts(self, population: list) -> list:
        """Return individuals from the first two Pareto fronts."""
        fronts = self.nondominated_sort(population)
        archive: list[dict] = []
        for front in fronts[:2]:
            for ind in front:
                if ind not in archive:
                    archive.append(ind)
        return archive

    def crowding_distance(self, front: list) -> dict:
        """Calculate crowding distance for a Pareto front."""
        dist = {id(p): 0.0 for p in front}
        if not front:
            return dist
        num_obj = len(self.objective_keys)
        values = {id(p): self.evaluate_objectives(p) for p in front}
        for m in range(num_obj):
            front.sort(key=lambda x: values[id(x)][m])
            dist[id(front[0])] = float('inf')
            dist[id(front[-1])] = float('inf')
            min_v = values[id(front[0])][m]
            max_v = values[id(front[-1])][m]
            if max_v == min_v:
                continue
            for i in range(1, len(front) - 1):
                prev_v = values[id(front[i - 1])][m]
                next_v = values[id(front[i + 1])][m]
                dist[id(front[i])] += (next_v - prev_v) / (max_v - min_v)
        return dist

    def crowding_distance_pruning(self, individuals: list, max_size: int) -> list:
        """Prune a set of individuals based on crowding distance."""
        if len(individuals) <= max_size:
            return individuals
        dist = self.crowding_distance(individuals)
        sorted_inds = sorted(individuals, key=lambda x: dist.get(id(x), 0.0), reverse=True)
        return sorted_inds[:max_size]

    def k_parent_crossover(self, parents: list[dict]) -> dict:
        """Create a child from multiple parents by mixing their attributes."""
        child: dict = {}
        keys = set()
        for p in parents:
            keys.update(p.keys())
        for k in keys:
            if k == 'embedding' and all(k in p for p in parents):
                length = len(parents[0][k])
                weights = [random.random() for _ in parents]
                total = sum(weights)
                if total == 0:
                    total = 1.0
                weights = [w / total for w in weights]
                vec = [0.0] * length
                for w, p in zip(weights, parents):
                    if len(p[k]) == length:
                        vec = [v + w * x for v, x in zip(vec, p[k])]
                child[k] = vec
            else:
                vals = [p.get(k) for p in parents if k in p]
                if vals:
                    child[k] = random.choice(vals)
        child['id'] = int(random.random() * 1e9)
        return child

    def adaptive_mutation(self, individual: dict, generation: int, max_generations: int,
                          base_sigma: float = 0.1) -> dict:
        """Apply mutation with strength decreasing over generations."""
        sigma = base_sigma * (1.0 - generation / max_generations)
        mutated = {k: v for k, v in individual.items()}
        for k, v in individual.items():
            if isinstance(v, (int, float)):
                if random.random() < 0.3:
                    noise = random.gauss(0.0, sigma)
                    mutated[k] = type(v)(v * (1 + noise))
            elif k == 'embedding' and isinstance(v, list):
                mutated[k] = [val + random.gauss(0.0, sigma) for val in v]
        mutated['id'] = int(random.random() * 1e9)
        return mutated

    def hypervolume_contribution(self, individuals: list) -> dict:
        """Approximate hypervolume contribution of each individual."""
        hv_all = self.compute_hypervolume(individuals)
        contrib = {}
        for ind in individuals:
            others = [h for h in individuals if h is not ind]
            contrib[id(ind)] = hv_all - self.compute_hypervolume(others)
        return contrib

    def select_next_generation(self, candidates: list, population_size: int) -> list:
        """Select next generation using hypervolume contribution and crowding distance."""
        fronts = self.nondominated_sort(candidates)
        next_pop: list[dict] = []
        for front in fronts:
            if len(next_pop) + len(front) <= population_size:
                next_pop.extend(front)
            else:
                hv_contrib = self.hypervolume_contribution(front)
                dist = self.crowding_distance(front)
                sorted_front = sorted(
                    front,
                    key=lambda x: (
                        hv_contrib.get(id(x), 0.0),
                        dist.get(id(x), 0.0),
                        calculate_score(x, self.criteria, self.weights),
                    ),
                    reverse=True,
                )
                remain = population_size - len(next_pop)
                next_pop.extend(sorted_front[:remain])
                break
        return next_pop

    def optimize_nsga2(self, houses: list, generations: int = 50, population_size: int = 50,
                        track: bool = False):
        """运行简化的 NSGA-II, 可选记录每代的超体积
        打印每一代的进度信息
        """
        if not houses:
            return [] if not track else ([], [])
        population = random.sample(houses, min(population_size, len(houses)))
        history: list[float] = []

        # determine global best house for each objective
        extreme_values: dict[str, float] = {}
        extreme_individuals: dict[str, dict] = {}
        for h in houses:
            vals = self.evaluate_objectives(h)
            for i, key in enumerate(self.objective_keys):
                val = vals[i]
                if key not in extreme_values or val < extreme_values[key]:
                    extreme_values[key] = val
                    extreme_individuals[key] = h

        for ind in extreme_individuals.values():
            if ind not in population:
                population.append(ind)
        if len(population) > population_size:
            population = self.crowding_distance_pruning(population, population_size)

        self.archive = self.top_two_fronts(population)
        for ind in extreme_individuals.values():
            if ind not in self.archive:
                self.archive.append(ind)
        for gen in range(generations):
            offspring: list[dict] = []
            while len(offspring) < population_size:
                if random.random() < 0.7 and len(population) >= 2:
                    k = min(3, len(population))
                    parents = random.sample(population, k)
                    child = self.k_parent_crossover(parents)
                else:
                    parent = random.choice(population)
                    child = parent
                child = self.adaptive_mutation(child, gen, generations)
                offspring.append(child)
            candidates = population + offspring
            population = self.select_next_generation(candidates, population_size)

            # update extremes with new population
            for h in population:
                vals = self.evaluate_objectives(h)
                for i, key in enumerate(self.objective_keys):
                    val = vals[i]
                    if val < extreme_values.get(key, float('inf')):
                        extreme_values[key] = val
                        extreme_individuals[key] = h

            for ind in extreme_individuals.values():
                if ind not in population:
                    population.append(ind)
            if len(population) > population_size:
                population = self.crowding_distance_pruning(population, population_size)

            # update archive with new non-dominated individuals
            self.archive = self.top_two_fronts(self.archive + population)
            for ind in extreme_individuals.values():
                if ind not in self.archive:
                    self.archive.append(ind)
            if track:
                history.append(self.compute_hypervolume(population))
            logger.info('NSGA-II generation %s/%s completed', gen + 1, generations)
        for ind in extreme_individuals.values():
            if ind not in self.archive:
                self.archive.append(ind)
        final_front = self.find_pareto_front(self.archive)
        if track:
            return final_front, history
        return final_front

    def optimize_moead(self, houses: list, population_size: int = 50) -> list:
        if not houses:
            return []
        dim = len(self.objective_keys)
        solutions = []
        for _ in range(population_size):
            weights = [random.random() for _ in range(dim)]
            total = sum(weights)
            weights = [w / total for w in weights] if total > 0 else [1.0 / dim] * dim
            best_house = None
            best_val = float('inf')
            for h in houses:
                obj_vals = self.evaluate_objectives(h)
                val = sum(w * v for w, v in zip(weights, obj_vals))
                if val < best_val:
                    best_val = val
                    best_house = h
            if best_house:
                solutions.append(best_house)
        return self.find_pareto_front(solutions)

    def optimize_hybrid(self, houses: list, generations: int = 50, population_size: int = 50,
                        track: bool = False):
        """NSGA-II 与 MOEA/D 协同优化，track=True 时返回超体积历史
        在两个阶段之间打印进度信息
        """
        logger.info('Hybrid optimization: running NSGA-II stage')
        if track:
            nsga_front, history = self.optimize_nsga2(
                houses, generations, population_size, track=True)
        else:
            nsga_front = self.optimize_nsga2(houses, generations, population_size)
            history = []
        logger.info('Hybrid optimization: running MOEA/D stage')
        moead = self.optimize_moead(houses, population_size)
        final_front = self.find_pareto_front(nsga_front + moead)
        return (final_front, history) if track else final_front

    def export_front_points(self, front: list, path: str = 'pareto_points.json', plot: bool = True) -> list:
        """保存帕累托前沿解集各目标取值，并可绘制前两目标散点图"""
        points = []
        for h in front:
            pt = []
            for k in self.objective_keys:
                pt.append(h.get(k, float('inf')))
            points.append(pt)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'objectives': self.objective_keys, 'points': points}, f, ensure_ascii=False, indent=4)
        if plot and len(self.objective_keys) >= 2 and points:
            x, y = zip(*[(p[0], p[1]) for p in points])
            plt.figure()
            plt.scatter(x, y)
            plt.xlabel(self.objective_keys[0])
            plt.ylabel(self.objective_keys[1])
            plt.tight_layout()
            img_path = path.replace('.json', '.png')
            plt.savefig(img_path)
        return points


def optimize_with_hybrid(houses: list, criteria: dict, generations: int = 50, population_size: int = 20,
                         save_pareto_path: str | None = None, track: bool = False):
    """运行混合进化算法，可选地保存帕累托前沿数据/图并返回超体积历史"""
    optimizer = EvolutionaryOptimizer(criteria)
    result = optimizer.optimize_hybrid(houses, generations, population_size, track=track)
    if track:
        front, history = result
    else:
        front, history = result, []
    if save_pareto_path:
        optimizer.export_front_points(front, save_pareto_path)
    return (front, history) if track else front


def rank_by_pareto_layers(houses: list, criteria: dict, weights: dict, top_n: int = 10) -> list:
    """按照帕累托层级进行排序, 每层内部按加权得分排序"""
    optimizer = EvolutionaryOptimizer(criteria)
    remaining = houses.copy()
    ranked_list = []
    while remaining and len(ranked_list) < top_n:
        front = optimizer.find_pareto_front(remaining)
        scored_front = rank_properties(front, criteria, weights)
        for house, _ in scored_front:
            ranked_list.append(house)
            if len(ranked_list) >= top_n:
                break
        remaining = [h for h in remaining if h not in front]
    return ranked_list

