from __future__ import annotations
from typing import List, Dict, Optional

from industrial_ml.preference_manager import PreferenceManager
import random
from collections import deque
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class RecommenderModel:
    """Base recommender interface."""

    def train_user(
            self,
            user_id: int,
            env,
            pref_manager: PreferenceManager | None = None,
    ) -> None:
        """Optional user-specific training step."""
        pass

    def recommend(self, user_id: int, top_k: int = 10) -> List[int]:
        raise NotImplementedError

    def observe(self, user_id: int, item_id: int, rating: float) -> None:
        pass


class ExperiencePool:
    """Shared memory storing Pareto-optimal experiences with preference info."""

    def __init__(self, capacity: int = 1000, quality_threshold: float | None = None):
        self.capacity = capacity
        self.quality_threshold = quality_threshold
        # original pareto solution buffer
        self.buffer: list[dict] = []
        # record how often each solution is sampled (for least-used eviction)
        self._usage: dict[int, int] = {}
        # new experience entries storing preference vector and policy snapshot
        self.entries: list[dict] = []

    @staticmethod
    def _dominates(a: list[float], b: list[float]) -> bool:
        """Return True if objective vector ``a`` dominates ``b`` (maximization)."""
        return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

    def _crowding_distance(self, entries: list[dict]) -> dict:
        dist = {id(e): 0.0 for e in entries}
        if not entries:
            return dist
        num_obj = len(entries[0]["objectives"])
        for m in range(num_obj):
            entries.sort(key=lambda x: x["objectives"][m])
            dist[id(entries[0])] = float("inf")
            dist[id(entries[-1])] = float("inf")
            min_v = entries[0]["objectives"][m]
            max_v = entries[-1]["objectives"][m]
            if max_v == min_v:
                continue
            for i in range(1, len(entries) - 1):
                prev_v = entries[i - 1]["objectives"][m]
                next_v = entries[i + 1]["objectives"][m]
                dist[id(entries[i])] += (next_v - prev_v) / (max_v - min_v)
        return dist

    def add(self, solution: dict, objectives: list[float], labels: dict | None = None,
            priority: float | None = None) -> None:
        score = sum(objectives)
        if self.quality_threshold is not None and score < self.quality_threshold:
            return
        entry = {
            "solution": solution,
            "objectives": objectives,
            "labels": labels or {},
            "timestamp": time.time(),
            "priority": priority if priority is not None else score,
        }
        for e in list(self.buffer):
            if self._dominates(e["objectives"], objectives):
                return
            if self._dominates(objectives, e["objectives"]):
                self.buffer.remove(e)
        self.buffer.append(entry)
        self._usage[id(entry)] = 0
        if len(self.buffer) > self.capacity:
            dist = self._crowding_distance(self.buffer)
            if dist:
                min_d = min(dist.values())
                candidates = [e for e in self.buffer if dist.get(id(e), 0.0) == min_d]
                candidates.sort(key=lambda x: (self._usage.get(id(x), 0), x.get("timestamp", 0.0)))
                victim = candidates[0]
            else:
                victim = min(self.buffer, key=lambda x: (self._usage.get(id(x), 0), x.get("timestamp", 0.0)))
            self.buffer.remove(victim)
            self._usage.pop(id(victim), None)

    def sample(self, n: int) -> list[dict]:
        if not self.buffer:
            return []
        n = min(n, len(self.buffer))
        weights = [max(0.0, e.get("priority", 0.0)) for e in self.buffer]
        if any(w > 0 for w in weights):
            # weighted random sampling without replacement
            pool = list(self.buffer)
            chosen = []
            w = weights[:]
            for _ in range(n):
                if not pool:
                    break
                total = sum(w)
                if total <= 0:
                    idx = random.randrange(len(pool))
                else:
                    r = random.random() * total
                    accum = 0.0
                    idx = 0
                    for i, weight in enumerate(w):
                        accum += weight
                        if r <= accum:
                            idx = i
                            break
                chosen.append(pool.pop(idx))
                w.pop(idx)
        else:
            chosen = random.sample(self.buffer, n)
        for e in chosen:
            self._usage[id(e)] = self._usage.get(id(e), 0) + 1
        return chosen

    def top_solutions(self, weights: List[float], m: int) -> List[dict]:
        """Return up to ``m`` solutions ranked by weighted objective value."""
        if not self.buffer:
            return []
        scored = []
        for entry in self.buffer:
            score = sum(w * o for w, o in zip(weights, entry["objectives"]))
            scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_entries = [e for _, e in scored[:m]]
        for e in top_entries:
            self._usage[id(e)] = self._usage.get(id(e), 0) + 1
        return [e["solution"] for e in top_entries]

    # --- new coop-hybrid extensions ---
    def add_experience(self, pref_vector, pareto_solution, policy_state_dict,
                       score: float | int | None = None,
                       priority: float | None = None) -> None:
        """Store preference vector, solution and policy parameters.

        Parameters
        ----------
        pref_vector : sequence | dict
            User preference vector at time of experience.
        pareto_solution : dict
            Pareto optimal solution associated with the policy snapshot.
        policy_state_dict : dict
            State dict of the policy network.
        score : float | int | None, optional
            Quality score or training step indicator of the policy.  Used
            for tie‑breaking when retrieving experiences.
        """
        entry = {
            "pref": pref_vector.copy() if hasattr(pref_vector, "copy") else pref_vector,
            "solution": pareto_solution,
            "policy_state": {
                k: v.clone() if hasattr(v, "clone") else v
                for k, v in policy_state_dict.items()
            } if hasattr(policy_state_dict, "items") else policy_state_dict,
            "timestamp": time.time(),
            "score": score,
            "priority": priority if priority is not None
            else (float(score) if score is not None else 0.0),
        }
        self.entries.append(entry)
        if len(self.entries) > self.capacity:
            self.entries.pop(0)

    def get_closest_experience(self, pref_vector):
        """Return entry with highest cosine similarity to ``pref_vector``."""
        if not self.entries:
            return None
        import math
        target = [float(x) for x in pref_vector]
        norm_target = math.sqrt(sum(a * a for a in target))
        best_sim = -1.0
        best_metric = -float("inf")
        best_entry = None
        for entry in self.entries:
            pv = [float(x) for x in entry["pref"]]
            dot = sum(a * b for a, b in zip(target, pv))
            norm_pv = math.sqrt(sum(a * a for a in pv))
            sim = float(dot / ((norm_target * norm_pv) + 1e-8))
            metric = entry.get("score")
            if metric is None:
                metric = entry.get("timestamp", 0.0)
            if sim > best_sim or (abs(sim - best_sim) <= 1e-8 and metric > best_metric):
                best_sim = sim
                best_metric = metric
                best_entry = entry
        if best_entry is not None:
            self._usage[id(best_entry)] = self._usage.get(id(best_entry), 0) + 1
        return best_entry

    def __len__(self) -> int:
        return len(self.buffer)


class NSGARecommender(RecommenderModel):
    """Simplified evolutionary recommender with optional experience pool."""

    def __init__(self, train, movies, pool: ExperiencePool | None = None,
                 pref_manager: PreferenceManager | None = None,
                 elite_capacity: int = 20,
                 rating_predictor: "BPRRecommender | None" = None):
        self.train = train
        self.movies = movies
        self.popularity = self._compute_popularity()
        self.pool = pool
        self.pref_manager = pref_manager
        self.elite_capacity = elite_capacity
        self.rating_predictor = rating_predictor
        # store tuples of (movie_id, [score, novelty])
        self.elite_set: list[tuple[int, list[float]]] = []

    def _compute_popularity(self):
        from collections import Counter
        c = Counter()
        for items in self.train.values():
            for _, m, _, _ in items:
                c[m] += 1
        return c

    @staticmethod
    def _pareto_front(pairs: list[tuple[int, list[float]]]) -> list[tuple[int, list[float]]]:
        """Return non-dominated items based on objective vectors."""
        front = []
        for p in pairs:
            dominated = False
            for q in pairs:
                if p is q:
                    continue
                if all(x <= y for x, y in zip(p[1], q[1])) and any(x < y for x, y in zip(p[1], q[1])):
                    dominated = True
                    break
            if not dominated:
                front.append(p)
        return front

    @staticmethod
    def _crowding_distance(objs: list[list[float]]) -> list[float]:
        dist = [0.0 for _ in objs]
        if not objs:
            return dist
        num_obj = len(objs[0])
        idxs = list(range(len(objs)))
        for m in range(num_obj):
            idxs.sort(key=lambda i: objs[i][m])
            dist[idxs[0]] = float('inf')
            dist[idxs[-1]] = float('inf')
            min_v = objs[idxs[0]][m]
            max_v = objs[idxs[-1]][m]
            if max_v == min_v:
                continue
            for j in range(1, len(objs) - 1):
                prev_v = objs[idxs[j - 1]][m]
                next_v = objs[idxs[j + 1]][m]
                dist[idxs[j]] += (next_v - prev_v) / (max_v - min_v)
        return dist

    def _update_elites(self, scored: list[tuple[int, float, float]]) -> None:
        pairs = [(m, [s, n]) for m, s, n in scored]
        combined = {m: obj for m, obj in self.elite_set}
        for m, obj in pairs:
            combined[m] = obj
        # compute front
        all_pairs = [(m, obj) for m, obj in combined.items()]
        front = self._pareto_front(all_pairs)
        # prune by crowding distance
        objs = [obj for _, obj in front]
        dist = self._crowding_distance(objs)
        sorted_front = [pair for _, pair in sorted(zip(dist, front), key=lambda x: x[0], reverse=True)]
        self.elite_set = sorted_front[: self.elite_capacity]

    def recommend(self, user_id: int, top_k: int = 10, seed_count: int = 5,
                  mutate_seeds: bool = False, rl: "RLRecommender | None" = None) -> List[int]:
        print(f"[NSGA-II  ] User {user_id:>4} | Start evolutionary ranking")
        # Compute simple pareto front between rating and novelty
        history = {m for _, m, _, _ in self.train.get(user_id, [])}
        prefs = self.pref_manager.get_preferences(user_id) if self.pref_manager else {}
        w_score = prefs.get("score_weight", 1.0)
        w_novel = prefs.get("novelty_weight", 1.0)

        unseen = [m for m in self.movies if m not in history]
        seeds: List[int] = []
        if rl is not None:
            for mid in rl.generate_topk(user_id, seed_count):
                if mid not in history and mid not in seeds:
                    seeds.append(mid)
        if self.pool and len(self.pool) > 0:
            weights = [w_score, w_novel]
            for sol in self.pool.top_solutions(weights, seed_count):
                mid = sol.get("movie_id")
                if mid not in history and mid not in seeds:
                    seeds.append(mid)
        if mutate_seeds:
            for i, mid in enumerate(list(seeds)):
                if random.random() < 0.3 and unseen:
                    alt = random.choice(unseen)
                    if alt not in seeds:
                        seeds[i] = alt
        candidates = seeds + [m for m in unseen if m not in seeds]
        # include elite solutions from previous calls
        for mid, _ in self.elite_set:
            if mid not in history and mid not in candidates:
                candidates.append(mid)
        if self.pool and len(self.pool) > 0:
            extra = [e["solution"]["movie_id"] for e in self.pool.sample(min(50, len(self.pool))) if
                     e["solution"]["movie_id"] not in history]
            for m in extra:
                if m not in candidates:
                    candidates.append(m)
        scored = []
        for idx, m in enumerate(candidates, start=1):
            pop = self.popularity.get(m, 1)
            if self.rating_predictor is not None:
                pred = self.rating_predictor.predict(user_id, m)
                pred = (pred - self.rating_predictor.mean_rating) / (
                        self.rating_predictor.std_rating or 1.0)
            else:
                pred = random.random()
            score = pred * w_score
            novelty = (1.0 / (1 + pop)) * w_novel
            scored.append((m, score, novelty))
            if (idx % 50 == 0) or idx == len(candidates):
                print(f"[NSGA-II  ] User {user_id:>4} | Scored {idx}/{len(candidates)}")
        # naive pareto: sort by score desc and popularity asc
        scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
        recs = [m for m, _, _ in scored[:top_k]]
        if self.pool is not None:
            for m in recs:
                pop = self.popularity.get(m, 1)
                if self.rating_predictor is not None:
                    rp = self.rating_predictor.predict(user_id, m)
                    rp = (rp - self.rating_predictor.mean_rating) / (
                            self.rating_predictor.std_rating or 1.0)
                else:
                    rp = 1.0
                self.pool.add({"movie_id": m}, [rp, 1.0 / (1 + pop)], {"source": "nsga"})
        # update elite set with current scored individuals
        self._update_elites(scored)
        print(f"[NSGA-II  ] User {user_id:>4} | Recommendation ready")
        return recs


class RNSGAIIIRecommender(NSGARecommender):
    """Simple yet more complete R-NSGA-III style recommender."""

    def __init__(self, train, movies, pool: ExperiencePool | None = None,
                 pref_manager: PreferenceManager | None = None,
                 elite_capacity: int = 20, ref_points: List[tuple[float, float]] | None = None,
                 population_size: int = 40, generations: int = 5,
                 rating_predictor: "BPRRecommender | None" = None):
        super().__init__(
            train,
            movies,
            pool=pool,
            pref_manager=pref_manager,
            elite_capacity=elite_capacity,
            rating_predictor=rating_predictor,
        )
        if ref_points is None:
            self.reference_points = [(i / 10.0, 1.0 - i / 10.0) for i in range(11)]
        else:
            self.reference_points = ref_points
        self.population_size = population_size
        self.generations = generations

    @staticmethod
    def _non_dominated_sort(objs: List[List[float]]) -> List[List[int]]:
        fronts: List[List[int]] = []
        S: List[List[int]] = [[] for _ in objs]
        n = [0 for _ in objs]
        for p, op in enumerate(objs):
            for q, oq in enumerate(objs):
                if p == q:
                    continue
                if all(x >= y for x, y in zip(op, oq)) and any(x > y for x, y in zip(op, oq)):
                    S[p].append(q)
                elif all(x <= y for x, y in zip(op, oq)) and any(x < y for x, y in zip(op, oq)):
                    n[p] += 1
        first_front = [i for i, c in enumerate(n) if c == 0]
        fronts.append(first_front)
        i = 0
        while i < len(fronts) and fronts[i]:
            next_front: List[int] = []
            for p in fronts[i]:
                for q in S[p]:
                    n[q] -= 1
                    if n[q] == 0:
                        next_front.append(q)
            if next_front:
                fronts.append(next_front)
            i += 1
        return fronts

    def _ref_distance(self, obj: List[float], ref: tuple[float, float]) -> float:
        rx, ry = ref
        norm = (rx ** 2 + ry ** 2) ** 0.5 or 1.0
        ux, uy = rx / norm, ry / norm
        d1 = obj[0] * ux + obj[1] * uy
        projx, projy = d1 * ux, d1 * uy
        dx, dy = obj[0] - projx, obj[1] - projy
        return (dx ** 2 + dy ** 2) ** 0.5

    def _select_by_reference(self, front: List[int], objs: List[List[float]], k: int) -> List[int]:
        dists = []
        for idx in front:
            obj = objs[idx]
            dist = min(self._ref_distance(obj, rp) for rp in self.reference_points)
            dists.append((dist, idx))
        dists.sort(key=lambda x: x[0])
        return [idx for _, idx in dists[:k]]

    def _evaluate_obj(self, movie_id: int, w_score: float, w_novel: float) -> List[float]:
        pop = self.popularity.get(movie_id, 1)
        if self.rating_predictor is not None:
            pred = self.rating_predictor.predict(0, movie_id)
            pred = (pred - self.rating_predictor.mean_rating) / (
                    self.rating_predictor.std_rating or 1.0)
        else:
            pred = random.random()
        rating = pred * w_score
        novelty = (1.0 / (1 + pop)) * w_novel
        return [rating, novelty]

    def _initialize_population(self, candidates: List[int]) -> List[int]:
        if not candidates:
            return []
        return random.sample(candidates, min(self.population_size, len(candidates)))

    def recommend(self, user_id: int, top_k: int = 10) -> List[int]:
        print(f"[R-NSGA-III] User {user_id:>4} | Start evolutionary ranking")
        history = {m for _, m, _, _ in self.train.get(user_id, [])}
        prefs = self.pref_manager.get_preferences(user_id) if self.pref_manager else {}
        w_score = prefs.get("score_weight", 1.0)
        w_novel = prefs.get("novelty_weight", 1.0)

        candidates = [m for m in self.movies if m not in history]
        if not candidates:
            candidates = list(self.movies.keys())

        population = self._initialize_population(candidates)

        for _ in range(self.generations):
            objs = [self._evaluate_obj(m, w_score, w_novel) for m in population]
            fronts = self._non_dominated_sort(objs)
            new_pop: List[int] = []
            for front in fronts:
                if len(new_pop) + len(front) <= self.population_size:
                    new_pop.extend(population[i] for i in front)
                else:
                    remain = self.population_size - len(new_pop)
                    chosen = self._select_by_reference(front, objs, remain)
                    new_pop.extend(population[i] for i in chosen)
                    break
            while len(new_pop) < self.population_size and candidates:
                new_pop.append(random.choice(candidates))
            population = new_pop

        objs = [self._evaluate_obj(m, w_score, w_novel) for m in population]
        fronts = self._non_dominated_sort(objs)
        recs: List[int] = []
        for front in fronts:
            if len(recs) + len(front) <= top_k:
                recs.extend(population[i] for i in front)
            else:
                remain = top_k - len(recs)
                chosen = self._select_by_reference(front, objs, remain)
                recs.extend(population[i] for i in chosen)
                break

        if self.pref_manager:
            total = w_score + w_novel
            rp = (w_score / total if total else 0.5, w_novel / total if total else 0.5)
            if rp not in self.reference_points:
                self.reference_points.append(rp)
                if len(self.reference_points) > 20:
                    self.reference_points.pop(0)

        if self.pool is not None:
            for m in recs:
                pop = self.popularity.get(m, 1)
                if self.rating_predictor is not None:
                    rp = self.rating_predictor.predict(user_id, m)
                    rp = (rp - self.rating_predictor.mean_rating) / (
                            self.rating_predictor.std_rating or 1.0)
                else:
                    rp = 1.0
                self.pool.add({"movie_id": m}, [rp, 1.0 / (1 + pop)], {"source": "rnsga3"})

        scored = [(m, obj[0], -self.popularity.get(m, 1)) for m, obj in zip(population, objs)]
        self._update_elites(scored)
        print(f"[R-NSGA-III] User {user_id:>4} | Recommendation ready")
        return recs


class DQN(nn.Module):
    def __init__(self, state_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)


class PrioritizedReplayBuffer:
    """Replay buffer with priority sampling."""

    def __init__(self, capacity: int = 10000, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer: list = []
        self.priorities: list[float] = []
        self.pos = 0

    def push(self, *transition):
        max_prio = max(self.priorities, default=1.0)
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(max_prio)
        else:
            self.buffer[self.pos] = transition
            self.priorities[self.pos] = max_prio
            self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4):
        prios = torch.tensor(self.priorities, dtype=torch.float)
        probs = prios.pow(self.alpha)
        probs /= probs.sum()
        indices = torch.multinomial(probs, batch_size, replacement=False)
        batch = [self.buffer[i] for i in indices.tolist()]
        state, action, reward, next_state, done = zip(*batch)
        data = (
            torch.stack(state),
            torch.tensor(action, dtype=torch.long),
            torch.tensor(reward, dtype=torch.float),
            torch.stack(next_state),
            torch.tensor(done, dtype=torch.float),
        )
        weights = (len(self.buffer) * probs[indices]).pow(-beta)
        weights /= weights.max()
        return data, indices, weights

    def update_priorities(self, indices, priorities):
        for idx, prio in zip(indices, priorities):
            self.priorities[int(idx)] = float(prio) + 1e-6

    def __len__(self):
        return len(self.buffer)


class RLRecommender(RecommenderModel):
    """DQN based recommender with optional GNN module."""

    def __init__(self, train, movies, feature_dim: int = 20, device=None,
                 pool: ExperiencePool | None = None,
                 pref_manager: PreferenceManager | None = None,
                 use_gnn: bool = False,
                 rating_predictor: "BPRRecommender | None" = None,
                 weight_perturb_interval: int = 50,
                 perturb_amount: float = 0.05,
                 recovery_rate: float = 0.1,
                 memory_capacity: int = 10000,
                 pr_alpha: float = 0.6,
                 pr_beta: float = 0.4,
                 lr: float = 1e-3,
                 gamma: float = 0.9,
                 epsilon_decay: float = 0.995,
                 epsilon_end: float = 0.1,
                 batch_size: int = 32,
                 target_update_freq: int = 1):
        self.train = train
        self.movies = movies
        self.feature_dim = feature_dim
        self.device = device or torch.device("cpu")
        self.policy = DQN(feature_dim).to(self.device)
        self.target = DQN(feature_dim).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.memory = PrioritizedReplayBuffer(memory_capacity, pr_alpha)
        self.pr_beta = pr_beta
        self.batch_size = batch_size
        self.pool = pool
        self.pref_manager = pref_manager
        self.rating_predictor = rating_predictor
        self.popularity = self._compute_popularity()
        self.gamma = gamma
        self.epsilon = 1.0
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        # --- preference weights ---
        self.pref_vector = None
        self.rating_weight = 1.0
        self.novelty_weight = 0.0
        self.base_rating_weight = self.rating_weight
        self.base_novelty_weight = self.novelty_weight
        self.weight_perturb_interval = weight_perturb_interval
        self.perturb_amount = perturb_amount
        self.recovery_rate = recovery_rate
        self.target_update_freq = target_update_freq
        self._step = 0
        self.last_loss: float | None = None
        # --- optional gnn encoder ---
        self.use_gnn = use_gnn
        self.gnn_model = None
        self.gnn_embeddings = None
        self._movie_id_map: dict[int, int] | None = None
        if self.use_gnn:
            try:
                from industrial_music.gnn import GraphRecGNN
                user_count = max(self.train.keys()) + 1 if self.train else 0
                movie_ids = sorted(self.movies.keys())
                self._movie_id_map = {m: i for i, m in enumerate(movie_ids)}
                edges: list[list[int]] = []
                for u, items in self.train.items():
                    for _, m, _, _ in items:
                        if m in self._movie_id_map:
                            v = user_count + self._movie_id_map[m]
                            edges.append([u, v])
                            edges.append([v, u])
                edge_index = (
                    torch.tensor(edges, dtype=torch.long).t().contiguous()
                    if edges else torch.empty((2, 0), dtype=torch.long)
                )
                num_nodes = user_count + len(movie_ids)
                x = torch.eye(num_nodes, dtype=torch.float)
                self.gnn_model = GraphRecGNN(num_nodes, self.feature_dim).to(self.device)
                with torch.no_grad():
                    emb = self.gnn_model(x.to(self.device), edge_index.to(self.device))
                self.gnn_embeddings = emb[user_count:]
            except Exception:
                self.gnn_model = None
                self.gnn_embeddings = None

    def _compute_popularity(self) -> dict[int, int]:
        from collections import Counter
        c = Counter()
        for items in self.train.values():
            for _, m, _, _ in items:
                c[m] += 1
        return c

    def _feature(self, movie_id: int):
        if self.use_gnn and self.gnn_model is not None and self.gnn_embeddings is not None:
            if self._movie_id_map is not None and movie_id in self._movie_id_map:
                idx = self._movie_id_map[movie_id]
                if idx < self.gnn_embeddings.size(0):
                    return self.gnn_embeddings[idx]
        genres = self.movies[movie_id]['genres']
        vec = torch.zeros(self.feature_dim)
        for g in genres:
            idx = hash(g) % self.feature_dim
            vec[idx] = 1.0
        return vec

    # -------- preference handling --------
    def update_preference(self, pref_vector):
        """Update internal weights according to ``pref_vector``."""
        changed = pref_vector != self.pref_vector
        self.pref_vector = pref_vector
        if isinstance(pref_vector, dict):
            self.rating_weight = pref_vector.get("rating_weight", self.rating_weight)
            self.novelty_weight = pref_vector.get("novelty_weight", self.novelty_weight)
        else:
            if len(pref_vector) > 0:
                self.rating_weight = pref_vector[0]
            if len(pref_vector) > 1:
                self.novelty_weight = pref_vector[1]
        if changed:
            self.base_rating_weight = self.rating_weight
            self.base_novelty_weight = self.novelty_weight

    def compute_reward(self, rating_reward: float, novelty_reward: float) -> float:
        """Combine multiple objective rewards by current weights."""
        return float(self.rating_weight * rating_reward + self.novelty_weight * novelty_reward)

    # -------- weight scheduling --------
    def _perturb_weights(self) -> None:
        import random
        dr = 1.0 + random.uniform(-self.perturb_amount, self.perturb_amount)
        dn = 1.0 + random.uniform(-self.perturb_amount, self.perturb_amount)
        self.rating_weight = self.base_rating_weight * dr
        self.novelty_weight = self.base_novelty_weight * dn

    def _recover_weights(self) -> None:
        self.rating_weight += self.recovery_rate * (self.base_rating_weight - self.rating_weight)
        self.novelty_weight += self.recovery_rate * (self.base_novelty_weight - self.novelty_weight)

    def load_policy(self, state_dict) -> None:
        """Load parameters into policy and target networks."""
        self.policy.load_state_dict(state_dict)
        if self.target is not None:
            self.target.load_state_dict(state_dict)

    def _train_step(self) -> None:
        if len(self.memory) < self.batch_size:
            return
        sample, indices, weights = self.memory.sample(self.batch_size, beta=self.pr_beta)
        states, actions, rewards, next_states, dones = sample
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        weights = weights.to(self.device)

        q_values = self.policy(states).gather(1, actions.unsqueeze(1)).squeeze()
        with torch.no_grad():
            next_q = self.target(next_states).max(1)[0]
            target = rewards + (1 - dones) * self.gamma * next_q
        td_errors = target - q_values
        loss = (weights * td_errors.pow(2)).mean()
        self.last_loss = float(loss.item())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._step += 1
        if self._step % self.target_update_freq == 0:
            self.target.load_state_dict(self.policy.state_dict())
        self.memory.update_priorities(indices.tolist(), td_errors.abs().detach().cpu().tolist())

    def generate_recommendation(self):
        """Placeholder: generate a recommendation using current policy."""
        # pick the movie with highest predicted Q among all
        candidates = list(self.movies.keys())
        scores = []
        for m in candidates:
            feat = self._feature(m).to(self.device)
            with torch.no_grad():
                q = self.policy(feat.unsqueeze(0))[0, 1].item()
            scores.append((m, q))
        scores.sort(key=lambda x: x[1], reverse=True)
        return {"movie_id": scores[0][0]} if scores else None

    def generate_topk(self, user_id: int, k: int) -> List[int]:
        """Return ``k`` movies with the highest predicted Q-values."""
        history = {m for _, m, _, _ in self.train.get(user_id, [])}
        candidates = [m for m in self.movies if m not in history]
        if self.pool and len(self.pool) > 0:
            extra = [
                e["solution"]["movie_id"]
                for e in self.pool.sample(min(50, len(self.pool)))
                if e["solution"]["movie_id"] not in history
            ]
            candidates = list(set(candidates + extra))
        scores = []
        for m in candidates:
            feat = self._feature(m).to(self.device)
            with torch.no_grad():
                q = self.policy(feat.unsqueeze(0))[0, 1].item()
            scores.append((m, q))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [m for m, _ in scores[:k]]

    def observe(self, user_id: int, item_id: int, rating: float,
                prefs: dict | None = None) -> None:
        """Store interaction with optional preference-based reward scaling."""
        reward = rating / 5.0
        if prefs is not None:
            reward *= prefs.get("rating_weight", 1.0)
        state = self._feature(item_id).to(self.device)
        self.memory.push(state, 1, reward, state, 1.0)
        self._train_step()
        if self.pool is not None:
            pop = self.popularity.get(item_id, 1) if hasattr(self, "popularity") else 1
            if self.rating_predictor is not None:
                rp = self.rating_predictor.predict(user_id, item_id)
                rp = (rp - self.rating_predictor.mean_rating) / (
                        self.rating_predictor.std_rating or 1.0)
            else:
                rp = rating / 5.0
            self.pool.add({"movie_id": item_id}, [rp, 1.0 / (1 + pop)], {"user": user_id})

    def train_user(self, user_id: int, env, pref_manager: PreferenceManager | None = None) -> None:
        """Interact with ``env`` using an epsilon-greedy policy."""
        state = env.reset(user_id)
        prefs = pref_manager.get_preferences(user_id) if pref_manager else {}
        self.update_preference(prefs)
        if state is None:
            print(f"[RL       ] User {user_id:>4} | No training data")
            return
        print(f"[RL       ] User {user_id:>4} | Start interactive training")
        step = 0
        done = False
        while not done and state is not None:
            if step > 0 and self.weight_perturb_interval and step % self.weight_perturb_interval == 0:
                self._perturb_weights()
            feat = self._feature(state["movie_id"]).to(self.device)
            if torch.rand(1).item() < self.epsilon:
                action = torch.randint(0, 2, (1,)).item()
            else:
                with torch.no_grad():
                    qv = self.policy(feat.unsqueeze(0))[0]
                    action = int(torch.argmax(qv).item())
            next_state, (r_rating, r_novel), done, _ = env.step(action)
            reward = self.compute_reward(r_rating / 5.0, r_novel) if action == 1 else 0.0
            next_feat = (
                self._feature(next_state["movie_id"]).to(self.device)
                if next_state is not None
                else torch.zeros_like(feat)
            )
            self.memory.push(feat.detach(), action, reward, next_feat.detach(), float(done))
            self._train_step()
            if action == 1 and self.pool is not None:
                pop = self.popularity.get(state["movie_id"], 1)
                if self.rating_predictor is not None:
                    rp = self.rating_predictor.predict(user_id, state["movie_id"])
                    rp = (rp - self.rating_predictor.mean_rating) / (
                            self.rating_predictor.std_rating or 1.0)
                else:
                    rp = reward
                self.pool.add({"movie_id": state["movie_id"]}, [rp, 1.0 / (1 + pop)], {"user": user_id})
            state = next_state
            step += 1
            self._recover_weights()
            if (step % 10 == 0) or done:
                print(f"[RL       ] User {user_id:>4} | Processed {step}")
        if self.pool and len(self.pool) > 0:
            weights = [1.0 for _ in self.pool.buffer[0]["objectives"]] if self.pool.buffer else [1.0, 1.0]
            elites = self.pool.top_solutions(weights, min(10, len(self.pool)))
            for sol in elites:
                m = sol.get("movie_id")
                feat = self._feature(m).to(self.device)
                self.memory.push(feat, 1, 1.0, feat, 1.0)
                self._train_step()
            remaining = min(20, len(self.pool)) - len(elites)
            if remaining > 0:
                for e in self.pool.sample(remaining):
                    m = e["solution"]["movie_id"]
                    r = e["objectives"][0]
                    feat = self._feature(m).to(self.device)
                    self.memory.push(feat, 1, r / 5.0, feat, 1.0)
                    self._train_step()
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def recommend(self, user_id: int, top_k: int = 10) -> List[int]:
        history = {m for _, m, _, _ in self.train.get(user_id, [])}
        candidates = [m for m in self.movies if m not in history]
        if self.pool and len(self.pool) > 0:
            extra = [e["solution"]["movie_id"] for e in self.pool.sample(min(50, len(self.pool))) if
                     e["solution"]["movie_id"] not in history]
            candidates = list(set(candidates + extra))
        print(f"[RL       ] User {user_id:>4} | Ranking {len(candidates)} candidates")
        scores = []
        for idx, m in enumerate(candidates, start=1):
            state = self._feature(m).to(self.device)
            with torch.no_grad():
                q = self.policy(state.unsqueeze(0))[0, 1].item()
            scores.append((m, q))
            if (idx % 50 == 0) or idx == len(candidates):
                print(f"[RL       ] User {user_id:>4} | Ranked {idx}/{len(candidates)}")
        scores.sort(key=lambda x: x[1], reverse=True)
        recs = [m for m, _ in scores[:top_k]]
        if self.pool is not None:
            for m in recs:
                pop = self.popularity.get(m, 1)
                if self.rating_predictor is not None:
                    rp = self.rating_predictor.predict(user_id, m)
                    rp = (rp - self.rating_predictor.mean_rating) / (
                            self.rating_predictor.std_rating or 1.0)
                else:
                    rp = 1.0
                self.pool.add({"movie_id": m}, [rp, 1.0 / (1 + pop)], {"source": "rl"})
        print(f"[RL       ] User {user_id:>4} | Recommendation ready")
        return recs


class HybridRecommender(RecommenderModel):
    """Cooperative hybrid of NSGA and RL."""

    def __init__(self, train, movies, pref_manager: PreferenceManager | None = None,
                 rating_predictor: "BPRRecommender | None" = None):
        self.nsga = NSGARecommender(
            train,
            movies,
            pref_manager=pref_manager,
            rating_predictor=rating_predictor,
        )
        self.rl = RLRecommender(
            train,
            movies,
            pref_manager=pref_manager,
            rating_predictor=rating_predictor,
        )

    def train_user(self, user_id: int, env, pref_manager: PreferenceManager | None = None) -> None:
        self.rl.train_user(user_id, env, pref_manager)

    def recommend(self, user_id: int, top_k: int = 10) -> List[int]:
        print(f"[Hybrid   ] User {user_id:>4} | NSGA candidate search")
        candidates = self.nsga.recommend(user_id, top_k * 5, rl=self.rl)
        print(f"[Hybrid   ] User {user_id:>4} | RL ranking of {len(candidates)} candidates")
        scores = []
        for idx, m in enumerate(candidates, start=1):
            state = self.rl._feature(m).to(self.rl.device)
            with torch.no_grad():
                q = self.rl.policy(state.unsqueeze(0))[0, 1].item()
            scores.append((m, q))
            if (idx % 10 == 0) or idx == len(candidates):
                print(f"[Hybrid   ] User {user_id:>4} | Ranked {idx}/{len(candidates)}")
        scores.sort(key=lambda x: x[1], reverse=True)
        recs = [m for m, _ in scores[:top_k]]
        print(f"[Hybrid   ] User {user_id:>4} | Recommendation ready")
        return recs


class CoopHybridRecommender(RecommenderModel):
    """Hybrid recommender with preference and policy sharing."""

    def __init__(self, train, movies, pref_manager: PreferenceManager | None = None,
                 use_gnn: bool = False,
                 rating_predictor: "BPRRecommender | None" = None,
                 weight_perturb_interval: int = 50,
                 perturb_amount: float = 0.05,
                 recovery_rate: float = 0.1,
                 lr: float = 1e-4,
                 gamma: float = 0.8,
                 epsilon_decay: float = 0.995,
                 epsilon_end: float = 0.1,
                 batch_size: int = 16,
                 target_update_freq: int = 5):
        self.train = train
        self.movies = movies
        self.pool = ExperiencePool()
        self.pref_manager = pref_manager
        self.nsga = NSGARecommender(
            train,
            movies,
            pool=self.pool,
            pref_manager=pref_manager,
            rating_predictor=rating_predictor,
        )
        self.rl = RLRecommender(
            train,
            movies,
            pool=self.pool,
            pref_manager=pref_manager,
            rating_predictor=rating_predictor,
            use_gnn=use_gnn,
            weight_perturb_interval=weight_perturb_interval,
            perturb_amount=perturb_amount,
            recovery_rate=recovery_rate,
            lr=lr,
            gamma=gamma,
            epsilon_decay=epsilon_decay,
            epsilon_end=epsilon_end,
            batch_size=batch_size,
            target_update_freq=target_update_freq,
        )
        self.current_pref_vector = None
        self.warm_start_solution = None

    def _rl_update_from_memory(self) -> None:
        """Train RL policy using samples accumulated in ``self.rl.memory``."""
        if len(self.rl.memory) < self.rl.batch_size:
            return
        self.rl._train_step()

    def update_user_preference(self, new_pref_vector):
        if self.current_pref_vector is not None and new_pref_vector != self.current_pref_vector:
            last_solution = self.get_current_solution()
            last_state = self.rl.policy.state_dict()
            metric = self.rl.last_loss if getattr(self.rl, "last_loss", None) is not None else self.rl._step
            self.pool.add_experience(self.current_pref_vector, last_solution, last_state, score=metric)
        entry = self.pool.get_closest_experience(new_pref_vector)
        if entry is not None:
            self.rl.load_policy(entry["policy_state"])
            self.warm_start_solution = entry["solution"]
        else:
            self.warm_start_solution = None
        self.current_pref_vector = new_pref_vector
        self.rl.update_preference(new_pref_vector)

    def train_user(self, user_id: int, env, pref_manager: PreferenceManager | None = None) -> None:
        pm = pref_manager or self.pref_manager
        if pm is not None:
            prefs = pm.get_preferences(user_id)
            if self.current_pref_vector is None or prefs != self.current_pref_vector:
                self.update_user_preference(prefs)
        self.rl.train_user(user_id, env, pm)

    def recommend(self, user_id: int, top_k: int = 10) -> List[int]:
        pm = self.pref_manager
        if pm is not None:
            prefs = pm.get_preferences(user_id)
            if self.current_pref_vector is None or prefs != self.current_pref_vector:
                self.update_user_preference(prefs)
        print(f"[CoopHybrid] User {user_id:>4} | NSGA candidate search")
        candidates = self.nsga.recommend(user_id, top_k * 5, rl=self.rl)
        print(f"[CoopHybrid] User {user_id:>4} | RL ranking of {len(candidates)} candidates")
        scores = []
        for idx, m in enumerate(candidates, start=1):
            state = self.rl._feature(m).to(self.rl.device)
            with torch.no_grad():
                q = self.rl.policy(state.unsqueeze(0))[0, 1].item()
            scores.append((m, q))
            if (idx % 10 == 0) or idx == len(candidates):
                print(f"[CoopHybrid] User {user_id:>4} | Ranked {idx}/{len(candidates)}")
        scores.sort(key=lambda x: x[1], reverse=True)
        recs = [m for m, _ in scores[:top_k]]
        for m in recs:
            pop = self.rl.popularity.get(m, 1)
            if self.nsga.rating_predictor is not None:
                rp = self.nsga.rating_predictor.predict(user_id, m)
                rp = (rp - self.nsga.rating_predictor.mean_rating) / (
                        self.nsga.rating_predictor.std_rating or 1.0)
            else:
                rp = 1.0
            self.pool.add({"movie_id": m}, [rp, 1.0 / (1 + pop)], {"source": "coop"})
        print(f"[CoopHybrid] User {user_id:>4} | Recommendation ready")
        return recs

    def run_generation(self, population: Optional[list[dict]] = None,
                       max_generations: int = 10,
                       patience: int = 3) -> list[dict]:
        """Run a cooperative generation loop returning the final Pareto set."""
        pop = population or []
        best_front: list[list[float]] | None = None
        stagnation = 0
        for _ in range(max_generations):
            candidate = self.rl.generate_recommendation()
            if candidate is not None:
                pop.append(candidate)
            pop = self.optimize_with_nsga(pop)
            # insert elites into RL buffer with priority
            for mid, obj in self.nsga.elite_set:
                feat = self.rl._feature(mid).to(self.rl.device)
                self.rl.memory.push(feat, 1, (obj[0] / 5.0) * 1.5, feat, 1.0)
            self._rl_update_from_memory()
            current_front = [obj for _, obj in self.nsga.elite_set]
            if best_front is None:
                best_front = current_front
            else:
                improved = False
                for obj in current_front:
                    if any(ExperiencePool._dominates(obj, b) for b in best_front):
                        improved = True
                        break
                if improved:
                    best_front = current_front
                    stagnation = 0
                else:
                    stagnation += 1
                    if stagnation >= patience:
                        break
        return [m for m, _ in self.nsga.elite_set]

    def adaptive_preference_shift(self, new_pref_vector) -> None:
        """Adapt model to a new preference vector according to drift magnitude."""
        if self.current_pref_vector is None:
            self.update_user_preference(new_pref_vector)
            return
        import numpy as np
        old = np.array(self.current_pref_vector, dtype=float)
        new = np.array(new_pref_vector, dtype=float)
        diff = float(np.linalg.norm(old - new))
        self.update_user_preference(new_pref_vector)
        if diff < 0.2:  # minor drift
            top = self.pool.top_solutions(list(new_pref_vector), 5)
            for sol in top:
                mid = sol.get("movie_id")
                feat = self.rl._feature(mid).to(self.rl.device)
                self.rl.memory.push(feat, 1, 1.0, feat, 1.0)
            self._rl_update_from_memory()
        elif diff < 0.5:  # moderate drift
            for e in self.pool.sample(min(5, len(self.pool))):
                mid = e["solution"].get("movie_id")
                feat = self.rl._feature(mid).to(self.rl.device)
                self.rl.memory.push(feat, 1, e["objectives"][0] / 5.0, feat, 1.0)
            self._rl_update_from_memory()
        else:  # major drift
            self.pool.buffer.clear()
            self.pool.entries.clear()
            self.nsga = NSGARecommender(
                self.train,
                self.movies,
                pool=self.pool,
                pref_manager=self.pref_manager,
                rating_predictor=self.nsga.rating_predictor,
            )
            self.rl = RLRecommender(
                self.train,
                self.movies,
                pool=self.pool,
                pref_manager=self.pref_manager,
                rating_predictor=self.rl.rating_predictor,
                use_gnn=self.rl.use_gnn,
                weight_perturb_interval=self.rl.weight_perturb_interval,
                perturb_amount=self.rl.perturb_amount,
                recovery_rate=self.rl.recovery_rate,
            )

    def optimize_with_nsga(self, initial_population=None):
        pop = initial_population or []
        if self.warm_start_solution is not None:
            pop.append(self.warm_start_solution)
        return self.nsga.recommend(0, len(self.movies), rl=self.rl) if not pop else pop

    def get_current_solution(self):
        return self.rl.generate_recommendation()


class BPRRecommender(RecommenderModel):
    """Simple matrix factorization with BPR loss."""

    def __init__(self, train, movies, factors: int = 20, lr: float = 0.05,
                 reg: float = 0.01, epochs: int = 1):
        import numpy as np
        self.train = train
        self.movies = movies
        self.n_users = max(train.keys()) + 1 if train else 0
        self.n_items = len(movies)
        self.factors = factors
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.U = np.random.normal(scale=0.1, size=(self.n_users, factors))
        self.V = np.random.normal(scale=0.1, size=(self.n_items, factors))
        self.user_pos = {
            u: {m for _, m, _, _ in items} for u, items in self.train.items()
        }
        ratings = [r for items in self.train.values() for (_, _, r, _) in items]
        if ratings:
            import numpy as np
            self.mean_rating = float(np.mean(ratings))
            self.std_rating = float(np.std(ratings) + 1e-8)
        else:
            self.mean_rating = 0.0
            self.std_rating = 1.0
        self._train()

    def predict(self, user_id: int, movie_id: int) -> float:
        import numpy as np
        if user_id >= self.U.shape[0] or movie_id >= self.V.shape[0]:
            return self.mean_rating
        return float(np.dot(self.U[user_id], self.V[movie_id]))

    def _train(self):
        import numpy as np
        import random
        for _ in range(self.epochs):
            for u, pos_items in self.user_pos.items():
                if not pos_items:
                    continue
                pos = random.choice(list(pos_items))
                neg = random.randrange(self.n_items)
                while neg in pos_items:
                    neg = random.randrange(self.n_items)
                u_vec = self.U[u]
                i_vec = self.V[pos]
                j_vec = self.V[neg]
                x = np.dot(u_vec, i_vec - j_vec)
                sig = 1.0 / (1.0 + np.exp(-x))
                self.U[u] += self.lr * ((1 - sig) * (i_vec - j_vec) - self.reg * u_vec)
                self.V[pos] += self.lr * ((1 - sig) * u_vec - self.reg * i_vec)
                self.V[neg] += self.lr * ((sig - 1) * u_vec - self.reg * j_vec)

    def recommend(self, user_id: int, top_k: int = 10) -> List[int]:
        import numpy as np
        history = self.user_pos.get(user_id, set())
        if user_id >= self.U.shape[0]:
            return []
        scores = self.V @ self.U[user_id]
        ranking = np.argsort(-scores)
        recs = [m for m in ranking if m not in history][:top_k]
        return recs


class MOEADRecommender(RecommenderModel):
    """改进后的 MOEA/D‐style Recommender：同时利用用户历史偏好与电影新颖度做加权排序。"""

    def __init__(self, train, movies, feature_dim: int = 20, weight_samples: int = 5,
                 idx2item: dict[int, int] | None = None):
        """
        train: Dict[int, List[Tuple[user_id, movie_id, rating, timestamp]]]
        movies: Dict[movie_id, Dict[str, Any]]  # 其中包含 'genres': List[str]
        feature_dim: 用于 genre one-hot 编码的向量维度
        weight_samples: 随机权重组合的轮数
        idx2item: 可选的内部索引到原始 MovieID 的映射，用于保持 ID 一致
        """
        self.train = train
        self.movies = movies
        self.feature_dim = feature_dim
        self.weight_samples = weight_samples
        self.popularity = self._compute_popularity()
        self.idx2item = idx2item
        if weight_samples > 1:
            self.weight_vectors = [
                (i / (weight_samples - 1), 1.0 - i / (weight_samples - 1))
                for i in range(weight_samples)
            ]
        else:
            self.weight_vectors = [(1.0, 0.0)]
        self.global_best: tuple[int, float] | None = None

    def _compute_popularity(self) -> dict[int, int]:
        """统计每个 movie 在训练集中被出现的次数，用于计算新颖度 (novelty)。"""
        from collections import Counter

        c = Counter()
        for items in self.train.values():
            for _, m, _, _ in items:
                c[m] += 1
        return c

    def _feature(self, movie_id: int) -> torch.Tensor:
        """
        把 movie_id 对应的 genres 转成一个 feature_dim 维度的 one-hot 向量：
        对每个 genre 用 hash 后对 feature_dim 取模的方式放一位 1。
        """
        vec = torch.zeros(self.feature_dim)
        for g in self.movies[movie_id]['genres']:
            idx = hash(g) % self.feature_dim
            vec[idx] = 1.0
        # 如果一个 movie 没有任何 genre (异常情况)，返回全零
        return vec

    def _evaluate_obj(self, movie_id: int, user_profile: torch.Tensor) -> tuple[float, float]:
        pop = self.popularity.get(movie_id, 0)
        novelty = 1.0 / (1 + pop)
        movie_feat = self._feature(movie_id)
        if user_profile.sum() == 0 or movie_feat.sum() == 0:
            sim = 0.0
        else:
            sim = F.cosine_similarity(user_profile.unsqueeze(0), movie_feat.unsqueeze(0), dim=1).item()
        return sim, novelty

    def _best_for_weight(self, candidates: List[int], user_profile: torch.Tensor, weight: tuple[float, float]) -> tuple[
        int, float]:
        best_id = -1
        best_score = -float('inf')
        w_sim, w_nov = weight
        for m in candidates:
            sim, nov = self._evaluate_obj(m, user_profile)
            score = w_sim * sim + w_nov * nov
            if score > best_score:
                best_score = score
                best_id = m
        return best_id, best_score

    def recommend(self, user_id: int, top_k: int = 10) -> List[int]:
        # 1. 构造用户历史偏好向量 (user_profile)
        user_history = self.train.get(user_id, [])
        if user_history:
            # 汇总所有看过的电影的 feature，然后做平均
            feats = []
            for _, m, _, _ in user_history:
                feats.append(self._feature(m))
            user_profile = torch.stack(feats, dim=0).mean(dim=0)
        else:
            # 如果用户训练集中没有历史，user_profile 设为零向量
            user_profile = torch.zeros(self.feature_dim)

        # 2. 构造候选集：排除用户训练集中已经看过的电影
        history_set = {m for _, m, _, _ in user_history}
        candidates = [m for m in self.movies if m not in history_set]
        if not candidates:
            # 所有电影都在历史中，退化为对全体电影打分
            candidates = list(self.movies.keys())

        # 根据每个权重向量分别选择最优解
        chosen = []
        for w in self.weight_vectors:
            best_id, best_score = self._best_for_weight(candidates, user_profile, w)
            if best_id >= 0:
                chosen.append((best_id, best_score))
                if self.global_best is None or best_score > self.global_best[1]:
                    self.global_best = (best_id, best_score)

        # 汇总所有候选解并按平均得分排序
        unique_ids = list({cid for cid, _ in chosen})
        scored: List[tuple[int, float]] = []
        for m in unique_ids:
            sims, novs = self._evaluate_obj(m, user_profile)
            score = 0.0
            for w in self.weight_vectors:
                score += w[0] * sims + w[1] * novs
            scored.append((m, score / len(self.weight_vectors)))
        scored.sort(key=lambda x: x[1], reverse=True)
        recs = [m for m, _ in scored[:top_k]]

        if self.idx2item is not None:
            recs = [self.idx2item.get(m, m) for m in recs]

        return recs


class GBEARecommender(MOEADRecommender):
    """MOEA/D-GBEA style recommender with simple global-best archive."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_best: tuple[int, float] | None = None

    def recommend(self, user_id: int, top_k: int = 10) -> List[int]:
        user_history = self.train.get(user_id, [])
        if user_history:
            feats = [self._feature(m) for _, m, _, _ in user_history]
            user_profile = torch.stack(feats, dim=0).mean(dim=0)
        else:
            user_profile = torch.zeros(self.feature_dim)

        history_set = {m for _, m, _, _ in user_history}
        candidates = [m for m in self.movies if m not in history_set]
        if not candidates:
            candidates = list(self.movies.keys())

        chosen = []
        for w in self.weight_vectors:
            best_id, best_score = self._best_for_weight(candidates, user_profile, w)
            if best_id >= 0:
                chosen.append((best_id, best_score))
                if self.global_best is None or best_score > self.global_best[1]:
                    self.global_best = (best_id, best_score)
        if self.global_best is not None:
            chosen.append(self.global_best)

        unique_ids = list({cid for cid, _ in chosen})
        scored: List[tuple[int, float]] = []
        for m in unique_ids:
            sim, nov = self._evaluate_obj(m, user_profile)
            score = 0.0
            for w in self.weight_vectors:
                score += w[0] * sim + w[1] * nov
            scored.append((m, score / len(self.weight_vectors)))
        scored.sort(key=lambda x: x[1], reverse=True)
        recs = [m for m, _ in scored[:top_k]]
        if self.idx2item is not None:
            recs = [self.idx2item.get(m, m) for m in recs]
        return recs