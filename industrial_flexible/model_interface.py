from __future__ import annotations

"""Model definitions for the flexible job shop optimisation tasks.

This module mirrors the high level logic of :mod:`industrial_ml.model_interface`
and now provides a cooperative hybrid optimiser (``CoopHybrid``).  The
implementation is intentionally lightweight but showcases the key ideas of the
Coop-Hybrid approach: a population based genetic search that exchanges
information with a reinforcement learning (RL) agent.  The RL agent is realised
as a small deep neural network whose inputs include the current preference
weights.  Solutions discovered under one preference configuration are stored in
an experience pool and reused when preferences change.

The implementation here is deliberately simple so it can run in minimal test
environments while still demonstrating the required interactions.
"""

import random
from typing import Dict, List, Tuple

from industrial_flexible.preference_manager import PreferenceManager

import torch
import torch.nn as nn
import torch.optim as optim

from industrial_flexible.data_loader import Job
from industrial_flexible.environment import ScheduleEnvironment
from industrial_flexible.gnn import OperationGCN


def random_schedule(jobs: List[Job]) -> Dict[int, List[int]]:
    sched = {}
    for job in jobs:
        assigns = []
        for op in job.operations:
            machine, _ = random.choice(op.machines)
            assigns.append(machine)
        sched[job.job_id] = assigns
    return sched


class ExperiencePool:
    """Store schedules, policy snapshots and training samples."""

    def __init__(self, capacity: int = 50, sample_capacity: int = 200):
        self.capacity = capacity
        self.sample_capacity = sample_capacity
        self.entries: List[dict] = []
        self.samples: List[dict] = []

    def add(self, pref_vector, schedule, policy_state, score):
        entry = {
            "pref": list(pref_vector),
            "schedule": schedule,
            "score": score,
            "policy_state": {k: v.clone() for k, v in policy_state.items()},
        }
        self.entries.append(entry)
        if len(self.entries) > self.capacity:
            self.entries.pop(0)

    # --- GA sample storage -------------------------------------------------
    def add_sample(self, pref_vector, schedule, score) -> None:
        sample = {
            "pref": list(pref_vector),
            "schedule": schedule,
            "score": score,
        }
        self.samples.append(sample)
        if len(self.samples) > self.sample_capacity:
            self.samples.pop(0)

    def sample_for_pref(self, pref_vector, k: int = 5) -> List[dict]:
        if not self.samples:
            return []
        import numpy as np
        target = np.array(pref_vector, dtype=float)
        scored = []
        for s in self.samples:
            pv = np.array(s["pref"], dtype=float)
            sim = float(np.dot(target, pv) / ((np.linalg.norm(target) * np.linalg.norm(pv)) + 1e-8))
            scored.append((sim, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:k]]

    def get_closest(self, pref_vector):
        if not self.entries:
            return None
        import numpy as np

        target = np.array(pref_vector, dtype=float)
        best, best_sim = None, -1.0
        for e in self.entries:
            pv = np.array(e["pref"], dtype=float)
            sim = float(np.dot(target, pv) / ((np.linalg.norm(target) * np.linalg.norm(pv)) + 1e-8))
            if sim > best_sim:
                best, best_sim = e, sim
        return best


class NSGAII:
    """Very small NSGA-II style optimizer with optional RL cooperation."""

    def __init__(self, env: ScheduleEnvironment, pop_size: int = 20, iters: int = 20,
                 rl_agent: 'RLAgent | None' = None,
                 pool: ExperiencePool | None = None):
        self.env = env
        self.pop_size = pop_size
        self.iters = iters
        self.rl_agent = rl_agent
        self.pool = pool

    def search(self, jobs: List[Job], seed: Dict[int, List[int]] | None = None) -> Tuple[List[Dict[int, List[int]]], List[Tuple[int, int]]]:
        population: List[Dict[int, List[int]]] = []
        if seed is not None:
            population.append(seed)
        if self.rl_agent is not None:
            rl_sched = self.rl_agent.optimise_schedule(jobs)
            population.append(rl_sched)
        while len(population) < self.pop_size:
            population.append(random_schedule(jobs))
        scores = [self.env.simulate(p) for p in population]
        for _ in range(self.iters):
            if self.rl_agent is not None:
                # provide best population score to RL agent
                best_idx = min(range(len(scores)), key=lambda i: self.rl_agent.weight[0] * scores[i][0] + self.rl_agent.weight[1] * scores[i][1])
                self.rl_agent.set_ga_stats(scores[best_idx])
            offspring = [random_schedule(jobs) for _ in range(self.pop_size)]
            if self.rl_agent is not None:
                rl_sched = self.rl_agent.optimise_schedule(jobs)
                offspring.append(rl_sched)
            off_scores = [self.env.simulate(p) for p in offspring]
            if self.rl_agent is not None:
                rl_score = off_scores[-1]
                reward = -float(self.rl_agent.weight[0] * rl_score[0] + self.rl_agent.weight[1] * rl_score[1])
                self.rl_agent._train(reward)
                # push best GA offspring as additional training data
                best_ga_idx = min(range(len(offspring) - 1),
                                  key=lambda i: self.rl_agent.weight[0] * off_scores[i][0]
                                  + self.rl_agent.weight[1] * off_scores[i][1])
                best_sched = offspring[best_ga_idx]
                best_score = off_scores[best_ga_idx]
                self.rl_agent.add_sample(best_sched, best_score)
                if self.pool is not None:
                    self.pool.add_sample(self.rl_agent.weight, best_sched, best_score)
                self.rl_agent._train(None)
            population += offspring
            scores += off_scores
            # simple nondominated filtering
            combined = list(zip(population, scores))
            nd = []
            for p, sc in combined:
                dominated = False
                for op, osc in combined:
                    if all(o <= s for o, s in zip(osc, sc)) and any(o < s for o, s in zip(osc, sc)):
                        dominated = True
                        break
                if not dominated:
                    nd.append((p, sc))
            if nd:
                population, scores = zip(*nd)
            population = list(population)[: self.pop_size]
            scores = list(scores)[: self.pop_size]
        return list(population), list(scores)

    def optimize(self, jobs: List[Job]) -> List[Tuple[int, int]]:
        _, scores = self.search(jobs)
        return scores


class MOEAD:
    """Simplified MOEA/D optimizer."""

    def __init__(self, env: ScheduleEnvironment, weights: List[Tuple[float, float]], iters: int = 30):
        self.env = env
        self.weights = weights
        self.iters = iters

    def optimize(self, jobs: List[Job]) -> List[Tuple[int, int]]:
        solutions = [random_schedule(jobs) for _ in self.weights]
        scores = [self.env.simulate(s) for s in solutions]
        for _ in range(self.iters):
            for i, w in enumerate(self.weights):
                new_sol = random_schedule(jobs)
                m, l = self.env.simulate(new_sol)
                cur = sum(w[j] * scores[i][j] for j in range(2))
                new = sum(w[j] * (m, l)[j] for j in range(2))
                if new < cur:
                    solutions[i] = new_sol
                    scores[i] = (m, l)
        return scores


class DQN(nn.Module):
    """Two layer MLP used by ``RLAgent``."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RLAgent:
    """Reinforcement learning optimiser with optional GNN encoder."""

    def __init__(self, env: ScheduleEnvironment, weight: Tuple[float, float], state_dim: int = 5, use_gnn: bool = False):
        self.env = env
        self.weight = list(weight)
        self.policy = DQN(state_dim)
        self.target = DQN(state_dim)
        self.target.load_state_dict(self.policy.state_dict())
        self.optim = optim.Adam(self.policy.parameters(), lr=1e-3)
        self.epsilon = 0.2
        self.memory: List[Tuple[torch.Tensor, float]] = []
        self.replay: List[Tuple[torch.Tensor, float]] = []
        self.batch_size = 32
        self.gamma = 0.9
        self.update_freq = 10
        self.step = 0
        self.ga_stats = (0.0, 0.0)
        self.use_gnn = use_gnn
        self.gnn = OperationGCN(1, 8, 4) if use_gnn else None

    def update_weight(self, weight: Tuple[float, float]):
        self.weight = list(weight)

    def set_ga_stats(self, stats: Tuple[float, float]):
        self.ga_stats = stats

    def _feature(self, pt: int) -> torch.Tensor:
        feat = torch.tensor([pt], dtype=torch.float32)
        if self.use_gnn and self.gnn is not None:
            with torch.no_grad():
                emb = self.gnn(feat.view(1, -1), torch.tensor([[0], [0]], dtype=torch.long))
                feat = torch.cat([emb.squeeze(0), torch.tensor([self.weight[0], self.weight[1], self.ga_stats[0], self.ga_stats[1]])])
        else:
            extra = torch.tensor([self.weight[0], self.weight[1], self.ga_stats[0], self.ga_stats[1]], dtype=torch.float32)
            feat = torch.cat([feat, extra])
        return feat

    def add_sample(self, schedule: Dict[int, List[int]], score: Tuple[int, int]) -> None:
        """Convert ``schedule`` and its objective ``score`` into memory samples."""
        reward = -float(self.weight[0] * score[0] + self.weight[1] * score[1])
        for job in self.env.jobs:
            assigns = schedule.get(job.job_id, [])
            for op_idx, op in enumerate(job.operations):
                if op_idx < len(assigns):
                    machine = assigns[op_idx]
                    pt = next((t for m, t in op.machines if m == machine), op.machines[0][1])
                else:
                    _, pt = op.machines[0]
                feat = self._feature(pt)
                self.replay.append((feat, reward))
                if len(self.replay) > 1000:
                    self.replay.pop(0)

    def preload_samples(self, samples: List[dict]) -> None:
        for s in samples:
            self.add_sample(s["schedule"], tuple(s["score"]))

    def optimise_schedule(self, jobs: List[Job]) -> Dict[int, List[int]]:
        sched = {}
        self.memory.clear()
        for job in jobs:
            assigns = []
            for op in job.operations:
                features = torch.stack([self._feature(pt) for _, pt in op.machines])
                if random.random() < self.epsilon:
                    idx = random.randrange(len(op.machines))
                else:
                    with torch.no_grad():
                        q = self.policy(features).squeeze(-1)
                        idx = int(torch.argmin(q).item())
                assigns.append(op.machines[idx][0])
                # store features with placeholder reward
                self.memory.append((features[idx], 0.0))
            sched[job.job_id] = assigns
        return sched

    def _train(self, reward: float | None = None) -> None:
        if not self.memory and not self.replay:
            return
        if reward is not None:
            for idx in range(len(self.memory)):
                s, _ = self.memory[idx]
                self.replay.append((s, reward))
                if len(self.replay) > 1000:
                    self.replay.pop(0)
        else:
            for s, r in self.memory:
                self.replay.append((s, r))
                if len(self.replay) > 1000:
                    self.replay.pop(0)
        self.memory.clear()

        if len(self.replay) < self.batch_size:
            return
        import random
        batch = random.sample(self.replay, self.batch_size)
        states = torch.stack([s for s, _ in batch])
        targets = torch.tensor([r for _, r in batch], dtype=torch.float32)
        preds = self.policy(states).squeeze(-1)
        loss = ((preds - targets) ** 2).mean()
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        self.step += 1
        if self.step % self.update_freq == 0:
            self.target.load_state_dict(self.policy.state_dict())

    def optimize(self, jobs: List[Job]) -> Tuple[int, int]:
        sched = self.optimise_schedule(jobs)
        m, l = self.env.simulate(sched)
        reward = -float(self.weight[0] * m + self.weight[1] * l)
        self._train(reward)
        return m, l


class CoopHybrid:
    """Combine NSGA-II population search with RL refinement and preference transfer."""

    def __init__(self, env: ScheduleEnvironment, weights: List[Tuple[float, float]],
                 pref_manager: PreferenceManager | None = None):
        self.env = env
        self.weights = weights
        self.pool = ExperiencePool()
        self.pref_manager = pref_manager or PreferenceManager()

    def optimize(self, jobs: List[Job]) -> List[Tuple[int, int]]:
        results = []
        for w in self.weights:
            # update preference manager and check if preference changed
            self.pref_manager.update_preferences(w)
            entry = self.pool.get_closest(w)

            agent = RLAgent(self.env, w, use_gnn=True)
            seed = None
            if entry is not None:
                agent.policy.load_state_dict(entry["policy_state"])
                seed = entry.get("schedule")
                samples = self.pool.sample_for_pref(w)
                agent.preload_samples(samples)
                agent._train(None)

            nsga = NSGAII(self.env, pop_size=10, iters=10, rl_agent=agent, pool=self.pool)
            population, scores = nsga.search(jobs, seed)
            idx = min(range(len(scores)), key=lambda i: w[0] * scores[i][0] + w[1] * scores[i][1])
            best_sched = population[idx]
            best_score = scores[idx]
            results.append(best_score)
            # store experience with current preference
            self.pool.add(w, best_sched, agent.policy.state_dict(), best_score)
        return results
