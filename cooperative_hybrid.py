import random
import math
import logging
from typing import List

EPS_PREF = 0.01
LOW_SCORE_PENALTY = -0.1
# Small penalty applied for each objective not covered in an episode
COVERAGE_PENALTY = -0.05

import torch

from evolutionary_optimizer import EvolutionaryOptimizer
from rl_agent import DQNAgent, ReplayBuffer
from ppo_agent import PreferenceActorCritic, PPOTrainer, RolloutBuffer
from morl_agent import (MultiObjectiveDQNAgent, MultiObjectiveReplayBuffer,
                        MORLRanker)
from preference_sampler import PreferenceSampler
from utils import calculate_score, rank_properties

logger = logging.getLogger(__name__)


class SharedDQNAgent(DQNAgent):
    """DQNAgent that uses an external replay buffer"""

    def __init__(self, state_dim: int, memory: ReplayBuffer, **kwargs):
        super().__init__(state_dim, **kwargs)
        self.memory = memory


class RLRankerShared:
    """RL ranker using a shared replay buffer"""

    def __init__(self, criteria: dict, preferences: dict, state_dim: int,
                 memory: ReplayBuffer, optimizer: EvolutionaryOptimizer,
                 algorithm: str = 'dqn', user_weight_ratio: float = 0.3,
                 hv_weight: float = 0.65):
        self.criteria = criteria
        self.weights = preferences.get('weights', {})
        self.weight_keys = list(self.weights.keys())
        self.weight_dim = len(self.weight_keys)
        eps_start = preferences.get('epsilon_start', 1.0)
        eps_end = preferences.get('epsilon_end', 0.1)
        eps_decay = preferences.get('epsilon_decay', 0.9995)
        self.diversity_weight = preferences.get('diversity_weight', 0.45)
        self.hv_weight = preferences.get('hv_weight', hv_weight)
        self.state_dim = state_dim
        self.click_threshold = preferences.get('click_threshold', 80.0)
        self.click_reward = preferences.get('click_reward', 1.2)
        self.algorithm = algorithm
        self.user_weight_ratio = user_weight_ratio
        if algorithm == 'ppo':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.actor_critic = PreferenceActorCritic(state_dim, self.weight_dim).to(self.device)
            self.trainer = PPOTrainer(self.actor_critic, lr=5e-4)
            self.rollout = RolloutBuffer()
            self.agent = None
        else:
            self.agent = SharedDQNAgent(state_dim, memory=memory, lr=5e-4,
                                        epsilon_start=eps_start,
                                        epsilon_end=eps_end,
                                        epsilon_decay=eps_decay,
                                        double_dqn=True,
                                        weight_dim=self.weight_dim)
        self.optimizer = optimizer

    def _weights_to_tensor(self, weights: dict) -> torch.Tensor:
        device = self.agent.device if self.algorithm != 'ppo' else self.device
        return torch.tensor([
            max(weights.get(k, 0.0), EPS_PREF) for k in self.weight_keys
        ], dtype=torch.float, device=device)

    def _normalize_probs(self, probs: torch.Tensor) -> torch.Tensor:
        """Clamp and renormalize action probabilities."""
        probs = torch.clamp(probs, 1e-6, 1.0)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        if torch.any(torch.isnan(probs)):
            probs = torch.full_like(probs, 1.0 / probs.size(-1))
        return probs

    def train(self, houses: List[dict], episodes: int = 50, sampler=None,
              verbose: bool = False) -> List[float]:
        """Train the agent while storing HV-based rewards."""
        episode_scores = []
        for ep in range(episodes):
            if self.algorithm != 'ppo' and self.agent is not None:
                self.agent.epsilon = max(0.5, self.agent.epsilon)
            if sampler is not None and random.random() > self.user_weight_ratio:
                ep_weights = sampler.sample()
            else:
                ep_weights = self.weights
            ep_houses = list(houses)
            random.shuffle(ep_houses)
            # periodically start from a diverse archive individual
            if ep % 5 == 0 and self.optimizer.archive:
                dist = self.optimizer.crowding_distance(self.optimizer.archive)
                sorted_arch = sorted(
                    self.optimizer.archive,
                    key=lambda x: dist.get(id(x), 0.0),
                    reverse=True,
                )
                seed = random.choice(sorted_arch[: min(5, len(sorted_arch))])
                if seed in ep_houses:
                    ep_houses.remove(seed)
                ep_houses.insert(0, seed)

            total = 0.0
            visited = set()
            coverage = {k: False for k in self.weight_keys}
            w_tensor = self._weights_to_tensor(ep_weights)
            scores = [calculate_score(h, self.criteria, ep_weights) for h in ep_houses]
            threshold = sum(scores) / max(1, len(scores))
            if self.algorithm == 'ppo':
                self.rollout.clear()
            for i, house in enumerate(ep_houses):
                state = torch.tensor(
                    house['embedding'], dtype=torch.float,
                    device=self.device if self.algorithm == 'ppo' else self.agent.device,
                )
                if self.algorithm == 'ppo':
                    probs, value = self.actor_critic(state.unsqueeze(0), w_tensor.unsqueeze(0))
                    probs = self._normalize_probs(probs)
                    dist = torch.distributions.Categorical(probs.squeeze(0))
                    action = int(dist.sample().item())
                    log_prob = dist.log_prob(torch.tensor(action, device=self.device))
                else:
                    action = self.agent.select_action(state, w_tensor)
                base = calculate_score(house, self.criteria, ep_weights) if action == 1 else 0.0
                if action == 1:
                    for k in self.weight_keys:
                        if calculate_score(house, self.criteria, {k: 1.0}) >= self.click_threshold:
                            coverage[k] = True
                bonus = 0.0
                if action == 1 and house['id'] not in visited:
                    bonus = self.diversity_weight * (1.0 - len(visited) / len(ep_houses))
                    visited.add(house['id'])
                discount = 1.0 / math.log(i + 2, 1.5)
                rank_reward = base * discount if action == 1 else 0.0
                click = (
                    self.click_reward * discount
                    if base >= self.click_threshold and action == 1
                    else 0.0
                )
                hv_reward = self.hv_contribution(house) if action == 1 else 0.0
                reward = self.hv_weight * hv_reward + rank_reward + bonus + click
                if action == 1 and base < threshold:
                    reward += LOW_SCORE_PENALTY
                done = i == len(ep_houses) - 1
                if self.algorithm == 'ppo':
                    self.rollout.push(state, w_tensor, action, log_prob.detach(), reward,
                                      value.squeeze(0).detach(), float(done))
                else:
                    next_state = torch.tensor(
                        ep_houses[(i + 1) % len(ep_houses)]['embedding'],
                        dtype=torch.float,
                        device=self.agent.device,
                    )
                    self.agent.store(state, w_tensor, action, reward, next_state, w_tensor, float(done))
                    self.agent.train_step()
                total += base
            if self.algorithm == 'ppo':
                self.trainer.update(self.rollout)
            else:
                miss = sum(1 for v in coverage.values() if not v)
                if miss:
                    penalty = COVERAGE_PENALTY * miss
                    self.agent.store(state, w_tensor, 0, penalty, state, w_tensor, 1.0)
                    self.agent.train_step()
            avg_score = total / max(1, len(ep_houses))
            episode_scores.append(avg_score)
            if (ep + 1) % 10 == 0 and self.algorithm != 'ppo':
                self.agent.perturb_parameters(0.01)
            if verbose:
                logger.debug('Episode %s: score=%.2f', ep + 1, avg_score)
        return episode_scores

    def rank(self, houses: List[dict]) -> List[dict]:
        scored = []
        w_tensor = self._weights_to_tensor(self.weights)
        for house in houses:
            state = torch.tensor(
                house['embedding'], dtype=torch.float,
                device=self.device if self.algorithm == 'ppo' else self.agent.device,
            )
            with torch.no_grad():
                if self.algorithm == 'ppo':
                    probs, _ = self.actor_critic(state.unsqueeze(0), w_tensor.unsqueeze(0))
                    probs = self._normalize_probs(probs)
                    score = probs.squeeze(0)[1].item()
                else:
                    q = self.agent.policy_net(state, w_tensor)
                    score = q[1].item()
            scored.append((house, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [h for h, _ in scored]

    def reward(self, house: dict | None, value: float) -> None:
        """Give the agent a reward. If ``house`` is ``None``, use a zero state."""
        w_tensor = self._weights_to_tensor(self.weights)
        if house is None:
            state = torch.zeros(self.state_dim, dtype=torch.float,
                               device=self.device if self.algorithm == 'ppo' else self.agent.device)
        else:
            state = torch.tensor(
                house['embedding'], dtype=torch.float,
                device=self.device if self.algorithm == 'ppo' else self.agent.device,
            )
        if self.algorithm == 'ppo':
            with torch.no_grad():
                probs, val = self.actor_critic(state.unsqueeze(0), w_tensor.unsqueeze(0))
            probs = self._normalize_probs(probs)
            dist = torch.distributions.Categorical(probs.squeeze(0))
            log_prob = dist.log_prob(torch.tensor(1, device=self.device))
            self.rollout.clear()
            self.rollout.push(
                state,
                w_tensor,
                1,
                log_prob.detach(),
                self.hv_weight * value,
                val.squeeze(0).detach(),
                1.0,
            )
            self.trainer.update(self.rollout)
        else:
            self.agent.store(
                state,
                w_tensor,
                1,
                self.hv_weight * value,
                state,
                w_tensor,
                1.0,
            )
            self.agent.train_step()

    def hv_contribution(self, house: dict) -> float:
        """Compute hypervolume contribution of a candidate relative to archive."""
        hv_before = self.optimizer.compute_hypervolume(self.optimizer.archive)
        new_arch = self.optimizer.top_two_fronts(self.optimizer.archive + [house])
        hv_after = self.optimizer.compute_hypervolume(new_arch)
        return hv_after - hv_before

    def propose_parameters(self) -> tuple[float, float]:
        """Propose crossover and mutation rates based on agent exploration."""
        eps = self.agent.epsilon if self.algorithm != 'ppo' else 0.0
        crossover = 0.6 + 0.3 * (1.0 - eps)
        mutation = 0.05 + 0.25 * eps
        if hasattr(self.optimizer, 'hv_history') and len(self.optimizer.hv_history) >= 2:
            trend = self.optimizer.hv_history[-1] - self.optimizer.hv_history[-2]
            if trend < 0:
                mutation += 0.05
            else:
                crossover += 0.05
        return crossover, mutation

    def update_weights(self, weights: dict) -> None:
        """Update user preference weights used during training."""
        self.weights = weights


class SharedMODQNAgent(MultiObjectiveDQNAgent):
    """Multi-objective agent using an external replay buffer."""

    def __init__(self, state_dim: int, num_objectives: int, memory: MultiObjectiveReplayBuffer,
                 **kwargs):
        super().__init__(state_dim, num_objectives, **kwargs)
        self.memory = memory


class ParetoDQNAgent:
    """Tabular multi-objective agent maintaining Pareto sets of Q-vectors."""

    def __init__(self, num_objectives: int, gamma: float = 0.99,
                 epsilon_start: float = 1.0, epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.999, action_dim: int = 2):
        self.num_obj = num_objectives
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.action_dim = action_dim
        self.q_sets: dict[tuple, list[torch.Tensor]] = {}
        self.device = torch.device('cpu')

    def perturb_parameters(self, sigma: float) -> None:
        """Add Gaussian noise to all stored Q-vectors."""
        with torch.no_grad():
            for key, vec_list in self.q_sets.items():
                self.q_sets[key] = [q + torch.randn_like(q) * sigma for q in vec_list]

    def _state_key(self, state: torch.Tensor) -> tuple:
        return tuple(state.cpu().numpy().round(6))

    @staticmethod
    def _dominates(a: torch.Tensor, b: torch.Tensor) -> bool:
        return torch.all(a >= b) and torch.any(a > b)

    def _insert_vector(self, vec_list: list[torch.Tensor], vec: torch.Tensor) -> list[torch.Tensor]:
        new_list: list[torch.Tensor] = []
        dominated = False
        for q in vec_list:
            if self._dominates(q, vec):
                dominated = True
                break
            if not self._dominates(vec, q):
                new_list.append(q)
        if not dominated:
            new_list.append(vec.detach())
        return new_list

    def select_action(self, state: torch.Tensor, weights: torch.Tensor) -> int:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        key = self._state_key(state)
        best_val = -float("inf")
        best_act = 0
        for a in range(self.action_dim):
            q_list = self.q_sets.get((key, a), [])
            if q_list:
                vals = [(q.to(weights.device) * weights).sum().item() for q in q_list]
                val = max(vals)
            else:
                val = 0.0
            if val > best_val:
                best_val = val
                best_act = a
        return best_act

    def update(self, state: torch.Tensor, action: int, reward_vec: torch.Tensor,
               next_state: torch.Tensor, done: float) -> None:
        key = self._state_key(state)
        next_key = self._state_key(next_state)
        next_set: list[torch.Tensor] = []
        for a in range(self.action_dim):
            next_set.extend(self.q_sets.get((next_key, a), []))
        if not next_set or done:
            targets = [reward_vec]
        else:
            targets = [reward_vec + self.gamma * q for q in next_set]
        current = self.q_sets.get((key, action), [])
        for t in targets:
            current = self._insert_vector(current, t)
        self.q_sets[(key, action)] = current

    def evaluate(self, state: torch.Tensor, weights: torch.Tensor, action: int) -> float:
        key = self._state_key(state)
        q_list = self.q_sets.get((key, action), [])
        if not q_list:
            return 0.0
        vals = [(q.to(weights.device) * weights).sum().item() for q in q_list]
        return max(vals)


class MORLRankerShared:
    """RL ranker with shared buffer and multi-objective agent."""

    def __init__(self, criteria: dict, preferences: dict, state_dim: int,
                 memory: MultiObjectiveReplayBuffer, optimizer: EvolutionaryOptimizer,
                 user_weight_ratio: float = 0.3, hv_weight: float = 0.65):
        self.criteria = criteria
        self.weights = preferences.get('weights', {})
        self.weight_keys = list(self.weights.keys())
        self.num_obj = len(self.weight_keys)
        eps_start = preferences.get('epsilon_start', 1.0)
        eps_end = preferences.get('epsilon_end', 0.1)
        eps_decay = preferences.get('epsilon_decay', 0.9995)
        self.diversity_weight = preferences.get('diversity_weight', 0.45)
        self.hv_weight = preferences.get('hv_weight', hv_weight)
        self.state_dim = state_dim
        self.click_threshold = preferences.get('click_threshold', 80.0)
        self.click_reward = preferences.get('click_reward', 1.2)
        self.user_weight_ratio = user_weight_ratio
        # Pareto-based agent replacing scalar Q-heads
        self.agent = ParetoDQNAgent(self.num_obj, epsilon_start=eps_start,
                                    epsilon_end=eps_end,
                                    epsilon_decay=eps_decay)
        self.optimizer = optimizer

    def _weights_to_tensor(self, weights: dict) -> torch.Tensor:
        return torch.tensor([
            max(weights.get(k, 0.0), EPS_PREF) for k in self.weight_keys
        ], dtype=torch.float, device=self.agent.device)

    def _objective_scores(self, house: dict) -> torch.Tensor:
        scores = [calculate_score(house, self.criteria, {k: 1.0})
                  for k in self.weight_keys]
        return torch.tensor(scores, dtype=torch.float, device=self.agent.device)

    def train(self, houses: List[dict], episodes: int = 50, sampler=None,
              verbose: bool = False) -> List[float]:
        """Train multi-objective agent with HV-based rewards."""
        episode_scores = []
        for ep in range(episodes):
            if sampler is not None and random.random() > self.user_weight_ratio:
                ep_weights = sampler.sample()
            else:
                ep_weights = self.weights
            ep_houses = list(houses)
            random.shuffle(ep_houses)
            if ep % 5 == 0 and self.optimizer.archive:
                dist = self.optimizer.crowding_distance(self.optimizer.archive)
                sorted_arch = sorted(
                    self.optimizer.archive,
                    key=lambda x: dist.get(id(x), 0.0),
                    reverse=True,
                )
                seed = random.choice(sorted_arch[: min(5, len(sorted_arch))])
                if seed in ep_houses:
                    ep_houses.remove(seed)
                ep_houses.insert(0, seed)

            total = 0.0
            visited = set()
            coverage = {k: False for k in self.weight_keys}
            w_tensor = self._weights_to_tensor(ep_weights)
            scores = [calculate_score(h, self.criteria, ep_weights) for h in ep_houses]
            threshold = sum(scores) / max(1, len(scores))
            for i, house in enumerate(ep_houses):
                state = torch.tensor(house['embedding'], dtype=torch.float, device=self.agent.device)
                action = self.agent.select_action(state, w_tensor)
                base_vec = (
                    self._objective_scores(house)
                    if action == 1
                    else torch.zeros(self.num_obj, device=self.agent.device)
                )
                base = calculate_score(house, self.criteria, ep_weights) if action == 1 else 0.0
                if action == 1:
                    for idx, k in enumerate(self.weight_keys):
                        if base_vec[idx].item() >= self.click_threshold:
                            coverage[k] = True
                bonus = 0.0
                if action == 1 and house['id'] not in visited:
                    bonus = self.diversity_weight * (1.0 - len(visited) / len(ep_houses))
                    visited.add(house['id'])
                discount = 1.0 / math.log(i + 2, 1.5)
                rank_reward = base_vec * discount
                click = (
                    self.click_reward * discount if base >= self.click_threshold and action == 1 else 0.0
                )
                hv_r = self.hv_contribution(house) if action == 1 else 0.0
                reward_vec = rank_reward + bonus + click + self.hv_weight * hv_r
                if action == 1 and base < threshold:
                    reward_vec += LOW_SCORE_PENALTY
                done = i == len(ep_houses) - 1
                next_state = torch.tensor(
                    ep_houses[(i + 1) % len(ep_houses)]['embedding'],
                    dtype=torch.float,
                    device=self.agent.device,
                )
                self.agent.update(state, action, reward_vec, next_state, float(done))
                total += base
            miss = [k for k, v in coverage.items() if not v]
            if miss:
                penalty_vec = torch.tensor([
                    COVERAGE_PENALTY if k in miss else 0.0 for k in self.weight_keys
                ], dtype=torch.float, device=self.agent.device)
                self.agent.update(state, 0, penalty_vec, state, 1.0)
            avg_score = total / max(1, len(ep_houses))
            episode_scores.append(avg_score)
            if (ep + 1) % 10 == 0:
                self.agent.perturb_parameters(0.01)
            if verbose:
                logger.debug('Episode %s: score=%.2f', ep + 1, avg_score)
        return episode_scores

    def rank(self, houses: List[dict]) -> List[dict]:
        scored = []
        w_tensor = self._weights_to_tensor(self.weights)
        for house in houses:
            state = torch.tensor(house['embedding'], dtype=torch.float, device=self.agent.device)
            score = self.agent.evaluate(state, w_tensor, 1)
            scored.append((house, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [h for h, _ in scored]

    def reward(self, house: dict | None, value: float) -> None:
        if house is None:
            state = torch.zeros(self.state_dim, dtype=torch.float, device=self.agent.device)
        else:
            state = torch.tensor(house['embedding'], dtype=torch.float, device=self.agent.device)
        self.agent.update(
            state,
            1,
            torch.tensor([self.hv_weight * value] * self.num_obj, device=self.agent.device),
            state,
            1.0,
        )

    def hv_contribution(self, house: dict) -> float:
        hv_before = self.optimizer.compute_hypervolume(self.optimizer.archive)
        new_arch = self.optimizer.top_two_fronts(self.optimizer.archive + [house])
        hv_after = self.optimizer.compute_hypervolume(new_arch)
        return hv_after - hv_before

    def propose_parameters(self) -> tuple[float, float]:
        eps = self.agent.epsilon
        crossover = 0.6 + 0.3 * (1.0 - eps)
        mutation = 0.05 + 0.25 * eps
        if hasattr(self.optimizer, 'hv_history') and len(self.optimizer.hv_history) >= 2:
            trend = self.optimizer.hv_history[-1] - self.optimizer.hv_history[-2]
            if trend < 0:
                mutation += 0.05
            else:
                crossover += 0.05
        return crossover, mutation


class CooperativeHybridOptimizer:
    """Evolutionary search combined with RL agents sharing one replay buffer.

    Parameters
    ----------
    criteria : dict
        Objective configuration used by :class:`EvolutionaryOptimizer`.
    preferences : list[dict] | dict
        User preference dictionaries for RL agents.
    state_dim : int
        Dimension of the state/embedding vector.
    population_size : int, optional
        Number of individuals maintained by the GA, by default 20.
    rl_episodes : int, optional
        Number of RL episodes per generation, by default 50.
    multi_objective : bool, optional
        Whether to use multi-objective RL agents, by default False.
    algorithm : str, optional
        RL algorithm ("dqn" or "ppo"), by default "dqn".
    adapter : optional
        Problem specific adapter providing ``crossover`` and ``mutate``
        methods as well as optional evaluation logic.
    """

    def __init__(self, criteria: dict, preferences: list[dict] | dict,
                 state_dim: int, population_size: int = 20,
                 rl_episodes: int = 50, multi_objective: bool = False,
                 algorithm: str = 'dqn', adapter=None):
        self.criteria = criteria
        self.population_size = population_size
        self.rl_episodes = rl_episodes
        self.optimizer = EvolutionaryOptimizer(criteria)
        self.optimizer.hv_history = []
        self.adapter = adapter
        if multi_objective:
            self.memory = MultiObjectiveReplayBuffer(10000)
        else:
            self.memory = ReplayBuffer(10000)

        if isinstance(preferences, dict):
            pref_list = [preferences]
        else:
            pref_list = preferences

        if multi_objective:
            self.agents = [
                MORLRankerShared(
                    criteria,
                    p,
                    state_dim,
                    self.memory,
                    self.optimizer,
                    hv_weight=p.get("hv_weight", 0.65),
                )
                for p in pref_list
            ]
        else:
            self.agents = [
                RLRankerShared(
                    criteria,
                    p,
                    state_dim,
                    self.memory,
                    self.optimizer,
                    algorithm=algorithm,
                    hv_weight=p.get("hv_weight", 0.65),
                )
                for p in pref_list
            ]
        self.sampler = PreferenceSampler(self.optimizer)
        self.crossover_rate = 0.8
        self.mutation_rate = 0.2
        self.mutation_sigma = 0.2
        self.max_sigma = 0.5
        self.stagnation_counter = 0

    def _update_parameters(self) -> None:
        """Update GA parameters according to RL agents."""
        if not self.agents:
            return
        cs, ms = [], []
        for ag in self.agents:
            c, m = ag.propose_parameters()
            cs.append(c)
            ms.append(m)
        self.crossover_rate = sum(cs) / len(cs)
        self.mutation_rate = sum(ms) / len(ms)

    def _nsga2_select(self, candidates: List[dict]) -> List[dict]:
        """Select next generation using NSGA-II ranking and crowding distance."""
        fronts = self.optimizer.nondominated_sort(candidates)
        new_pop = []
        for front in fronts:
            if len(new_pop) + len(front) <= self.population_size:
                new_pop.extend(front)
            else:
                dist = self.optimizer.crowding_distance(front)
                sorted_front = sorted(front, key=lambda x: dist.get(id(x), 0.0), reverse=True)
                remain = self.population_size - len(new_pop)
                new_pop.extend(sorted_front[:remain])
                break
        return new_pop

    def _crossover(self, a: dict, b: dict) -> dict:
        """Create a child individual."""
        if self.adapter and hasattr(self.adapter, "crossover"):
            return self.adapter.crossover(a, b)
        child = {}
        keys = set(a.keys()) | set(b.keys())
        for k in keys:
            if k == 'embedding' and k in a and k in b:
                alpha = random.random()
                child[k] = [alpha * x + (1 - alpha) * y for x, y in zip(a[k], b[k])]
            else:
                child[k] = random.choice([a.get(k), b.get(k)])
        child['id'] = int(random.random() * 1e9)
        return child

    def _mutate(self, house: dict, sigma: float | None = None) -> dict:
        """Apply Gaussian noise to numeric fields and embeddings"""
        if self.adapter and hasattr(self.adapter, "mutate"):
            return self.adapter.mutate(house, sigma or self.mutation_sigma)
        if sigma is None:
            sigma = self.mutation_sigma
        new_house = {k: v for k, v in house.items()}
        for k, v in house.items():
            if isinstance(v, (int, float)):
                if random.random() < 0.5:
                    noise = random.gauss(0.0, sigma)
                    new_val = v * (1 + noise)
                    new_house[k] = type(v)(new_val)
            elif k == 'embedding' and isinstance(v, list):
                new_house[k] = [val + random.gauss(0.0, sigma) for val in v]
        new_house['id'] = int(random.random() * 1e9)
        return new_house

    def _evolve(self, population: List[dict], all_houses: List[dict]) -> List[dict]:
        """Generate offspring using crossover and mutation."""
        offspring = []
        dist = self.optimizer.crowding_distance(population)
        finite = [v for v in dist.values() if v != float('inf')]
        avg_dist = sum(finite) / len(finite) if finite else 0.0
        while len(offspring) < self.population_size:
            if random.random() < self.mutation_rate:
                parent = random.choice(population)
                sigma = self.mutation_sigma
                if dist.get(id(parent), float('inf')) < avg_dist:
                    sigma *= 1.5
                child = self._mutate(parent, sigma=sigma)
            else:
                if random.random() < self.crossover_rate and len(population) >= 2:
                    p1, p2 = random.sample(population, 2)
                    child = self._crossover(p1, p2)
                else:
                    parent = random.choice(population)
                    sigma = self.mutation_sigma
                    if dist.get(id(parent), float('inf')) < avg_dist:
                        sigma *= 1.5
                    child = self._mutate(parent, sigma=sigma)
            if self.adapter and hasattr(self.adapter, "evaluate"):
                self.adapter.evaluate(child)
            offspring.append(child)
        return offspring

    def run(self, houses: List[dict], generations: int = 20,
            population: List[dict] | None = None, resume: bool = False):
        """Run cooperative optimization alternating RL and GA phases.

        Each generation performs an RL update on the current population,
        evolves the population using GA seeded with the best RL solutions,
        then performs another RL update incorporating the GA offspring. The
        hypervolume history is tracked for reward shaping.
        """

        top_k = max(1, self.population_size // 5)
        if population is None:
            weights = self.agents[0].weights if self.agents else {}
            ranked = rank_properties(houses, self.criteria, weights)
            top_houses = [h for h, _ in ranked[:top_k]]
            remaining = [h for h in houses if h not in top_houses]
            rest = min(self.population_size - len(top_houses), len(remaining))
            population = top_houses + random.sample(remaining, rest)
            if self.adapter and hasattr(self.adapter, "evaluate"):
                for ind in population:
                    self.adapter.evaluate(ind)
        if not resume or not self.optimizer.archive:
            self.optimizer.archive = self.optimizer.top_two_fronts(population)
        hv_start = self.optimizer.compute_hypervolume(self.optimizer.archive)
        history = [hv_start]
        if not resume or not self.optimizer.hv_history:
            self.optimizer.hv_history.append(hv_start)
        prev_hv = hv_start
        agent_prev_hv = [hv_start for _ in self.agents]
        ga_offspring: List[dict] = []

        for gen in range(generations):
            if gen % 10 == 0:
                for ag in self.agents:
                    base_agent = getattr(ag, "agent", ag)
                    if hasattr(base_agent, "perturb_parameters"):
                        base_agent.perturb_parameters(0.01)
            if gen > 0:
                for agent in self.agents:
                    if hasattr(agent, 'hv_weight'):
                        agent.hv_weight *= 0.95
            # -------- RL phase 1 --------
            for agent in self.agents:
                for child in ga_offspring:
                    reward = agent.hv_contribution(child)
                    if reward > 0:
                        agent.reward(child, reward)
                agent.train(population, episodes=self.rl_episodes, sampler=self.sampler, verbose=False)

            # use top RL solutions to seed GA
            rl_candidates: List[dict] = []
            for agent in self.agents:
                top_list = agent.rank(population)[: max(1, len(population) // len(self.agents))]
                rl_candidates.extend(top_list)

            unique_candidates = []
            seen = set()
            for cand in rl_candidates:
                hid = cand.get('id')
                if hid not in seen:
                    unique_candidates.append(cand)
                    seen.add(hid)
            for agent in self.agents:
                for cand in unique_candidates:
                    reward = agent.hv_contribution(cand)
                    if reward > 0:
                        agent.reward(cand, reward)
                        self.optimizer.archive = self.optimizer.top_two_fronts(
                            self.optimizer.archive + [cand]
                        )

            hv_current = self.optimizer.compute_hypervolume(self.optimizer.archive)
            for idx, agent in enumerate(self.agents):
                delta = hv_current - agent_prev_hv[idx]
                agent.reward(None, delta)
                agent_prev_hv[idx] = hv_current

            population.extend(unique_candidates)
            if len(population) > self.population_size:
                population = self._nsga2_select(population)

            # -------- GA phase --------
            self._update_parameters()
            ga_offspring = self._evolve(population, houses)
            population = self._nsga2_select(population + ga_offspring)
            while len(population) < self.population_size:
                population.append(random.choice(houses))

            # update archive and HV history for reward shaping
            self.optimizer.archive = self.optimizer.top_two_fronts(self.optimizer.archive + population)
            hv = self.optimizer.compute_hypervolume(self.optimizer.archive)
            history.append(hv)
            self.optimizer.hv_history.append(hv)
            for idx, agent in enumerate(self.agents):
                delta = hv - agent_prev_hv[idx]
                agent.reward(None, delta)
                agent_prev_hv[idx] = hv
            if hv <= prev_hv:
                self.mutation_sigma = min(self.mutation_sigma * 1.1, self.max_sigma)
                self.stagnation_counter += 1
                if self.stagnation_counter >= 3:
                    self.mutation_rate = min(self.mutation_rate * 1.5, 0.9)
                    self.crossover_rate = max(self.crossover_rate * 0.7, 0.1)
            else:
                self.mutation_sigma = max(self.mutation_sigma * 0.9, 0.01)
                self.stagnation_counter = 0
            prev_hv = hv

            # -------- RL phase 2 --------
            for agent in self.agents:
                for child in ga_offspring:
                    reward = agent.hv_contribution(child)
                    if reward > 0:
                        agent.reward(child, reward)
                agent.train(population, episodes=self.rl_episodes, sampler=self.sampler, verbose=False)
            hv_current = self.optimizer.compute_hypervolume(self.optimizer.archive)
            for idx, agent in enumerate(self.agents):
                delta = hv_current - agent_prev_hv[idx]
                agent.reward(None, delta)
                agent_prev_hv[idx] = hv_current

            logger.info('Cooperative generation %s/%s completed', gen + 1, generations)

        final_front = self.optimizer.find_pareto_front(self.optimizer.archive)
        return final_front, history, population


def optimize_with_cooperative_hybrid(houses: List[dict], criteria: dict, preferences: list[dict] | dict,
                                     generations: int = 20, population_size: int = 20,
                                     rl_episodes: int = 50,
                                     save_pareto_path: str | None = None,
                                     multi_objective: bool = False,
                                     algorithm: str = 'dqn', adapter=None):
    if not houses:
        return [] if save_pareto_path is None else ([], [])
    state_dim = len(houses[0].get('embedding', []))
    optimizer = CooperativeHybridOptimizer(criteria, preferences, state_dim,
                                           population_size, rl_episodes,
                                           multi_objective=multi_objective,
                                           algorithm=algorithm,
                                           adapter=adapter)
    front, history, _ = optimizer.run(houses, generations)
    if save_pareto_path:
        optimizer.optimizer.export_front_points(front, save_pareto_path)
    return front, history
