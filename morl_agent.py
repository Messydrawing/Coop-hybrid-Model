import random
import math
import logging
from collections import deque
from typing import List, Optional

EPS_PREF = 0.01
LOW_SCORE_PENALTY = -0.1
# Penalty vector magnitude for uncovered objectives per episode
COVERAGE_PENALTY = -0.05

import torch
import torch.nn as nn
import torch.optim as optim

from utils import calculate_score

logger = logging.getLogger(__name__)


class MultiObjectiveReplayBuffer:
    """Replay buffer storing vector rewards."""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *transition):
        self.buffer.append(transition)

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        transposed = list(zip(*batch))
        state, action, reward, next_state, done = transposed
        return (
            torch.stack(state),
            torch.tensor(action, dtype=torch.long),
            torch.stack(reward),
            torch.stack(next_state),
            torch.tensor(done, dtype=torch.float),
        )

    def __len__(self):
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """Replay buffer with priority sampling for vector rewards."""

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

    def sample(self, batch_size: int):
        prios = torch.tensor(self.priorities, dtype=torch.float)
        probs = prios.pow(self.alpha)
        probs /= probs.sum()
        indices = torch.multinomial(probs, batch_size, replacement=False)
        batch = [self.buffer[i] for i in indices.tolist()]
        transposed = list(zip(*batch))
        state, action, reward, next_state, done = transposed
        data = (
            torch.stack(state),
            torch.tensor(action, dtype=torch.long),
            torch.stack(reward),
            torch.stack(next_state),
            torch.tensor(done, dtype=torch.float),
        )
        return data, indices

    def update_priorities(self, indices, priorities):
        for idx, prio in zip(indices, priorities):
            self.priorities[int(idx)] = float(prio) + 1e-6

    def __len__(self):
        return len(self.buffer)


class MultiObjectiveQNetwork(nn.Module):
    """Simple feed-forward network with multiple Q-value heads."""

    def __init__(self, state_dim: int, hidden_dim: int, num_objectives: int,
                 action_dim: int = 2):
        super().__init__()
        self.num_objectives = num_objectives
        self.action_dim = action_dim
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden_dim, action_dim * num_objectives)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.shared(x)
        out = self.head(feat)
        return out.view(-1, self.action_dim, self.num_objectives)


class MultiObjectiveDQNAgent:
    """DQN agent with multiple Q-heads and vector rewards."""

    def __init__(self, state_dim: int, num_objectives: int, hidden_dim: int = 64,
                 lr: float = 5e-4, gamma: float = 0.99,
                 epsilon_start: float = 1.0, epsilon_end: float = 0.1,
                 epsilon_decay: float = 0.9995, buffer_size: int = 10000,
                 batch_size: int = 32, target_update: int = 10,
                 double_dqn: bool = True, action_dim: int = 2,
                 prioritized_replay: bool = False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_objectives = num_objectives
        self.policy_net = MultiObjectiveQNetwork(state_dim, hidden_dim,
                                                 num_objectives, action_dim).to(self.device)
        self.target_net = MultiObjectiveQNetwork(state_dim, hidden_dim,
                                                 num_objectives, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.prioritized_replay = prioritized_replay
        if prioritized_replay:
            self.memory = PrioritizedReplayBuffer(buffer_size)
        else:
            self.memory = MultiObjectiveReplayBuffer(buffer_size)
        self.steps = 0
        self.double_dqn = double_dqn
        self.action_dim = action_dim

    def perturb_parameters(self, sigma: float) -> None:
        """Add Gaussian noise to policy network parameters."""
        with torch.no_grad():
            for p in self.policy_net.parameters():
                p.add_(torch.randn_like(p) * sigma)
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def select_action(self, state: torch.Tensor, weights: torch.Tensor) -> int:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            q = self.policy_net(state.to(self.device))[0]
            scalar_q = (q * weights.to(self.device)).sum(dim=1)
            return int(torch.argmax(scalar_q).item())

    def store(self, state, action, reward_vec, next_state, done):
        self.memory.push(state, action, reward_vec, next_state, done)

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return
        if self.prioritized_replay:
            sample, indices = self.memory.sample(self.batch_size)
            states, actions, rewards, next_states, dones = sample
        else:
            states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states = states.to(self.device)
        next_states = next_states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)

        q_values = self.policy_net(states)
        q_pred = q_values[torch.arange(self.batch_size), actions]

        with torch.no_grad():
            next_q_target = self.target_net(next_states)
            if self.double_dqn:
                next_actions = self.policy_net(next_states).mean(dim=2).argmax(1)
                next_q = next_q_target[torch.arange(self.batch_size), next_actions]
            else:
                next_q = next_q_target.max(dim=1)[0]
        target = rewards + (1 - dones.unsqueeze(1)) * self.gamma * next_q
        td_errors = (target - q_pred).abs().mean(dim=1)
        loss = nn.functional.mse_loss(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.prioritized_replay:
            self.memory.update_priorities(indices.tolist(), td_errors.detach().cpu().tolist())
        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())


class MORLRanker:
    """Ranker using MultiObjectiveDQNAgent."""

    def __init__(self, criteria: dict, preferences: dict, state_dim: int,
                 max_select: Optional[int] = None):
        self.criteria = criteria
        self.weights = preferences.get('weights', {})
        self.weight_keys = list(self.weights.keys())
        self.num_obj = len(self.weight_keys)
        eps_start = preferences.get('epsilon_start', 1.0)
        eps_end = preferences.get('epsilon_end', 0.1)
        eps_decay = preferences.get('epsilon_decay', 0.9995)
        self.diversity_weight = preferences.get('diversity_weight', 0.45)
        self.click_threshold = preferences.get('click_threshold', 80.0)
        self.click_reward = preferences.get('click_reward', 1.2)
        self.max_select = max_select
        self.agent = MultiObjectiveDQNAgent(state_dim, self.num_obj,
                                            epsilon_start=eps_start,
                                            epsilon_end=eps_end,
                                            epsilon_decay=eps_decay,
                                            prioritized_replay=preferences.get('prioritized_replay', False))

    def _weights_to_tensor(self, weights: dict) -> torch.Tensor:
        return torch.tensor([
            max(weights.get(k, 0.0), EPS_PREF) for k in self.weight_keys
        ], dtype=torch.float, device=self.agent.device)

    def _objective_scores(self, house: dict) -> torch.Tensor:
        scores = [calculate_score(house, self.criteria, {k: 1.0})
                  for k in self.weight_keys]
        return torch.tensor(scores, dtype=torch.float, device=self.agent.device)

    def train(self, houses: List[dict], episodes: int = 100, weight_sampler=None,
              sampler=None, verbose: bool = False) -> List[float]:
        if not houses:
            return []
        episode_scores = []
        for ep in range(episodes):
            if sampler is not None:
                ep_weights = sampler.sample()
            else:
                ep_weights = weight_sampler() if weight_sampler else self.weights
            w_tensor = self._weights_to_tensor(ep_weights)
            scores = [calculate_score(h, self.criteria, ep_weights) for h in houses]
            threshold = sum(scores) / max(1, len(scores))
            coverage = {k: False for k in self.weight_keys}
            total = 0.0
            visited = set()
            random.shuffle(houses)
            for i, house in enumerate(houses):
                state = torch.tensor(house['embedding'], dtype=torch.float,
                                     device=self.agent.device)
                action = self.agent.select_action(state, w_tensor)
                base_scores = self._objective_scores(house) if action == 1 else torch.zeros(self.num_obj, device=self.agent.device)
                base = calculate_score(house, self.criteria, ep_weights) if action == 1 else 0.0
                if action == 1:
                    for idx, k in enumerate(self.weight_keys):
                        if base_scores[idx].item() >= self.click_threshold:
                            coverage[k] = True
                bonus = 0.0
                if action == 1 and house['id'] not in visited:
                    bonus = self.diversity_weight * (1.0 - len(visited) / len(houses))
                    visited.add(house['id'])
                discount = 1.0 / math.log(i + 2, 1.5)
                rank_reward = base_scores * discount
                click = self.click_reward * discount if base >= self.click_threshold and action == 1 else 0.0
                reward_vec = rank_reward + bonus + click
                if action == 1 and base < threshold:
                    reward_vec += LOW_SCORE_PENALTY
                terminate = self.max_select is not None and len(visited) >= self.max_select
                done = terminate or i == len(houses) - 1
                next_state = torch.tensor(houses[(i + 1) % len(houses)]['embedding'],
                                          dtype=torch.float, device=self.agent.device)
                self.agent.store(state, action, reward_vec, next_state, float(done))
                self.agent.train_step()
                total += base
                if terminate:
                    break
            miss = [k for k, v in coverage.items() if not v]
            if miss:
                penalty_vec = torch.tensor([
                    COVERAGE_PENALTY if k in miss else 0.0 for k in self.weight_keys
                ], dtype=torch.float, device=self.agent.device)
                self.agent.store(state, 0, penalty_vec, state, 1.0)
                self.agent.train_step()
            avg_score = total / max(1, len(houses))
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
            with torch.no_grad():
                q = self.agent.policy_net(state)[0]
                scalar_q = (q * w_tensor).sum(dim=1)
            scored.append((house, scalar_q[1].item()))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [h for h, _ in scored]

    def rank_with_scores(self, houses: List[dict]) -> List[tuple]:
        scored = []
        w_tensor = self._weights_to_tensor(self.weights)
        for house in houses:
            state = torch.tensor(house['embedding'], dtype=torch.float, device=self.agent.device)
            with torch.no_grad():
                q = self.agent.policy_net(state)[0]
                scalar_q = (q * w_tensor).sum(dim=1)
            scored.append((house, scalar_q[1].item()))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def update_weights(self, weights: dict) -> None:
        self.weights = weights
