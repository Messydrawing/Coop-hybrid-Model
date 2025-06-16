import random
import math
import logging
from collections import deque
from typing import List, Optional

EPS_PREF = 0.01
LOW_SCORE_PENALTY = -0.1
# Penalty applied at the end of each episode for objectives that were never
# sufficiently satisfied during selection
COVERAGE_PENALTY = -0.05

import torch
import torch.nn as nn
import torch.optim as optim

from utils import calculate_score

logger = logging.getLogger(__name__)
from ppo_agent import PreferenceActorCritic, PPOTrainer, RolloutBuffer


class ConditionalQNetwork(nn.Module):
    """Q-network conditioned on a weight vector."""

    def __init__(self, state_dim: int, weight_dim: int, hidden_dim: int,
                 action_dim: int = 2):
        super().__init__()
        self.weight_dim = weight_dim
        if weight_dim > 0:
            self.weight_embed = nn.Sequential(
                nn.Linear(weight_dim, hidden_dim // 2),
                nn.ReLU(),
            )
            self.scale = nn.Linear(hidden_dim // 2, state_dim)
            self.bias = nn.Linear(hidden_dim // 2, state_dim)
        else:
            self.weight_embed = None
            self.scale = None
            self.bias = None
        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state: torch.Tensor, weights: torch.Tensor | None = None):
        if self.weight_embed is not None:
            if weights is None:
                raise ValueError("Weight vector required")
            w = self.weight_embed(weights)
            scale = self.scale(w)
            bias = self.bias(w)
            x = state * scale + bias
        else:
            x = state
        return self.model(x)


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int = 2):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.model(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *transition):
        self.buffer.append(transition)

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        transposed = list(zip(*batch))
        if len(transposed) == 5:
            state, action, reward, next_state, done = transposed
            return (torch.stack(state),
                    torch.tensor(action, dtype=torch.long),
                    torch.tensor(reward, dtype=torch.float),
                    torch.stack(next_state),
                    torch.tensor(done, dtype=torch.float))
        else:
            state, weight, action, reward, next_state, next_weight, done = transposed
            return (torch.stack(state),
                    torch.stack(weight),
                    torch.tensor(action, dtype=torch.long),
                    torch.tensor(reward, dtype=torch.float),
                    torch.stack(next_state),
                    torch.stack(next_weight),
                    torch.tensor(done, dtype=torch.float))

    def __len__(self):
        return len(self.buffer)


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

    def sample(self, batch_size: int):
        prios = torch.tensor(self.priorities, dtype=torch.float)
        probs = prios.pow(self.alpha)
        probs /= probs.sum()
        indices = torch.multinomial(probs, batch_size, replacement=False)
        batch = [self.buffer[i] for i in indices.tolist()]
        transposed = list(zip(*batch))
        if len(transposed) == 5:
            state, action, reward, next_state, done = transposed
            data = (
                torch.stack(state),
                torch.tensor(action, dtype=torch.long),
                torch.tensor(reward, dtype=torch.float),
                torch.stack(next_state),
                torch.tensor(done, dtype=torch.float),
            )
        else:
            state, weight, action, reward, next_state, next_weight, done = transposed
            data = (
                torch.stack(state),
                torch.stack(weight),
                torch.tensor(action, dtype=torch.long),
                torch.tensor(reward, dtype=torch.float),
                torch.stack(next_state),
                torch.stack(next_weight),
                torch.tensor(done, dtype=torch.float),
            )
        return data, indices

    def update_priorities(self, indices, priorities):
        for idx, prio in zip(indices, priorities):
            self.priorities[int(idx)] = float(prio) + 1e-6

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, state_dim: int, hidden_dim: int = 64, lr: float = 5e-4,
                 gamma: float = 0.99, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.1, epsilon_decay: float = 0.9995,
                 buffer_size: int = 10000, batch_size: int = 32,
                 target_update: int = 10, double_dqn: bool = True,
                 weight_dim: int = 0, prioritized_replay: bool = False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.weight_dim = weight_dim
        if weight_dim > 0:
            self.policy_net = ConditionalQNetwork(state_dim, weight_dim, hidden_dim).to(self.device)
            self.target_net = ConditionalQNetwork(state_dim, weight_dim, hidden_dim).to(self.device)
        else:
            self.policy_net = QNetwork(state_dim, hidden_dim).to(self.device)
            self.target_net = QNetwork(state_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.prioritized_replay = prioritized_replay
        if prioritized_replay:
            self.memory = PrioritizedReplayBuffer(buffer_size)
        else:
            self.memory = ReplayBuffer(buffer_size)
        self.steps = 0
        self.double_dqn = double_dqn

    def perturb_parameters(self, sigma: float) -> None:
        """Add Gaussian noise to policy network parameters."""
        with torch.no_grad():
            for p in self.policy_net.parameters():
                p.add_(torch.randn_like(p) * sigma)
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def select_action(self, state: torch.Tensor, weight: torch.Tensor | None = None) -> int:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        if random.random() < self.epsilon:
            return random.randrange(2)
        with torch.no_grad():
            if self.weight_dim > 0:
                q_values = self.policy_net(state.to(self.device), weight.to(self.device))
            else:
                q_values = self.policy_net(state.to(self.device))
            return int(torch.argmax(q_values).item())

    def store(self, state, weight, action, reward, next_state, next_weight, done):
        """Store transition without altering tensor devices."""
        # States may already reside on GPU, so avoid unnecessary copies.
        if self.weight_dim > 0:
            self.memory.push(state, weight, action, reward, next_state, next_weight, done)
        else:
            self.memory.push(state, action, reward, next_state, done)

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return
        if self.prioritized_replay:
            sample, indices = self.memory.sample(self.batch_size)
        else:
            sample = self.memory.sample(self.batch_size)
        if self.weight_dim > 0:
            states, weights, actions, rewards, next_states, next_weights, dones = sample
            weights = weights.to(self.device)
            next_weights = next_weights.to(self.device)
        else:
            states, actions, rewards, next_states, dones = sample
            weights = next_weights = None
        states = states.to(self.device)
        next_states = next_states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)

        if self.weight_dim > 0:
            q_values = self.policy_net(states, weights)
        else:
            q_values = self.policy_net(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze()

        with torch.no_grad():
            if self.double_dqn:
                if self.weight_dim > 0:
                    next_actions = self.policy_net(next_states, next_weights).argmax(1)
                    next_q = self.target_net(next_states, next_weights).gather(1, next_actions.unsqueeze(1)).squeeze()
                else:
                    next_actions = self.policy_net(next_states).argmax(1)
                    next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze()
            else:
                if self.weight_dim > 0:
                    next_q = self.target_net(next_states, next_weights).max(1)[0]
                else:
                    next_q = self.target_net(next_states).max(1)[0]
        target = rewards + (1 - dones) * self.gamma * next_q
        td_errors = (target - q_values).abs()
        loss = nn.functional.mse_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.prioritized_replay:
            self.memory.update_priorities(indices.tolist(), td_errors.detach().cpu().tolist())
        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())


class RLRanker:
    """根据用户偏好对房产进行排序，可选 DQN 或 PPO"""

    def __init__(self, criteria: dict, preferences: dict, state_dim: int,
                 algorithm: str = 'dqn', max_select: Optional[int] = None):
        self.criteria = criteria
        self.weights = preferences.get('weights', {})
        self.weight_keys = list(self.weights.keys())
        self.weight_dim = len(self.weight_keys)
        eps_start = preferences.get('epsilon_start', 1.0)
        eps_end = preferences.get('epsilon_end', 0.1)
        eps_decay = preferences.get('epsilon_decay', 0.9995)
        self.diversity_weight = preferences.get('diversity_weight', 0.45)
        self.click_threshold = preferences.get('click_threshold', 80.0)
        self.click_reward = preferences.get('click_reward', 1.2)
        self.algorithm = algorithm
        self.max_select = max_select
        if algorithm == 'ppo':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.actor_critic = PreferenceActorCritic(state_dim, self.weight_dim).to(self.device)
            self.trainer = PPOTrainer(self.actor_critic, lr=5e-4)
            self.rollout = RolloutBuffer()
        else:
            self.agent = DQNAgent(state_dim, lr=5e-4,
                                  epsilon_start=eps_start,
                                  epsilon_end=eps_end,
                                  epsilon_decay=eps_decay,
                                  double_dqn=True,
                                  weight_dim=self.weight_dim,
                                  prioritized_replay=preferences.get('prioritized_replay', False))

    def _weights_to_tensor(self, weights: dict) -> torch.Tensor:
        device = self.agent.device if self.algorithm != 'ppo' else self.device
        return torch.tensor([
            max(weights.get(k, 0.0), EPS_PREF) for k in self.weight_keys
        ], dtype=torch.float, device=device)

    def train(self, houses: List[dict], episodes: int = 100, weight_sampler=None,
              sampler=None, verbose: bool = False) -> list:
        """Train agent and return average weighted score per episode."""
        if not houses:
            return []
        episode_scores = []
        for ep in range(episodes):
            if self.algorithm != 'ppo':
                self.agent.epsilon = max(0.5, self.agent.epsilon)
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
            if self.algorithm == 'ppo':
                self.rollout.clear()
            for i, house in enumerate(houses):
                state = torch.tensor(
                    house['embedding'], dtype=torch.float,
                    device=self.device if self.algorithm == 'ppo' else self.agent.device,
                )
                if self.algorithm == 'ppo':
                    probs, value = self.actor_critic(state.unsqueeze(0), w_tensor.unsqueeze(0))
                    probs = torch.clamp(probs, 1e-6, 1.0)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                    if torch.any(torch.isnan(probs)):
                        probs = torch.full_like(probs, 1.0 / probs.size(-1))
                    dist = torch.distributions.Categorical(probs.squeeze(0))
                    action = int(dist.sample().item())
                    log_prob = dist.log_prob(torch.tensor(action, device=self.device))
                else:
                    action = self.agent.select_action(state, w_tensor)
                base = calculate_score(house, self.criteria, ep_weights) if action == 1 else 0.0
                if action == 1:
                    for k in self.weight_keys:
                        score_k = calculate_score(house, self.criteria, {k: 1.0})
                        if score_k >= self.click_threshold:
                            coverage[k] = True
                bonus = 0.0
                if action == 1 and house['id'] not in visited:
                    bonus = self.diversity_weight * (1.0 - len(visited) / len(houses))
                    visited.add(house['id'])
                discount = 1.0 / math.log(i + 2, 1.5)
                rank_reward = base * discount if action == 1 else 0.0
                click = self.click_reward * discount if base >= self.click_threshold and action == 1 else 0.0
                reward = rank_reward + bonus + click
                if action == 1 and base < threshold:
                    reward += LOW_SCORE_PENALTY
                terminate = self.max_select is not None and len(visited) >= self.max_select
                done = terminate or i == len(houses) - 1
                if self.algorithm == 'ppo':
                    self.rollout.push(state, w_tensor, action, log_prob.detach(), reward, value.squeeze(0).detach(), float(done))
                else:
                    next_state = torch.tensor(
                        houses[(i + 1) % len(houses)]['embedding'], dtype=torch.float,
                        device=self.agent.device,
                    )
                    self.agent.store(state, w_tensor, action, reward, next_state, w_tensor, float(done))
                    self.agent.train_step()
                total += base
                if terminate:
                    break
            if self.algorithm == 'ppo':
                self.trainer.update(self.rollout)
            else:
                miss = sum(1 for v in coverage.values() if not v)
                if miss:
                    penalty = COVERAGE_PENALTY * miss
                    final_state = state
                    self.agent.store(final_state, w_tensor, 0, penalty, final_state, w_tensor, 1.0)
                    self.agent.train_step()
            avg_score = total / max(1, len(houses))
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
                device=self.device if self.algorithm == 'ppo' else self.agent.device
            )
            with torch.no_grad():
                if self.algorithm == 'ppo':
                    probs, _ = self.actor_critic(state.unsqueeze(0), w_tensor.unsqueeze(0))
                    probs = torch.clamp(probs, 1e-6, 1.0)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                    if torch.any(torch.isnan(probs)):
                        probs = torch.full_like(probs, 1.0 / probs.size(-1))
                    score = probs.squeeze(0)[1].item()
                else:
                    q = self.agent.policy_net(state, w_tensor)
                    score = q[1].item()
            scored.append((house, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [h for h, _ in scored]

    def rank_with_scores(self, houses: List[dict]) -> List[tuple]:
        """返回按得分排序的 (house, score) 列表"""
        scored = []
        w_tensor = self._weights_to_tensor(self.weights)
        for house in houses:
            state = torch.tensor(
                house['embedding'], dtype=torch.float,
                device=self.device if self.algorithm == 'ppo' else self.agent.device
            )
            with torch.no_grad():
                if self.algorithm == 'ppo':
                    probs, _ = self.actor_critic(state.unsqueeze(0), w_tensor.unsqueeze(0))
                    probs = torch.clamp(probs, 1e-6, 1.0)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                    if torch.any(torch.isnan(probs)):
                        probs = torch.full_like(probs, 1.0 / probs.size(-1))
                    score = probs.squeeze(0)[1].item()
                else:
                    q = self.agent.policy_net(state, w_tensor)
                    score = q[1].item()
            scored.append((house, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def update_weights(self, weights: dict) -> None:
        """在训练过程中动态调整权重"""
        self.weights = weights

