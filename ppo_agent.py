import math
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim


class PreferenceActorCritic(nn.Module):
    """Actor-Critic networks conditioned on preference weights."""

    def __init__(self, state_dim: int, weight_dim: int, hidden_dim: int = 64,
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
        in_dim = state_dim
        self.actor = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1),
        )
        self.critic = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, weight: torch.Tensor | None = None):
        if self.weight_embed is not None:
            if weight is None:
                raise ValueError("Weight tensor required")
            w = self.weight_embed(weight)
            scale = self.scale(w)
            bias = self.bias(w)
            x = state * scale + bias
        else:
            x = state
        probs = self.actor(x)
        value = self.critic(x).squeeze(-1)
        return probs, value


@dataclass
class Transition:
    state: torch.Tensor
    weight: torch.Tensor | None
    action: int
    log_prob: torch.Tensor
    reward: float
    value: torch.Tensor
    done: float


class RolloutBuffer:
    def __init__(self):
        self.data: List[Transition] = []

    def push(self, *args):
        self.data.append(Transition(*args))

    def clear(self):
        self.data.clear()

    def __len__(self):
        return len(self.data)


class PPOTrainer:
    def __init__(self, model: PreferenceActorCritic, lr: float = 3e-4,
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 eps_clip: float = 0.2, value_coef: float = 0.5,
                 entropy_coef: float = 0.01, update_epochs: int = 4,
                 batch_size: int = 32):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        self.batch_size = batch_size

    def compute_returns(self, rollouts: List[Transition]) -> tuple[torch.Tensor, torch.Tensor]:
        rewards = []
        values = []
        dones = []
        for tr in rollouts:
            rewards.append(tr.reward)
            values.append(tr.value)
            dones.append(tr.done)
        device = values[0].device if len(values) > 0 else torch.device('cpu')
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        values = torch.stack(values).to(device)
        dones = torch.tensor(dones, dtype=torch.float, device=device)
        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)
        next_value = torch.tensor(0.0, device=device)
        next_advantage = torch.tensor(0.0, device=device)
        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * mask - values[t]
            next_advantage = delta + self.gamma * self.gae_lambda * mask * next_advantage
            advantages[t] = next_advantage
            next_value = values[t]
        returns = advantages + values.detach()
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )
        return returns, advantages

    def update(self, rollouts: RolloutBuffer):
        if len(rollouts) == 0:
            return
        returns, advantages = self.compute_returns(rollouts.data)
        states = torch.stack([tr.state for tr in rollouts.data])
        if rollouts.data[0].weight is not None:
            weights = torch.stack([tr.weight for tr in rollouts.data])
        else:
            weights = None
        actions = torch.tensor(
            [tr.action for tr in rollouts.data],
            dtype=torch.long,
            device=states.device,
        )
        old_log_probs = torch.stack([tr.log_prob for tr in rollouts.data])

        for _ in range(self.update_epochs):
            for idx in range(0, len(actions), self.batch_size):
                end = idx + self.batch_size
                batch_slice = slice(idx, end)
                b_states = states[batch_slice]
                b_actions = actions[batch_slice]
                b_returns = returns[batch_slice]
                b_adv = advantages[batch_slice]
                b_old_log = old_log_probs[batch_slice]
                if weights is not None:
                    b_weights = weights[batch_slice]
                    probs, values = self.model(b_states, b_weights)
                else:
                    probs, values = self.model(b_states)
                # guard against numerical issues that can yield NaNs
                probs = torch.clamp(probs, 1e-6, 1.0)
                probs = probs / probs.sum(dim=-1, keepdim=True)
                if torch.any(torch.isnan(probs)):
                    probs = torch.full_like(probs, 1.0 / probs.size(-1))
                dist = torch.distributions.Categorical(probs)
                log_probs = dist.log_prob(b_actions)
                ratio = torch.exp(log_probs - b_old_log)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, b_returns)
                entropy = dist.entropy().mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        rollouts.clear()

