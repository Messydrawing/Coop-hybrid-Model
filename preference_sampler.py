import random

import numpy as np

from evolutionary_optimizer import EvolutionaryOptimizer


class PreferenceSampler:
    """Sample preference weights based on optimizer archive clusters."""

    def __init__(self, optimizer: EvolutionaryOptimizer, num_clusters: int = 3):
        self.optimizer = optimizer
        self.num_clusters = max(num_clusters, len(optimizer.objective_keys) // 2)
        self.extremes = []
        for obj in optimizer.objective_keys:
            w = {k: 0.0 for k in optimizer.objective_keys}
            w[obj] = 1.0
            self.extremes.append(w)

    def _kmeans(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Simple k-means implementation."""
        if len(data) == 0:
            return np.zeros((0, data.shape[1])), np.array([], dtype=int)
        if len(data) <= self.num_clusters:
            labels = np.arange(len(data))
            return data, labels
        idx = np.random.choice(len(data), self.num_clusters, replace=False)
        centers = data[idx]
        for _ in range(10):
            dists = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = dists.argmin(axis=1)
            new_centers = []
            for i in range(self.num_clusters):
                members = data[labels == i]
                if len(members) > 0:
                    new_centers.append(members.mean(axis=0))
                else:
                    new_centers.append(centers[i])
            centers = np.array(new_centers)
        return centers, labels

    def sample(self) -> dict:
        """Return a new preference weight vector."""
        if not self.optimizer.archive:
            return random.choice(self.extremes)
        data = np.array([
            self.optimizer.evaluate_objectives(h)
            for h in self.optimizer.archive
        ], dtype=float)
        centers, labels = self._kmeans(data)
        counts = np.bincount(labels, minlength=len(centers))
        inv = 1.0 / (counts + 1)
        prob = inv / inv.sum()
        cluster = int(np.random.choice(len(centers), p=prob))
        center = np.abs(centers[cluster])
        if center.sum() == 0:
            center = np.ones_like(center)
        weights = center / center.sum()
        weight_dict = {
            key: float(w) for key, w in zip(self.optimizer.objective_keys, weights)
        }
        if random.random() < 0.1:
            return random.choice(self.extremes)
        return weight_dict

