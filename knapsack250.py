import random
from typing import List


class Knapsack250Adapter:
    """250-item multi-objective knapsack adapter."""

    def __init__(self, n_obj: int = 2, capacity: int = 100):
        self.n_items = 250
        self.n_obj = n_obj
        self.capacity = capacity
        self.weights = [random.randint(1, 10) for _ in range(self.n_items)]
        self.profits = [
            [random.randint(1, 20) for _ in range(n_obj)]
            for _ in range(self.n_items)
        ]
        self.objective_keys = [f"f{i+1}" for i in range(n_obj)]

    def random_solution(self) -> dict:
        vec = [random.randint(0, 1) for _ in range(self.n_items)]
        ind = {"id": random.randint(0, int(1e9)), "embedding": vec}
        self.evaluate(ind)
        return ind

    def random_population(self, size: int) -> List[dict]:
        return [self.random_solution() for _ in range(size)]

    def evaluate(self, individual: dict) -> None:
        vec = individual["embedding"]
        weight = sum(w * x for w, x in zip(self.weights, vec))
        profits = [0 for _ in range(self.n_obj)]
        for i, x in enumerate(vec):
            if x:
                for j in range(self.n_obj):
                    profits[j] += self.profits[i][j]
        if weight > self.capacity:
            penalty = weight - self.capacity
            profits = [p - penalty for p in profits]
        for k, v in zip(self.objective_keys, profits):
            individual[k] = -v  # minimization in optimizer

    def crossover(self, a: dict, b: dict) -> dict:
        cut = random.randint(1, self.n_items - 1)
        child_vec = a["embedding"][:cut] + b["embedding"][cut:]
        child = {"id": random.randint(0, int(1e9)), "embedding": child_vec}
        self.evaluate(child)
        return child

    def mutate(self, individual: dict, sigma: float = 0.05) -> dict:
        vec = individual["embedding"][:]
        for i in range(self.n_items):
            if random.random() < sigma:
                vec[i] = 1 - vec[i]
        child = {"id": random.randint(0, int(1e9)), "embedding": vec}
        self.evaluate(child)
        return child
