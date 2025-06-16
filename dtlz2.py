import math
import random
from typing import List


class DTLZ2Adapter:
    """Simple adapter implementing the DTLZ2 test function."""

    def __init__(self, n_var: int = 12, n_obj: int = 3):
        self.n_var = n_var
        self.n_obj = n_obj
        self.objective_keys = [f"f{i+1}" for i in range(n_obj)]

    def random_solution(self) -> dict:
        x = [random.random() for _ in range(self.n_var)]
        ind = {"id": random.randint(0, int(1e9)), "embedding": x}
        self.evaluate(ind)
        return ind

    def random_population(self, size: int) -> List[dict]:
        return [self.random_solution() for _ in range(size)]

    def evaluate(self, individual: dict) -> None:
        x = individual["embedding"]
        m = self.n_obj
        g = sum((xi - 0.5) ** 2 for xi in x[m - 1 :])
        f_vals = []
        for i in range(m):
            prod = 1 + g
            for xj in x[: m - i - 1]:
                prod *= math.cos(xj * math.pi / 2)
            if i > 0:
                prod *= math.sin(x[m - i - 1] * math.pi / 2)
            f_vals.append(prod)
        for k, v in zip(self.objective_keys, f_vals):
            individual[k] = v

    def crossover(self, a: dict, b: dict) -> dict:
        alpha = random.random()
        child_vec = [alpha * x + (1 - alpha) * y for x, y in zip(a["embedding"], b["embedding"])]
        child = {"id": random.randint(0, int(1e9)), "embedding": child_vec}
        self.evaluate(child)
        return child

    def mutate(self, individual: dict, sigma: float = 0.1) -> dict:
        vec = individual["embedding"]
        new_vec = []
        for v in vec:
            nv = v + random.gauss(0.0, sigma)
            nv = min(1.0, max(0.0, nv))
            new_vec.append(nv)
        child = {"id": random.randint(0, int(1e9)), "embedding": new_vec}
        self.evaluate(child)
        return child
