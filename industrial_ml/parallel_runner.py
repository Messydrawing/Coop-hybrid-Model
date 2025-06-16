from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple


class ParallelRunner:
    def __init__(self, environment, num_workers: int = 4):
        self.env = environment
        self.num_workers = num_workers

    def _worker(self, user_id, model):
        print(f"[Parallel ] Start user {user_id}")
        result = self.env.run_experiment(user_id, model)
        print(f"[Parallel ] End   user {user_id}")
        return result

    def run_experiments(self, user_ids: List[int], model) -> List[Tuple[int, List[int], set]]:
        results = []
        print(f"[Parallel ] Starting {len(user_ids)} users with {self.num_workers} workers")
        from concurrent.futures import as_completed
        with ProcessPoolExecutor(max_workers=self.num_workers) as exe:
            futures = {exe.submit(self._worker, uid, model): uid for uid in user_ids}
            for fut in as_completed(futures):
                res = fut.result()
                results.append(res)
                uid = futures[fut]
                print(f"[Parallel ] Result user {uid}")
        return results