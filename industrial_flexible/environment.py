from __future__ import annotations
from typing import Dict, List, Tuple

from industrial_flexible.data_loader import Job


class ScheduleEnvironment:
    """Simulate schedules and compute simple objectives."""

    def __init__(self, jobs: List[Job]):
        self.jobs = jobs

    def simulate(self, schedule: Dict[int, List[int]]) -> Tuple[int, int]:
        """Compute makespan and machine load imbalance for a given schedule.

        Args:
            schedule: mapping job_id -> list of machine ids for each operation
        Returns:
            makespan, load imbalance (max load - min load)
        """
        machine_available: Dict[int, int] = {}
        job_complete: Dict[int, int] = {}

        for job in self.jobs:
            j_load = job_complete.setdefault(job.job_id, 0)
            assigns = schedule.get(job.job_id, [])
            for op_idx, op in enumerate(job.operations):
                if op_idx >= len(assigns):
                    # if missing assignment choose first machine
                    machine, pt = op.machines[0]
                else:
                    machine = assigns[op_idx]
                    # find processing time
                    pt = next((t for m, t in op.machines if m == machine), None)
                    if pt is None:
                        machine, pt = op.machines[0]
                start = max(machine_available.get(machine, 0), job_complete[job.job_id])
                finish = start + pt
                machine_available[machine] = finish
                job_complete[job.job_id] = finish

        makespan = max(job_complete.values()) if job_complete else 0
        if machine_available:
            loads = list(machine_available.values())
            load_imbalance = max(loads) - min(loads)
        else:
            load_imbalance = 0
        return makespan, load_imbalance
