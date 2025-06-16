import os
import sys

sys.path.append(os.path.abspath('.'))

from industrial_flexible.data_loader import load_instance
from industrial_flexible.environment import ScheduleEnvironment
import pytest
import math
import random
from industrial_flexible.metrics import hypervolume, diversity

torch = pytest.importorskip("torch", reason="torch required for CoopHybrid")
from industrial_flexible.model_interface import CoopHybrid


def test_coop_hybrid_runs():
    random.seed(42)
    torch.manual_seed(42)
    instance_path = os.path.join('flexible-job-shop', 'Instances', 'Small', 'Ins.#1.csv')
    jobs = load_instance(instance_path)
    env = ScheduleEnvironment(jobs)
    weights = [(0.7, 0.3), (0.5, 0.5), (0.2, 0.8)]
    opt = CoopHybrid(env, weights)
    results = opt.optimize(jobs)
    assert isinstance(results, list)
    assert len(results) == len(weights)
    for r in results:
        assert isinstance(r, tuple) and len(r) == 2
        assert r[0] >= 0 and r[1] >= 0

    hv = hypervolume([list(r) for r in results])
    div = diversity([list(r) for r in results])
    assert hv > 0 and div > 0

    random.seed(42)
    torch.manual_seed(42)
    opt2 = CoopHybrid(env, weights)
    results2 = opt2.optimize(jobs)
    hv2 = hypervolume([list(r) for r in results2])
    div2 = diversity([list(r) for r in results2])
    assert math.isclose(hv, hv2, rel_tol=1e-6)
    assert math.isclose(div, div2, rel_tol=1e-6)


def test_ga_to_rl_sharing():
    instance_path = os.path.join('flexible-job-shop', 'Instances', 'Small', 'Ins.#1.csv')
    jobs = load_instance(instance_path)
    env = ScheduleEnvironment(jobs)
    weights = [(0.6, 0.4), (0.4, 0.6)]
    opt = CoopHybrid(env, weights)
    results = opt.optimize(jobs)
    assert len(results) == len(weights)
    # NSGA-II should have stored GA samples for reuse
    assert len(opt.pool.samples) > 0
