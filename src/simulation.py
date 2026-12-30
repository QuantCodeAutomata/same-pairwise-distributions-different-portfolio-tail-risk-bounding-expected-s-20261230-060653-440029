"""Paired replications of the complete and mixed sampling plans (sections 6.4, 6.5)."""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import partial
from typing import Sequence

import numpy as np

from data import generate_synthetic
from src import config, estimators

PLANS = ("complete", "mixed")


def plan_sizes(budget: int) -> tuple[int, int]:
    """(complete rows, extra rows per pair) of the mixed plan: 10T/13 and 5T/13."""
    if budget <= 0 or budget % config.BLOCK_COST:
        raise ValueError(f"budget must be a positive multiple of {config.BLOCK_COST}")
    blocks = budget // config.BLOCK_COST
    return blocks * config.BLOCK_COMPLETE_ROWS, blocks * config.BLOCK_PAIR_ROWS


def replicate(
    replication: int,
    budget: int,
    theta: float,
    qs: Sequence[Fraction],
    stream: tuple[int, ...],
) -> np.ndarray:
    """Estimates of one paired replication, shape (plans, tail masses).

    The mixed plan reuses the first 10T/13 of the T complete rows of the
    complete plan; its pair rows are fresh independent scenarios.
    """
    rng = generate_synthetic.replicate_rng(*stream, budget, replication)
    complete_count, pair_count = plan_sizes(budget)
    rows = generate_synthetic.complete_rows(rng, budget, theta)
    pairs = generate_synthetic.pair_rows(rng, pair_count)
    losses = rows @ np.full(config.DIMENSION, float(config.WEIGHT))
    benchmark = [estimators.empirical_shortfall(losses, q) for q in qs]
    mixed = estimators.pair_corrected_shortfall(rows[:complete_count], pairs, qs)
    return np.array([benchmark, mixed])


def run_replications(
    budget: int,
    theta: float,
    qs: Sequence[Fraction],
    replications: int,
    stream: tuple[int, ...],
    workers: int = config.WORKERS,
) -> np.ndarray:
    """Estimates of all replications, shape (replications, plans, tail masses).

    Every replication has its own seed, so results do not depend on workers.
    """
    task = partial(replicate, budget=budget, theta=theta, qs=tuple(qs), stream=stream)
    if workers == 1:
        return np.array([task(n) for n in range(replications)])
    with ProcessPoolExecutor(workers) as pool:
        return np.array(list(pool.map(task, range(replications), chunksize=64)))
