"""Simulated scenarios of the three-desk model (sections 6.4 and 6.5)."""

from itertools import combinations

import numpy as np

from src import config, model

PAIRS: tuple[tuple[int, int], ...] = tuple(combinations(range(config.DIMENSION), 2))


def replicate_rng(*key: int) -> np.random.Generator:
    """Independent reproducible generator for the stream identified by key."""
    return np.random.default_rng(np.random.SeedSequence([config.SEED, *key]))


def complete_rows(rng: np.random.Generator, count: int, theta: float = 0.0) -> np.ndarray:
    """i.i.d. rows of f_theta, shape (count, 3).

    theta = 0 inverts G coordinatewise.  Otherwise proposals from f_0 are
    accepted with probability (1 + theta x y z) / (1 + |theta|) (section 6.5).
    """
    if count < 0:
        raise ValueError("count must be nonnegative")
    if abs(theta) > 1.0:
        raise ValueError("accept-reject requires |theta| <= 1")
    if theta == 0.0:
        return model.marginal_quantile(rng.random((count, config.DIMENSION)))
    accepted: list[np.ndarray] = []
    missing = count
    while missing > 0:
        size = int(missing * (1.0 + abs(theta)) * 1.05) + 16
        proposal = model.marginal_quantile(rng.random((size, config.DIMENSION)))
        keep = rng.random(size) * (1.0 + abs(theta)) <= 1.0 + theta * proposal.prod(axis=1)
        batch = proposal[keep][:missing]
        accepted.append(batch)
        missing -= len(batch)
    return np.concatenate(accepted) if accepted else np.empty((0, config.DIMENSION))


def pair_rows(rng: np.random.Generator, count: int) -> dict[tuple[int, int], np.ndarray]:
    """Fresh independent scenarios of each pair law g(x) g(y), each of shape (count, 2)."""
    return {pair: model.marginal_quantile(rng.random((count, 2))) for pair in PAIRS}
