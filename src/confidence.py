"""Simultaneous confidence sets for pair moments estimated from samples (Theorem 2.5)."""

from math import comb

import numpy as np

from src import config

PAIRS = 3


def degree_weight(degree: np.ndarray | int) -> np.ndarray:
    """w_j = 1 / ((j+1)(j+2)); the weights sum to one over j >= 0."""
    degree = np.asarray(degree, dtype=float)
    return 1.0 / ((degree + 1.0) * (degree + 2.0))


def moment_radius(
    size: np.ndarray | int, a: int, b: int, alpha: float = config.CONFIDENCE_ALPHA
) -> np.ndarray:
    """r_m(a, b) = x/(m eta) + eta/2 with k = floor(log2 m) and eta = sqrt(2x / 2^k).

    x = log(2 C(d,2) / (alpha w_a w_b w_k)).
    """
    size = np.asarray(size, dtype=float)
    if np.any(size < 1):
        raise ValueError("sample size must be at least one")
    block = np.floor(np.log2(size))
    weights = degree_weight(a) * degree_weight(b) * degree_weight(block)
    x = np.log(2.0 * comb(config.DIMENSION, 2) / (alpha * weights))
    eta = np.sqrt(2.0 * x / 2.0**block)
    return x / (size * eta) + eta / 2.0


def moment_intervals(
    sample: np.ndarray, level: int, alpha: float = config.CONFIDENCE_ALPHA
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper limits, shape (level+1, level+1), for E[X_i^a X_j^b].

    sample has shape (m, 2); limits are clipped to [-1, 1]; (0, 0) equals one.
    """
    powers = [np.vander(sample[:, axis], level + 1, increasing=True) for axis in (0, 1)]
    means = powers[0].T @ powers[1] / len(sample)
    radius = np.array(
        [[moment_radius(len(sample), a, b, alpha) for b in range(level + 1)]
         for a in range(level + 1)]
    )
    lower, upper = np.clip(means - radius, -1.0, 1.0), np.clip(means + radius, -1.0, 1.0)
    lower[0, 0] = upper[0, 0] = 1.0
    return lower, upper


def covers_all_prefixes(
    sample: np.ndarray, truth: np.ndarray, alpha: float = config.CONFIDENCE_ALPHA
) -> bool:
    """Whether every prefix interval of every moment a, b <= level contains the truth."""
    level = len(truth) - 1
    sizes = np.arange(1, len(sample) + 1)
    powers = [np.vander(sample[:, axis], level + 1, increasing=True) for axis in (0, 1)]
    for a in range(level + 1):
        for b in range(level + 1):
            means = np.cumsum(powers[0][:, a] * powers[1][:, b]) / sizes
            if np.any(np.abs(means - truth[a, b]) > moment_radius(sizes, a, b, alpha)):
                return False
    return True
