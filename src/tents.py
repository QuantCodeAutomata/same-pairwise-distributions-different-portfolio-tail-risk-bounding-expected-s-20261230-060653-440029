"""Tent tests of log-concavity of f(x) exp(kappa |x|^2 / 2) (section 2, equation 2.3).

T_{j,a}(x) = exp(kappa |x|^2 / 2) prod_i (1 - |x_i - a_i| / 2^-j)_+ and the test
requires B_j(a) B_j(b) <= B_j((a+b)/2)^2 with B_j(c) = E[T_{j,c}(X)].
"""

from functools import lru_cache
from typing import NamedTuple, Sequence

import numpy as np
from scipy.stats import qmc

from src import config, model

QUADRATURE_NODES, QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(40)


class TentTest(NamedTuple):
    """One midpoint test: scale 2^-j and centers a, b of R^3."""

    pair_index: int
    scale_index: int
    a: tuple[float, ...]
    b: tuple[float, ...]

    @property
    def radius(self) -> float:
        """r_j = 2^-j."""
        return 2.0**-self.scale_index

    @property
    def centers(self) -> tuple[tuple[float, ...], ...]:
        """(a, b, midpoint)."""
        middle = tuple((u + v) / 2.0 for u, v in zip(self.a, self.b))
        return self.a, self.b, middle


def center_pairs(count: int) -> np.ndarray:
    """First count center pairs (a, b), shape (count, 2, 3).

    The paper asks for a fixed dense sequence.  This one is the Halton sequence in
    [-2, 2]^6; tents centered farther out vanish on K at every scale.
    """
    sampler = qmc.Halton(d=2 * config.DIMENSION, scramble=False)
    sampler.fast_forward(config.CENTER_SEQUENCE_SKIP)
    return (4.0 * sampler.random(count) - 2.0).reshape(count, 2, config.DIMENSION)


def level_tests(level: int) -> list[TentTest]:
    """Tests of level n: scales 0..n for the first n+1 center pairs."""
    if level < 0:
        raise ValueError("level must be nonnegative")
    pairs = center_pairs(level + 1)
    return [
        TentTest(k, j, tuple(pairs[k, 0]), tuple(pairs[k, 1]))
        for k in range(level + 1)
        for j in range(level + 1)
    ]


def axis_factor(points: np.ndarray, center: float, radius: float) -> np.ndarray:
    """exp(kappa x^2 / 2) (1 - |x - a| / r)_+ on one axis."""
    weight = np.exp(float(config.KAPPA) * points**2 / 2.0)
    return weight * np.clip(1.0 - np.abs(points - center) / radius, 0.0, None)


def tent_bound(center: Sequence[float], radius: float) -> float:
    """max over K of T_{j,a}; attained coordinatewise at a_i clipped to [-1, 1]."""
    return float(
        np.prod([axis_factor(np.clip(c, -1.0, 1.0), c, radius) for c in center])
    )


@lru_cache(maxsize=None)
def axis_integrals(center: float, radius: float) -> tuple[float, float]:
    """int g(x) x^m exp(kappa x^2/2) (1-|x-a|/r)_+ dx over [-1, 1] for m = 0, 1."""
    breaks = np.unique(np.clip([center - radius, center, center + radius], -1.0, 1.0))
    totals = np.zeros(2)
    for low, high in zip(breaks[:-1], breaks[1:]):
        x = (low + high) / 2.0 + (high - low) / 2.0 * QUADRATURE_NODES
        values = model.marginal_density(x) * axis_factor(x, center, radius)
        values *= (high - low) / 2.0 * QUADRATURE_WEIGHTS
        totals += [values.sum(), (values * x).sum()]
    return float(totals[0]), float(totals[1])


def family_value(center: Sequence[float], radius: float, theta: float) -> float:
    """B_j(a) under f_theta, which factorizes over the axes."""
    plain, tilted = zip(*(axis_integrals(float(c), radius) for c in center))
    return float(np.prod(plain) + theta * np.prod(tilted))


def violation(values: Sequence[float]) -> float:
    """sqrt(B(a) B(b)) - B(midpoint); positive when the test fails."""
    left, right, middle = values
    return float(np.sqrt(max(left, 0.0) * max(right, 0.0)) - middle)


def family_violation(test: TentTest, theta: float) -> float:
    """Violation of one test by f_theta."""
    return violation([family_value(c, test.radius, theta) for c in test.centers])


def targeted_test(scale_index: int, height: float, offset: float) -> TentTest:
    """Test across (0, 0, height) along the direction (1, 1, 0).

    This is where the curvature bound of Proposition 5.1 is first lost.
    """
    return TentTest(-1, scale_index, (offset, offset, height), (-offset, -offset, height))


def first_rejecting_level(theta: float, max_level: int) -> int | None:
    """Smallest level n <= max_level whose tests reject f_theta, or None."""
    pairs = center_pairs(max_level + 1)
    best: int | None = None
    for k in range(max_level + 1):
        if best is not None and k >= best:
            break
        for j in range(max_level + 1 if best is None else best):
            test = TentTest(k, j, tuple(pairs[k, 0]), tuple(pairs[k, 1]))
            if family_violation(test, theta) > config.FEASIBILITY_TOLERANCE:
                level = max(k, j)
                best = level if best is None else min(best, level)
                break
    return best
