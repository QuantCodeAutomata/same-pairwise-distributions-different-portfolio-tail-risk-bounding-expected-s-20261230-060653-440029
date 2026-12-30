"""Pair density g, its distribution function and the Sarmanov family (section 5)."""

from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike

from src import config


def marginal_density(x: ArrayLike) -> np.ndarray:
    """g(x) = 3 (2 - x^2) / 10 on [-1, 1] and zero elsewhere."""
    x = np.asarray(x, dtype=float)
    return np.where(np.abs(x) <= 1.0, 0.3 * (2.0 - x**2), 0.0)


def marginal_cdf(x: ArrayLike) -> np.ndarray:
    """G(x) = 1/2 + 3x/5 - x^3/10 on [-1, 1] (section 6.4)."""
    x = np.clip(np.asarray(x, dtype=float), -1.0, 1.0)
    return 0.5 + 0.6 * x - 0.1 * x**3


def marginal_quantile(u: ArrayLike) -> np.ndarray:
    """Inverse of G: the root of x^3 - 6x + 10u - 5 = 0 in [-1, 1] (trigonometric form)."""
    u = np.asarray(u, dtype=float)
    if np.any((u < 0.0) | (u > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    angle = np.arccos(-(10.0 * u - 5.0) / (4.0 * np.sqrt(2.0)))
    return 2.0 * np.sqrt(2.0) * np.cos((angle - 2.0 * np.pi) / 3.0)


def marginal_moment(order: int) -> Fraction:
    """Exact E[X^order] under g; 7/25 for order 2."""
    if order < 0:
        raise ValueError("order must be nonnegative")
    if order % 2:
        return Fraction(0)
    return Fraction(3, 10) * (Fraction(4, order + 1) - Fraction(2, order + 3))


def family_density(points: ArrayLike, theta: float) -> np.ndarray:
    """f_theta = g(x) g(y) g(z) (1 + theta x y z) for points of shape (..., 3)."""
    points = np.asarray(points, dtype=float)
    return np.prod(marginal_density(points), axis=-1) * (1.0 + theta * np.prod(points, axis=-1))


def negative_log_hessian(points: ArrayLike, theta: float) -> np.ndarray:
    """-Hess log f_theta at interior points of shape (n, 3); result (n, 3, 3)."""
    x = np.atleast_2d(np.asarray(points, dtype=float))
    tilt = 1.0 + theta * np.prod(x, axis=1)
    if np.any(tilt <= 0.0):
        raise ValueError("f_theta must be positive at the evaluated points")
    gradient = theta * np.stack([x[:, 1] * x[:, 2], x[:, 0] * x[:, 2], x[:, 0] * x[:, 1]], axis=1)
    hessian = gradient[:, :, None] * gradient[:, None, :] / tilt[:, None, None] ** 2
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        cross = theta * x[:, k] / tilt
        hessian[:, i, j] -= cross
        hessian[:, j, i] -= cross
    for i in range(3):
        square = x[:, i] ** 2
        # -(log g)'' = 2 (2 + x^2) / (2 - x^2)^2
        hessian[:, i, i] += 2.0 * (2.0 + square) / (2.0 - square) ** 2
    return hessian


def positive_octant_probability(theta: Fraction) -> Fraction:
    """P(X1 > 0, X2 > 0, X3 > 0) = 1/8 + theta (9/40)^3 (equation 5.1)."""
    if abs(theta) > config.THETA_MAX:
        raise ValueError("theta outside the admissible family")
    return Fraction(1, 8) + theta * Fraction(9, 40) ** 3
