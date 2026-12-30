"""Exact upper tail of S = X1 + X2 + X3 and expected shortfall bounds (section 5.1)."""

from fractions import Fraction
from functools import lru_cache
from math import factorial, floor
from typing import NamedTuple

from src import polynomial

# Deficit factors multiplied by the factorial of their degree (equation 5.2).
BASE_FACTOR = (1, 2, -2)
TILT_FACTOR = (1, 1, -6, 6)
# The same factors for a deficit beyond its upper end 2, written in u - 2.
BEYOND_BASE_FACTOR = (1, -2, -2)
BEYOND_TILT_FACTOR = (-1, 1, 6, 6)


class ShortfallRow(NamedTuple):
    """One certified row in the layout of Table 1."""

    q: Fraction
    theta: Fraction
    k: int
    h: Fraction
    lower: Fraction
    upper: Fraction


def _mix(base_product, tilt_product, theta: Fraction) -> tuple[Fraction, ...]:
    """Coefficients of base_product + theta tilt_product."""
    base = polynomial.coefficients(base_product)
    tilt = polynomial.coefficients(tilt_product)
    length = max(len(base), len(tilt))
    base += [Fraction(0)] * (length - len(base))
    tilt += [Fraction(0)] * (length - len(tilt))
    return tuple(a + theta * c for a, c in zip(base, tilt))


@lru_cache(maxsize=None)
def tail_coefficients(theta: Fraction) -> tuple[Fraction, ...]:
    """[v^d] of (1 + 2v - 2v^2)^3 + theta (1 + v - 6v^2 + 6v^3)^3, d = 0..9."""
    base = polynomial.from_coefficients(BASE_FACTOR)
    tilt = polynomial.from_coefficients(TILT_FACTOR)
    return _mix(base**3, tilt**3, theta)


@lru_cache(maxsize=None)
def beyond_coefficients(theta: Fraction) -> tuple[Fraction, ...]:
    """Coefficients of the region with one deficit above 2, needed for t < 1."""
    base = polynomial.from_coefficients(BASE_FACTOR)
    tilt = polynomial.from_coefficients(TILT_FACTOR)
    return _mix(
        base**2 * polynomial.from_coefficients(BEYOND_BASE_FACTOR),
        tilt**2 * polynomial.from_coefficients(BEYOND_TILT_FACTOR),
        theta,
    )


def _simplex_sum(order: int, budget: Fraction, values: tuple[Fraction, ...]) -> Fraction:
    """sum_d budget^(3+j+d) / (3+j+d)! times the d-th coefficient."""
    return sum(
        budget ** (3 + order + d) / factorial(3 + order + d) * value
        for d, value in enumerate(values)
    )


def tail_moment(order: int, strike: Fraction, theta: Fraction) -> Fraction:
    """T_j(t) = E_theta[1{S > t} (S - t)^j] for j in {0, 1} and 0 <= t <= 3.

    Equation (5.2) covers 1 <= t <= 3. Below 1 the deficit budget exceeds 2, and
    the part of the simplex outside the cube is removed by inclusion-exclusion.
    """
    if order not in (0, 1):
        raise ValueError("order must be 0 or 1")
    if not 0 <= strike <= 3:
        raise ValueError("the sum strike must lie in [0, 3]")
    budget = 3 - Fraction(strike)
    total = _simplex_sum(order, budget, tail_coefficients(theta))
    if budget > 2:
        total -= 3 * _simplex_sum(order, budget - 2, beyond_coefficients(theta))
    return Fraction(27, 1000) * total


@lru_cache(maxsize=None)
def cutoff_bracket(q: Fraction, theta: Fraction, bits: int) -> int:
    """Integer k with T_0(k/2^bits) > q > T_0((k+1)/2^bits), by bisection of the sum strike."""
    scale = 2**bits
    low, high = 0, 3 * scale
    if not tail_moment(0, Fraction(0), theta) > q > tail_moment(0, Fraction(3), theta):
        raise ValueError("the sum cutoff does not lie in (0, 3)")
    while high - low > 1:
        middle = (low + high) // 2
        mass = tail_moment(0, Fraction(middle, scale), theta)
        if mass == q:
            raise ArithmeticError("cutoff is dyadic; the strict bracket does not exist")
        if mass > q:
            low = middle
        else:
            high = middle
    return low


def shortfall_bounds(q: Fraction, theta: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Bounds (l + T_1(r)/q)/3 <= H_q(f_theta) <= (r + T_1(l)/q)/3 (equation 5.3)."""
    k = cutoff_bracket(q, theta, bits)
    left, right = Fraction(k, 2**bits), Fraction(k + 1, 2**bits)
    lower = (left + tail_moment(1, right, theta) / q) / 3
    upper = (right + tail_moment(1, left, theta) / q) / 3
    assert lower <= upper
    return lower, upper


def certified_row(q: Fraction, theta: Fraction, bits: int, decimals: int) -> ShortfallRow:
    """Row of Table 1: h with h < H_q(f_theta) <= h + 10^-decimals."""
    lower, upper = shortfall_bounds(q, theta, bits)
    scale = 10**decimals
    h = Fraction(floor(lower * scale), scale)
    if not (h < lower and upper <= h + Fraction(1, scale)):
        raise ArithmeticError(f"bracket of {bits} bits does not fix {decimals} decimals")
    return ShortfallRow(q, theta, cutoff_bracket(q, theta, bits), h, lower, upper)


def shortfall_midpoint(q: Fraction, theta: Fraction, bits: int) -> tuple[float, float]:
    """Midpoint and width of the shortfall bracket."""
    lower, upper = shortfall_bounds(q, theta, bits)
    return float((lower + upper) / 2), float(upper - lower)


def exceeds_level(q: Fraction, theta: Fraction, level: Fraction, bits: int) -> bool:
    """Whether H_q(f_theta) > level, refining the cutoff bracket until decided."""
    for extra in (0, 20, 60, 140):
        lower, upper = shortfall_bounds(q, theta, bits + extra)
        if lower > level:
            return True
        if upper < level:
            return False
    raise ArithmeticError("shortfall cannot be separated from the level")


def breach_boundary(
    q: Fraction,
    level: Fraction,
    low: Fraction,
    high: Fraction,
    tolerance: Fraction,
    bits: int,
) -> tuple[Fraction, Fraction]:
    """Enclosure of theta_lim with H_q(f_theta_lim) = level by bisection in theta.

    H_q is strictly increasing in theta for 0 < q < 1/6 (Proposition 5.1).
    """
    if exceeds_level(q, low, level, bits) or not exceeds_level(q, high, level, bits):
        raise ValueError("[low, high] does not bracket the boundary")
    while high - low > tolerance:
        middle = (low + high) / 2
        if exceeds_level(q, middle, level, bits):
            high = middle
        else:
            low = middle
    return low, high
