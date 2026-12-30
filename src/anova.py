"""ANOVA variance components of the shortfall influence function at independence.

Sections 4.3 and 6.3: psi = z_t0 - P0 z_t0 with z_t = (L - t)_+ / q.  All
quantities are exact rational polynomials in the deficit budget b = 3 - 3 t0.
"""

from fractions import Fraction
from math import comb
from typing import NamedTuple

from sympy.polys.rings import PolyElement

from src import polynomial, tail

SUBSET_SIZES = (1, 2, 3)


class VarianceComponents(NamedTuple):
    """Certified bounds of v_1, v_2, v_3 (dicts keyed by subset size)."""

    q: Fraction
    deficit_bracket: tuple[Fraction, Fraction]
    lower: dict[int, Fraction]
    upper: dict[int, Fraction]

    @property
    def midpoint(self) -> dict[int, Fraction]:
        """Midpoints of the bounds."""
        return {k: (self.lower[k] + self.upper[k]) / 2 for k in SUBSET_SIZES}


def deficit_bracket(q: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Rational bracket of b = 3 - 3 t0 with P0(S > 3 t0) = q."""
    k = tail.cutoff_bracket(q, Fraction(0), bits)
    return 3 - Fraction(k + 1, 2**bits), 3 - Fraction(k, 2**bits)


def squared_expectation_polynomials() -> dict[int, PolyElement]:
    """M_k(b) = I^k (I^(3-k) p)^2 with p(b) = b, for k = 0..3 (section 6.3)."""
    p = polynomial.B
    return {k: polynomial.apply_i(polynomial.apply_i(p, 3 - k) ** 2, k) for k in range(4)}


def variance_components(q: Fraction, bits: int) -> VarianceComponents:
    """v_k = (1/(9 q^2)) sum_j (-1)^(k-j) C(k, j) M_j for k = 1, 2, 3.

    Each M_j is nondecreasing in b, so positive terms take one end of the
    cutoff bracket and negative terms the other.
    """
    low, high = deficit_bracket(q, bits)
    moments = squared_expectation_polynomials()
    at_low = {j: polynomial.evaluate(m, low) for j, m in moments.items()}
    at_high = {j: polynomial.evaluate(m, high) for j, m in moments.items()}
    lower, upper = {}, {}
    for k in SUBSET_SIZES:
        terms = [(j, (-1) ** (k - j) * comb(k, j)) for j in range(k + 1)]
        lower[k] = sum(c * (at_low[j] if c > 0 else at_high[j]) for j, c in terms) / (9 * q**2)
        upper[k] = sum(c * (at_high[j] if c > 0 else at_low[j]) for j, c in terms) / (9 * q**2)
        assert 0 < lower[k] <= upper[k]
    return VarianceComponents(q, (low, high), lower, upper)


def complete_variance(v: dict[int, Fraction]) -> Fraction:
    """V0 = 3 v1 + 3 v2 + v3 = P0 psi^2."""
    return 3 * v[1] + 3 * v[2] + v[3]


def critical_pair_price(v: dict[int, Fraction]) -> Fraction:
    """c* = (2 v1 + v2) / V0 (Corollary 4.3 with d = 3, equal weights, pairs only)."""
    return (2 * v[1] + v[2]) / complete_variance(v)


def _pattern_terms(v: dict[int, Fraction], price: Fraction) -> list[tuple[Fraction, Fraction]]:
    """(numerator, slope of the denominator in s) for the three terms of F_c."""
    return [
        (3 * v[1], Fraction(2, 3) / price - 1),
        (3 * v[2], Fraction(1, 3) / price - 1),
        (v[3], Fraction(-1)),
    ]


def allocation_variance(share: Fraction, v: dict[int, Fraction], price: Fraction) -> Fraction:
    """F_c(s) = 3v1/(1-s+2s/(3c)) + 3v2/(1-s+s/(3c)) + v3/(1-s), 0 <= s < 1."""
    if not 0 <= share < 1:
        raise ValueError("the pair share must lie in [0, 1)")
    return sum(n / (1 + slope * share) for n, slope in _pattern_terms(v, price))


def allocation_derivative(share: Fraction, v: dict[int, Fraction], price: Fraction) -> Fraction:
    """Derivative of F_c in the pair share."""
    return sum(-n * slope / (1 + slope * share) ** 2 for n, slope in _pattern_terms(v, price))


def optimal_pair_share(
    v: dict[int, Fraction], price: Fraction, tolerance: Fraction
) -> Fraction:
    """Minimizer of the convex function F_c by bisection of its derivative."""
    if allocation_derivative(Fraction(0), v, price) >= 0:
        return Fraction(0)
    low, high = Fraction(0), Fraction(1)
    while high - low > tolerance:
        middle = (low + high) / 2
        if allocation_derivative(middle, v, price) < 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2
