"""Limiting MSE ratio R(theta) of the mixed plan (section 6.6, Proposition 6.2).

Y = (b - u1 - u2 - u3)_+ with u_i = 1 - X_i and b = 3 - 3 t_theta.  Every moment
is a rational polynomial in b, and theta = N(b)/U(b) solves the cutoff equation.
"""

from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

from sympy.polys.rings import PolyElement

from src import polynomial


class Moments(NamedTuple):
    """Polynomials in b of Proposition 6.2; variance = base + theta * tilted."""

    mu: PolyElement
    eta: PolyElement
    second_base: PolyElement
    second_tilt: PolyElement
    b0: PolyElement
    two_a: PolyElement
    e_term: PolyElement
    i_one: PolyElement
    j_one: PolyElement


@lru_cache(maxsize=1)
def moments() -> Moments:
    """Operator calculus of section 6.6 with p(b) = b."""
    apply_i, apply_j = polynomial.apply_i, polynomial.apply_j
    p, one = polynomial.B, polynomial.RING(1)
    a, e, mu = apply_i(p), apply_i(p, 2), apply_i(p, 3)
    eta = apply_j(p, 3)
    half, third = polynomial.to_qq(Fraction(1, 2)), polynomial.to_qq(Fraction(1, 3))
    b0 = apply_i(a**2, 2) - apply_i(e**2) * half - mu**2 * half
    two_a = apply_j(a * apply_j(p), 2) * 2 - apply_j(e * apply_j(p, 2)) - mu * eta
    e_term = apply_j(apply_j(a) ** 2) * (2 * third) - apply_j(e) * apply_j(a, 2) * third
    return Moments(
        mu, eta, apply_i(p**2, 3), apply_j(p**2, 3), b0, two_a, e_term,
        apply_i(one, 3), apply_j(one, 3),
    )


def cutoff_fraction(q: Fraction) -> tuple[PolyElement, PolyElement]:
    """(N, U) with theta = N/U from q = I^3 1 + theta J^3 1."""
    m = moments()
    return polynomial.RING(polynomial.to_qq(q)) - m.i_one, m.j_one


def theta_of_deficit(q: Fraction, deficit: Fraction) -> Fraction:
    """Family parameter whose tail-q cutoff has deficit budget b."""
    n, u = cutoff_fraction(q)
    return polynomial.evaluate(n, deficit) / polynomial.evaluate(u, deficit)


def deficit_of_theta(
    q: Fraction,
    theta: Fraction,
    interval: tuple[Fraction, Fraction],
    tolerance: Fraction,
) -> tuple[Fraction, Fraction]:
    """Bracket of b with theta(b) = theta; theta(b) is decreasing on the interval."""
    low, high = interval
    if not theta_of_deficit(q, low) > theta > theta_of_deficit(q, high):
        raise ValueError(f"theta={theta} is not covered by the interval")
    while high - low > tolerance:
        middle = (low + high) / 2
        if theta_of_deficit(q, middle) > theta:
            low = middle
        else:
            high = middle
    return low, high


class RiskRatio(NamedTuple):
    """Limiting quantities at one (b, theta) pair."""

    sigma2: Fraction
    covariance: Fraction
    variance_sum: Fraction
    saving: Fraction
    ratio: Fraction
    shortfall: Fraction


def risk_ratio(q: Fraction, deficit: Fraction, theta: Fraction) -> RiskRatio:
    """sigma^2, Cov(Y,D), Var(D)+6Var0(D12), B, R and H_q at deficit b and theta.

    R = (13/10) (sigma^2 - B) / sigma^2; H_q = (3 - b + E Y / q) / 3 is exact
    when theta = theta(b).
    """
    m = moments()
    value = lambda poly: polynomial.evaluate(poly, deficit)  # noqa: E731
    mean = value(m.mu) + theta * value(m.eta)
    sigma2 = value(m.second_base) + theta * value(m.second_tilt) - mean**2
    a_value = value(m.two_a) / 2
    covariance = value(m.b0) + theta * a_value
    variance_sum = value(m.b0) + theta * value(m.e_term)
    saving = 2 * covariance - variance_sum
    ratio = Fraction(13, 10) * (sigma2 - saving) / sigma2
    return RiskRatio(sigma2, covariance, variance_sum, saving, ratio, (3 - deficit + mean / q) / 3)


def ratio_at_theta(
    q: Fraction, theta: Fraction, interval: tuple[Fraction, Fraction], tolerance: Fraction
) -> tuple[RiskRatio, tuple[Fraction, Fraction]]:
    """Quantities at theta (cutoff solved by bisection) and the bracket of R.

    R(b) is increasing, so its values at the bracket ends enclose R(theta).
    """
    low, high = deficit_of_theta(q, theta, interval, tolerance)
    bounds = tuple(risk_ratio(q, b, theta_of_deficit(q, b)).ratio for b in (low, high))
    return risk_ratio(q, (low + high) / 2, theta), bounds


def break_even_price(ratio: Fraction) -> Fraction:
    """Pair price c with (10 + 15 c) ratio / 13 = 1."""
    return (13 / ratio - 10) / 15


def unit_ratio_crossing(
    q: Fraction, interval: tuple[Fraction, Fraction], tolerance: Fraction
) -> tuple[Fraction, Fraction]:
    """Enclosure (theta_low, theta_high) of the parameter with R(theta) = 1."""
    ratio_of = lambda b: risk_ratio(q, b, theta_of_deficit(q, b)).ratio  # noqa: E731
    low, high = interval
    if not ratio_of(low) < 1 < ratio_of(high):
        raise ValueError("R does not cross one on the interval")
    while high - low > tolerance:
        middle = (low + high) / 2
        if ratio_of(middle) < 1:
            low = middle
        else:
            high = middle
    return theta_of_deficit(q, high), theta_of_deficit(q, low)


def certificate_polynomials(q: Fraction) -> dict[str, PolyElement]:
    """U, Q = U^2 sigma^2, N U' - N' U and P' Q - P Q' with P = U^2 (13/10)(sigma^2 - B)."""
    m = moments()
    n, u = cutoff_fraction(q)
    mean_times_u = m.mu * u + n * m.eta
    q_poly = m.second_base * u**2 + m.second_tilt * n * u - mean_times_u**2
    saving_times_u2 = m.b0 * u**2 + (m.two_a - m.e_term) * n * u
    p_poly = (q_poly - saving_times_u2) * polynomial.to_qq(Fraction(13, 10))
    derivative = lambda poly: poly.diff(polynomial.B)  # noqa: E731
    return {
        "U": u,
        "Q": q_poly,
        "NU'-N'U": n * derivative(u) - derivative(n) * u,
        "P'Q-PQ'": derivative(p_poly) * q_poly - p_poly * derivative(q_poly),
    }


def positivity_certificate(
    q: Fraction, interval: tuple[Fraction, Fraction], degrees: tuple[int, ...]
) -> dict[str, Fraction]:
    """Smallest coefficient of (1+x)^m F((l+ux)/(1+x)) for the four polynomials."""
    result = {}
    for (name, poly), degree in zip(certificate_polynomials(q).items(), degrees):
        result[name] = min(polynomial.mobius_coefficients(poly, *interval, degree))
    return result
