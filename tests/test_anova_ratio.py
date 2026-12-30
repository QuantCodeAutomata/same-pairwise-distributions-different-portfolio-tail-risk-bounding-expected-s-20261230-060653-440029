"""Variance components (Table 2) and the limiting ratio R(theta) (section 6.6)."""

from fractions import Fraction

import numpy as np
import pytest

from data import generate_synthetic
from src import anova, config, polynomial, ratio

INTERVALS = {
    config.Q95: config.CERTIFICATE_INTERVAL_Q95,
    config.Q99: config.CERTIFICATE_INTERVAL_Q99,
}


def components(q: Fraction) -> dict[int, Fraction]:
    return anova.variance_components(q, config.ANOVA_CUTOFF_BITS).midpoint


def test_operator_matches_direct_integral() -> None:
    # I p (b) = (3/10) int_0^b (1 + 2u - u^2)(b - u) du
    b = Fraction(3, 2)
    expected = Fraction(3, 10) * (b**2 / 2 + b**3 / 3 - b**4 / 12)
    assert polynomial.evaluate(polynomial.apply_i(polynomial.B), b) == expected
    nodes, weights = np.polynomial.legendre.leggauss(8)
    u = float(b) / 2 * (nodes + 1)
    integrand = (1 + 2 * u - u**2) * (1 - u) * (float(b) - u)
    numeric = 0.3 * float(b) / 2 * weights @ integrand
    image = polynomial.evaluate(polynomial.apply_j(polynomial.B), b)
    assert float(image) == pytest.approx(numeric, rel=1e-12)


@pytest.mark.parametrize("q", [config.Q95, config.Q99])
def test_components_add_up_to_the_variance_of_the_excess(q: Fraction) -> None:
    v = components(q)
    low, high = ratio.deficit_of_theta(q, Fraction(0), INTERVALS[q], Fraction(1, 10**20))
    sigma2 = ratio.risk_ratio(q, (low + high) / 2, Fraction(0)).sigma2
    assert float(anova.complete_variance(v)) == pytest.approx(float(sigma2 / (9 * q**2)), rel=1e-12)


def test_first_component_matches_conditional_simulation() -> None:
    q = config.Q95
    low, high = anova.deficit_bracket(q, 40)
    strike = 1.0 - float(low + high) / 6.0
    rng = np.random.default_rng(3)
    others = generate_synthetic.complete_rows(rng, 100_000)[:, 1:].sum(axis=1)
    nodes, weights = np.polynomial.legendre.leggauss(30)
    weights = weights * 0.3 * (2 - nodes**2)
    conditional = np.array(
        [np.clip((x + others) / 3 - strike, 0, None).mean() / float(q) for x in nodes]
    )
    variance = weights @ (conditional - weights @ conditional) ** 2
    assert variance == pytest.approx(float(components(q)[1]), rel=0.03)


def test_allocation_objective_properties() -> None:
    v = components(config.Q95)
    price = config.PAIR_PRICE
    assert anova.allocation_variance(Fraction(0), v, price) == anova.complete_variance(v)
    share, step = Fraction(1, 5), Fraction(1, 10**6)
    numeric = (
        anova.allocation_variance(share + step, v, price)
        - anova.allocation_variance(share - step, v, price)
    ) / (2 * step)
    assert float(numeric) == pytest.approx(float(anova.allocation_derivative(share, v, price)), rel=1e-6)
    with pytest.raises(ValueError):
        anova.allocation_variance(Fraction(1), v, price)


@pytest.mark.parametrize("q", [config.Q95, config.Q99])
def test_optimal_share_follows_the_critical_price(q: Fraction) -> None:
    v = components(q)
    critical = anova.critical_pair_price(v)
    above = anova.optimal_pair_share(v, critical + Fraction(1, 100), Fraction(1, 10**8))
    below = anova.optimal_pair_share(v, critical - Fraction(1, 100), Fraction(1, 10**8))
    assert above == 0 and below > 0


def test_table2_values() -> None:
    v95, v99 = components(config.Q95), components(config.Q99)
    assert [round(float(v95[k]), 6) for k in (1, 2, 3)] == [0.029273, 0.058390, 0.102968]
    assert [round(float(v99[k]), 6) for k in (1, 2, 3)] == [0.024521, 0.104545, 0.404593]
    share = anova.optimal_pair_share(v95, config.PAIR_PRICE, Fraction(1, 10**8))
    assert float(share) == pytest.approx(0.23111, abs=5e-6)
    assert anova.optimal_pair_share(v99, config.PAIR_PRICE, Fraction(1, 10**8)) == 0


@pytest.mark.parametrize("theta", [Fraction(-1, 2), Fraction(2, 3)])
def test_covariance_identities_match_simulation(theta: Fraction) -> None:
    """Cov(Y, D) and Var(D) + 6 Var0(D12) from the definition of D on simulated rows."""
    q = config.Q95
    low, high = ratio.deficit_of_theta(q, theta, INTERVALS[q], Fraction(1, 10**10))
    b = float(low + high) / 2
    exact = ratio.risk_ratio(q, (low + high) / 2, theta)
    single = polynomial.coefficients(polynomial.apply_i(polynomial.B, 2))
    joint = polynomial.coefficients(polynomial.apply_i(polynomial.B))
    a_two, a_single = 1 / 3, -1 / 12

    def conditional(coefficients: list[Fraction], budget: np.ndarray) -> np.ndarray:
        values = [float(c) for c in coefficients]
        return np.polynomial.polynomial.polyval(np.clip(budget, 0, None), values)

    def pair_term(u: np.ndarray, i: int, j: int) -> np.ndarray:
        return a_two * conditional(joint, b - u[:, i] - u[:, j]) + a_single * (
            conditional(single, b - u[:, i]) + conditional(single, b - u[:, j])
        )

    rng = np.random.default_rng(4)
    u = 1.0 - generate_synthetic.complete_rows(rng, 2_000_000, float(theta))
    y = np.clip(b - u.sum(axis=1), 0, None)
    d = pair_term(u, 0, 1) + pair_term(u, 0, 2) + pair_term(u, 1, 2)
    d12 = pair_term(1.0 - generate_synthetic.complete_rows(rng, 2_000_000), 0, 1)
    assert np.cov(y, d)[0, 1] == pytest.approx(float(exact.covariance), rel=0.02)
    assert d.var() + 6 * d12.var() == pytest.approx(float(exact.variance_sum), rel=0.02)
    assert y.var() == pytest.approx(float(exact.sigma2), rel=0.02)


@pytest.mark.parametrize("q", [config.Q95, config.Q99])
def test_ratio_strictly_decreases_in_theta(q: Fraction) -> None:
    values = [
        ratio.ratio_at_theta(q, Fraction(n, 9), INTERVALS[q], Fraction(1, 10**8))[0].ratio
        for n in range(-6, 7)
    ]
    assert all(left > right for left, right in zip(values[:-1], values[1:]))


def test_ratio_shortfall_matches_the_cutoff_bisection() -> None:
    values = ratio.ratio_at_theta(
        config.Q95, Fraction(0), INTERVALS[config.Q95], Fraction(1, 10**13)
    )[0]
    assert float(values.shortfall) == pytest.approx(0.6125820571, abs=1e-10)


def test_independence_ratio_equals_table2_allocation() -> None:
    v = components(config.Q95)
    table2 = anova.allocation_variance(
        config.SIMULATED_SHARE, v, config.PAIR_PRICE
    ) / anova.complete_variance(v)
    limit = ratio.ratio_at_theta(
        config.Q95, Fraction(0), INTERVALS[config.Q95], Fraction(1, 10**13)
    )[0].ratio
    assert float(limit) == pytest.approx(float(table2), rel=1e-10)


def test_break_even_price_solves_the_block_cost_equation() -> None:
    value = Fraction(101, 100)
    price = ratio.break_even_price(value)
    assert (10 + 15 * price) * value / 13 == 1


def test_crossing_lies_in_the_stated_interval() -> None:
    low, high = ratio.unit_ratio_crossing(
        config.Q95, INTERVALS[config.Q95], config.CROSSING_TOLERANCE
    )
    assert -0.5906360 < float(low) <= float(high) < -0.5906359


@pytest.mark.parametrize("q", [config.Q95, config.Q99])
def test_positivity_certificate(q: Fraction) -> None:
    smallest = ratio.positivity_certificate(q, INTERVALS[q], config.CERTIFICATE_DEGREES)
    for value, bound in zip(smallest.values(), config.CERTIFICATE_MIN_COEFFICIENTS):
        assert value > bound


def test_mobius_transform_rejects_low_degree_bound() -> None:
    with pytest.raises(ValueError):
        polynomial.mobius_coefficients(polynomial.B**3, Fraction(0), Fraction(1), 2)


def test_deficit_outside_interval_is_rejected() -> None:
    with pytest.raises(ValueError):
        ratio.deficit_of_theta(config.Q95, Fraction(5), INTERVALS[config.Q95], Fraction(1, 100))
