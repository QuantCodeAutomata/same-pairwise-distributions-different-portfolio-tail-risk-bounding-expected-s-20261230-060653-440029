"""Pair density, Sarmanov family and exact shortfall pipeline (sections 5.1 and 6)."""

from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import quad

from data import generate_synthetic
from src import config, estimators, model, tail

FAMILY_ENDS = (-config.THETA_MAX, config.THETA_MAX)


@pytest.mark.parametrize("order", range(7))
def test_marginal_moments_match_quadrature(order: int) -> None:
    value = quad(lambda x: x**order * float(model.marginal_density(x)), -1, 1)[0]
    assert value == pytest.approx(float(model.marginal_moment(order)), abs=1e-12)


def test_marginal_second_moment_and_support() -> None:
    assert model.marginal_moment(2) == Fraction(7, 25)
    assert model.marginal_moment(4) == Fraction(27, 175)
    assert model.marginal_density(1.5) == 0.0


def test_quantile_inverts_distribution_function() -> None:
    u = np.linspace(0.0, 1.0, 1001)
    x = model.marginal_quantile(u)
    assert np.all(np.diff(x) > 0)
    assert x[0] == pytest.approx(-1.0) and x[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(model.marginal_cdf(x), u, atol=1e-12)


def test_quantile_rejects_values_outside_unit_interval() -> None:
    with pytest.raises(ValueError):
        model.marginal_quantile(1.1)


def test_family_keeps_every_pair_density() -> None:
    nodes, weights = np.polynomial.legendre.leggauss(12)
    for theta in (-2 / 3, 0.4):
        points = np.column_stack(
            [np.full(nodes.size, 0.3), np.full(nodes.size, -0.7), nodes]
        )
        pair = weights @ model.family_density(points, theta)
        expected = model.marginal_density(0.3) * model.marginal_density(-0.7)
        assert pair == pytest.approx(float(expected), rel=1e-12)


@pytest.mark.parametrize("theta", [-2 / 3, 2 / 3])
def test_negative_log_hessian_matches_finite_differences(theta: float) -> None:
    point = np.array([0.4, -0.6, 0.8])
    step = 1e-4

    def log_density(x: np.ndarray) -> float:
        return float(np.log(model.family_density(x, theta)))

    numeric = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            e_i, e_j = step * np.eye(3)[i], step * np.eye(3)[j]
            numeric[i, j] = -(
                log_density(point + e_i + e_j) - log_density(point + e_i - e_j)
                - log_density(point - e_i + e_j) + log_density(point - e_i - e_j)
            ) / (4 * step**2)
    np.testing.assert_allclose(model.negative_log_hessian(point, theta)[0], numeric, atol=1e-5)


def test_curvature_bound_holds_up_to_two_thirds_and_fails_beyond() -> None:
    corner = np.array([[0.0, 0.0, 1.0 - 1e-9]])
    for theta, admissible in ((2 / 3, True), (0.667, False), (-0.667, False)):
        smallest = np.linalg.eigvalsh(model.negative_log_hessian(corner, theta))[0, 0]
        assert (smallest - 1 / 3 > 0) == admissible


def test_tail_mass_end_values_and_symmetry() -> None:
    assert tail.tail_moment(0, Fraction(0), Fraction(0)) == Fraction(1, 2)
    assert tail.tail_moment(0, Fraction(3), Fraction(2, 3)) == 0
    assert tail.tail_moment(1, Fraction(3), Fraction(2, 3)) == 0


@pytest.mark.parametrize("strike", [Fraction(1, 2), Fraction(3, 2)])
def test_tail_moments_match_simulation(strike: Fraction) -> None:
    theta = Fraction(-1, 2)
    rows = generate_synthetic.complete_rows(np.random.default_rng(1), 1_000_000, float(theta))
    excess = rows.sum(axis=1) - float(strike)
    assert (excess > 0).mean() == pytest.approx(float(tail.tail_moment(0, strike, theta)), abs=2e-3)
    assert np.clip(excess, 0, None).mean() == pytest.approx(
        float(tail.tail_moment(1, strike, theta)), abs=1e-3
    )


@pytest.mark.parametrize(
    ("q", "theta", "k", "h"),
    [
        (config.Q95, Fraction(0), 3335341746741, "0.6125820571"),
        (config.Q95, Fraction(-406502, 10**6), 3272500601292, "0.5999999946"),
        (config.Q99, Fraction(-2, 3), 4338868952552, "0.7259756436"),
    ],
)
def test_table1_rows(q: Fraction, theta: Fraction, k: int, h: str) -> None:
    row = tail.certified_row(q, theta, config.CUTOFF_BITS, config.SHORTFALL_DECIMALS)
    assert row.k == k
    assert row.h == Fraction(h)
    assert row.h < row.lower <= row.upper <= row.h + Fraction(1, 10**10)


def test_bracket_contains_the_tail_mass() -> None:
    k = tail.cutoff_bracket(config.Q95, Fraction(0), 30)
    left, right = Fraction(k, 2**30), Fraction(k + 1, 2**30)
    assert tail.tail_moment(0, left, Fraction(0)) > config.Q95
    assert tail.tail_moment(0, right, Fraction(0)) < config.Q95


@pytest.mark.parametrize("q", [Fraction(1, 1000), config.Q99, config.Q95, Fraction(33, 200)])
def test_shortfall_increases_in_theta(q: Fraction) -> None:
    thetas = [Fraction(n, 12) for n in range(-8, 9)]
    bounds = [tail.shortfall_bounds(q, theta, 41) for theta in thetas]
    assert all(left[1] < right[0] for left, right in zip(bounds[:-1], bounds[1:]))


def test_breach_boundary_and_range() -> None:
    low, high = tail.breach_boundary(
        config.Q95, config.RISK_LIMIT, *FAMILY_ENDS, Fraction(1, 10**8), config.CUTOFF_BITS
    )
    assert Fraction(-406502, 10**6) < low <= high < Fraction(-406501, 10**6)
    ends = [tail.shortfall_midpoint(config.Q95, t, 41)[0] for t in FAMILY_ENDS]
    assert ends[0] == pytest.approx(0.5916, abs=5e-5)
    assert ends[1] == pytest.approx(0.6317, abs=5e-5)
    assert model.positive_octant_probability(low) == Fraction(1, 8) + low * Fraction(9, 40) ** 3


def test_exact_shortfall_agrees_with_sample_estimate() -> None:
    rows = generate_synthetic.complete_rows(np.random.default_rng(2), 1_000_000)
    estimate = estimators.empirical_shortfall(rows.sum(axis=1) / 3.0, config.Q95)
    exact = tail.shortfall_midpoint(config.Q95, Fraction(0), 41)[0]
    assert estimate == pytest.approx(exact, abs=2e-3)


def test_tail_functions_reject_bad_input() -> None:
    with pytest.raises(ValueError):
        tail.tail_moment(2, Fraction(1), Fraction(0))
    with pytest.raises(ValueError):
        tail.tail_moment(0, Fraction(4), Fraction(0))
    with pytest.raises(ValueError):
        model.positive_octant_probability(Fraction(1))
