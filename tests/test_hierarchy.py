"""Tent tests, finite programs D_n, certification and confidence sets (section 2)."""

from fractions import Fraction

import numpy as np
import pytest

from data import generate_synthetic
from src import config, confidence, hierarchy, moment_lp, tail, tents
from src.moment_lp import Grid

GRID_POINTS = 21
CHECK_POINTS = 41


def family_ends() -> tuple[float, float]:
    return tuple(
        tail.shortfall_midpoint(config.Q95, theta, 41)[0]
        for theta in (-config.THETA_MAX, config.THETA_MAX)
    )


def test_level_tests_are_nested_and_within_the_stated_count() -> None:
    previous: set = set()
    for level in range(4):
        current = {(t.a, t.b, t.scale_index) for t in tents.level_tests(level)}
        assert previous <= current
        assert len(current) == (level + 1) ** 2
        previous = current
    with pytest.raises(ValueError):
        tents.level_tests(-1)


def test_family_value_matches_quadrature_of_the_tent() -> None:
    center, radius, theta = (0.2, -0.3, 0.5), 0.5, 0.5
    rng = np.random.default_rng(9)
    rows = generate_synthetic.complete_rows(rng, 2_000_000, theta)
    values = np.prod(
        [tents.axis_factor(rows[:, i], center[i], radius) for i in range(3)], axis=0
    )
    assert values.mean() == pytest.approx(tents.family_value(center, radius, theta), rel=0.02)
    assert values.max() <= tents.tent_bound(center, radius) + 1e-12


def test_admissible_laws_pass_and_inadmissible_tilt_fails() -> None:
    targeted = [tents.targeted_test(j, 0.9, 0.05) for j in range(4)]
    for theta in (-2 / 3, 0.0, 2 / 3):
        assert max(tents.family_violation(t, theta) for t in targeted) <= 1e-9
        assert tents.first_rejecting_level(theta, 3) is None
    assert max(tents.family_violation(t, 1.0) for t in targeted) > 1e-9


def test_atomic_shortfall_on_a_known_law() -> None:
    losses = np.array([0.0, 1.0, 2.0])
    weights = np.array([0.9, 0.06, 0.04])
    value, strike = hierarchy.atomic_shortfall(losses, weights, 0.05)
    assert strike == 1.0
    assert value == pytest.approx((0.04 * 2 + 0.01 * 1) / 0.05)


def test_certification_logic() -> None:
    assert hierarchy.certification_verdict(0.6, 0.1, 0.5) == "compliance"
    assert hierarchy.certification_verdict(0.6, 0.61, 0.9) == "breach"
    assert hierarchy.certification_verdict(0.6, 0.5, 0.7) == "undecided"


def test_family_witness_matches_moments_and_tent_values() -> None:
    level, theta = 2, config.THETA_MAX
    grid = Grid(GRID_POINTS, level)
    law, tent = hierarchy.family_witness(grid, level, theta, config.Q95)
    violation, moment_error = hierarchy.law_violations(grid, tent, law, level)
    assert violation <= config.FEASIBILITY_TOLERANCE
    assert moment_error <= config.FEASIBILITY_TOLERANCE
    assert np.all(law.weights > 0) and law.weights.sum() == pytest.approx(1.0)
    values = hierarchy.tent_values(grid, tent, law)
    expected = [
        [tents.family_value(c, t.radius, float(theta)) for c in t.centers] for t in tent.tests
    ]
    np.testing.assert_allclose(values, expected, atol=1e-8)
    shortfall = hierarchy.law_shortfall(grid, law, 0.05)[0]
    assert shortfall == pytest.approx(family_ends()[1], abs=1e-8)


def bounds(level: int) -> tuple[float, float]:
    grid, check = Grid(GRID_POINTS, level), Grid(CHECK_POINTS, level)
    lower = hierarchy.outer_minimum(level, 0.05, grid, check)
    upper = hierarchy.outer_maximum(level, 0.05, grid, check)
    assert lower.feasible and upper.feasible
    return lower.value, upper.value


def test_outer_intervals_are_nested_and_contain_the_family() -> None:
    family_low, family_high = family_ends()
    one, two = bounds(1), bounds(2)
    for low, high in (one, two):
        assert low <= family_low and high >= family_high
    assert two[0] >= one[0] - 2e-3 and two[1] <= one[1] + 2e-3
    assert two[1] - two[0] < one[1] - one[0]


def test_attained_values_bracket_the_family_inside_the_outer_interval() -> None:
    level = 2
    grid = Grid(GRID_POINTS, level)
    low, high = bounds(level)
    family_low, family_high = family_ends()
    smallest = hierarchy.inner_minimum(level, config.Q95, grid, -config.THETA_MAX)
    largest = hierarchy.inner_maximum(level, config.Q95, grid, config.THETA_MAX)
    assert low - 1e-6 <= smallest.value <= family_low
    assert family_high <= largest.value <= high + 1e-6
    for point in (smallest, largest):
        violation, moment_error = hierarchy.law_violations(
            grid, hierarchy.tent_set(grid, level), point.law, level
        )
        assert max(violation, moment_error) <= config.FEASIBILITY_TOLERANCE
        assert len(point.law.atoms) <= 12 * (level + 1) ** 2 + 2


def test_inconsistent_pair_moments_give_an_empty_set() -> None:
    matrix = np.array([[1.0, 0.0], [0.0, -0.5]])
    grid = Grid(GRID_POINTS, 1)
    bound = hierarchy.outer_maximum(1, 0.05, grid, grid, [(matrix, matrix)] * 3)
    assert not bound.feasible
    assert len(moment_lp.PAIR_AXES) == 3


def test_confidence_radius_formula_and_monotonicity() -> None:
    size, a, b, alpha = 1000, 1, 2, 0.05
    weights = (1 / 6) * (1 / 12) * (1 / (10 * 11))  # w_1 w_2 w_9, 2^9 <= 1000 < 2^10
    x = np.log(6 / (alpha * weights))
    eta = np.sqrt(2 * x / 2**9)
    assert confidence.moment_radius(size, a, b, alpha) == pytest.approx(x / (size * eta) + eta / 2)
    radii = confidence.moment_radius(np.array([10, 1000, 100_000]), 1, 1)
    assert np.all(np.diff(radii) < 0)
    with pytest.raises(ValueError):
        confidence.moment_radius(0, 1, 1)


def test_confidence_intervals_cover_the_true_moments() -> None:
    rng = np.random.default_rng(10)
    sample = generate_synthetic.pair_rows(rng, 4096)[0, 1]
    second = 7 / 25
    truth = np.array([[1, 0, second], [0, 0, 0], [second, 0, second**2]])
    lower, upper = confidence.moment_intervals(sample, 2)
    assert np.all(lower <= truth) and np.all(truth <= upper)
    assert lower[0, 0] == upper[0, 0] == 1.0
    assert lower.min() >= -1.0 and upper.max() <= 1.0
    assert confidence.covers_all_prefixes(sample, truth)


def test_sampled_outer_interval_contains_the_exact_one() -> None:
    level = 1
    grid = Grid(GRID_POINTS, level)
    truth = np.outer(*[hierarchy.marginal_expectations("legendre", level)] * 2)
    intervals = [(truth - 0.05, truth + 0.05)] * 3
    wide = hierarchy.outer_maximum(level, 0.05, grid, grid, intervals).value
    exact = hierarchy.outer_maximum(level, 0.05, grid, grid).value
    assert wide >= exact - 1e-9


def test_family_parameter_outside_range_is_still_a_probability() -> None:
    value = tents.family_value((0.0, 0.0, 0.0), 2.0, float(Fraction(2, 3)))
    assert value > 0
