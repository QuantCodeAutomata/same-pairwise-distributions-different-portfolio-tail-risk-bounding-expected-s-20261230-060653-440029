"""Simulated scenarios, the two estimators and the paired summaries (sections 6.4, 6.5)."""

from fractions import Fraction
from itertools import combinations
from math import ceil

import numpy as np
import pytest

from data import generate_synthetic
from src import config, estimators, evaluation, model, simulation

WEIGHT = 1.0 / 3.0


def test_streams_are_reproducible_and_distinct() -> None:
    first = generate_synthetic.complete_rows(generate_synthetic.replicate_rng(1, 2), 50)
    again = generate_synthetic.complete_rows(generate_synthetic.replicate_rng(1, 2), 50)
    other = generate_synthetic.complete_rows(generate_synthetic.replicate_rng(1, 3), 50)
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


@pytest.mark.parametrize("theta", [-0.5, 0.0, 0.6])
def test_complete_rows_have_the_family_moments(theta: float) -> None:
    rows = generate_synthetic.complete_rows(np.random.default_rng(5), 1_000_000, theta)
    assert rows.shape == (1_000_000, 3) and np.abs(rows).max() <= 1.0
    second = float(model.marginal_moment(2))
    assert rows.prod(axis=1).mean() == pytest.approx(theta * second**3, abs=8e-4)
    assert (rows[:, 0] * rows[:, 1]).mean() == pytest.approx(0.0, abs=2e-3)
    assert (rows**2).mean() == pytest.approx(second, abs=2e-3)


def test_accept_reject_rejects_impossible_tilt_and_empty_request() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        generate_synthetic.complete_rows(rng, 10, 1.5)
    assert generate_synthetic.complete_rows(rng, 0, 0.5).shape == (0, 3)


def test_equal_cost_of_the_two_plans() -> None:
    for budget in config.BUDGETS:
        complete, pair = simulation.plan_sizes(budget)
        assert complete + 3 * pair * Fraction(1, 5) == budget
    assert simulation.plan_sizes(1300) == (1000, 500)
    with pytest.raises(ValueError):
        simulation.plan_sizes(1301)


def test_coefficients_of_the_correction() -> None:
    pair, single = estimators.pattern_coefficients(Fraction(1, 2))
    assert pair == pytest.approx(1 / 3) and single == pytest.approx(-1 / 12)


@pytest.mark.parametrize("size", [1, 7, 20, 101])
def test_empirical_shortfall_is_the_rockafellar_uryasev_minimum(size: int) -> None:
    losses = np.random.default_rng(size).normal(size=size)
    brute = min(t + np.clip(losses - t, 0, None).mean() / 0.05 for t in losses)
    assert estimators.empirical_shortfall(losses, config.Q95) == pytest.approx(brute)


def test_empirical_shortfall_input_checks() -> None:
    assert estimators.empirical_shortfall(np.array([2.0]), config.Q95) == 2.0
    with pytest.raises(ValueError):
        estimators.empirical_shortfall(np.array([]), config.Q95)
    with pytest.raises(ValueError):
        estimators.empirical_shortfall(np.array([1.0]), Fraction(2))


def test_training_cutoff_ranks() -> None:
    losses = np.arange(1.0, 101.0)
    # mq = 5 is integral: midpoint of descending ranks 5 and 6.
    assert estimators.training_cutoff(losses, config.Q95) == 95.5
    # mq = 0.5 * 101 / 10 is not integral: descending rank ceil(mq).
    assert estimators.training_cutoff(np.arange(1.0, 102.0), config.Q95) == 96.0
    with pytest.raises(ValueError):
        estimators.training_cutoff(np.array([1.0]), config.Q95)


def test_hinge_mean_matches_direct_average() -> None:
    values = np.random.default_rng(6).normal(size=200)
    thresholds = np.array([-5.0, -0.3, 0.0, values[3], 5.0])
    expected = [np.clip(values - c, 0, None).mean() for c in thresholds]
    np.testing.assert_allclose(estimators.HingeMean(values)(thresholds), expected, atol=1e-12)


def naive_pair_corrected(
    complete: np.ndarray, pairs: dict[tuple[int, int], np.ndarray], q: Fraction
) -> float:
    """Equation (4.1) written out row by row."""
    half, extra_half = len(complete) // 2, len(next(iter(pairs.values()))) // 2
    used = complete[: 2 * half]
    total = 0.0
    for fold in (0, 1):
        own = used[fold * half : (fold + 1) * half]
        training = used[(1 - fold) * half : (2 - fold) * half]
        ordered = np.sort(WEIGHT * training.sum(axis=1))[::-1]
        mass = half * q
        rank = ceil(mass)
        cutoff = ordered[rank - 1]
        if mass.denominator == 1:
            cutoff = (ordered[rank - 1] + ordered[rank]) / 2

        def fitted(coordinates: tuple[int, ...], values: np.ndarray) -> float:
            rest = [k for k in range(3) if k not in coordinates]
            remainder = WEIGHT * training[:, rest].sum(axis=1)
            return float(np.mean(
                [np.clip(WEIGHT * v.sum() + remainder - cutoff, 0, None).mean() for v in values]
            ) / float(q))

        for i, j in combinations(range(3), 2):
            rows = pairs[i, j][fold * extra_half : (fold + 1) * extra_half]
            for coordinates, columns, weight in (
                ((i, j), [0, 1], 1 / 3), ((i,), [0], -1 / 12), ((j,), [1], -1 / 12)
            ):
                delta = fitted(coordinates, rows[:, columns]) - fitted(
                    coordinates, own[:, list(coordinates)]
                )
                total += 0.5 * weight * delta
    base = estimators.empirical_shortfall(WEIGHT * used.sum(axis=1), q)
    return base + total


@pytest.mark.parametrize("q", [config.Q95, config.Q99])
def test_pair_corrected_estimator_matches_equation_4_1(q: Fraction) -> None:
    rng = np.random.default_rng(7)
    complete = generate_synthetic.complete_rows(rng, 241)
    pairs = generate_synthetic.pair_rows(rng, 121)
    fast = estimators.pair_corrected_shortfall(complete, pairs, [q])[0]
    assert fast == pytest.approx(naive_pair_corrected(complete, pairs, q), abs=1e-12)


def test_mixed_plan_reuses_the_first_complete_rows() -> None:
    qs = (config.Q95, config.Q99)
    result = simulation.replicate(0, 1300, 0.0, qs, (99,))
    rng = generate_synthetic.replicate_rng(99, 1300, 0)
    rows = generate_synthetic.complete_rows(rng, 1300)
    pairs = generate_synthetic.pair_rows(rng, 500)
    assert result[0, 0] == pytest.approx(
        estimators.empirical_shortfall(rows.sum(axis=1) / 3, config.Q95)
    )
    np.testing.assert_allclose(
        result[1], estimators.pair_corrected_shortfall(rows[:1000], pairs, qs)
    )


def test_results_do_not_depend_on_the_number_of_workers() -> None:
    qs = (config.Q95,)
    serial = simulation.run_replications(1300, -0.5, qs, 6, (8,), workers=1)
    parallel = simulation.run_replications(1300, -0.5, qs, 6, (8,), workers=2)
    assert serial.shape == (6, 2, 1)
    np.testing.assert_array_equal(serial, parallel)


def test_paired_mse_and_rates() -> None:
    complete = np.array([0.01, -0.02, 0.03, 0.01])
    summary = evaluation.paired_mse(complete / 2, complete)
    assert summary["ratio"] == pytest.approx(0.25)
    assert summary["paired_se"] == pytest.approx(0.0, abs=1e-12)
    assert summary["mse_complete"] == pytest.approx(1e6 * np.mean(complete**2))
    rates = evaluation.paired_rates(np.array([1, 0, 0, 0]), np.array([1, 1, 0, 0]))
    assert rates["difference_pp"] == -25.0
    assert rates["paired_se_pp"] == pytest.approx(100 * np.std([0, -1, 0, 0], ddof=1) / 2)
    with pytest.raises(ValueError):
        evaluation.paired_mse(np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        evaluation.paired_rates(np.array([1.0, 0.0]), np.array([1.0]))
