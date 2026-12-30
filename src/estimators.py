"""Complete-row and two-fold pair-corrected shortfall estimators (sections 4.1, 6.4)."""

from fractions import Fraction
from math import ceil
from typing import Sequence

import numpy as np

from src import config


def empirical_shortfall(losses: np.ndarray, q: Fraction) -> float:
    """min_t t + mean((L - t)_+) / q; a minimizer is the loss of descending rank ceil(n q)."""
    ordered = np.sort(np.asarray(losses, dtype=float))[::-1]
    if ordered.size == 0:
        raise ValueError("empty loss sample")
    if not 0 < q < 1:
        raise ValueError("tail mass must lie in (0, 1)")
    rank = ceil(ordered.size * Fraction(q))
    strike = ordered[rank - 1]
    return float(strike + (ordered[: rank - 1] - strike).sum() / (ordered.size * float(q)))


def training_cutoff(sorted_losses: np.ndarray, q: Fraction) -> float:
    """Loss of descending rank ceil(m q); midpoint of ranks mq, mq+1 if mq is integral.

    sorted_losses must be in ascending order (section 6.4).
    """
    size = sorted_losses.size
    mass = size * Fraction(q)
    rank = ceil(mass)
    if not 0 < rank < size:
        raise ValueError("training fold too small for this tail mass")
    if mass.denominator == 1:
        return float(0.5 * (sorted_losses[size - rank] + sorted_losses[size - rank - 1]))
    return float(sorted_losses[size - rank])


class HingeMean:
    """c -> mean_r (v_r - c)_+ over a fixed sample v, evaluated by binary search."""

    def __init__(self, values: np.ndarray) -> None:
        self.values = np.sort(values)
        self.suffix = np.append(np.cumsum(self.values[::-1])[::-1], 0.0)

    def __call__(self, thresholds: np.ndarray) -> np.ndarray:
        index = np.searchsorted(self.values, thresholds, side="right")
        size = self.values.size
        return (self.suffix[index] - thresholds * (size - index)) / size


def pattern_coefficients(ratio: Fraction) -> tuple[float, float]:
    """(a_2, a_1 - a_2) with a_1 = r/(1+2r) and a_2 = r/(1+r)."""
    a_one, a_two = ratio / (1 + 2 * ratio), ratio / (1 + ratio)
    return float(a_two), float(a_one - a_two)


def pair_corrected_shortfall(
    complete: np.ndarray,
    pairs: dict[tuple[int, int], np.ndarray],
    qs: Sequence[Fraction],
    ratio: Fraction = config.EXTRA_PAIR_RATIO,
) -> np.ndarray:
    """Two-fold control-variate estimate of H_q for each tail mass in qs.

    min_t J_n(t) on the complete rows plus
    (1/2) sum_f sum_{i<j} Delta_{ij,f}[a_2 h_{ij,-f} + (a_1 - a_2)(h_{i,-f} + h_{j,-f})],
    where Delta is the mean over extra ij rows of fold f minus the mean over
    complete rows of fold f and h_{U,-f} is fitted on the other complete fold.
    Folds are the first and second halves; an odd last row is dropped.
    """
    weight = float(config.WEIGHT)
    half = len(complete) // 2
    weighted = weight * complete[: 2 * half]
    totals = weighted.sum(axis=1)
    pair_weight, single_weight = pattern_coefficients(ratio)
    corrections = np.zeros(len(qs))
    for fold in (0, 1):
        own = slice(fold * half, (fold + 1) * half)
        other = slice((1 - fold) * half, (2 - fold) * half)
        training_losses = np.sort(totals[other])
        singles = [HingeMean(totals[other] - weighted[other, i]) for i in range(config.DIMENSION)]
        joints = {
            (i, j): HingeMean(totals[other] - weighted[other, i] - weighted[other, j])
            for i, j in pairs
        }
        cutoffs = [training_cutoff(training_losses, q) for q in qs]
        own_single_sums = [weighted[own, i] for i in range(config.DIMENSION)]
        for n, (q, cutoff) in enumerate(zip(qs, cutoffs)):
            own_single = [singles[i](cutoff - s).mean() for i, s in enumerate(own_single_sums)]
            for (i, j), extra in pairs.items():
                size = len(extra) // 2
                x_i, x_j = weight * extra[fold * size : (fold + 1) * size].T
                own_pair = joints[i, j](cutoff - own_single_sums[i] - own_single_sums[j]).mean()
                delta_pair = joints[i, j](cutoff - x_i - x_j).mean() - own_pair
                delta_singles = (
                    singles[i](cutoff - x_i).mean()
                    - own_single[i]
                    + singles[j](cutoff - x_j).mean()
                    - own_single[j]
                )
                corrections[n] += 0.5 * (
                    pair_weight * delta_pair + single_weight * delta_singles
                ) / float(q)
    base = [empirical_shortfall(totals, q) for q in qs]
    return np.array(base) + corrections
