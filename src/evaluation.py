"""Paired Monte Carlo summaries of Tables 3 and 4 and paper comparisons."""

import numpy as np


def paired_mse(mixed_errors: np.ndarray, complete_errors: np.ndarray) -> dict[str, float]:
    """MSEs (x 1e6), their ratio and the paired delta-method standard error of the ratio.

    SE = sd(A - R B) / (sqrt(N) mean(B)) with squared errors A (mixed), B (complete).
    """
    a = np.asarray(mixed_errors, dtype=float) ** 2
    b = np.asarray(complete_errors, dtype=float) ** 2
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("need two paired one-dimensional samples of equal length")
    ratio = a.mean() / b.mean()
    return {
        "mse_complete": float(b.mean() * 1e6),
        "mse_mixed": float(a.mean() * 1e6),
        "ratio": float(ratio),
        "paired_se": float(np.std(a - ratio * b, ddof=1) / (np.sqrt(a.size) * b.mean())),
    }


def paired_rates(mixed: np.ndarray, complete: np.ndarray) -> dict[str, float]:
    """Error rates in percent, their difference and its paired standard error."""
    mixed = np.asarray(mixed, dtype=float)
    complete = np.asarray(complete, dtype=float)
    if mixed.shape != complete.shape or mixed.ndim != 1 or mixed.size < 2:
        raise ValueError("need two paired one-dimensional indicator samples")
    difference = mixed - complete
    return {
        "complete_pct": float(100 * complete.mean()),
        "mixed_pct": float(100 * mixed.mean()),
        "difference_pp": float(100 * difference.mean()),
        "paired_se_pp": float(100 * np.std(difference, ddof=1) / np.sqrt(mixed.size)),
    }
