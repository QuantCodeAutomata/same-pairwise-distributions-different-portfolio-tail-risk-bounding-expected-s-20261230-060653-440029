"""Finite certification hierarchy for the three-desk example (section 2).

Computes outer intervals for A_n, attained members of A_n, certification
verdicts against several limits, tent tests of the Sarmanov family and the
variant with sampled pair laws.
"""

from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic
from src import config, confidence, hierarchy, moment_lp, reporting, tail, tents
from src.moment_lp import Grid

LEVELS = tuple(range(config.HIERARCHY_MAX_LEVEL + 1))
# Stream labels of the simulated pair samples.
SAMPLED_STREAM = 6
COVERAGE_STREAM = 7


def family_range() -> tuple[float, float]:
    """H_q(f_theta) at the two ends of the admissible family."""
    low, high = (
        tail.shortfall_midpoint(config.Q95, theta, config.CUTOFF_BITS)[0]
        for theta in (-config.THETA_MAX, config.THETA_MAX)
    )
    return float(low), float(high)


def level_bounds(level: int) -> dict:
    """Outer interval and attained values of A_n at one level."""
    grid = Grid(config.ATOM_GRID_POINTS, level)
    check = Grid(config.DUAL_CHECK_GRID_POINTS, level)
    q = float(config.Q95)
    upper = hierarchy.outer_maximum(level, q, grid, check)
    lower = hierarchy.outer_minimum(level, q, grid, check)
    tent = hierarchy.tent_set(grid, level)
    row = {
        "level": level,
        "tent_tests": len(tent.tests),
        "atom_bound_d_n_plus_2": (config.DIMENSION**2 + 3) * (level + 1) ** 2 + 2,
        "outer_min": lower.value,
        "outer_max": upper.value,
        "dual_gap_min": lower.dual_gap,
        "dual_gap_max": upper.dual_gap,
    }
    for name, search, theta in (
        ("min", hierarchy.inner_minimum, -config.THETA_MAX),
        ("max", hierarchy.inner_maximum, config.THETA_MAX),
    ):
        point = search(level, config.Q95, grid, theta)
        violation, moment_error = hierarchy.law_violations(grid, tent, point.law, level)
        row[f"attained_{name}"] = point.value
        row[f"atoms_{name}"] = len(point.law.atoms)
        row[f"tent_violation_{name}"] = violation
        row[f"moment_error_{name}"] = moment_error
    print(row, flush=True)
    return row


def nest(rows: list[dict]) -> list[dict]:
    """Use D_{n+1} within D_n: outer ends from lower levels, attained values from higher ones."""
    for n, row in enumerate(rows):
        row["nested_outer_min"] = max(r["outer_min"] for r in rows[: n + 1])
        row["nested_outer_max"] = min(r["outer_max"] for r in rows[: n + 1])
        row["nested_attained_min"] = min(r["attained_min"] for r in rows[n:])
        row["nested_attained_max"] = max(r["attained_max"] for r in rows[n:])
    return rows


def certification_rows(rows: list[dict]) -> list[dict]:
    """Verdict of every level for every tried limit."""
    return [
        {
            "level": row["level"],
            "limit": limit,
            "verdict": hierarchy.certification_verdict(
                limit, row["nested_outer_min"], row["nested_outer_max"]
            ),
        }
        for row in rows
        for limit in config.CERTIFICATION_LIMITS
    ]


def tent_test_rows() -> list[dict]:
    """Largest tent violation by f_theta over the level tests and over targeted tests."""
    top = config.HIERARCHY_MAX_LEVEL
    targeted = [
        tents.targeted_test(j, height, offset)
        for j in range(top + 1)
        for height in (-0.9, -0.5, 0.5, 0.9)
        for offset in (0.05, 0.1, 0.25)
    ]
    rows = []
    for theta in (-float(config.THETA_MAX), float(config.THETA_MAX),
                  -config.INADMISSIBLE_THETA, config.INADMISSIBLE_THETA):
        level_worst = max(tents.family_violation(t, theta) for t in tents.level_tests(top))
        targeted_worst = max(tents.family_violation(t, theta) for t in targeted)
        first = tents.first_rejecting_level(theta, top)
        rows.append({
            "theta": theta,
            "admissible": abs(theta) <= float(config.THETA_MAX) + 1e-12,
            "level_tests_max_violation": level_worst,
            "targeted_tests_max_violation": targeted_worst,
            "first_rejecting_level": "none" if first is None else first,
        })
    return rows


def inconsistent_pairs_are_rejected() -> bool:
    """E X_i X_j = -1/2 for all pairs admits no joint law on the cube, so A_1 is empty.

    x1 x2 + x1 x3 + x2 x3 >= -1 on [-1, 1]^3, while each pair alone is realizable.
    """
    lower = np.array([[1.0, 0.0], [0.0, -0.5]])
    intervals = [(lower, lower.copy())] * len(moment_lp.PAIR_AXES)
    grid = Grid(config.ATOM_GRID_POINTS, 1)
    bound = hierarchy.outer_maximum(1, float(config.Q95), grid, grid, intervals)
    return not bound.feasible


def sampled_rows() -> list[dict]:
    """Outer intervals when the pair moments carry simultaneous confidence intervals."""
    level = config.SAMPLED_LEVEL
    rng = generate_synthetic.replicate_rng(SAMPLED_STREAM)
    samples = generate_synthetic.pair_rows(rng, max(config.SAMPLED_PREFIX_LENGTHS))
    grid = Grid(config.ATOM_GRID_POINTS, level)
    check = Grid(config.DUAL_CHECK_GRID_POINTS, level)
    truth = true_legendre_moments(level)
    rows = []
    for size in config.SAMPLED_PREFIX_LENGTHS:
        monomial = [
            confidence.moment_intervals(samples[pair][:size], level)
            for pair in generate_synthetic.PAIRS
        ]
        intervals = [to_legendre(low, high) for low, high in monomial]
        covered = all(
            np.all(low <= truth + 1e-12) and np.all(truth <= high + 1e-12)
            for low, high in intervals
        )
        q = float(config.Q95)
        lower = hierarchy.outer_minimum(level, q, grid, check, intervals)
        upper = hierarchy.outer_maximum(level, q, grid, check, intervals)
        rows.append({
            "pair_sample_size": size,
            "level": level,
            "largest_moment_half_width": max(
                float(np.max(confidence.moment_radius(size, a, b)))
                for a in range(level + 1) for b in range(level + 1) if a or b
            ),
            "moments_covered": bool(covered),
            "outer_min": lower.value,
            "outer_max": upper.value,
        })
        print(rows[-1], flush=True)
    return rows


def legendre_conversion(degree: int) -> np.ndarray:
    """Monomial coefficients of the Legendre polynomials, one per row."""
    matrix = np.zeros((degree + 1, degree + 1))
    for a in range(degree + 1):
        coefficients = np.polynomial.legendre.leg2poly(np.eye(degree + 1)[a])
        matrix[a, : len(coefficients)] = coefficients
    return matrix


def to_legendre(low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interval arithmetic image of monomial moment intervals in the Legendre basis."""
    matrix = legendre_conversion(len(low) - 1)
    centre, radius = (low + high) / 2.0, (high - low) / 2.0
    new_centre = matrix @ centre @ matrix.T
    new_radius = np.abs(matrix) @ radius @ np.abs(matrix).T
    return new_centre - new_radius, new_centre + new_radius


def true_legendre_moments(level: int) -> np.ndarray:
    """E P_a(X_i) P_b(X_j) under the product pair law."""
    expectations = hierarchy.marginal_expectations("legendre", level)
    return np.outer(expectations, expectations)


def coverage_row() -> dict:
    """Frequency with which all prefix intervals of all pairs hold simultaneously."""
    level = config.SAMPLED_LEVEL
    marginal = hierarchy.marginal_expectations("monomial", level)
    truth = np.outer(marginal, marginal)
    hits = 0
    for replication in range(config.COVERAGE_REPLICATIONS):
        rng = generate_synthetic.replicate_rng(COVERAGE_STREAM, replication)
        samples = generate_synthetic.pair_rows(rng, config.COVERAGE_MAX_PREFIX)
        hits += all(confidence.covers_all_prefixes(s, truth) for s in samples.values())
    return {
        "replications": config.COVERAGE_REPLICATIONS,
        "longest_prefix": config.COVERAGE_MAX_PREFIX,
        "nominal_coverage": 1 - config.CONFIDENCE_ALPHA,
        "simultaneous_coverage": hits / config.COVERAGE_REPLICATIONS,
    }


def structural_checks(
    rows: list[dict], certification: list[dict], tent_rows: list[dict], sampled: list[dict]
) -> list[dict]:
    """Statements of section 2 and section 6 on the computed bounds."""
    low, high = family_range()
    tolerance = 1e-6
    at_limit = [r["verdict"] for r in certification if r["limit"] == float(config.RISK_LIMIT)]
    worst = max(
        max(r["tent_violation_min"], r["tent_violation_max"],
            r["moment_error_min"], r["moment_error_max"])
        for r in rows
    )
    return [
        reporting.check(
            "family range inside the attained interval of A_n at every level",
            all(r["nested_attained_min"] <= low and r["nested_attained_max"] >= high for r in rows),
            f"family [{low:.6f}, {high:.6f}]",
        ),
        reporting.check(
            "attained interval inside the outer interval at every level",
            all(
                r["nested_outer_min"] <= r["nested_attained_min"] + tolerance
                and r["nested_attained_max"] <= r["nested_outer_max"] + tolerance
                for r in rows
            ),
        ),
        reporting.check(
            "attained laws pass the tent tests and pair moments",
            worst <= config.FEASIBILITY_TOLERANCE,
            f"largest residual {worst:.1e}",
        ),
        reporting.check(
            "support of attained laws at most d_n + 2 atoms",
            all(max(r["atoms_min"], r["atoms_max"]) <= r["atom_bound_d_n_plus_2"] for r in rows),
        ),
        reporting.check(
            "outer interval narrows from the first to the last level",
            rows[-1]["nested_outer_max"] < rows[0]["nested_outer_max"]
            and rows[-1]["nested_outer_min"] > rows[0]["nested_outer_min"],
        ),
        reporting.check(
            "$6 million limit undecided at every level",
            all(v == "undecided" for v in at_limit),
            f"{len(at_limit)} levels",
        ),
        reporting.check(
            "admissible laws pass all tent tests",
            all(
                max(r["level_tests_max_violation"], r["targeted_tests_max_violation"])
                <= config.FEASIBILITY_TOLERANCE
                for r in tent_rows if r["admissible"]
            ),
        ),
        reporting.check(
            "targeted tent tests reject an inadmissible tilt",
            all(
                r["targeted_tests_max_violation"] > config.FEASIBILITY_TOLERANCE
                for r in tent_rows if not r["admissible"]
            ),
        ),
        reporting.check("inconsistent pair moments give an empty A_1", inconsistent_pairs_are_rejected()),
        reporting.check(
            "sampled outer intervals contain the family range",
            all(r["outer_min"] <= low and r["outer_max"] >= high for r in sampled),
        ),
    ]


def plot_bounds(rows: list[dict]) -> None:
    """Outer and attained ends of A_n by level, in millions of dollars."""
    scale = config.MILLIONS_PER_UNIT
    levels = [r["level"] for r in rows]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for key, label, style in (
        ("nested_outer", "outer bounds", "o-"),
        ("nested_attained", "attained by atomic laws", "s--"),
    ):
        axis.plot(levels, [scale * r[f"{key}_max"] for r in rows], style, color="tab:blue" if
                  key == "nested_outer" else "tab:orange", label=label)
        axis.plot(levels, [scale * r[f"{key}_min"] for r in rows], style, color="tab:blue" if
                  key == "nested_outer" else "tab:orange")
    low, high = family_range()
    axis.axhspan(scale * low, scale * high, color="grey", alpha=0.3, label="Sarmanov family range")
    axis.axhline(scale * float(config.RISK_LIMIT), color="black", linestyle=":",
                 label="$6 million limit")
    axis.set_xlabel("hierarchy level n")
    axis.set_ylabel("95% CVaR ($ million)")
    axis.set_title("Finite hierarchy for the three-desk example")
    axis.legend(fontsize=8)
    figure.tight_layout()
    reporting.RESULTS_DIR.mkdir(exist_ok=True)
    figure.savefig(reporting.RESULTS_DIR / "exp6_bounds.png", dpi=150)
    plt.close(figure)


def main() -> None:
    """Write the level bounds, verdicts, tent tests, sampled variant and checks."""
    rows = nest([level_bounds(level) for level in LEVELS])
    reporting.save_csv("exp6_levels.csv", rows)
    certification = certification_rows(rows)
    reporting.save_csv("exp6_certification.csv", certification)
    tent_rows = tent_test_rows()
    reporting.save_csv("exp6_tent_tests.csv", tent_rows)
    sampled = sampled_rows()
    reporting.save_csv("exp6_sampled_pairs.csv", sampled)
    coverage = coverage_row()
    reporting.save_csv("exp6_coverage.csv", [coverage])
    checks = structural_checks(rows, certification, tent_rows, sampled)
    checks.append(reporting.check(
        "simultaneous coverage at least 1 - alpha",
        coverage["simultaneous_coverage"] >= coverage["nominal_coverage"],
        f"{coverage['simultaneous_coverage']:.4f}",
    ))
    reporting.save_csv("exp6_checks.csv", checks)
    plot_bounds(rows)
    for row in tent_rows + [coverage] + checks:
        print(row)


if __name__ == "__main__":
    main()
