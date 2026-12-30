"""Table 1, the $6 million boundary and Proposition 5.1 (sections 5.1 and 6.2)."""

from fractions import Fraction
from itertools import permutations

import numpy as np

from src import config, model, reference, reporting, tail

# Tail masses spread over the range 0 < q < 1/6 of Proposition 5.1.
MONOTONICITY_MASSES = (Fraction(1, 1000), config.Q99, config.Q95, Fraction(1, 10), Fraction(33, 200))


def table1_rows() -> list[dict]:
    """Certified rows (k, h) of Table 1 next to the paper's values."""
    rows = []
    for q, thetas in ((config.Q95, config.TABLE1_THETAS_Q95), (config.Q99, config.TABLE1_THETAS_Q99)):
        for theta in thetas:
            row = tail.certified_row(q, theta, config.CUTOFF_BITS, config.SHORTFALL_DECIMALS)
            label = str(float(theta)) if theta.denominator > 3 else str(theta)
            paper_k, paper_h = reference.TABLE1[(str(float(q)), label)]
            matches = row.k == paper_k and abs(float(row.h) - paper_h) < 5e-11
            rows.append({
                "q": float(q), "theta": label, "k": row.k, "paper_k": paper_k,
                "h": f"{float(row.h):.10f}", "paper_h": f"{paper_h:.10f}",
                "bound_width": float(row.upper - row.lower),
                "verdict": "reproduced" if matches else
                reporting.verdict(float(row.h), paper_h, 5e-11),
            })
    return rows


def curvature_axis() -> np.ndarray:
    """Uniform interior points plus points close to the faces."""
    uniform = np.linspace(-1.0, 1.0, config.CURVATURE_GRID_POINTS + 2)[1:-1]
    edges = np.array([1.0 - offset for offset in config.CURVATURE_EDGE_OFFSETS])
    return np.unique(np.concatenate([uniform, edges, -edges]))


def smallest_curvature_slack(theta: float) -> float:
    """Minimum over the grid of the smallest eigenvalue of -Hess log f_theta - I/3."""
    axis = curvature_axis()
    plane = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    smallest = np.inf
    for x in axis:
        points = np.column_stack([np.full(len(plane), x), plane])
        eigenvalues = np.linalg.eigvalsh(model.negative_log_hessian(points, theta))
        smallest = min(smallest, float(eigenvalues[:, 0].min()))
    return smallest - float(config.KAPPA)


def curvature_rows() -> list[dict]:
    """Curvature slack at the ends of the family and just outside it."""
    limit = float(config.THETA_MAX)
    rows = []
    for theta in (-limit - 0.001, -limit, 0.0, limit, limit + 0.001):
        slack = smallest_curvature_slack(theta)
        rows.append({
            "theta": theta,
            "smallest_eigenvalue_minus_kappa": slack,
            "admissible_by_proposition": abs(theta) <= limit + 1e-12,
            "positive_on_grid": slack > 0,
        })
    return rows


def certificate_rows() -> list[dict]:
    """Coefficient counts of the determinant certificate behind Proposition 5.1."""
    rows = []
    for sign in (1, -1):
        coefficients = model.determinant_certificate(sign)
        values = list(coefficients.values())
        rows.append({
            "sign": sign,
            "positive": sum(value > 0 for value in values),
            "zero": sum(value == 0 for value in values),
            "negative": sum(value < 0 for value in values),
            "constant_term": coefficients[(0, 0, 0)],
            "negative_values": " ".join(str(v) for v in sorted({v for v in values if v < 0})),
            "negative_exponents": " ".join(
                "".join(map(str, index)) for index, v in coefficients.items() if v < 0
            ),
            "values_at_perm_025": " ".join(
                str(v) for v in sorted({coefficients[i] for i in permutations((0, 2, 5))})
            ),
        })
    return rows


def monotonicity_rows() -> list[dict]:
    """Whether the shortfall brackets increase strictly along the theta grid."""
    step = 2 * config.THETA_MAX / (config.MONOTONICITY_GRID_POINTS - 1)
    thetas = [-config.THETA_MAX + n * step for n in range(config.MONOTONICITY_GRID_POINTS)]
    rows = []
    for q in MONOTONICITY_MASSES:
        bounds = [tail.shortfall_bounds(q, t, config.CUTOFF_BITS) for t in thetas]
        separated = [right[0] - left[1] for left, right in zip(bounds[:-1], bounds[1:])]
        rows.append({
            "q": float(q),
            "grid_points": len(thetas),
            "smallest_certified_increment": float(min(separated)),
            "strictly_increasing": min(separated) > 0,
            "shortfall_at_minus_two_thirds": float(sum(bounds[0]) / 2),
            "shortfall_at_two_thirds": float(sum(bounds[-1]) / 2),
        })
    return rows


def breach_summary() -> dict:
    """theta_lim, probability that all desks lose there and the family range."""
    low, high = tail.breach_boundary(
        config.Q95, config.RISK_LIMIT, -config.THETA_MAX, config.THETA_MAX,
        config.THETA_LIM_TOLERANCE, config.CUTOFF_BITS,
    )
    ends = [
        tail.shortfall_midpoint(config.Q95, t, config.CUTOFF_BITS)[0]
        for t in (-config.THETA_MAX, config.THETA_MAX)
    ]
    theta_lim = (low + high) / 2
    return {
        "theta_lim_lower": float(low),
        "theta_lim_upper": float(high),
        "all_lose_probability_pct": 100 * float(model.positive_octant_probability(theta_lim)),
        "range_millions": [config.MILLIONS_PER_UNIT * value for value in ends],
        "family_gap": ends[1] - ends[0],
        "limit_inside_range": bool(ends[0] < config.RISK_LIMIT < ends[1]),
    }


def comparison_rows(summary: dict) -> list[dict]:
    """Section 6.2 quantities against the paper."""
    low, high = reference.THETA_LIM_INTERVAL
    midpoint = (summary["theta_lim_lower"] + summary["theta_lim_upper"]) / 2
    rows = [
        reporting.comparison("theta_lim", midpoint, (low + high) / 2, (high - low) / 2),
        reporting.comparison(
            "P(all desks lose) at theta_lim, %", summary["all_lose_probability_pct"],
            reference.ALL_LOSE_PROBABILITY_PCT, 5e-4,
        ),
    ]
    for name, value, paper in zip(
        ("lowest 95% CVaR, $M", "highest 95% CVaR, $M"),
        summary["range_millions"], reference.RANGE_MILLIONS,
    ):
        rows.append(reporting.comparison(name, value, paper, 5e-4))
    return rows


def main() -> None:
    """Write Table 1, the boundary and the Proposition 5.1 checks."""
    rows = table1_rows()
    reporting.save_csv("exp1_table1.csv", rows)
    summary = breach_summary()
    reporting.save_json("exp1_boundary.json", summary)
    reporting.save_csv("exp1_comparison.csv", comparison_rows(summary))
    curvature = curvature_rows()
    reporting.save_csv("exp1_curvature.csv", curvature)
    certificate = certificate_rows()
    reporting.save_csv("exp1_certificate.csv", certificate)
    monotonicity = monotonicity_rows()
    reporting.save_csv("exp1_monotonicity.csv", monotonicity)
    for row in rows + curvature + certificate + monotonicity + comparison_rows(summary):
        print(row)


if __name__ == "__main__":
    main()
