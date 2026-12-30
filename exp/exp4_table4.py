"""Table 4: breach classification errors under dependent Sarmanov laws (section 6.5)."""

import argparse
from fractions import Fraction

import numpy as np

from src import config, evaluation, reference, reporting, simulation, tail

MASSES = (config.Q95, config.Q99)
STREAM = 4
CASES = (
    ("false breach", config.THETA_FALSE_BREACH),
    ("missed breach", config.THETA_MISSED_BREACH),
)


def true_shortfall_millions(theta: Fraction) -> float:
    """True 95% CVaR of f_theta in millions from the exact polynomial formula (5.2)."""
    value = tail.shortfall_midpoint(config.Q95, theta, config.CUTOFF_BITS)[0]
    return config.MILLIONS_PER_UNIT * value


def error_indicators(estimates: np.ndarray, theta: Fraction) -> np.ndarray:
    """Whether the decision 'breach iff estimate > 0.6' is wrong, shape as estimates."""
    truly_breached = tail.exceeds_level(
        config.Q95, theta, config.RISK_LIMIT, config.CUTOFF_BITS
    )
    return (estimates > float(config.RISK_LIMIT)) != truly_breached


def table4_rows(replications: int) -> list[dict]:
    """Error rates of both plans for every (theta, budget)."""
    rows = []
    for number, (error, theta) in enumerate(CASES):
        truth = true_shortfall_millions(theta)
        for budget in config.BUDGETS:
            estimates = simulation.run_replications(
                budget, float(theta), MASSES, replications, (STREAM, number)
            )
            wrong = error_indicators(estimates[:, :, MASSES.index(config.Q95)], theta)
            summary = evaluation.paired_rates(
                wrong[:, simulation.PLANS.index("mixed")],
                wrong[:, simulation.PLANS.index("complete")],
            )
            rows.append({
                "error": error, "theta": float(theta), "budget": budget,
                "true_cvar_millions": truth, "replications": replications, **summary,
                "exceeds_two_se": abs(summary["difference_pp"]) > 2 * summary["paired_se_pp"],
            })
    return rows


def comparison_rows(rows: list[dict]) -> list[dict]:
    """Table 4 against the paper, with 1.96 paired standard errors as tolerance."""
    result = []
    for row in rows:
        key = (str(row["theta"]), row["budget"])
        complete, mixed, difference, se = reference.TABLE4[key]
        for name, paper, half_width in (
            ("complete_pct", complete, 1.96 * se),
            ("mixed_pct", mixed, 1.96 * se),
            ("difference_pp", difference, 1.96 * se),
            ("paired_se_pp", se, 5e-3),
        ):
            result.append({
                "theta": key[0], "budget": key[1],
                **reporting.comparison(name, row[name], paper, half_width),
            })
    return result


def statement_rows(rows: list[dict]) -> list[dict]:
    """Statements of section 6.5 about the eight rates."""
    rates = [row[name] for row in rows for name in ("complete_pct", "mixed_pct")]
    largest_se = max(row["paired_se_pp"] for row in rows)
    return [
        reporting.check("all eight error rates exceed one third",
                        min(rates) > 100 / 3, f"smallest {min(rates):.2f}%"),
        reporting.check("every paired standard error is below 0.56 points",
                        largest_se < 0.56, f"largest {largest_se:.3f}"),
        reporting.check(
            "no absolute difference exceeds two paired standard errors",
            not any(row["exceeds_two_se"] for row in rows),
            f"largest |difference|/SE "
            f"{max(abs(r['difference_pp']) / r['paired_se_pp'] for r in rows):.2f}",
        ),
    ]


def main() -> None:
    """Run the paired replications and write Table 4."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=config.REPLICATIONS)
    rows = table4_rows(parser.parse_args().replications)
    reporting.save_csv("exp4_table4.csv", rows)
    comparison = comparison_rows(rows)
    reporting.save_csv("exp4_comparison.csv", comparison)
    statements = statement_rows(rows)
    reporting.save_csv("exp4_checks.csv", statements)
    for row in rows + comparison + statements:
        print(row)


if __name__ == "__main__":
    main()
