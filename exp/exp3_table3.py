"""Table 3: paired Monte Carlo comparison of the two plans at independence."""

import argparse
import math
from fractions import Fraction

import numpy as np

from src import anova, config, evaluation, reference, reporting, simulation, tail

MASSES = (config.Q95, config.Q99)
STREAM = (3,)
PRECISION_STREAM = (99,)


def independence_targets() -> dict[Fraction, float]:
    """True shortfalls at theta = 0 as midpoints of brackets narrower than 5e-12."""
    targets = {}
    for q in MASSES:
        value, width = tail.shortfall_midpoint(q, Fraction(0), config.TARGET_CUTOFF_BITS)
        assert width < config.TARGET_WIDTH
        targets[q] = value
    return targets


def asymptotic_ratio(q: Fraction) -> float:
    """F_{1/5}(3/13) / V0 of Table 2."""
    v = anova.variance_components(q, config.ANOVA_CUTOFF_BITS).midpoint
    share = anova.allocation_variance(config.SIMULATED_SHARE, v, config.PAIR_PRICE)
    return float(share / anova.complete_variance(v))


def table3_rows(replications: int) -> list[dict]:
    """MSEs, ratios and paired standard errors at both budgets and tail masses."""
    targets = independence_targets()
    asymptotic = {q: asymptotic_ratio(q) for q in MASSES}
    rows = []
    for budget in config.BUDGETS:
        estimates = simulation.run_replications(budget, 0.0, MASSES, replications, STREAM)
        for level, q in enumerate(MASSES):
            errors = estimates[:, :, level] - targets[q]
            complete = errors[:, simulation.PLANS.index("complete")]
            mixed = errors[:, simulation.PLANS.index("mixed")]
            summary = evaluation.paired_mse(mixed, complete)
            dollars = config.MILLIONS_PER_UNIT * 1e6
            rows.append({
                "budget": budget, "q": float(q), "replications": replications, **summary,
                "asymptotic_ratio": asymptotic[q],
                "rmse_complete_dollars": dollars * math.sqrt(np.mean(complete**2)),
                "rmse_mixed_dollars": dollars * math.sqrt(np.mean(mixed**2)),
                "bias_complete": float(complete.mean()),
                "bias_mixed": float(mixed.mean()),
            })
    return rows


def precision_rows(replications: int) -> list[dict]:
    """Ratios of an independent, larger run and the spread over blocks of REPLICATIONS."""
    targets = independence_targets()
    estimates = simulation.run_replications(
        config.PRECISION_BUDGET, 0.0, MASSES, replications, PRECISION_STREAM
    )
    complete_column, mixed_column = (simulation.PLANS.index(p) for p in ("complete", "mixed"))
    size = config.REPLICATIONS
    rows = []
    for level, q in enumerate(MASSES):
        errors = estimates[:, :, level] - targets[q]
        mixed, complete = errors[:, mixed_column], errors[:, complete_column]
        pooled = evaluation.paired_mse(mixed, complete)
        blocks = [
            evaluation.paired_mse(mixed[s : s + size], complete[s : s + size])["ratio"]
            for s in range(0, replications - size + 1, size)
        ]
        paper_ratio, paper_se = reference.TABLE3[(config.PRECISION_BUDGET, str(float(q)))][2:]
        rows.append({
            "budget": config.PRECISION_BUDGET, "q": float(q), "replications": replications,
            "ratio": pooled["ratio"], "paired_se": pooled["paired_se"],
            "blocks": len(blocks), "block_ratio_min": min(blocks), "block_ratio_max": max(blocks),
            "block_ratio_sd": float(np.std(blocks, ddof=1)),
            "paper_ratio": paper_ratio,
            "paper_gap_in_combined_se": (paper_ratio - pooled["ratio"])
            / math.hypot(paper_se, pooled["paired_se"]),
        })
    return rows


def comparison_rows(rows: list[dict]) -> list[dict]:
    """Table 3 and the dollar errors of section 6.4 against the paper."""
    result = []
    for row in rows:
        key = (row["budget"], str(row["q"]))
        paper_complete, paper_mixed, paper_ratio, paper_se = reference.TABLE3[key]
        interval = 1.96 * paper_se
        for name, paper, half_width in (
            ("mse_complete", paper_complete, None),
            ("mse_mixed", paper_mixed, None),
            ("ratio", paper_ratio, interval),
            ("paired_se", paper_se, 5e-4),
        ):
            result.append({
                "budget": key[0], "q": key[1],
                **reporting.comparison(name, row[name], paper, half_width),
            })
        if row["budget"] == 1300:
            for plan, paper in reference.RMSE_DOLLARS_1300[key[1]].items():
                result.append({
                    "budget": key[0], "q": key[1],
                    **reporting.comparison(f"rmse_{plan}_dollars", row[f"rmse_{plan}_dollars"], paper),
                })
    return result


def main() -> None:
    """Run the paired replications and write Table 3."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=config.REPLICATIONS)
    parser.add_argument("--precision-replications", type=int, default=config.PRECISION_REPLICATIONS)
    arguments = parser.parse_args()
    rows = table3_rows(arguments.replications)
    reporting.save_csv("exp3_table3.csv", rows)
    comparison = comparison_rows(rows)
    reporting.save_csv("exp3_comparison.csv", comparison)
    precision = precision_rows(arguments.precision_replications)
    reporting.save_csv("exp3_precision.csv", precision)
    for row in rows + comparison + precision:
        print(row)


if __name__ == "__main__":
    main()
