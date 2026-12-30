"""Table 2: variance components and pair-purchase allocation at independence."""

from fractions import Fraction

from src import anova, config, polynomial, reference, reporting

DERIVATIVE_GRID = 200
ROUNDING = {
    "v1": 5e-7, "v2": 5e-7, "v3": 5e-7, "v3_share": 5e-7,
    "critical_price": 5e-6, "optimal_share": 5e-6, "ratio_3_13": 5e-6,
}


def table2_column(q: Fraction) -> tuple[dict[str, float], float]:
    """Quantities of Table 2 at tail mass q and the largest width of the v_k bounds."""
    components = anova.variance_components(q, config.ANOVA_CUTOFF_BITS)
    v = components.midpoint
    total = anova.complete_variance(v)
    share = anova.optimal_pair_share(v, config.PAIR_PRICE, config.SHARE_TOLERANCE)
    values = {
        "v1": v[1], "v2": v[2], "v3": v[3], "v3_share": v[3] / total,
        "critical_price": anova.critical_pair_price(v),
        "optimal_share": share,
        "ratio_3_13": anova.allocation_variance(config.SIMULATED_SHARE, v, config.PAIR_PRICE) / total,
        "V0": total,
        "ratio_optimal": anova.allocation_variance(share, v, config.PAIR_PRICE) / total,
    }
    width = max(components.upper[k] - components.lower[k] for k in anova.SUBSET_SIZES)
    return {name: float(value) for name, value in values.items()}, float(width)


def monotonicity_of_squares() -> bool:
    """Whether dM_j/db >= 0 on a grid of 0 < b <= 2 for j = 0..3."""
    for poly in anova.squared_expectation_polynomials().values():
        derivative = poly.diff(polynomial.B)
        for n in range(1, DERIVATIVE_GRID + 1):
            if polynomial.evaluate(derivative, Fraction(2 * n, DERIVATIVE_GRID)) < 0:
                return False
    return True


def main() -> None:
    """Write Table 2 and the structural checks of section 6.3."""
    rows, checks, extras = [], [], []
    monotone = monotonicity_of_squares()
    for q in (config.Q95, config.Q99):
        values, width = table2_column(q)
        level = str(float(q))
        for name, paper in reference.TABLE2[level].items():
            rows.append({"q": level, **reporting.comparison(name, values[name], paper, ROUNDING[name])})
        improves = values["ratio_3_13"] < 1
        below = float(config.PAIR_PRICE) < values["critical_price"]
        checks.append(reporting.check(
            f"q={level}: share 3/13 lowers the leading MSE exactly when c=1/5 < c*",
            improves == below, f"c*={values['critical_price']:.5f}, ratio={values['ratio_3_13']:.5f}",
        ))
        extras.append({
            "q": level, "V0": values["V0"], "ratio_at_optimal_share": values["ratio_optimal"],
            "largest_v_bound_width": width,
        })
    checks.append(reporting.check("M_j nondecreasing in b on (0, 2]", monotone))
    reporting.save_csv("exp2_table2.csv", rows)
    reporting.save_csv("exp2_checks.csv", checks)
    reporting.save_csv("exp2_variance_totals.csv", extras)
    for row in rows + checks + extras:
        print(row)


if __name__ == "__main__":
    main()
