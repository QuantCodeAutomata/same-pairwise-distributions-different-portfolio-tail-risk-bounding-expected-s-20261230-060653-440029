"""Limiting MSE ratio R(theta): Proposition 6.2, Table 5 and Figure 1 (section 6.6)."""

from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import anova, config, ratio, reference, reporting

INTERVALS = {
    config.Q95: config.CERTIFICATE_INTERVAL_Q95,
    config.Q99: config.CERTIFICATE_INTERVAL_Q99,
}


def quantities(q: Fraction, theta: Fraction) -> tuple[ratio.RiskRatio, tuple[Fraction, Fraction]]:
    """Exact quantities and the bracket of R at theta."""
    return ratio.ratio_at_theta(q, theta, INTERVALS[q], config.DEFICIT_TOLERANCE)


def proposition_rows() -> list[dict]:
    """Largest and smallest R and the family break-even price (Proposition 6.2)."""
    rows = []
    for q in INTERVALS:
        largest = quantities(q, -config.THETA_MAX)[0].ratio
        smallest = quantities(q, config.THETA_MAX)[0].ratio
        price = ratio.break_even_price(largest)
        level = str(float(q))
        paper = reference.PROPOSITION62[level]
        for name, value, target in zip(
            ("max_ratio", "min_ratio", "break_even_price"), (largest, smallest, price), paper
        ):
            rows.append({"q": level, **reporting.comparison(name, float(value), target, 5e-6)})
    return rows


def certificate_rows() -> list[dict]:
    """Positivity test of the four polynomials at both tail masses."""
    rows = []
    for q, interval in INTERVALS.items():
        smallest = ratio.positivity_certificate(q, interval, config.CERTIFICATE_DEGREES)
        for (name, value), degree, bound in zip(
            smallest.items(), config.CERTIFICATE_DEGREES, config.CERTIFICATE_MIN_COEFFICIENTS
        ):
            rows.append({
                "q": float(q), "polynomial": name, "degree_bound": degree,
                "smallest_coefficient": float(value), "paper_lower_bound": bound,
                "all_positive": value > 0, "exceeds_paper_bound": value > bound,
            })
    return rows


def theta_grid(points: int) -> list[Fraction]:
    """Equally spaced parameters over the admissible family."""
    step = 2 * config.THETA_MAX / (points - 1)
    return [-config.THETA_MAX + n * step for n in range(points)]


def curve(q: Fraction) -> dict[str, np.ndarray]:
    """theta, CVaR in millions and R on the figure grid."""
    thetas = theta_grid(config.FIGURE_GRID_POINTS)
    values = [quantities(q, theta)[0] for theta in thetas]
    return {
        "theta": np.array([float(t) for t in thetas]),
        "cvar": np.array([config.MILLIONS_PER_UNIT * float(v.shortfall) for v in values]),
        "ratio": np.array([float(v.ratio) for v in values]),
    }


def table5_rows() -> list[dict]:
    """95% CVaR and limiting MSE ratio at the parameters of Table 5."""
    rows = []
    thetas = sorted(config.TABLE5_THETAS + (config.TABLE5_EXTRA_THETA,))
    for theta in thetas:
        values, bracket = quantities(config.Q95, theta)
        cvar = config.MILLIONS_PER_UNIT * float(values.shortfall)
        paper = reference.TABLE5.get(str(theta))
        rows.append({
            "theta": str(theta),
            "cvar_millions": cvar,
            "paper_cvar_millions": paper[0] if paper else "not listed",
            "cvar_verdict": reporting.verdict(cvar, paper[0], 5e-4) if paper else "not compared",
            "mse_ratio": float(values.ratio),
            "paper_mse_ratio": paper[1] if paper else "not listed",
            "ratio_verdict": reporting.verdict(float(values.ratio), paper[1], 5e-4)
            if paper else "not compared",
            "ratio_bracket_width": float(bracket[1] - bracket[0]),
        })
    return rows


def crossing_and_checks(curves: dict[Fraction, dict]) -> tuple[list[dict], list[dict], tuple]:
    """Crossing R = 1 at q = 0.05 and the qualitative statements of section 6.6."""
    low, high = ratio.unit_ratio_crossing(
        config.Q95, INTERVALS[config.Q95], config.CROSSING_TOLERANCE
    )
    paper_low, paper_high = reference.CROSSING_INTERVAL
    crossing = [reporting.comparison(
        "theta with R = 1 (q=0.05)", float((low + high) / 2),
        (paper_low + paper_high) / 2, (paper_high - paper_low) / 2,
    )]
    checks = [
        reporting.check(
            f"q={float(q)}: R strictly decreasing on the theta grid",
            bool(np.all(np.diff(values["ratio"]) < 0)), f"{len(values['theta'])} points",
        )
        for q, values in curves.items()
    ]
    checks.append(reporting.check(
        "q=0.01: mixed plan has the larger limiting MSE for every theta",
        bool(np.all(curves[config.Q99]["ratio"] > 1)),
        f"smallest R {curves[config.Q99]['ratio'].min():.5f}",
    ))
    checks.append(reporting.check(
        "crossing lies in the stated 1e-7 bracket",
        paper_low < float(low) <= float(high) < paper_high,
        f"[{float(low):.10f}, {float(high):.10f}]",
    ))
    checks.append(independence_price_check())
    checks.append(reporting.check(
        "theta -> b covers the family inside the certificate intervals",
        all(
            ratio.theta_of_deficit(q, interval[0]) > config.THETA_MAX
            and ratio.theta_of_deficit(q, interval[1]) < -config.THETA_MAX
            for q, interval in INTERVALS.items()
        ),
    ))
    return crossing, checks, (float(low), float(high))


def independence_price_check() -> dict:
    """Break-even price of the fixed mix at independence, checked against F_c of Table 2.

    It lies below c*, which refers to a vanishing pair share (Corollary 4.3).
    """
    price = ratio.break_even_price(quantities(config.Q95, Fraction(0))[0].ratio)
    v = anova.variance_components(config.Q95, config.ANOVA_CUTOFF_BITS).midpoint
    pair_cost = price * 3 * config.BLOCK_PAIR_ROWS
    share = pair_cost / (config.BLOCK_COMPLETE_ROWS + pair_cost)
    relative = anova.allocation_variance(share, v, price) / anova.complete_variance(v)
    return reporting.check(
        "q=0.05, theta=0: F_c/V0 of the r = 1/2 mix is 1 at its break-even price, below c*",
        abs(float(relative) - 1) < 1e-9 and price < anova.critical_pair_price(v),
        f"break-even {float(price):.6f}, c* {float(anova.critical_pair_price(v)):.6f}",
    )


def plot_figure(values: dict[str, np.ndarray], crossing: float, theta_lim: float) -> None:
    """Figure 1: 95% CVaR and MSE ratio against theta with the favourable region shaded."""
    figure, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    panels = (
        (axes[0], values["cvar"], config.MILLIONS_PER_UNIT * float(config.RISK_LIMIT),
         "95% CVaR ($ million)", "$6 million limit"),
        (axes[1], values["ratio"], 1.0, "limiting MSE ratio mixed / complete", "equal MSE"),
    )
    for axis, series, level, label, level_label in panels:
        axis.plot(values["theta"], series, color="black", label=label)
        axis.axhline(level, color="grey", linestyle="--", label=level_label)
        axis.axvspan(crossing, theta_lim, color="tab:blue", alpha=0.2,
                     label="limit met and mixed plan better")
        axis.set_ylabel(label)
        axis.legend(loc="best", fontsize=8)
    axes[0].set_title("Sarmanov family at 95% confidence (r = 1/2, c = 1/5)")
    axes[1].set_xlabel(r"interaction parameter $\theta$")
    figure.tight_layout()
    reporting.RESULTS_DIR.mkdir(exist_ok=True)
    figure.savefig(reporting.RESULTS_DIR / "exp5_figure1.png", dpi=150)
    plt.close(figure)


def limit_parameter() -> float:
    """theta at which the 95% CVaR equals the limit, from the deficit equations."""
    low, high = -config.THETA_MAX, config.THETA_MAX
    while high - low > config.CROSSING_TOLERANCE:
        middle = (low + high) / 2
        if quantities(config.Q95, middle)[0].shortfall > config.RISK_LIMIT:
            high = middle
        else:
            low = middle
    return float((low + high) / 2)


def main() -> None:
    """Write the Proposition 6.2 table, its certificate, Table 5 and Figure 1."""
    proposition = proposition_rows()
    reporting.save_csv("exp5_proposition62.csv", proposition)
    certificate = certificate_rows()
    reporting.save_csv("exp5_certificate.csv", certificate)
    table5 = table5_rows()
    reporting.save_csv("exp5_table5.csv", table5)
    curves = {q: curve(q) for q in INTERVALS}
    crossing, checks, bracket = crossing_and_checks(curves)
    theta_lim = limit_parameter()
    reporting.save_csv("exp5_crossing.csv", crossing)
    reporting.save_csv("exp5_checks.csv", checks)
    plot_figure(curves[config.Q95], sum(bracket) / 2, theta_lim)
    for row in proposition + certificate + table5 + crossing + checks:
        print(row)
    print("theta_lim", theta_lim)


if __name__ == "__main__":
    main()
