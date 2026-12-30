"""Finite programs D_n and the bounds A_n = H_q(D_n) of section 2 for d = 3.

D_n holds the laws on [-1, 1]^3 whose pair moments of degree a, b <= n match the
given pair laws and which pass the tent tests of level n.  Laws are supported on
a grid.  Outer bounds drop the nonconvex tent tests to their convex envelope;
inner points of A_n are atomic laws that pass the exact tests.
"""

from fractions import Fraction
from typing import NamedTuple

import numpy as np

from src import config, model, moment_lp, tail, tents
from src.moment_lp import Grid, Kind, Rows, Solution

PAIRS = moment_lp.PAIR_AXES
# (pair, position) through which each univariate moment of a coordinate is imposed.
UNIVARIATE_SLOT = ((0, 0), (0, 1), (1, 1))


class TentSet(NamedTuple):
    """Tests of one level with the grid factors and maxima of their three tents."""

    tests: list[tents.TentTest]
    axes: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    bounds: np.ndarray


def tent_set(grid: Grid, level: int) -> TentSet:
    """Tent functions (a, b, midpoint) of every test of level n."""
    tests = tents.level_tests(level)
    axes, bounds = [], []
    for test in tests:
        for center in test.centers:
            axes.append(tuple(tents.axis_factor(grid.axis, c, test.radius) for c in center))
            bounds.append(tents.tent_bound(center, test.radius))
    return TentSet(tests, axes, np.array(bounds).reshape(-1, 3))


def marginal_expectations(basis: str, degree: int) -> np.ndarray:
    """E psi_a(X) under g for the Legendre or monomial basis."""
    monomial = np.array([float(model.marginal_moment(n)) for n in range(degree + 1)])
    if basis == "monomial":
        return monomial
    conversion = [np.polynomial.legendre.leg2poly(np.eye(degree + 1)[a]) for a in range(degree + 1)]
    return np.array([monomial[: len(c)] @ c for c in conversion])


class RowBuilder:
    """Accumulates constraint rows of one linear program."""

    def __init__(self, grid: Grid, tent_axes: list) -> None:
        self.degree = grid.table.shape[1] - 1
        self.tent_axes = tent_axes
        self.rows: list[tuple[float, bool, list, dict]] = []
        self.grid_terms: list[tuple[int, np.ndarray]] = []

    def add(
        self,
        rhs: float,
        equality: bool,
        moments: list[tuple[int, int, int, float]] | None = None,
        tent_weights: dict[int, float] | None = None,
        values: np.ndarray | None = None,
    ) -> int:
        """Append E[sum of terms] = rhs (or <= rhs); returns the row number."""
        if values is not None:
            self.grid_terms.append((len(self.rows), values))
        self.rows.append((rhs, equality, moments or [], tent_weights or {}))
        return len(self.rows) - 1

    def exact_moments(self, expectations: np.ndarray) -> None:
        """Mass one, univariate and pair moments 1 <= a, b <= n of the product pair laws."""
        self.add(1.0, True, [(0, 0, 0, 1.0)])
        for pair, position in UNIVARIATE_SLOT:
            for a in range(1, self.degree + 1):
                powers = (a, 0) if position == 0 else (0, a)
                self.add(expectations[a], True, [(pair, *powers, 1.0)])
        for pair in range(len(PAIRS)):
            for a in range(1, self.degree + 1):
                for b in range(1, self.degree + 1):
                    self.add(expectations[a] * expectations[b], True, [(pair, a, b, 1.0)])

    def interval_moments(self, intervals: list[tuple[np.ndarray, np.ndarray]]) -> None:
        """Mass one and lower <= E psi_a(X_i) psi_b(X_j) <= upper for every pair."""
        self.add(1.0, True, [(0, 0, 0, 1.0)])
        for pair, (lower, upper) in enumerate(intervals):
            for a in range(self.degree + 1):
                for b in range(self.degree + 1):
                    if a or b:
                        self.add(upper[a, b], False, [(pair, a, b, 1.0)])
                        self.add(-lower[a, b], False, [(pair, a, b, -1.0)])

    def build(self) -> Rows:
        """Dense representation used by the solver."""
        count, size = len(self.rows), self.degree + 1
        moments = np.zeros((count, len(PAIRS), size, size))
        tent_matrix = np.zeros((count, len(self.tent_axes)))
        for r, (_, _, moment_terms, tent_terms) in enumerate(self.rows):
            for pair, a, b, coefficient in moment_terms:
                moments[r, pair, a, b] += coefficient
            for number, coefficient in tent_terms.items():
                tent_matrix[r, number] += coefficient
        return Rows(
            np.array([row[0] for row in self.rows]),
            np.array([row[1] for row in self.rows]),
            moments,
            tent_matrix,
            self.tent_axes,
            self.grid_terms,
        )


def add_tent_envelope(builder: RowBuilder, tent: TentSet) -> None:
    """Convex relaxation B(m) >= sqrt(U_a U_b) (B(a)/U_a + B(b)/U_b - 1) of each test."""
    for n, (u_a, u_b, _) in enumerate(tent.bounds):
        if u_a > 0 and u_b > 0:
            weights = {3 * n: np.sqrt(u_b / u_a), 3 * n + 1: np.sqrt(u_a / u_b), 3 * n + 2: -1.0}
            builder.add(float(np.sqrt(u_a * u_b)), False, tent_weights=weights)


def add_tent_linearization(builder: RowBuilder, tent: TentSet, slopes: np.ndarray) -> None:
    """(s B(a) + B(b)/s)/2 <= B(m), which implies sqrt(B(a) B(b)) <= B(m) for every s > 0."""
    for n, (u_a, u_b, _) in enumerate(tent.bounds):
        if u_a > 0 and u_b > 0:
            s = slopes[n]
            builder.add(0.0, False, tent_weights={3 * n: s / 2, 3 * n + 1: 0.5 / s, 3 * n + 2: -1.0})


def tangent_slopes(values: np.ndarray) -> np.ndarray:
    """s = sqrt(B(b)/B(a)) per test, from tent values of shape (tests, 3)."""
    floor = 1e-12
    return np.clip(
        np.sqrt((values[:, 1] + floor) / (values[:, 0] + floor)), 1e-6, 1e6
    )


class AtomicLaw(NamedTuple):
    """Weights on grid points."""

    atoms: np.ndarray
    weights: np.ndarray


def merge_atoms(solution: Solution) -> AtomicLaw:
    """Law of a solution, adding the weights of the two atom kinds."""
    atoms, inverse = np.unique(solution.atoms, return_inverse=True)
    weights = np.bincount(inverse, weights=solution.weights)
    keep = weights > 1e-12
    return AtomicLaw(atoms[keep], weights[keep])


def tent_values(grid: Grid, tent: TentSet, law: AtomicLaw) -> np.ndarray:
    """B of the three tents of every test, shape (tests, 3)."""
    index = np.unravel_index(law.atoms, grid.shape)
    values = [law.weights @ (f[0][index[0]] * f[1][index[1]] * f[2][index[2]]) for f in tent.axes]
    return np.array(values).reshape(-1, 3)


def law_violations(grid: Grid, tent: TentSet, law: AtomicLaw, level: int) -> tuple[float, float]:
    """(largest tent violation, largest pair-moment error) of an atomic law."""
    violation = max(tents.violation(v) for v in tent_values(grid, tent, law))
    builder = RowBuilder(grid, [])
    builder.exact_moments(marginal_expectations("legendre", level))
    rows = builder.build()
    error = np.abs(rows.columns(grid, law.atoms) @ law.weights - rows.rhs).max()
    return float(violation), float(error)


def atomic_shortfall(losses: np.ndarray, weights: np.ndarray, q: float) -> tuple[float, float]:
    """(H_q, minimizing strike) of an atomic loss law; the minimum is at an atom."""
    order = np.argsort(losses)[::-1]
    losses, weights = losses[order], weights[order] / weights.sum()
    tail_mass = np.cumsum(weights)
    position = int(np.searchsorted(tail_mass, q * (1.0 - 1e-9)))
    strike = losses[position]
    return float(strike + weights @ np.clip(losses - strike, 0.0, None) / q), float(strike)


def law_shortfall(grid: Grid, law: AtomicLaw, q: float) -> tuple[float, float]:
    """Shortfall and strike of an atomic law on the grid."""
    return atomic_shortfall(grid.loss.ravel()[law.atoms], law.weights, q)


def family_witness(
    grid: Grid, level: int, theta: Fraction, q: Fraction
) -> tuple[AtomicLaw, TentSet]:
    """Atomic law sharing the level-n test values and the shortfall of f_theta.

    It matches the pair moments, every tent value, P(L > t) = q and E(L - t)_+ at
    the cutoff t of f_theta (cubature of section 2), so its support is at most
    the number of equality rows.
    """
    strike = float(Fraction(tail.cutoff_bracket(q, theta, 60), 2**60))
    excess = float(tail.tail_moment(1, Fraction(strike), theta)) / 3.0
    tent = tent_set(grid, level)
    builder = RowBuilder(grid, tent.axes)
    builder.exact_moments(marginal_expectations("legendre", level))
    for n, test in enumerate(tent.tests):
        for c, center in enumerate(test.centers):
            if tent.bounds[n, c] > 0:
                value = tents.family_value(center, test.radius, float(theta))
                builder.add(value, True, tent_weights={3 * n + c: 1.0})
    cutoff = strike / 3.0
    builder.add(float(q), True, values=(grid.loss > cutoff).astype(float))
    builder.add(excess, True, values=np.clip(grid.loss - cutoff, 0.0, None))
    rows = builder.build()
    feasibility = Kind(np.zeros(grid.shape), np.zeros(len(rows.rhs)))
    solution = moment_lp.maximize(grid, rows, [feasibility])
    if solution.infeasibility > 1e-8:
        raise RuntimeError(f"no grid cubature of f_theta: residual {solution.infeasibility:.2e}")
    return merge_atoms(solution), tent


def _shortfall_program(builder: RowBuilder, grid: Grid, q: float) -> tuple[Rows, list[Kind]]:
    """max E[L 1_tail]/q: each atom is split between bulk and a tail of total mass q."""
    tail_row = builder.add(q, True)
    rows = builder.build()
    in_tail = np.zeros(len(rows.rhs))
    in_tail[tail_row] = 1.0
    bulk = Kind(np.zeros(grid.shape), np.zeros(len(rows.rhs)))
    return rows, [bulk, Kind(grid.loss / q, in_tail)]


class OuterBound(NamedTuple):
    """One end of an outer interval for A_n."""

    value: float
    dual_gap: float
    feasible: bool
    programs: int


def _dual_gap(rows: Rows, kinds: list[Kind], solution: Solution, check: Grid, build_check) -> float:
    """Largest dual constraint violation on a finer grid."""
    check_rows, check_kinds = build_check(check)
    return max(
        0.0,
        max(moment_lp.reduced_costs(check, check_rows, k, solution.dual).max() for k in check_kinds),
    )


def outer_maximum(
    level: int, q: float, grid: Grid, check: Grid, intervals: list | None = None
) -> OuterBound:
    """u_n >= max A_n: maximum over the moment set and the tent envelope."""

    def build(target: Grid) -> tuple[Rows, list[Kind]]:
        tent = tent_set(target, level)
        builder = RowBuilder(target, tent.axes)
        if intervals is None:
            builder.exact_moments(marginal_expectations("legendre", level))
        else:
            builder.interval_moments(intervals)
        add_tent_envelope(builder, tent)
        return _shortfall_program(builder, target, q)

    rows, kinds = build(grid)
    solution = moment_lp.maximize(grid, rows, kinds)
    if solution.infeasibility > 1e-8:
        return OuterBound(float("-inf"), 0.0, False, 1)
    gap = _dual_gap(rows, kinds, solution, check, build)
    return OuterBound(float(solution.dual @ rows.rhs) + gap, gap, True, 1)


def _excess_program(
    level: int, strike: float, target: Grid, intervals: list | None, slopes: np.ndarray | None
) -> tuple[Rows, list[Kind]]:
    """max -E(L - t)_+ under the moments and the tent envelope or linearization."""
    tent = tent_set(target, level)
    builder = RowBuilder(target, tent.axes)
    if intervals is None:
        builder.exact_moments(marginal_expectations("legendre", level))
    else:
        builder.interval_moments(intervals)
    if slopes is None:
        add_tent_envelope(builder, tent)
    else:
        add_tent_linearization(builder, tent, slopes)
    rows = builder.build()
    objective = -np.clip(target.loss - strike, 0.0, None)
    return rows, [Kind(objective, np.zeros(len(rows.rhs)))]


def outer_minimum(
    level: int, q: float, grid: Grid, check: Grid, intervals: list | None = None
) -> OuterBound:
    """l_n <= min A_n by branch and bound over strikes.

    v(t) = min E(L - t)_+ is nonincreasing and 1-Lipschitz, so on [t_a, t_b]
    t + v(t)/q >= t + max(v(t_b), v(t_a) - (t - t_a))/q.  Strikes are refined with
    the grid values of v; the bound is then evaluated with the dual-certified ones.
    """
    solutions: dict[float, tuple[Rows, list[Kind], Solution]] = {}

    def excess(strike: float) -> float:
        rows, kinds = _excess_program(level, strike, grid, intervals, None)
        solution = moment_lp.maximize(grid, rows, kinds)
        if solution.infeasibility > 1e-8:
            raise ArithmeticError("infeasible")
        solutions[strike] = rows, kinds, solution
        return max(0.0, -solution.value)

    def interval_bound(a: float, v_a: float, b: float, v_b: float) -> float:
        strike = min(max(a + v_a - v_b, a), b)
        return strike + max(v_b, v_a - (strike - a)) / q

    def bounds(values: dict[float, float]) -> list[tuple[float, float, float]]:
        strikes = sorted(values)
        return [
            (interval_bound(a, values[a], b, values[b]), a, b)
            for a, b in zip(strikes[:-1], strikes[1:])
        ]

    try:
        values = {t: excess(t) for t in (-1.0, 0.0, 1.0)}
    except ArithmeticError:
        return OuterBound(float("inf"), 0.0, False, 1)
    while True:
        lower, a, b = min(bounds(values))
        best = min(t + value / q for t, value in values.items())
        if best - lower <= config.STRIKE_BOUND_GAP:
            break
        values[(a + b) / 2.0] = excess((a + b) / 2.0)
    certified, gaps = dict(values), {}
    while True:
        lower, a, b = min(bounds(certified))
        pending = [t for t in (a, b) if t not in gaps]
        if not pending:
            return OuterBound(float(lower), float(max(gaps.values())), True, len(values))
        for t in pending:
            rows, kinds, solution = solutions[t]
            gaps[t] = _dual_gap(
                rows, kinds, solution, check,
                lambda target: _excess_program(level, t, target, intervals, None),
            )
            certified[t] = max(0.0, -(float(solution.dual @ rows.rhs) + gaps[t]))


class InnerPoint(NamedTuple):
    """Attained member of A_n with its atomic law."""

    value: float
    law: AtomicLaw
    iterations: int


def inner_maximum(level: int, q: Fraction, grid: Grid, theta: Fraction) -> InnerPoint:
    """Ascent on H_q over D_n from the cubature of f_theta (convex-concave procedure)."""
    law, tent = family_witness(grid, level, theta, q)
    mass = float(q)
    value = law_shortfall(grid, law, mass)[0]
    values = np.array(
        [[tents.family_value(c, t.radius, float(theta)) for c in t.centers] for t in tent.tests]
    )
    iterations = 0
    for iterations in range(1, config.MAX_CCP_ITERATIONS + 1):
        builder = RowBuilder(grid, tent.axes)
        builder.exact_moments(marginal_expectations("legendre", level))
        add_tent_linearization(builder, tent, tangent_slopes(values))
        rows, kinds = _shortfall_program(builder, grid, mass)
        start = np.concatenate([law.atoms, law.atoms])
        labels = np.repeat([0, 1], law.atoms.size)
        solution = moment_lp.maximize(grid, rows, kinds, start, labels)
        if solution.infeasibility > 1e-8:
            break
        candidate = merge_atoms(solution)
        improved = law_shortfall(grid, candidate, mass)[0]
        if improved <= value + config.CCP_TOLERANCE:
            if improved > value:
                law, value = candidate, improved
            break
        law, value = candidate, improved
        values = tent_values(grid, tent, law)
    return InnerPoint(value, law, iterations)


def inner_minimum(level: int, q: Fraction, grid: Grid, theta: Fraction) -> InnerPoint:
    """Descent on H_q over D_n: alternate the strike and the linearized program."""
    law, tent = family_witness(grid, level, theta, q)
    mass = float(q)
    value, strike = law_shortfall(grid, law, mass)
    values = np.array(
        [[tents.family_value(c, t.radius, float(theta)) for c in t.centers] for t in tent.tests]
    )
    iterations = 0
    for iterations in range(1, config.MAX_CCP_ITERATIONS + 1):
        rows, kinds = _excess_program(level, strike, grid, None, tangent_slopes(values))
        solution = moment_lp.maximize(
            grid, rows, kinds, law.atoms, np.zeros(law.atoms.size, dtype=int)
        )
        if solution.infeasibility > 1e-8:
            break
        candidate = merge_atoms(solution)
        improved, strike = law_shortfall(grid, candidate, mass)
        if improved >= value - config.CCP_TOLERANCE:
            if improved < value:
                law, value = candidate, improved
            break
        law, value = candidate, improved
        values = tent_values(grid, tent, law)
    return InnerPoint(value, law, iterations)


def certification_verdict(limit: float, lower: float, upper: float) -> str:
    """Compliance if u <= b, breach if l > b, otherwise undecided."""
    if upper <= limit:
        return "compliance"
    if lower > limit:
        return "breach"
    return "undecided"
