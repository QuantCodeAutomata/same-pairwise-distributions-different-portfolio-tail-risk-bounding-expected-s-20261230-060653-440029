"""Linear programs over measures on a grid of the cube, by column generation.

A row is a test function: a combination of pair polynomials psi_a(x_i) psi_b(x_j),
tent functions and general grid functions.  Atoms are grid points; the master
problem is solved by SciPy HiGHS and new atoms are priced on the whole grid.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from src import config

PAIR_AXES = ((0, 1), (0, 2), (1, 2))
ARTIFICIAL_PENALTY = 1e3


class Grid:
    """Tensor grid of [-1, 1]^3 with a one-dimensional polynomial basis."""

    def __init__(self, points: int, degree: int, basis: str = "legendre") -> None:
        self.axis = np.linspace(-1.0, 1.0, points)
        if basis == "legendre":
            self.table = np.polynomial.legendre.legvander(self.axis, degree)
        elif basis == "monomial":
            self.table = np.vander(self.axis, degree + 1, increasing=True)
        else:
            raise ValueError(f"unknown basis {basis!r}")
        x = self.axis
        self.loss = (x[:, None, None] + x[None, :, None] + x[None, None, :]) / 3.0

    @property
    def shape(self) -> tuple[int, int, int]:
        """Grid shape."""
        return self.loss.shape


@dataclass
class Rows:
    """Constraint rows E[F_r] = rhs_r (equalities) or <= rhs_r.

    moments has shape (rows, 3 pairs, degree+1, degree+1); tents maps tent
    number to rows; tent_axes holds the three one-dimensional factors per tent.
    """

    rhs: np.ndarray
    is_equality: np.ndarray
    moments: np.ndarray
    tent_matrix: np.ndarray
    tent_axes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    grid_terms: list[tuple[int, np.ndarray]] = field(default_factory=list)

    def values_on_grid(self, grid: Grid, dual: np.ndarray) -> np.ndarray:
        """sum_r dual_r F_r on the whole grid."""
        coefficient = np.tensordot(dual, self.moments, axes=1)
        planes = [grid.table @ c @ grid.table.T for c in coefficient]
        total = planes[0][:, :, None] + planes[1][:, None, :] + planes[2][None, :, :]
        for weight, factors in zip(dual @ self.tent_matrix, self.tent_axes):
            if weight == 0.0:
                continue
            support = [np.flatnonzero(f) for f in factors]
            if any(s.size == 0 for s in support):
                continue
            total[np.ix_(*support)] += weight * np.einsum(
                "i,j,k->ijk", *(f[s] for f, s in zip(factors, support))
            )
        for row, values in self.grid_terms:
            if dual[row] != 0.0:
                total += dual[row] * values
        return total

    def columns(self, grid: Grid, atoms: np.ndarray) -> np.ndarray:
        """Matrix (rows, atoms) of F_r at flat grid indices."""
        index = np.unravel_index(atoms, grid.shape)
        matrix = np.zeros((len(self.rhs), atoms.size))
        for p, (i, j) in enumerate(PAIR_AXES):
            left, right = grid.table[index[i]], grid.table[index[j]]
            matrix += np.einsum("rab,na,nb->rn", self.moments[:, p], left, right, optimize=True)
        if self.tent_axes:
            tents = np.array(
                [f[0][index[0]] * f[1][index[1]] * f[2][index[2]] for f in self.tent_axes]
            )
            matrix += self.tent_matrix @ tents
        for row, values in self.grid_terms:
            matrix[row] += values.ravel()[atoms]
        return matrix


@dataclass
class Kind:
    """A type of atom: objective on the grid and extra per-row contributions."""

    objective: np.ndarray
    extra: np.ndarray


@dataclass
class Solution:
    """Optimal grid measure and dual multipliers of a maximization."""

    value: float
    dual: np.ndarray
    atoms: np.ndarray
    kinds: np.ndarray
    weights: np.ndarray
    infeasibility: float
    rounds: int


def _solve_master(
    rows: Rows, matrix: np.ndarray, objective: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Penalized master problem; returns (weights, dual, artificial mass)."""
    count = len(rows.rhs)
    identity = np.eye(count)
    equal, upper = rows.is_equality, ~rows.is_equality
    artificial = np.hstack([identity[:, equal], -identity[:, equal], -identity[:, upper]])
    full = np.hstack([matrix, artificial])
    cost = np.concatenate([-objective, np.full(artificial.shape[1], ARTIFICIAL_PENALTY)])
    result = linprog(
        cost,
        A_ub=full[upper] if upper.any() else None,
        b_ub=rows.rhs[upper] if upper.any() else None,
        A_eq=full[equal],
        b_eq=rows.rhs[equal],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"linear program failed: {result.message}")
    dual = np.zeros(count)
    dual[equal] = -result.eqlin.marginals
    if upper.any():
        dual[upper] = -result.ineqlin.marginals
    size = matrix.shape[1]
    return result.x[:size], dual, float(result.x[size:].sum())


def reduced_costs(grid: Grid, rows: Rows, kind: Kind, dual: np.ndarray) -> np.ndarray:
    """objective - sum_r dual_r (F_r + extra_r); nonpositive everywhere at optimality."""
    return kind.objective - rows.values_on_grid(grid, dual) - dual @ kind.extra


def maximize(
    grid: Grid,
    rows: Rows,
    kinds: list[Kind],
    start: np.ndarray | None = None,
    start_kinds: np.ndarray | None = None,
) -> Solution:
    """max sum objective dmu over nonnegative grid measures satisfying the rows."""
    rng = np.random.default_rng(config.SEED)
    size = grid.loss.size
    seed_atoms = rng.choice(size, size=config.COLUMNS_PER_ROUND, replace=False)
    atoms = np.concatenate([seed_atoms] * len(kinds))
    labels = np.repeat(np.arange(len(kinds)), seed_atoms.size)
    if start is not None:
        atoms = np.concatenate([atoms, start])
        labels = np.concatenate([labels, start_kinds])

    def build(new_atoms: np.ndarray, new_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        matrix = rows.columns(grid, new_atoms)
        objective = np.empty(new_atoms.size)
        for number, kind in enumerate(kinds):
            mine = new_labels == number
            matrix[:, mine] += kind.extra[:, None]
            objective[mine] = kind.objective.ravel()[new_atoms[mine]]
        return matrix, objective

    matrix, objective = build(atoms, labels)
    for round_number in range(1, config.MAX_COLUMN_ROUNDS + 1):
        weights, dual, infeasibility = _solve_master(rows, matrix, objective)
        new_atoms, new_labels = [], []
        for number, kind in enumerate(kinds):
            gain = reduced_costs(grid, rows, kind, dual).ravel()
            # Columns already in the master satisfy optimality up to solver round-off.
            gain[atoms[labels == number]] = 0.0
            violating = np.flatnonzero(gain > config.REDUCED_COST_TOLERANCE)
            if violating.size > config.COLUMNS_PER_ROUND:
                half = config.COLUMNS_PER_ROUND // 2
                best = violating[np.argpartition(gain[violating], -half)[-half:]]
                violating = np.union1d(best, rng.choice(violating, size=half, replace=False))
            new_atoms.append(violating)
            new_labels.append(np.full(violating.size, number))
        new_atoms, new_labels = np.concatenate(new_atoms), np.concatenate(new_labels)
        if new_atoms.size == 0:
            break
        extra_matrix, extra_objective = build(new_atoms, new_labels)
        atoms, labels = np.concatenate([atoms, new_atoms]), np.concatenate([labels, new_labels])
        matrix = np.hstack([matrix, extra_matrix])
        objective = np.concatenate([objective, extra_objective])
    else:
        raise RuntimeError("column generation did not converge")
    support = weights > 0
    return Solution(
        float(objective @ weights), dual, atoms[support], labels[support],
        weights[support], infeasibility, round_number,
    )
