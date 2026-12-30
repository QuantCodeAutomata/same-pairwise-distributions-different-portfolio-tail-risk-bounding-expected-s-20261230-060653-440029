"""Parameters of all experiments (section numbers refer to the paper)."""

from fractions import Fraction

# ---------------------------------------------------------------------------
# Three-desk model (sections 5 and 6)
# ---------------------------------------------------------------------------
# Number of desks / coordinates of X on K = [-1, 1]^d (section 5).
DIMENSION = 3
# Portfolio weight of each desk in L = S/3, dimensionless (section 5).
WEIGHT = Fraction(1, 3)
# Curvature lower bound kappa of -Hess log f, dimensionless (section 5).
KAPPA = Fraction(1, 3)
# Largest admissible |theta| of the Sarmanov family (Proposition 5.1).
THETA_MAX = Fraction(2, 3)
# Tail mass of the 95% expected shortfall (section 6).
Q95 = Fraction(1, 20)
# Tail mass of the 99% expected shortfall (section 6).
Q99 = Fraction(1, 100)
# Risk limit for the normalized 95% shortfall, i.e. $6 million (section 6).
RISK_LIMIT = Fraction(6, 10)
# Millions of dollars per unit of normalized loss L (section 6: loss is 10 L).
MILLIONS_PER_UNIT = 10

# ---------------------------------------------------------------------------
# Experiment 1: Table 1 and the breach boundary (sections 5.1 and 6.1)
# ---------------------------------------------------------------------------
# Binary digits of the sum-cutoff bracket [k, k+1] / 2^bits (Table 1).
CUTOFF_BITS = 41
# Decimals of the reported shortfall lower bound h (Table 1).
SHORTFALL_DECIMALS = 10
# Family parameters of the 95% rows of Table 1.
TABLE1_THETAS_Q95 = (
    Fraction(-2, 3),
    Fraction(-406502, 10**6),
    Fraction(-406501, 10**6),
    Fraction(0),
    Fraction(2, 3),
)
# Family parameters of the 99% rows of Table 1.
TABLE1_THETAS_Q99 = (Fraction(-2, 3), Fraction(2, 3))
# Width at which the bisection for theta_lim stops; not specified in the paper.
THETA_LIM_TOLERANCE = Fraction(1, 10**12)
# Uniform interior points per axis of the curvature grid; not specified in the paper.
CURVATURE_GRID_POINTS = 101
# Distances from the faces added to the curvature grid; not specified in the paper.
CURVATURE_EDGE_OFFSETS = (1e-3, 1e-5, 1e-7)
# Points of the theta grid for the monotonicity check; not specified in the paper.
MONOTONICITY_GRID_POINTS = 41

# ---------------------------------------------------------------------------
# Experiment 2: Table 2 (sections 4.3 and 6.3)
# ---------------------------------------------------------------------------
# Price of one pair row relative to one complete row (section 6.3).
PAIR_PRICE = Fraction(1, 5)
# Budget share spent on pairs by the simulated mixed plan (section 6.3).
SIMULATED_SHARE = Fraction(3, 13)
# Binary digits of the cutoff bracket behind the variance components;
# not specified in the paper.
ANOVA_CUTOFF_BITS = 80
# Width at which the bisection for the optimal share stops; not specified in the paper.
SHARE_TOLERANCE = Fraction(1, 10**12)

# ---------------------------------------------------------------------------
# Experiments 3 and 4: Tables 3 and 4 (sections 5.2, 6.4 and 6.5)
# ---------------------------------------------------------------------------
# Total budgets T in complete-row cost units (section 6.4).
BUDGETS = (1300, 5200)
# Independent paired replicates per budget / table row (sections 6.4 and 6.5).
REPLICATIONS = 8192
# Cost units of one allocation block: 13 complete rows (section 6.3).
BLOCK_COST = 13
# Complete rows bought by the mixed plan per block (section 6.3).
BLOCK_COMPLETE_ROWS = 10
# Extra rows of each pair bought by the mixed plan per block (section 6.3).
BLOCK_PAIR_ROWS = 5
# Ratio r of extra pair rows to complete rows (section 6.3).
EXTRA_PAIR_RATIO = Fraction(BLOCK_PAIR_ROWS, BLOCK_COMPLETE_ROWS)
# Family parameter of the false-breach rows of Table 4 (section 6.5).
THETA_FALSE_BREACH = Fraction(-1, 2)
# Family parameter of the missed-breach rows of Table 4 (section 6.5).
THETA_MISSED_BREACH = Fraction(-3, 10)
# Binary digits of the cutoff bracket behind the simulation targets (section 6.4).
TARGET_CUTOFF_BITS = 41
# Largest admitted width of the target shortfall bracket (section 6.4).
TARGET_WIDTH = 5e-12
# Replications of the precision check of Table 3 at the smaller budget, used to
# measure the Monte Carlo spread of the ratios; not specified in the paper.
PRECISION_REPLICATIONS = 16 * REPLICATIONS
# Budget of that check in complete-row cost units (the smaller budget of section 6.4).
PRECISION_BUDGET = 1300
# Seed of the random streams; not specified in the paper.
SEED = 20261230
# Worker processes of the simulation (computational setting).
WORKERS = 4

# ---------------------------------------------------------------------------
# Experiment 5: Proposition 6.2, Table 5 and Figure 1 (section 6.6)
# ---------------------------------------------------------------------------
# Deficit interval [l, u] of the positivity certificate at q = 0.05 (Prop. 6.2).
CERTIFICATE_INTERVAL_Q95 = (Fraction(7, 5), Fraction(8, 5))
# Deficit interval [l, u] of the positivity certificate at q = 0.01 (Prop. 6.2).
CERTIFICATE_INTERVAL_Q99 = (Fraction(22, 25), Fraction(26, 25))
# Degree bounds m for U, Q, NU' - N'U and P'Q - PQ' (Proposition 6.2).
CERTIFICATE_DEGREES = (12, 44, 20, 87)
# Stated lower bounds of the smallest coefficients, same order (Proposition 6.2).
CERTIFICATE_MIN_COEFFICIENTS = (3e-3, 7e-9, 1e-4, 1e-17)
# Width of the deficit bisection; not specified in the paper.
DEFICIT_TOLERANCE = Fraction(1, 10**13)
# Width of the bisection for the crossing R(theta) = 1; the paper states a 1e-7 bracket.
CROSSING_TOLERANCE = Fraction(1, 10**10)
# Family parameters of Table 5.
TABLE5_THETAS = (Fraction(-2, 3), Fraction(-1, 2), Fraction(-3, 10), Fraction(0), Fraction(2, 3))
# Additional tabulated parameter that Table 5 of the paper does not list.
TABLE5_EXTRA_THETA = Fraction(1, 3)
# Points of the theta grid of the Figure 1 curves; not specified in the paper.
FIGURE_GRID_POINTS = 201

# ---------------------------------------------------------------------------
# Experiment 6: finite hierarchy (section 2)
# ---------------------------------------------------------------------------
# Highest hierarchy level n computed; not specified in the paper.
HIERARCHY_MAX_LEVEL = 5
# Leading points of the Halton sequence skipped; the paper does not specify the
# dense sequence of tent-center pairs.
CENTER_SEQUENCE_SKIP = 1
# Points per axis of the grid that carries the atomic laws; not specified in the paper.
ATOM_GRID_POINTS = 81
# Columns added per atom kind and column-generation round; computational setting.
COLUMNS_PER_ROUND = 400
# Largest number of column-generation rounds; computational setting.
MAX_COLUMN_ROUNDS = 500
# Reduced-cost tolerance that ends column generation; computational setting.
REDUCED_COST_TOLERANCE = 1e-7
# Largest number of convex-concave iterations for the tent constraints.
MAX_CCP_ITERATIONS = 8
# Change of the shortfall that ends the convex-concave iterations.
CCP_TOLERANCE = 1e-6
# Points per axis of the grid that checks dual polynomial feasibility.
DUAL_CHECK_GRID_POINTS = 161
# Gap of the branch-and-bound over strikes for the lower outer bound.
STRIKE_BOUND_GAP = 1e-3
# Violation of a tent inequality or moment equality accepted as round-off.
FEASIBILITY_TOLERANCE = 1e-9
# Risk limits (normalized) tried against the outer bounds; 0.6 is the paper's limit.
CERTIFICATION_LIMITS = (0.2, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8)
# Parameter of an inadmissible law used to check that the tent test rejects it.
INADMISSIBLE_THETA = 1.0
# Error level alpha of the simultaneous confidence sets (section 2); not specified.
CONFIDENCE_ALPHA = 0.05
# Level of the hierarchy used with sampled pair laws; not specified in the paper.
SAMPLED_LEVEL = 3
# Pair-stream lengths at which outer bounds are computed; not specified in the paper.
SAMPLED_PREFIX_LENGTHS = (10**3, 10**4, 10**5, 10**6)
# Replications of the simultaneous-coverage check; not specified in the paper.
COVERAGE_REPLICATIONS = 400
# Longest prefix of each pair stream in the coverage check; not specified in the paper.
COVERAGE_MAX_PREFIX = 2**14
