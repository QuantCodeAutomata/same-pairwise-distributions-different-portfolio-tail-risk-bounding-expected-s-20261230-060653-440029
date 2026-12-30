# Results

Zhengpu Zhao (2026), *Same Pairwise Distributions, Different Portfolio Tail Risk: Bounding Expected
Shortfall and Valuing Complete Observations under Log-Concavity*, arXiv:2612.45625v1 [math.ST],
28 December 2026.

No market data are involved: every quantity follows from the three-desk model of the paper or from
scenarios simulated from it. All experiments ran in their full configuration (8192 paired
replications for Tables 3 and 4, all parameters in `src/config.py`).

**Verdicts.** *Reproduced*: within the paper's interval or the rounding of its number (for Monte
Carlo ratios and error rates, ±1.96 of the paper's paired standard error), or else within 10% with
the same sign. *Not reproduced*: opposite sign or more than 50% away. *Partially reproduced*:
otherwise. Losses are normalized; "$M" means ten times the normalized value.

## Exact rational computation of expected shortfall bounds over the pair-preserving Sarmanov family (Table 1) and location of the $6 million breach boundary

Exact rational evaluation of (5.2), bisection of the sum cutoff to k/2^41 and the sandwich (5.3).
Files: `exp1_table1.csv`, `exp1_comparison.csv`, `exp1_boundary.json`, `exp1_curvature.csv`,
`exp1_certificate.csv`, `exp1_monotonicity.csv`.

| q | θ | k | k (paper) | h | h (paper) | verdict |
|---|---|---|---|---|---|---|
| 0.05 | -2/3 | 3233283040905 | 3233283040905 | 0.5915953800 | 0.5915953800 | reproduced |
| 0.05 | -0.406502 | 3272500601292 | 3272500601292 | 0.5999999946 | 0.5999999946 | reproduced |
| 0.05 | -0.406501 | 3272500753652 | 3272500753652 | 0.6000000264 | 0.6000000264 | reproduced |
| 0.05 | 0 | 3335341746741 | 3335341746741 | 0.6125820571 | 0.6125820571 | reproduced |
| 0.05 | 2/3 | 3441336258905 | 3441336258905 | 0.6317438999 | 0.6317438999 | reproduced |
| 0.01 | -2/3 | 4338868952552 | 4338868952552 | 0.7259756436 | 0.7259756436 | reproduced |
| 0.01 | 2/3 | 4644473999673 | 4644473999673 | 0.7719920981 | 0.7719920981 | reproduced |

All bound widths are below 4·10⁻¹³.

| metric | computed | paper | verdict |
|---|---|---|---|
| theta_lim | -0.406501833 | −0.406502 < θ_lim < −0.406501 | reproduced |
| P(all desks lose) at theta_lim, % | 12.037 | 12.037 | reproduced |
| lowest 95% CVaR, $M | 5.916 | 5.916 | reproduced |
| highest 95% CVaR, $M | 6.317 | 6.317 | reproduced |

The 95% CVaR over the family runs from 5.9160 to 6.3174 million dollars and straddles the
$6 million limit. H(2/3) − H(−2/3) = 0.040149, above the 0.04014 of section 6.2 (reproduced).

**Proposition 5.1.** Numerical check of strict curvature:

| θ | smallest eigenvalue of −∇² log f_θ − I/3 on the grid | |θ| ≤ 2/3 |
|---|---|---|
| -0.667667 | -0.001 | False |
| -0.666667 | 6.67e-08 | True |
| 0.000000 | 0.667 | True |
| 0.666667 | 6.67e-08 | True |
| 0.667667 | -0.001 | False |

The determinant certificate of the proof is also expanded exactly: for one sign of the product
`s` it has 207 positive, 9 zero and 0 negative coefficients; for the other the only negative
coefficient value is -54, at the permutations of exponents (1,1,5).

**Monotonicity in θ** (41 grid points, increments certified by disjoint brackets):

| q | smallest certified increment on the θ grid | H_q(f_{-2/3}) | H_q(f_{2/3}) |
|---|---|---|---|
| 0.001 | 5.82e-04 | 0.847665 | 0.886111 |
| 0.01 | 8.79e-04 | 0.725976 | 0.771992 |
| 0.05 | 9.15e-04 | 0.591595 | 0.631744 |
| 0.1 | 7.82e-04 | 0.514221 | 0.546455 |
| 0.165 | 5.95e-04 | 0.447847 | 0.471702 |

## Analysis-of-variance components and optimal pair-purchase allocation at independence (Table 2)

Exact iterated integrals M_k at a cutoff bracketed to 2^-80, binomial inversion, and bisection on
F'_c. Files: `exp2_table2.csv`, `exp2_variance_totals.csv`, `exp2_checks.csv`.

| confidence | metric | computed | paper | verdict |
|---|---|---|---|---|
| 95% | v₁ | 0.029273 | 0.029273 | reproduced |
| 95% | v₂ | 0.058390 | 0.05839 | reproduced |
| 95% | v₃ | 0.102968 | 0.102968 | reproduced |
| 95% | v₃/V₀ | 0.281365 | 0.281365 | reproduced |
| 95% | c_* | 0.319536 | 0.31954 | reproduced |
| 95% | optimal share | 0.231106 | 0.23111 | reproduced |
| 95% | F_{1/5}(3/13)/V₀ | 0.936598 | 0.9366 | reproduced |
| 99% | v₁ | 0.024521 | 0.024521 | reproduced |
| 99% | v₂ | 0.104545 | 0.104545 | reproduced |
| 99% | v₃ | 0.404593 | 0.404593 | reproduced |
| 99% | v₃/V₀ | 0.510984 | 0.510984 | reproduced |
| 99% | c_* | 0.193974 | 0.19397 | reproduced |
| 99% | optimal share | 0.000000 | 0 | reproduced |
| 99% | F_{1/5}(3/13)/V₀ | 1.067963 | 1.06796 | reproduced |

V₀ = 0.365958 (95%) and 0.791791 (99%). At 95% the price c = 1/5 lies below c_* and a share of
the budget on pairs lowers the leading mean squared error; at 99% it lies above c_* and the optimum
buys complete observations only. The values of c_* are also the shares of the variance of the excess
that one pair explains (about 32% and 19%, section 7).

## Paired Monte Carlo comparison of mixed versus complete sampling plans at independence (Table 3)

Two-fold pair-corrected estimator (4.1) against the complete-row empirical shortfall, 8192 paired
replications per budget, both tail masses on the same draws. Files: `exp3_table3.csv`,
`exp3_comparison.csv`, `exp3_precision.csv`.

| T | confidence | metric | computed | paper | verdict |
|---|---|---|---|---|---|
| 1300 | 95% | MSE ×10⁶, complete | 277.3 | 287.0 | reproduced |
| 1300 | 95% | MSE ×10⁶, mixed | 263.5 | 262.0 | reproduced |
| 1300 | 95% | MSE ratio | 0.950 | 0.911 | reproduced |
| 1300 | 95% | paired SE | 0.014 | 0.014 | reproduced |
| 1300 | 95% | RMSE, complete ($) | 166,532 | 170,000 | reproduced |
| 1300 | 95% | RMSE, mixed ($) | 162,338 | 162,000 | reproduced |
| 1300 | 99% | MSE ×10⁶, complete | 592.8 | 621.0 | reproduced |
| 1300 | 99% | MSE ×10⁶, mixed | 657.2 | 670.0 | reproduced |
| 1300 | 99% | MSE ratio | 1.109 | 1.079 | reproduced |
| 1300 | 99% | paired SE | 0.016 | 0.016 | reproduced |
| 1300 | 99% | RMSE, complete ($) | 243,479 | 249,000 | reproduced |
| 1300 | 99% | RMSE, mixed ($) | 256,358 | 259,000 | reproduced |
| 5200 | 95% | MSE ×10⁶, complete | 70.9 | 70.4 | reproduced |
| 5200 | 95% | MSE ×10⁶, mixed | 66.2 | 66.6 | reproduced |
| 5200 | 95% | MSE ratio | 0.933 | 0.946 | reproduced |
| 5200 | 95% | paired SE | 0.014 | 0.014 | reproduced |
| 5200 | 99% | MSE ×10⁶, complete | 148.9 | 152.0 | reproduced |
| 5200 | 99% | MSE ×10⁶, mixed | 161.7 | 162.0 | reproduced |
| 5200 | 99% | MSE ratio | 1.086 | 1.063 | reproduced |
| 5200 | 99% | paired SE | 0.015 | 0.015 | reproduced |

| T | confidence | simulated ratio | asymptotic ratio (Table 2) |
|---|---|---|---|
| 1300 | 95% | 0.950 | 0.937 |
| 1300 | 99% | 1.109 | 1.068 |
| 5200 | 95% | 0.933 | 0.937 |
| 5200 | 99% | 1.086 | 1.068 |

The ratios move toward the asymptotic values as the budget grows, as in section 6.4.

A separate run of 131072 replications at T = 1300 measures the Monte Carlo spread:

| confidence | replications | ratio | paired SE | ratios of 16 blocks of 8192 (min – max) | paper | paper − computed, combined SE |
|---|---|---|---|---|---|---|
| 95% | 131072 | 0.9432 | 0.0035 | 0.915 – 0.962 | 0.911 | -2.2 |
| 99% | 131072 | 1.0941 | 0.0040 | 1.067 – 1.122 | 1.079 | -0.9 |

At 95% the paper's 0.911 lies just below the smallest of the 16 block ratios. It meets the 10%
threshold, and the cause of the difference was not identified.

## Classification error rates near the $6 million limit under dependent Sarmanov laws (Table 4)

Accept–reject draws from f_θ for the complete rows, the same two estimators, breach reported when the
estimated 95% CVaR exceeds $6 million. True values: 5.970 million at θ = −0.5 and 6.034 million
at θ = −0.3. Files: `exp4_table4.csv`, `exp4_comparison.csv`, `exp4_checks.csv`.

| error | θ | T | metric | computed | paper | verdict |
|---|---|---|---|---|---|---|
| false breach | -0.5 | 1300 | complete (%) | 41.20 | 40.1 | reproduced |
| false breach | -0.5 | 1300 | mixed (%) | 40.28 | 39.6 | reproduced |
| false breach | -0.5 | 1300 | mixed − complete (points) | -0.92 | -0.54 | reproduced |
| false breach | -0.5 | 1300 | paired SE (points) | 0.55 | 0.53 | reproduced |
| false breach | -0.5 | 5200 | complete (%) | 34.28 | 34.6 | reproduced |
| false breach | -0.5 | 5200 | mixed (%) | 34.08 | 34.3 | reproduced |
| false breach | -0.5 | 5200 | mixed − complete (points) | -0.20 | -0.29 | reproduced |
| false breach | -0.5 | 5200 | paired SE (points) | 0.52 | 0.53 | reproduced |
| missed breach | -0.3 | 1300 | complete (%) | 44.58 | 43.6 | reproduced |
| missed breach | -0.3 | 1300 | mixed (%) | 45.61 | 44.4 | reproduced |
| missed breach | -0.3 | 1300 | mixed − complete (points) | 1.03 | 0.76 | reproduced |
| missed breach | -0.3 | 1300 | paired SE (points) | 0.55 | 0.55 | reproduced |
| missed breach | -0.3 | 5200 | complete (%) | 35.62 | 35.6 | reproduced |
| missed breach | -0.3 | 5200 | mixed (%) | 35.42 | 35.2 | reproduced |
| missed breach | -0.3 | 5200 | mixed − complete (points) | -0.20 | -0.39 | reproduced |
| missed breach | -0.3 | 5200 | paired SE (points) | 0.53 | 0.52 | reproduced |

The differences between the plans are close to zero and are judged against the paper's paired
standard errors. As in section 6.5, all eight rates exceed one third (smallest 34.08%), every paired
standard error is below 0.56 points and no difference exceeds two standard errors
(largest |difference|/SE 1.88), so the ranking by classification error is unresolved.

## Limiting MSE ratio R(θ) of the mixed plan across the Sarmanov family, break-even pair prices, and Figure 1 / Table 5 curves

Exact polynomial integration in the deficit variables (Proposition 6.2), with θ = N/U for each
cutoff. Files: `exp5_proposition62.csv`, `exp5_crossing.csv`, `exp5_certificate.csv`,
`exp5_table5.csv`, `exp5_checks.csv`, `exp5_figure1.png`.

| confidence | metric | computed | paper | verdict |
|---|---|---|---|---|
| 95% | max ratio | 1.01066 | 1.01066 | reproduced |
| 95% | min ratio | 0.89286 | 0.89286 | reproduced |
| 95% | break even price | 0.19086 | 0.19086 | reproduced |
| 99% | max ratio | 1.16145 | 1.16145 | reproduced |
| 99% | min ratio | 1.03306 | 1.03306 | reproduced |
| 99% | break even price | 0.07953 | 0.07953 | reproduced |

R(θ) = 1 at θ = -0.5906360 (q = 0.05); the paper brackets it between −0.5906360 and
−0.5906359: reproduced.

Positivity certificate for the monotonicity of R:

| confidence | polynomial | degree bound | smallest coefficient | paper: exceeds | verdict |
|---|---|---|---|---|---|
| 95% | U | 12 | 8.235e-03 | 0.003 | reproduced |
| 95% | Q | 44 | 4.146e-07 | 7e-09 | reproduced |
| 95% | NU'-N'U | 20 | 9.254e-04 | 0.0001 | reproduced |
| 95% | P'Q-PQ' | 87 | 1.609e-13 | 1e-17 | reproduced |
| 99% | U | 12 | 3.261e-03 | 0.003 | reproduced |
| 99% | Q | 44 | 7.104e-09 | 7e-09 | reproduced |
| 99% | NU'-N'U | 20 | 1.240e-04 | 0.0001 | reproduced |
| 99% | P'Q-PQ' | 87 | 1.560e-17 | 1e-17 | reproduced |

Table 5:

| θ | CVaR $M | paper | verdict | MSE ratio | paper | verdict |
|---|---|---|---|---|---|---|
| -2/3 | 5.916 | 5.916 | reproduced | 1.011 | 1.011 | reproduced |
| -1/2 | 5.970 | 5.97 | reproduced | 0.988 | 0.988 | reproduced |
| -3/10 | 6.034 | 6.034 | reproduced | 0.965 | 0.965 | reproduced |
| 0 | 6.126 | 6.126 | reproduced | 0.937 | 0.937 | reproduced |
| 1/3 | 6.224 | not listed | not compared | 0.912 | not listed | not compared |
| 2/3 | 6.317 | 6.317 | reproduced | 0.893 | 0.893 | reproduced |

R(θ) is strictly decreasing on a grid of 201 points at both tail masses, and at 99% the mixed plan
has the larger limiting risk for every θ. The threshold c_* = 0.31954 of section 6.6 concerns moving
a small share of the budget to pairs. The fixed mix r = 1/2 at θ = 0 breaks even at a lower price,
0.258668, which solves (10 + 15c)R(0)/13 = 1.

![Figure 1](exp5_figure1.png)

## Implementation and stress test of the finite certification hierarchy for attainable shortfalls under log-concavity (Section 2)

Levels n = 0,…,5 for d = 3, κ = 1/3, L = S/3 and q = 0.05. The paper gives no numbers for the
hierarchy, so its statements are checked qualitatively. At each level the endpoints of A_n are
bracketed: `outer` bounds come from linear programs in which each tent test is replaced by its convex
envelope, and `attained` values are shortfalls of atomic laws passing the exact tests. Files:
`exp6_levels.csv`, `exp6_certification.csv`, `exp6_tent_tests.csv`, `exp6_sampled_pairs.csv`,
`exp6_coverage.csv`, `exp6_checks.csv`, `exp6_bounds.png`.

95% CVaR in $ million, using D_(n+1) ⊂ D_n:

| n | tent tests | d_n + 2 | atoms used (min / max law) | outer l_n | attained min | attained max | outer u_n |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 14 | 1 / 2 | -10.000 | -4.000 | 10.000 | 10.000 |
| 1 | 4 | 50 | 8 / 11 | 0.000 | 1.917 | 10.000 | 10.000 |
| 2 | 9 | 110 | 20 / 20 | 1.594 | 3.609 | 9.858 | 9.862 |
| 3 | 16 | 194 | 37 / 39 | 1.732 | 3.609 | 8.215 | 8.224 |
| 4 | 25 | 302 | 61 / 62 | 2.475 | 3.609 | 7.734 | 7.750 |
| 5 | 36 | 434 | 91 / 92 | 2.475 | 3.609 | 7.688 | 7.708 |

Largest moment or tent residual of the attained laws: 1.3e-13.

Certification against a limit b (compliance if u_n ≤ b, breach if l_n > b):

| n \ limit ($M) | 2 | 5 | 5.5 | 6 | 6.5 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| 0 | undecided | undecided | undecided | undecided | undecided | undecided | undecided |
| 1 | undecided | undecided | undecided | undecided | undecided | undecided | undecided |
| 2 | undecided | undecided | undecided | undecided | undecided | undecided | undecided |
| 3 | undecided | undecided | undecided | undecided | undecided | undecided | undecided |
| 4 | breach | undecided | undecided | undecided | undecided | undecided | compliance |
| 5 | breach | undecided | undecided | undecided | undecided | undecided | compliance |

Tent tests applied to the Sarmanov laws (positive means rejected):

| θ | admissible | largest violation, level tests n ≤ 5 | largest violation, targeted tests |
|---|---|---|---|
| -0.6667 | True | 0.00e+00 | -7.65e-10 |
| 0.6667 | True | 0.00e+00 | -7.65e-10 |
| -1.0000 | False | 0.00e+00 | 1.60e-05 |
| 1.0000 | False | 0.00e+00 | 1.60e-05 |

The level tests up to n = 5 do not reject the inadmissible laws θ = ±1; tests aimed at the place
where curvature is first lost do. Finite levels of a fixed sequence of centers can therefore be weak.

Sampled pair laws (Theorem 2.5, α = 0.05, level 3):

| pairs per law m | largest moment half-width | all true moments covered | outer min ($M) | outer max ($M) |
|---|---|---|---|---|
| 1000 | 0.1859 | True | -1.503 | 10.000 |
| 10000 | 0.0571 | True | -0.013 | 10.000 |
| 100000 | 0.0186 | True | 0.875 | 10.000 |
| 1000000 | 0.0061 | True | 1.487 | 9.443 |

All prefixes of all moment intervals held in 100% of 400 replications with streams of length
16384, above the nominal 95%: the sets are conservative.

| statement | holds | detail |
|---|---|---|
| family range inside the attained interval of A_n at every level | True | family [0.591595, 0.631744] |
| attained interval inside the outer interval at every level | True |  |
| attained laws pass the tent tests and pair moments | True | largest residual 1.3e-13 |
| support of attained laws at most d_n + 2 atoms | True |  |
| outer interval narrows from the first to the last level | True |  |
| $6 million limit undecided at every level | True | 6 levels |
| admissible laws pass all tent tests | True |  |
| targeted tent tests reject an inadmissible tilt | True |  |
| inconsistent pair moments give an empty A_1 | True |  |
| sampled outer intervals contain the family range | True |  |
| simultaneous coverage at least 1 - alpha | True | 1.0000 |

The family range [5.916, 6.317] lies inside the attained interval at every computed level (the
searches start from atomic laws that reproduce the level-n tests and shortfall of f_(±2/3)), so the
$6 million verdict is not settled at any of these levels. At n = 5, max A_5 lies in
[7.688, 7.708] and min A_5 in [2.475, 3.609] million dollars.

![Hierarchy bounds](exp6_bounds.png)

## Deviations from the paper

Simulation (Tables 3 and 4)

- The paper does not specify a generator or seed: NumPy PCG64 streams seeded by (20261230,
  experiment, budget, replication). Coordinates are obtained by inverting G.
- "Two equal folds before seeing the data" is taken as the first and second halves of each sample.
  All sample sizes here are even, so no row is dropped.
- The complete plan's shortfall uses the loss of descending rank ⌈nq⌉ as strike (any minimizer of
  J_n gives the same value).

Exact computations (Tables 1, 2, 5)

- (5.2) is stated for 1 ≤ t ≤ 3. The monotonicity check up to q = 0.165 also needs sum strikes below
  1, obtained by the inclusion–exclusion terms of the same integral and checked by simulation.
- Tolerances the paper does not specify: θ_lim bisection 10⁻¹², cutoff bracket 2^-80 for Table 2,
  share bisection 10⁻¹², deficit bisection 10⁻¹³.
- The curvature check uses a grid (101 points per axis plus points near the faces) in addition to the
  symbolic certificate; the paper proves the statement.
- Table 5 and Figure 1 are also evaluated at θ = 1/3, which Table 5 does not tabulate. The curves of
  Figure 1 are drawn from 201 points.
- The threshold c_* = 0.31954 is not applied to the fixed mix r = 1/2: section 6.6 states it for
  shifting a small budget share to pairs, and the fixed mix at θ = 0 breaks even at 0.258668.

Hierarchy (section 2)

- The paper gives no algorithm for the programs with free atom locations. Atoms are restricted to an
  81³ grid; linear programs are solved by column generation with SciPy HiGHS.
- Outer bounds relax each tent test to its convex envelope, so they bound A_n from outside and are
  not A_n itself. Dual feasibility is checked on a 161³ grid and the largest violation is added.
  They are numerical bounds, not certificates over the continuous cube.
- Attained values come from a convex–concave local search started at an atomic law matching f_(±2/3);
  they need not be the extremes of A_n.
- The "fixed dense sequence" of center pairs is not specified: a Halton sequence in [−2, 2]⁶ is used.
- Pair moments are imposed in a Legendre basis (the same constraints as monomial moments). In the
  sampled variant, monomial intervals are mapped to that basis by interval arithmetic, which widens
  them.
- α = 0.05, level 3 and stream lengths up to 10⁶ are choices for the sampled variant.

## Not reproduced

- The limits min A_n ↑ min A_q and max A_n ↓ max A_q of Theorem 2.4: only levels 0–5 were computed
  and their endpoints are bracketed rather than solved exactly (the exact program is nonconvex).
- The hierarchy for several simultaneous losses (d_n + 2p atoms).
- The general theorems of sections 2–4 (identification, minimax lower bounds, asymptotic optimality)
  are proofs and are not tested beyond the quantities above.
- The supplementary sections SM1–SM5, which the article places in a separate supplementary file.
