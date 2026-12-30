# Same Pairwise Distributions, Different Portfolio Tail Risk

Replication of

> Zhengpu Zhao (2026). *Same Pairwise Distributions, Different Portfolio Tail Risk: Bounding
> Expected Shortfall and Valuing Complete Observations under Log-Concavity.*
> arXiv:2612.45625v1 [math.ST], 28 December 2026.

The paper asks what exact knowledge of every pair distribution says about the expected shortfall of
a portfolio when the joint density has a curvature lower bound, and when pair samples are worth
buying instead of complete observations. Its running example is three desks with losses on
`[-1, 1]`, pair density `g(x) g(y)`, `g(x) = 3(2 - x^2)/10`, a three-way interaction `theta`, and a
$6 million limit on 95% CVaR.

All quantities are analytic or simulated: no market data and no API keys are needed.

## Experiments

| Command | Content | Paper |
|---|---|---|
| `python -m exp.exp1_table1` | Exact rational shortfall bounds over the family and the breach boundary | Table 1, sections 5.1, 6.1, 6.2 |
| `python -m exp.exp2_table2` | Variance components and optimal pair purchases at independence | Table 2, sections 4.3, 6.3 |
| `python -m exp.exp3_table3` | Paired Monte Carlo of the mixed and complete plans | Table 3, sections 5.2, 6.4 |
| `python -m exp.exp4_table4` | False and missed breaches under dependence | Table 4, section 6.5 |
| `python -m exp.exp5_ratio` | Limiting MSE ratio, break-even prices, curves | Proposition 6.2, Figure 1, Table 5 |
| `python -m exp.exp6_hierarchy` | Finite programs bounding the attainable shortfalls | Section 2 |

The findings, their comparison with the paper and the departures from it are in
[`results/RESULTS.md`](results/RESULTS.md).

## Setup and run

Python 3.12. From the repository root:

```bash
pip install -r requirements.txt
python -m pytest
./reproduce.sh          # tests and all six experiments
```

The tests take about 10 seconds and the full reproduction about 6 minutes on 4 CPUs, with a peak of
about 0.5 GB of memory per process. Experiments 3 and 4 accept `--replications`, and experiment 3
also `--precision-replications`, for quicker runs.

## Layout

```
src/       model, exact tail formulas, variance components, ratio R(theta), estimators,
           simulation, hierarchy programs; all parameters in src/config.py
exp/       one script per experiment
data/      generate_synthetic.py: scenarios of the three-desk model
tests/     unit and integration tests
results/   summary tables (.csv, .json), figures (.png) and RESULTS.md
```
