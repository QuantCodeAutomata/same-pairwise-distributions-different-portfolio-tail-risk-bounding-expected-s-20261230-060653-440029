# Guide to the repository

Replication of Zhengpu Zhao (2026), *Same Pairwise Distributions, Different Portfolio Tail Risk:
Bounding Expected Shortfall and Valuing Complete Observations under Log-Concavity*,
arXiv:2612.45625v1: Tables 1–5, Figure 1, Proposition 6.2 and the finite programs of section 2.

## Layout

- `src/config.py`: every experiment parameter, with its meaning and source.
- `src/model.py`, `src/tail.py`, `src/polynomial.py`: the three-desk model and the exact upper-tail
  formula (5.2)–(5.3).
- `src/anova.py`, `src/ratio.py`: operators of sections 4.3 and 6.6, `R(theta)`.
- `src/estimators.py`, `src/simulation.py`, `src/evaluation.py`: estimator (4.1), sampling plans,
  paired comparisons.
- `src/tents.py`, `src/moment_lp.py`, `src/hierarchy.py`, `src/confidence.py`: section 2.
- `src/reference.py`: numbers printed in the paper, used only for comparison.
- `src/reporting.py`: verdicts and result files.
- `data/generate_synthetic.py`: all random scenarios.

## Commands (from the repository root)

```bash
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"   # same set: no test needs market data
python -m exp.exp1_table1
python -m exp.exp2_table2
python -m exp.exp3_table3
python -m exp.exp4_table4
python -m exp.exp5_ratio
python -m exp.exp6_hierarchy
./reproduce.sh
```

The defaults are the full paper configuration (8192 replications for Tables 3 and 4).

## Conventions

- Parameters only in `src/config.py`; random data only through `data/`.
- Tables 1, 2 and 5 use exact rational arithmetic (`fractions.Fraction`, sympy polynomial rings);
  floating point enters only in reported values.
- Losses are normalized; dollar values are ten times larger, in millions.
- Tests run on small or synthetic inputs and reduced replication counts.
- No market data or API keys are used.
- A rerun overwrites the files in `results/`; the numbers and verdicts in `results/RESULTS.md` must
  then be checked against the new files and updated by hand.
