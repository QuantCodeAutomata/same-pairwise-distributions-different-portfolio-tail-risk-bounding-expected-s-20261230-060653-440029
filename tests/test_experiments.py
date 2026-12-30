"""Integration tests of the experiment scripts; full-size settings are reduced."""

import csv
from pathlib import Path

import numpy as np
import pytest

from exp import exp1_table1, exp2_table2, exp3_table3, exp4_table4, exp5_ratio, exp6_hierarchy
from src import config, reporting


@pytest.fixture()
def results_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(reporting, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_verdict_thresholds() -> None:
    assert reporting.verdict(1.05, 1.0) == "reproduced"
    assert reporting.verdict(1.3, 1.0) == "partially reproduced"
    assert reporting.verdict(1.6, 1.0) == "not reproduced"
    assert reporting.verdict(-0.1, 0.1) == "not reproduced"
    assert reporting.verdict(-0.1, 0.1, half_width=0.5) == "reproduced"


def test_exp1_table_and_boundary() -> None:
    rows = exp1_table1.table1_rows()
    assert len(rows) == 7 and {row["verdict"] for row in rows} == {"reproduced"}
    comparison = exp1_table1.comparison_rows(exp1_table1.breach_summary())
    assert {row["verdict"] for row in comparison} == {"reproduced"}


def test_exp2_writes_table2(results_dir: Path) -> None:
    exp2_table2.main()
    with (results_dir / "exp2_table2.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 14 and {row["verdict"] for row in rows} == {"reproduced"}


def test_exp3_reduced_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "BUDGETS", (1300,))
    rows = exp3_table3.table3_rows(replications=200)
    assert [row["q"] for row in rows] == [0.05, 0.01]
    for row in rows:
        assert row["mse_complete"] > 0 and row["mse_mixed"] > 0
        assert 0.6 < row["ratio"] < 1.5
    assert rows[0]["mse_complete"] < rows[1]["mse_complete"]
    assert len(exp3_table3.comparison_rows(rows)) == 12


def test_exp4_reduced_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "BUDGETS", (1300,))
    rows = exp4_table4.table4_rows(replications=200)
    assert [row["error"] for row in rows] == ["false breach", "missed breach"]
    assert rows[0]["true_cvar_millions"] == pytest.approx(5.970, abs=5e-4)
    assert rows[1]["true_cvar_millions"] == pytest.approx(6.034, abs=5e-4)
    for row in rows:
        assert 20 < row["complete_pct"] < 60 and 20 < row["mixed_pct"] < 60
    assert len(exp4_table4.statement_rows(rows)) == 3


def test_exp5_table5_and_proposition() -> None:
    assert {row["verdict"] for row in exp5_ratio.proposition_rows()} == {"reproduced"}
    table = exp5_ratio.table5_rows()
    listed = [row for row in table if row["paper_mse_ratio"] != "not listed"]
    assert len(listed) == 5
    assert {row["cvar_verdict"] for row in listed} == {"reproduced"}
    assert {row["ratio_verdict"] for row in listed} == {"reproduced"}


def test_exp6_reduced_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "ATOM_GRID_POINTS", 21)
    monkeypatch.setattr(config, "DUAL_CHECK_GRID_POINTS", 41)
    rows = exp6_hierarchy.nest([exp6_hierarchy.level_bounds(level) for level in (0, 1, 2)])
    certification = exp6_hierarchy.certification_rows(rows)
    at_limit = [r["verdict"] for r in certification if r["limit"] == float(config.RISK_LIMIT)]
    assert at_limit == ["undecided"] * 3
    low, high = exp6_hierarchy.family_range()
    for row in rows:
        assert row["nested_outer_min"] <= low and row["nested_outer_max"] >= high
    assert exp6_hierarchy.inconsistent_pairs_are_rejected()


def test_exp6_legendre_intervals_cover_converted_moments() -> None:
    truth = exp6_hierarchy.true_legendre_moments(2)
    marginal = [1.0, 0.0, 7 / 25]
    monomial = np.outer(marginal, marginal)
    low, high = exp6_hierarchy.to_legendre(monomial - 0.01, monomial + 0.01)
    assert np.all(low <= truth) and np.all(truth <= high)
