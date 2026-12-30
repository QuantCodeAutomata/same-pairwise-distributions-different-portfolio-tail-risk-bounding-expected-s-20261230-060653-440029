"""Verdicts against the paper and writers of the aggregate result files."""

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def verdict(value: float, paper: float, half_width: float | None = None) -> str:
    """Compare a computed value with the paper's.

    reproduced: inside paper +- half_width (the paper's interval or the rounding
    of its number), or within 10% with the same sign; not reproduced: opposite
    sign or more than 50% away; otherwise partially reproduced.
    """
    difference = abs(value - paper)
    if half_width is not None and difference <= half_width:
        return "reproduced"
    if paper == 0:
        return "reproduced" if difference == 0 else "not reproduced"
    if value * paper < 0 or difference > 0.5 * abs(paper):
        return "not reproduced"
    return "reproduced" if difference <= 0.1 * abs(paper) else "partially reproduced"


def comparison(
    metric: str, value: float, paper: float, half_width: float | None = None
) -> dict[str, Any]:
    """One row of a comparison table."""
    return {
        "metric": metric,
        "value": value,
        "paper": paper,
        "difference": value - paper,
        "verdict": verdict(value, paper, half_width),
    }


def check(metric: str, holds: bool, detail: str = "") -> dict[str, Any]:
    """One row for a qualitative or structural statement of the paper."""
    return {"metric": metric, "holds": bool(holds), "detail": detail}


def save_csv(name: str, rows: Iterable[Mapping[str, Any]]) -> Path:
    """Write rows (dicts with identical keys) to results/name."""
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows for {name}")
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_json(name: str, payload: Mapping[str, Any]) -> Path:
    """Write a mapping to results/name."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    return path
