#!/usr/bin/env bash
# Run the tests and every experiment from the repository root.
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
python -m exp.exp1_table1
python -m exp.exp2_table2
python -m exp.exp3_table3
python -m exp.exp4_table4
python -m exp.exp5_ratio
python -m exp.exp6_hierarchy
