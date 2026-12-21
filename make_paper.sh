#!/usr/bin/env bash
# Regenerate every table, figure and number of the report from the stored per-episode results
# (CPU only, about a minute).  The LaTeX source of the report is not part of the repository; where it
# is present next to the generated files (paper/build.sh), the PDF is rebuilt as well.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT/improve"
PY=../.venv/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}          # nothing below needs the GPU
$PY analysis/repro_table.py results/final_test analysis/out/repro.json      # Table 1
$PY analysis/final_summary.py > analysis/out/final_summary.txt              # Table 2 and all method rows
$PY analysis/time_to_success.py                                              # time to success, compute per episode
$PY analysis/failure_anatomy.py                                              # Section 4, "Remaining failures"
$PY analysis/fig_repro.py                                                    # Figure 1
$PY analysis/fig_method.py                                                   # Figure 2
$PY analysis/fig_budget.py                                                   # Figure 3
$PY analysis/fig_why.py                                                      # Figure 4
$PY analysis/paper_numbers.py                                                # paper/numbers.tex, table bodies
if [ -f ../paper/build.sh ] && command -v pdflatex > /dev/null; then bash ../paper/build.sh; fi
