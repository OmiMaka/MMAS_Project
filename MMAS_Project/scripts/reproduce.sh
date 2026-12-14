#!/usr/bin/env bash
# Reproduce every submitted output on a CPU, from MMAS_Project/:   bash scripts/reproduce.sh [--with-cpu]
# Writes experiments/ (pytest, smoke, tables, optional cpu, compute.json, receipt.json, validation) and report.pdf.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p experiments
python -m pytest | tee experiments/pytest_output.txt
python scripts/run_config.py config/smoke.yaml
python scripts/run_config.py config/tables.yaml
if [[ "${1:-}" == "--with-cpu" ]]; then                       # needs the pinned embeddings (cache/README.md)
  python scripts/run_config.py config/cpu.yaml
fi
python scripts/replay.py experiments/smoke/trace.jsonl --runs configs/runs_synthetic.json --cache cache_smoke \
  | sed 's/, [0-9.]* s$//' | tee experiments/replay_output.txt
python scripts/validate_receipt.py experiments/receipt.json --strict | tee experiments/validate_output.txt
if command -v pdflatex >/dev/null; then                         # optional: rebuild the report from the new numbers
  python report/make_numbers.py
  (cd report && pdflatex -interaction=nonstopmode main >/dev/null && bibtex main >/dev/null \
     && pdflatex -interaction=nonstopmode main >/dev/null && pdflatex -interaction=nonstopmode main >/dev/null)
  cp report/main.pdf report.pdf
fi
