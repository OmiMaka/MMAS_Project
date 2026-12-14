# Submitted evidence

Regenerate everything with `bash scripts/reproduce.sh` (add `--with-cpu` once the embeddings are fetched).

| file | written by |
|---|---|
| `pytest_output.txt` | `python -m pytest` |
| `compute.json` | `scripts/run_config.py`, one record per profile (wall time and peak RSS per step, threads, versions) |
| `receipt.json` | `scripts/make_receipt.py` (via `run_config.py`), one section per profile |
| `validate_output.txt` | `scripts/validate_receipt.py experiments/receipt.json --strict` |
| `replay_output.txt` | `scripts/replay.py experiments/smoke/trace.jsonl ...` |
| `smoke/` | smoke profile: `eval_*.json`, `failure_*.json`, `diagnostics.json`, `policy.json`, `summary.csv`, `tables.md`, `verify_report.json`, `trace.jsonl`, `predictions/`, `replay_report.json` |
| `tables/paper_stats.json` | tables profile: every recomputed statistic and its check |

The receipt records the code commit the profiles ran on (`repository.commit`); these files were committed
afterwards, together with the report. `cpu/` appears after `config/cpu.yaml` has run.
