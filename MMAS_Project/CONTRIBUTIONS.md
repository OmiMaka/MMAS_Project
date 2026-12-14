# Contributions

| Name | NetID | Track | Work mode |
|---|---|---|---|
| Omikumar Bhavinkumar Makadia | om232 | Graduate | Individual |

This project was completed individually; I own every part of it:

- **Problem and method:** the anchor-gap and anisotropy diagnostic, the covariance-weighted score, BindBeam-Bal
  (`WO+P`) and BindBeam (`EM-WO+P`), the label-free policy (`mmas/`).
- **Experiments:** embedding extraction and description generation (`scripts/extract_embeddings.py`,
  `scripts/make_descriptions.py`, `scripts/embed_descriptions.py`), all CPU experiments (`scripts/run_experiments.py`),
  baselines with the authors' code (`baselines/`), claim checks (`verify.py`).
- **Reproducible system:** smoke / tables / CPU configurations (`config/`), runner with compute records
  (`scripts/run_config.py`), deterministic trace and replay (`mmas/pipeline.py`, `scripts/replay.py`), receipt and
  validator (`scripts/make_receipt.py`, `scripts/validate_receipt.py`), cache export / fetch with hash pinning,
  re-derivation of the report's statistics (`scripts/paper_stats.py`), tests (`tests/`), lockfile.
- **Report:** `report/` (LaTeX source) and `report.pdf`.

Use of AI assistance is described in the report's LLM usage statement.
