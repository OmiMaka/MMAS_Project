# BindBeam: re-aiming zero-shot classifiers in multimodal binding spaces

**Omikumar Bhavinkumar Makadia** · ECE / SNR LAB, Rutgers University · Graduate track · final project

ImageBind and LanguageBind put audio, video, thermal and depth inputs into one embedding space with text, so an
infrared frame or a sound clip can be classified from class names alone, by cosine similarity to a text anchor.
We measure that the anchors are misaimed (20-49% of ImageBind's audio anchors are closer to another class's
centre than to their own) and that the within-class noise is strongly anisotropic, and we replace cosine with a
**label-free, covariance-weighted score** estimated from the unlabelled test batch, with frozen encoders.

| name in the report | name in the code | class sizes |
|---|---|---|
| **BindBeam-Bal** | `WO+P` | assumed equal (Sinkhorn) |
| **BindBeam** | `EM-WO+P` | estimated (EM prior) |
| (not in the report) | `PA-WO+P` | estimated once, then enforced |

## Reproduce (CPU only)

```bash
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock         # exact environment (numpy, scipy, pyyaml, pytest)

python -m pytest | tee experiments/pytest_output.txt                # 21 tests, ~15 s
python scripts/run_config.py config/smoke.yaml                      # synthetic end to end + replay, ~5 s
python scripts/run_config.py config/tables.yaml                     # report statistics from cached per-run results, ~1 s
python scripts/fetch_cache.py && python scripts/run_config.py config/cpu.yaml   # real embeddings (781 MB download; 74 min, 5.2 GB RAM on 2 cores)
python scripts/validate_receipt.py experiments/receipt.json --strict | tee experiments/validate_output.txt
```

Every `run_config.py` call runs its steps in fresh processes with fixed BLAS threads (smoke and tables start
from an empty results folder, so every fit is recomputed; cpu resumes), appends one record to
`experiments/compute.json`, rebuilds `experiments/receipt.json` and validates it; it exits non-zero if a step
fails or a gated claim does not pass.

## Submission checklist

| deliverable | where |
|---|---|
| six-page report + references | `report.pdf`, LaTeX source in `report/` |
| repository | this folder of [github.com/OmiMaka/MMAS_Project](https://github.com/OmiMaka/MMAS_Project) |
| environment lockfile | `requirements.lock` (hash-pinned, Python 3.12); direct dependencies in `requirements.txt` |
| smoke and CPU configurations | `config/smoke.yaml`, `config/cpu.yaml`; plus `config/tables.yaml` |
| tests | `tests/` (`pytest.ini`); last output in `experiments/pytest_output.txt` |
| `compute.json` | `experiments/compute.json`: one record per profile (wall time and peak RSS per step, threads, versions) |
| `receipt.json` | `experiments/receipt.json`, checked by `scripts/validate_receipt.py --strict` |
| deterministic trace / replay | `experiments/<profile>/trace.jsonl`, `predictions/`, `replay_report.json`; `scripts/replay.py` |
| cached artifacts for CPU evaluation | `cache_smoke/` (smoke), `artifacts/paper/` (per-run results, tables profile), `cache/MANIFEST.json` (embeddings for the CPU profile; hashes and URLs filled in by `scripts/publish_cache.sh` when they are released) |
| `CONTRIBUTIONS.md` | `CONTRIBUTIONS.md` |

## The three profiles

| profile | inputs | what it establishes | runtime |
|---|---|---|---|
| `smoke` | synthetic bundle, regenerated bit-identically (`cache_smoke/`) | the whole pipeline (diagnose, evaluate, failure tests, calibrate, report, verify) runs and every fit replays bit-exactly; C1-C4, F3, F4 on data with both failure modes built in | ~5 s |
| `tables` | per-run results of the paper (`artifacts/paper/*.csv`) | every aggregate the report quotes (means over runs, runs below cosine, wins-losses-ties, sign and Wilcoxon tests, ablation steps, LLM-writer gains, a supplementary bound) follows from the per-run numbers; the tables agree with each other | ~1 s |
| `cpu` | cached ImageBind / LanguageBind embeddings (`cache/MANIFEST.json`) | the 13 runs of `configs/runs.json` from embeddings: R (Table 1 reproduced), C1, C2 gated; C3, C4, F3, F4 measured. Last run: gate `act`; C1, C2 13/13, R 26/26; C3 23/26, C4 32/39, F4 10/13 fail; F3 no data (description texts not yet released) | 74 min, 5.2 GB peak (2 cores, 8 GB) |

The CPU profile fails closed: `scripts/fetch_cache.py` verifies the content SHA-256 of every bundle before any
step runs; if a bundle is missing or differs it stops with gate `request_evidence` or `refuse`. All 13 bundles are
published (release `cache-v1`). Peak memory needs about 6 GB free; on smaller machines run the light datasets only,
e.g. `python scripts/run_experiments.py evaluate --only esc50,us8k,kinetics400,llvip`.

## Trace, replay and receipt

* **Trace.** Every prediction goes through one function, `mmas.pipeline.predict_part`. Each fit appends a line
  to `trace.jsonl` (run, method, anchor, condition, seed, SHA-256 of the exact inputs and of the prediction
  vector, top-1, mean recall) and saves the prediction vector in `predictions/*.npz`.
* **Replay.** `scripts/replay.py` re-executes every traced fit (or every n-th with `--stride`) through the same
  function and checks the input hash, the prediction hash and both metrics; `--offline` checks only the saved
  predictions against the labels. Nothing is initialised at random, so a replay is bit-exact (verified: 1 and 2
  BLAS threads give identical predictions on the smoke run). A changed prediction or metric makes it fail
  (`tests/test_reproducibility.py`).
* **Receipt.** `scripts/make_receipt.py` copies each claim's status from the checker report it cites, hashes the
  lockfile, the config, every input and every artifact, records the git commit, and computes a gate per profile:
  `act` (gated claims pass, steps ok, replay exact), `request_evidence` (inputs missing) or `refuse`.
  `scripts/validate_receipt.py` re-hashes everything, re-reads the reports and recomputes the gate, so an edited
  result, a forged status or a stale compute record is detected.

## Claims and failure tests

| | claim / test | checker |
|---|---|---|
| **C1** | BindBeam-Bal beats reproduced cosine on every balanced run | `verify.py` |
| **C2** | BindBeam-Bal falls below cosine at 50x imbalance (expected failure F1) | `verify.py` |
| **C3** | BindBeam is never more than 0.5 points below cosine at 10x / 50x | `verify.py` |
| **C4** | the label-free policy is never more than 0.5 below cosine | `verify.py` |
| **R** | cached bundles reproduce Table 1 (within 0.1 of `configs/expected.json`) | `verify.py` |
| **F2** | two-class LLVIP under imbalance | `llvip` runs |
| **F3** | the LLM gain is specific: shuffled and random-word descriptions gain less | `verify.py` |
| **F4** | inductive split: fit on half A, score half B without refitting | `verify.py` |
| **T1-T7** | the report's aggregate statistics follow from the per-run results | `scripts/paper_stats.py` |

Status on real data (paper): C1 holds on all 13 runs; C2 holds at 50x on all 16; C3 has one exception
(Kinetics-400 / ImageBind at 10x, 52.8 vs 53.5); C4 fails at moderate imbalance (the best of eight label-free
statistics falls below cosine on 7 of 14 held-out runs at 10x), so the report recommends BindBeam as the default.
F3 and F4 have been run on synthetic data only.

**Data partitions.** ESC-50 and VGGSound with ImageBind set every constant (development runs); all other runs
were evaluated once with those constants frozen (`gamma = 0.1, k = 10, alpha = 0.5, epsilon = 0.02, tau = 0.01`).

## Main results (from the report; per-run numbers in `artifacts/paper/`)

* Balanced test sets: BindBeam-Bal improves on cosine in 20 of 21 encoder-benchmark pairs, by +4.0 points on
  average (+6.2 where text alignment is emergent, +3.1 where it is direct).
* 50x imbalance, template anchors, 16 runs: BindBeam 64.9% vs cosine 63.4%, above cosine on all 16;
  BindBeam-Bal collapses to 49.3%. TransCLIP with the same EM prior ties BindBeam (9-6-1, Wilcoxon p = 0.42).
* LLM-written anchors (Llama-3.3 70B, 3 generations): BindBeam is the only one of ten methods never below cosine
  at 50x (11 wins, 1 tie of 12 runs).

## Repository layout

```
mmas/          geometry.py (score, Sinkhorn / EM priors, k-NN smoothing, methods), pipeline.py (single prediction
               path, hashing, trace), anchors.py, data.py (bundles, skew_idx), metrics.py, policy.py, results.py,
               encoders.py (GPU, lazy)
scripts/       run_config.py, run_experiments.py, replay.py, make_receipt.py, validate_receipt.py, paper_stats.py,
               fetch_cache.py, export_cache.py, make_synthetic.py; GPU-once: extract_embeddings.py,
               make_descriptions.py, embed_descriptions.py
config/        smoke.yaml, tables.yaml, cpu.yaml
configs/       runs.json (13 runs, dev / heldout), runs_synthetic.json, expected.json (Table 1), policy.json, templates.json
baselines/     TransCLIP and ZLaP wrappers (authors' code, pinned commits), restored from git history
artifacts/     paper/: per-run results behind every table of the report, expected.json (quoted numbers)
cache/         MANIFEST.json (embedding list; hashes filled in on release), README.md;   cache_smoke/: synthetic bundle
descriptions/  versioned LLM descriptions (README.md)
experiments/   compute.json, receipt.json, pytest / validate outputs; smoke/ and tables/ evidence
report/        LaTeX source of report.pdf
tests/         test_smoke.py, test_geometry.py, test_reproducibility.py
verify.py      claim checks C1-C4, R, F3, F4 and the hypothesis verdict
```

## Full pipeline from raw inputs (GPU once, then CPU)

1. **Embeddings (GPU, once).** `scripts/extract_embeddings.py --encoder imagebind --modality audio --manifest
   manifests/esc50.csv --classnames classnames/esc50.txt --out cache/esc50_imagebind.pt` (bundle keys `emb`,
   `text_emb`, `labels`, `classnames`). The bundles used in the report were built in Colab;
   `bash scripts/publish_cache.sh <bundle folder> [<description folder>]` exports them to `.npz`, writes their
   hashes and release URLs into `cache/MANIFEST.json` and uploads them to the `cache-v1` release.
2. **Descriptions (once).** `scripts/make_descriptions.py --model meta-llama/Llama-3.3-70B-Instruct
   --generation g` against any OpenAI-compatible endpoint (temperature 0.7, g = 0, 1, 2); `--random-control`
   writes the F3 twin. Then `scripts/embed_descriptions.py` (GPU).
3. **Experiments (CPU).** `python scripts/run_config.py config/cpu.yaml`, or step by step:
   `run_experiments.py diagnose | evaluate --split dev | failure --split dev | calibrate | evaluate --split heldout |
   failure --split heldout | report`, then `verify.py` and `scripts/replay.py`. Every step resumes after an
   interruption; ImageNet (50k x 1000) dominates the runtime.

Labels are read only to score predictions and by `diagnose`; `tests/test_geometry.py` checks that shuffling
the labels leaves every prediction unchanged.

## Data and ethics

All benchmarks are public and used under their licences; embeddings are released only where the licences
allow. LLVIP is used as released. Open-weight LLMs write the class descriptions; no LLM produced, selected or
modified any result.

## References

R. Girdhar et al., ImageBind, CVPR 2023 · B. Zhu et al., LanguageBind, ICLR 2024 · M. Zanella et al., TransCLIP,
NeurIPS 2024 · V. Stojnić et al., ZLaP, CVPR 2024 · M. Saerens et al., prior shift by EM, Neural Computation 2002 ·
B. D. Van Veen and K. M. Buckley, Beamforming, IEEE ASSP Magazine 1988. Full list in `report/references.bib`.
