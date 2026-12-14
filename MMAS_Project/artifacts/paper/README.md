# Cached per-run results behind the report

These CSV files are the per-run numbers of the BindBeam paper (main text and supplementary Tables 4, 11-14, 16,
18-20, Fig. 3), one row per encoder-benchmark run, method, anchor type and imbalance level. `config/tables.yaml`
(`scripts/paper_stats.py`) recomputes every aggregate the report quotes from them (means over runs, runs below
cosine, wins-losses-ties, sign and Wilcoxon tests, ablation steps, the Proposition 1 bound) and checks each
against `expected.json`; it also cross-checks the tables against each other. It runs on a CPU in seconds.

Method names: `CW-Bal` = BindBeam-Bal (code: `WO+P`), `CW-EM` = BindBeam (code: `EM-WO+P`).
Levels: `x1` balanced, `x10` / `x50` largest-to-smallest class ratio 10 / 50 (mean of 3 subsample draws).
`D` anchors: templates + Llama-3.3 70B descriptions, mean (and s.d.) over 3 generations.

| file | source | contents |
|---|---|---|
| `template_runs.csv` | Tabs. 11-14 | top-1 per run for cosine, TransCLIP, ZLaP, CW-Bal, CW-EM (template anchors) |
| `balanced_pairs.csv` | Fig. 3 (+ proposal Tab. 1 for ESC-10) | the 21 balanced pairs, emergent flag, gain |
| `delta50_template.csv` | Tab. 20 | CW-EM minus TransCLIP / TransCLIP+EM / StatA / OTTER+EM at 50x, CI, McNemar p, Holm flag |
| `delta_llm.csv` | Tab. 19 | CW-EM minus cosine / TransCLIP / TransCLIP+EM / StatA / ZLaP with LLM anchors |
| `llm_runs.csv` | Tab. 18 | top-1 per run, templates (T) and LLM anchors (D) |
| `ablation.csv` | Tab. 4 | component ablation, four audio runs |
| `writers.csv` | Tab. 16 | four LLM writers, three generations each |

These are results, not raw data: they let a reader re-derive the report's statistics without the embeddings.
Re-deriving the per-run numbers themselves needs the cached embeddings (`config/cpu.yaml`, `cache/MANIFEST.json`).
