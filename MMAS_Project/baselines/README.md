# Baselines run with their authors' code (GPU; not part of any CPU profile)

TransCLIP and ZLaP numbers in the report (Tables 11-14) come from the authors' code at pinned commits, run on the
same cached embeddings, anchors and imbalance subsamples (`mmas.data.skew_idx`, seeds 0-2) as BindBeam.
The two modules below are restored verbatim from the v17 Colab notebook in this repository's git history
(commit `4723b56`, file `Colab_v17_imbalance_image_video (1).ipynb`); only their imports (now `mmas`) and the bundle loader (now `.pt` or `.npz`) changed.

| file | contents |
|---|---|
| `setup_baselines.py` | clones TransCLIP @ `6a9e8f3` and ZLaP @ `89ab14b`, applies the memory-only chunk-size patch |
| `v16_baselines.py` | wrappers: TransCLIP (authors' solver, zero-shot defaults), ZLaP (authors' code, k=5, gamma=5, alpha=0.3; exact k-NN instead of FAISS), a line-by-line SciPy port of ZLaP for CPU cross-checks |
| `v17_vision.py` | the same protocol on ImageNet / Places365 / Kinetics, with TransCLIP's affinity computed in row blocks for N > 20,000 (memory only) |

```bash
python baselines/setup_baselines.py --dest _baselines
pip install torch cupy-cuda12x                         # GPU runtime (Colab T4 was used)
python - <<'PY'
import baselines.v17_vision as V
M = V.methods("_baselines/_TransCLIP", "_baselines/_ZLaP")
V.run_one("esc50/imagebind", "cache/esc50_imagebind.npz", "experiments/baselines/v17_esc50_imagebind.json", M)
PY
```

Not in this repository: the runner used for StatA, OTTER (uniform and EM prior), "EM prior only" and
TransCLIP + EM (Tables 2, 3, 10, 17, 20). Their per-run results are in `artifacts/paper/` and are checked by
`config/tables.yaml`; the code that produced them should be added here before the final submission.
