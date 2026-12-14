# Cached embeddings (inputs of `config/cpu.yaml`)

The CPU profile runs on frozen ImageBind / LanguageBind embeddings extracted once on a GPU
(`scripts/extract_embeddings.py`, `scripts/embed_descriptions.py`). They are too large for git, so they are
published as release assets and pinned here by content SHA-256:

```bash
python scripts/fetch_cache.py          # downloads every file listed in MANIFEST.json and verifies its hash
```

`fetch_cache.py` exits 3 while a file is missing or unpinned (the receipt then says `request_evidence`) and
1 if a file does not match its hash (`refuse`); `config/cpu.yaml` runs nothing in either case.

**Publishing them (once, by the author):** where the `.pt` bundles live (Colab with Drive mounted),

```bash
python scripts/export_cache.py --src /content/drive/MyDrive/ortho-v7/cache --out cache \
    --base-url https://github.com/OmiMaka/MMAS_Project/releases/download/cache-v1
```

then upload `cache/*.npz` to a GitHub release tagged `cache-v1` and commit the updated `MANIFEST.json`.
Arrays are kept in float32, unchanged, so results are identical to the paper's runs.

`cache_smoke/` (in the repository) is the synthetic bundle of `config/smoke.yaml`; it is regenerated
bit-identically by `scripts/make_synthetic.py --seed 0`.
