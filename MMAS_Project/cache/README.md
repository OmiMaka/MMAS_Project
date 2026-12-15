# Cached embeddings (inputs of `config/cpu.yaml`)

The CPU profile runs on frozen ImageBind / LanguageBind embeddings extracted once on a GPU
(`scripts/extract_embeddings.py`, `scripts/embed_descriptions.py`). They are too large for git, so they are
published as release assets and listed here with their content SHA-256 (filled in when they are released):

```bash
python scripts/fetch_cache.py          # downloads every file listed in MANIFEST.json and verifies its hash
```

`fetch_cache.py` exits 3 while a file is missing or unpinned (the receipt then says `request_evidence`) and
1 if a file does not match its hash (`refuse`); `config/cpu.yaml` runs nothing in either case.

**Publishing them (once, by the author):** where the `.pt` bundles live (Colab with Drive mounted),

```bash
bash scripts/publish_cache.sh /content/drive/MyDrive/ortho-v7/cache [<folder with description .json files>]
```

It exports every bundle to `cache/*.npz`, writes each file's content SHA-256 and release URL into
`MANIFEST.json` (entries with no file are dropped), verifies the files, copies the description JSON files to
`descriptions/`, uploads the `.npz` files to the release `cache-v1` if the `gh` CLI is signed in (otherwise it
lists them for upload on GitHub), and commits the manifest and descriptions. Push, then run `config/cpu.yaml`
and commit `experiments/` so `compute.json` and `receipt.json` gain the cpu record.
Arrays are kept in float32, unchanged, so results are identical to the paper's runs.

`cache_smoke/` (in the repository) is the synthetic bundle of `config/smoke.yaml`; it is regenerated
bit-identically by `scripts/make_synthetic.py --seed 0`.
