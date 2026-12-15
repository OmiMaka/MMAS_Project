#!/usr/bin/env python
"""Export cached embedding bundles to portable .npz files and pin them in cache/MANIFEST.json.

Run once where the bundles live (e.g. Colab with Drive mounted, or locally after downloading them):

  python scripts/export_cache.py --src /content/drive/MyDrive/ortho-v7/cache --out cache
  python scripts/export_cache.py --src cache_pt --out cache --base-url https://github.com/OmiMaka/MMAS_Project/releases/download/cache-v1

For every run in configs/runs.json it looks for <dataset>_<encoder>.pt|.npz (and the optional _desc / _desc_random
description files), writes <dataset>_<encoder>[...].npz with the arrays unchanged (float32, no precision loss),
and records file name, size, content SHA-256 and download URL in the manifest. Upload the .npz files as
release assets (or any static host) and commit the manifest; scripts/fetch_cache.py downloads and verifies them.
The content hash covers the arrays, not the zip container, so it is the same on every machine.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mmas import data as D                       # noqa: E402
from mmas.pipeline import sha256_content          # noqa: E402


def to_np(v, dtype=None):
    a = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    return a.astype(dtype) if dtype else a


def export_bundle(src, dst):
    d = D._load_any(src)
    np.savez_compressed(dst, emb=to_np(d["emb"], np.float32), text_emb=to_np(d["text_emb"], np.float32),
                        labels=to_np(d["labels"], np.int64), classnames=np.array([str(n) for n in d["classnames"]]))


def export_desc(src, dst):
    if src.endswith(".npz"):
        raw = dict(np.load(src, allow_pickle=False))
    else:
        raw = {f"{agent}::{cls}": to_np(v, np.float32) for agent, by in D._load_any(src).items() for cls, v in by.items()}
    np.savez_compressed(dst, **{k: np.asarray(v, np.float32) for k, v in raw.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="folder with the .pt/.npz bundles")
    p.add_argument("--out", default=os.path.join(ROOT, "cache"))
    p.add_argument("--runs", default=os.path.join(ROOT, "configs", "runs.json"))
    p.add_argument("--base-url", default="", help="URL prefix the files will be downloadable from")
    p.add_argument("--prune", action="store_true",
                   help="drop manifest entries for files not exported in this run, so the manifest lists exactly the release")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man_path = os.path.join(a.out, "MANIFEST.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {"files": {}}
    exported = set()
    for r in D.load_runs_config(a.runs):
        stems = [f"{s}_{r['encoder']}" for s in r.get("aliases", [r["dataset"]])]
        for suffix, fn in (("", export_bundle), ("_desc", export_desc), ("_desc_random", export_desc)):
            src = D.find_file(a.src, stems, suffix)
            if src is None:
                if suffix == "":
                    print(f"[missing] {r['dataset']}/{r['encoder']}: no bundle in {a.src}")
                continue
            name = f"{r['dataset']}_{r['encoder']}{suffix}.npz"
            dst = os.path.join(a.out, name)
            fn(src, dst)
            manifest["files"][name] = {"run": f"{r['dataset']}/{r['encoder']}", "kind": suffix.strip("_") or "bundle",
                                       "bytes": os.path.getsize(dst), "sha256": sha256_content(dst),
                                       "url": (a.base_url.rstrip("/") + "/" + name) if a.base_url else None}
            exported.add(name)
            print(f"[ok] {name}  {os.path.getsize(dst) / 2**20:7.1f} MB  {manifest['files'][name]['sha256'][:16]}")
    if a.prune:
        for name in sorted(set(manifest["files"]) - exported):
            print(f"[pruned] {name}: not found in {a.src}, removed from the manifest")
            del manifest["files"][name]
    json.dump(manifest, open(man_path, "w"), indent=1, sort_keys=True)
    total = sum(f["bytes"] or 0 for f in manifest["files"].values()) / 2**20
    print(f"manifest: {len(manifest['files'])} file(s), {total:.0f} MB -> {man_path}")


if __name__ == "__main__":
    main()
