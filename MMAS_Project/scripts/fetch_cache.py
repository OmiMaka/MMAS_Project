#!/usr/bin/env python
"""Download (if needed) and verify the cached embedding bundles listed in cache/MANIFEST.json.

  python scripts/fetch_cache.py                    # verify local files, download missing ones that have a URL
  python scripts/fetch_cache.py --only esc50,us8k  # a subset (dataset names or dataset/encoder)

A file passes only if its content SHA-256 equals the manifest's. The CPU profile fails closed:
  exit 0  every listed file present and verified
  exit 3  evidence missing (a file absent with no URL, or not yet pinned) -> receipt gate request_evidence
  exit 1  a file does not match its pinned hash                           -> receipt gate refuse
"""
import argparse
import json
import os
import shutil
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mmas.pipeline import sha256_content   # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=os.path.join(ROOT, "cache", "MANIFEST.json"))
    p.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    p.add_argument("--only", help="comma-separated datasets or dataset/encoder pairs")
    a = p.parse_args()
    files = json.load(open(a.manifest))["files"]
    keep = set(a.only.split(",")) if a.only else None
    os.makedirs(a.cache, exist_ok=True)
    bad, missing = [], []
    for name, meta in sorted(files.items()):
        if keep and meta["run"] not in keep and meta["run"].split("/")[0] not in keep:
            continue
        dst = os.path.join(a.cache, name)
        if not os.path.exists(dst):
            if not meta.get("url"):
                print(f"[missing] {name}: not in {a.cache} and no URL in the manifest")
                missing.append(name)
                continue
            print(f"[download] {name} ({(meta.get('bytes') or 0) / 2**20:.0f} MB) <- {meta['url']}")
            tmp = dst + ".part"
            with urllib.request.urlopen(meta["url"]) as r, open(tmp, "wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            os.replace(tmp, dst)
        if not meta.get("sha256"):
            print(f"[unpinned] {name}: manifest has no SHA-256 (run scripts/export_cache.py)")
            missing.append(name)
        elif sha256_content(dst) != meta["sha256"]:
            print(f"[MISMATCH] {name}: content hash differs from the manifest")
            bad.append(name)
        else:
            print(f"[ok] {name}")
    print(f"fetch: {len(bad)} mismatch(es), {len(missing)} missing" if bad or missing
          else "fetch: all bundles present and verified")
    sys.exit(1 if bad else 3 if missing else 0)


if __name__ == "__main__":
    main()
