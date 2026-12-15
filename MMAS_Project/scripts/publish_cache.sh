#!/usr/bin/env bash
# Publish the cached embeddings for config/cpu.yaml (run once, by the author, where the bundles live).
#
#   bash scripts/publish_cache.sh <folder with .pt/.npz bundles> [<folder with description .json files>]
#
# 1. exports every bundle of configs/runs.json to cache/*.npz and writes its content SHA-256 and release URL
#    into cache/MANIFEST.json (entries with no file are dropped, so the manifest lists exactly the release);
# 2. verifies the exported files against the new manifest;
# 3. copies the description JSON files (scripts/make_descriptions.py output) into descriptions/;
# 4. uploads cache/*.npz to the GitHub release cache-v1 if the gh CLI is signed in, otherwise lists the files
#    to upload by hand (GitHub > Releases > Draft a new release, tag cache-v1);
# 5. commits the manifest and the descriptions. Push afterwards, then run config/cpu.yaml (see the end).
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=${1:?usage: bash scripts/publish_cache.sh <bundle folder> [<description folder>]}
DESC=${2:-}
TAG=cache-v1
URL=https://github.com/OmiMaka/MMAS_Project/releases/download/$TAG

python scripts/export_cache.py --src "$SRC" --out cache --base-url "$URL" --prune
python scripts/fetch_cache.py --cache cache

if [ -n "$DESC" ]; then
  ls "$DESC"/*.json >/dev/null
  cp "$DESC"/*.json descriptions/
  echo "copied $(ls "$DESC"/*.json | wc -l) description file(s) to descriptions/"
fi

if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  gh release view "$TAG" >/dev/null 2>&1 \
    || gh release create "$TAG" --title "Cached embeddings ($TAG)" \
         --notes "Inputs of config/cpu.yaml. Hashes are in cache/MANIFEST.json; scripts/fetch_cache.py downloads and verifies them."
  gh release upload "$TAG" cache/*.npz --clobber
  echo "uploaded $(ls cache/*.npz | wc -l) file(s) to release $TAG"
else
  echo
  echo "gh is not signed in. Create a release with tag $TAG on GitHub and attach these files:"
  ls -lh cache/*.npz
fi

git add cache/MANIFEST.json descriptions/
git commit -m "Publish cached embeddings ($TAG): manifest hashes and URLs, description files"
echo
echo "Next: git push origin HEAD:main   (after the release files are uploaded)"
echo "Then: python scripts/run_config.py config/cpu.yaml   and commit experiments/ (compute.json, receipt.json, cpu/)"
