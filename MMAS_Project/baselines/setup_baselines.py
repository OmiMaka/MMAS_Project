#!/usr/bin/env python
"""Clone the authors' baseline code at the commits used for the paper and apply the one memory-only patch.

  python baselines/setup_baselines.py --dest _baselines     # then see baselines/README.md
Restored from the v17 Colab notebook (git history, commit 4723b56).
"""
import argparse, os, subprocess

PINS = [("https://github.com/MaxZanella/transduction-for-vlms.git", "_TransCLIP", "6a9e8f3ba57a11d1c5affe248a82df56dbc7f1b8"),
        ("https://github.com/vladan-stojnic/ZLaP.git", "_ZLaP", "89ab14bef8904a9397f8b6a7e5f3e6af2c288b93")]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--dest", default="_baselines"); a = p.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    for url, name, sha in PINS:
        d = os.path.join(a.dest, name)
        if not os.path.exists(d):
            subprocess.check_call(["git", "clone", "-q", url, d])
        subprocess.check_call(["git", "-C", d, "checkout", "-q", sha])
        print(f"{name} @ {sha[:7]}")
    # TransCLIP's fixed chunk size becomes a variable (memory only; predictions unchanged)
    f = os.path.join(a.dest, "_TransCLIP", "TransCLIP_solver", "TransCLIP_utils.py")
    src = open(f).read()
    if not src.startswith("CHUNK = 2500"):
        assert src.count("chunk_size = 2500") == 2, "TransCLIP code changed"
        open(f, "w").write("CHUNK = 2500  # patched: chunk size set per dataset (memory only)\n" + src.replace("chunk_size = 2500", "chunk_size = CHUNK"))
    print("patched TransCLIP chunk size (memory only)")


if __name__ == "__main__":
    main()
