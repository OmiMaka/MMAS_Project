"""Reproducible-systems tests: determinism, replay, failure injection, receipt tamper detection, fail-closed fetch.
Each test works on a private copy of the repository in a temporary folder, so the committed evidence is never touched."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mmas.pipeline import read_trace, sha256_content   # noqa: E402

ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="0")


def py(cwd, *args, check=True):
    return subprocess.run([sys.executable, *args], cwd=cwd, env=ENV, capture_output=True, text=True, check=check)


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """Copy of the code (no .git, no experiments) with the smoke profile already run once."""
    dst = tmp_path_factory.mktemp("repo") / "MMAS_Project"
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns("experiments", "cache_smoke", "__pycache__", ".pytest_cache",
                                                             "cache", "report"))
    (dst / "cache").mkdir()
    shutil.copy(os.path.join(ROOT, "cache", "MANIFEST.json"), dst / "cache" / "MANIFEST.json")
    r = py(dst, "scripts/run_config.py", "config/smoke.yaml", check=False)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return dst


def test_smoke_profile_outputs(repo):
    res = repo / "experiments" / "smoke"
    rep = json.load(open(res / "verify_report.json"))
    assert all(rep["status"][c] for c in ("C1", "C2", "C3", "C4", "F3", "F4"))
    comp = json.load(open(repo / "experiments" / "compute.json"))["profiles"]["smoke"]
    assert comp["all_steps_ok"] and comp["device"] == "cpu" and comp["threads"] == 1
    rec = json.load(open(repo / "experiments" / "receipt.json"))
    assert rec["profiles"]["smoke"]["gate"]["outcome"] == "act"
    assert rec["profiles"]["smoke"]["replay"]["passed"]


def test_two_runs_are_bit_identical(repo, tmp_path):
    """A second, independent run writes the same predictions and metrics, line for line."""
    out = tmp_path / "again"
    common = ["--runs", "configs/runs_synthetic.json", "--cache", "cache_smoke", "--results", str(out),
              "--policy", str(out / "policy.json")]
    for cmd in ("evaluate", "failure"):
        py(repo, "scripts/run_experiments.py", cmd, *common)
    strip = lambda t: [{k: v for k, v in e.items() if k != "seconds"} for e in t]          # noqa: E731
    assert strip(read_trace(out / "trace.jsonl")) == strip(read_trace(repo / "experiments" / "smoke" / "trace.jsonl"))


def test_replay_detects_a_changed_prediction(repo, tmp_path):
    src = repo / "experiments" / "smoke"
    work = tmp_path / "smoke"
    shutil.copytree(src, work)
    pred = work / "predictions" / "eval_synthetic_imagebind.npz"
    d = dict(np.load(pred))
    k = "EM-WO+P | T||balanced|None"
    d[k] = d[k].copy()
    d[k][0] = (d[k][0] + 1) % 20
    np.savez_compressed(pred, **d)
    r = py(repo, "scripts/replay.py", str(work / "trace.jsonl"), "--runs", "configs/runs_synthetic.json",
           "--cache", "cache_smoke", "--offline", check=False)
    assert r.returncode == 1 and "saved prediction does not match" in r.stdout


def test_replay_detects_a_changed_metric(repo, tmp_path):
    work = tmp_path / "smoke"
    shutil.copytree(repo / "experiments" / "smoke", work)
    lines = open(work / "trace.jsonl").read().splitlines()
    e = json.loads(lines[3])
    e["top1"] += 0.5
    lines[3] = json.dumps(e, sort_keys=True)
    open(work / "trace.jsonl", "w").write("\n".join(lines) + "\n")
    r = py(repo, "scripts/replay.py", str(work / "trace.jsonl"), "--runs", "configs/runs_synthetic.json",
           "--cache", "cache_smoke", check=False)
    assert r.returncode == 1 and "REPLAY FAILED" in r.stdout


def test_verify_strict_fails_on_injected_fault(repo, tmp_path):
    """The progress-review failure injection: BindBeam-Bal's balanced top-1 edited below cosine -> C1 FAIL, exit 1."""
    work = tmp_path / "fault"
    shutil.copytree(repo / "experiments" / "smoke", work)
    p = work / "eval_synthetic_imagebind.json"
    res = json.load(open(p))
    res["parts"]["WO+P | T"]["balanced|None"]["top1"] = 50.0
    json.dump(res, open(p, "w"))
    clean = py(repo, "verify.py", "--results", str(repo / "experiments" / "smoke"), "--policy",
               str(repo / "experiments" / "smoke" / "policy.json"), "--strict", check=False)
    bad = py(repo, "verify.py", "--results", str(work), "--policy", str(work / "policy.json"), "--strict", check=False)
    assert clean.returncode == 0
    assert bad.returncode == 1 and "C1   FAIL" in bad.stdout


def test_receipt_detects_tampered_artifact(repo, tmp_path):
    ok = py(repo, "scripts/validate_receipt.py", "experiments/receipt.json", "--strict", check=False)
    assert ok.returncode == 0, ok.stdout
    target = repo / "experiments" / "smoke" / "summary.csv"
    keep = target.read_bytes()
    try:
        target.write_bytes(keep.replace(b"99.92", b"99.93"))
        bad = py(repo, "scripts/validate_receipt.py", "experiments/receipt.json", check=False)
        assert bad.returncode == 1 and "changed since the receipt was written" in bad.stdout
    finally:
        target.write_bytes(keep)


def test_receipt_detects_forged_gate(repo, tmp_path):
    rec = json.load(open(repo / "experiments" / "receipt.json"))
    rec["profiles"]["smoke"]["claims"][0]["status"] = "fail"           # report says pass
    forged = tmp_path / "receipt.json"
    json.dump(rec, open(forged, "w"))
    bad = py(repo, "scripts/validate_receipt.py", str(forged), check=False)
    assert bad.returncode == 1 and "report says pass" in bad.stdout


def test_fetch_fails_closed(repo, tmp_path):
    cache = tmp_path / "cache"
    shutil.copytree(repo / "cache_smoke", cache)
    f = cache / "synthetic_imagebind.npz"
    man = tmp_path / "MANIFEST.json"
    entry = {"run": "synthetic/imagebind", "kind": "bundle", "bytes": f.stat().st_size, "url": None}
    json.dump({"files": {f.name: dict(entry, sha256=sha256_content(str(f)))}}, open(man, "w"))
    assert py(repo, "scripts/fetch_cache.py", "--manifest", str(man), "--cache", str(cache), check=False).returncode == 0
    json.dump({"files": {f.name: dict(entry, sha256="0" * 64)}}, open(man, "w"))
    assert py(repo, "scripts/fetch_cache.py", "--manifest", str(man), "--cache", str(cache), check=False).returncode == 1
    json.dump({"files": {"absent.npz": dict(entry, sha256="0" * 64)}}, open(man, "w"))
    assert py(repo, "scripts/fetch_cache.py", "--manifest", str(man), "--cache", str(cache), check=False).returncode == 3


def test_paper_statistics_follow_from_cached_results(tmp_path):
    r = py(ROOT, "scripts/paper_stats.py", "--out", str(tmp_path), check=False)
    rep = json.load(open(tmp_path / "paper_stats.json"))
    assert all(rep["status"][c] for c in ("T1", "T2", "T3", "T4", "T5", "T6", "T7")), r.stdout
    # the five cells the paper prints 0.1 apart in two tables; a new mismatch would show up here
    assert sum(not i["ok"] for i in rep["checks"]["X"]) == 5
