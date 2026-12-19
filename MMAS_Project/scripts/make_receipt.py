#!/usr/bin/env python
"""Build (or update) experiments/receipt.json for one profile from its measured outputs.

  python scripts/make_receipt.py --config config/smoke.yaml

Called by scripts/run_config.py after the profile's steps. Nothing is written as "passed" by hand: every claim
status is copied from the checker's own report (verify.py -> verify_report.json, or paper_stats.py ->
paper_stats.json), every artifact is hashed, and the gate is computed from those statuses:

  act               every claim the config gates on (expect_pass) passed, every step exited 0, and the replay
                    (when the profile has a trace) re-executed every checked fit bit-for-bit
  request_evidence  a gated claim has no data (for example the cached embeddings are missing)
  refuse            a gated claim failed, a step failed, or the replay found a mismatch

Claims that are measured but not gated (e.g. C3/C4 on real data) are recorded with their status.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mmas.pipeline import sha256_content, sha256_file   # noqa: E402

SCHEMA = "mmas-receipt/1"
CLAIM_TEXT = {
    "C1": ("BindBeam-Bal (code: WO+P) beats reproduced cosine on every balanced run.",
           "balanced top-1 of 'WO+P | T' > 'cosine | T' on every eval_*.json", "deterministic"),
    "C2": ("BindBeam-Bal falls below cosine under 50x class imbalance (expected failure F1).",
           "IR50 top-1 of 'WO+P | T' < 'cosine | T' on every run", "deterministic"),
    "C3": ("BindBeam (code: EM-WO+P) is never more than 0.5 points below cosine at 10x or 50x imbalance.",
           "IR10 and IR50 top-1 of 'EM-WO+P | T' >= cosine - 0.5 on every run", "statistical"),
    "C4": ("The label-free policy is never more than 0.5 points below cosine (balanced, 10x, 50x).",
           "policy choice looked up from the computed variants, >= cosine - 0.5", "statistical"),
    "R": ("The cached bundles reproduce the balanced cosine and BindBeam-Bal numbers of Table 1.",
          "balanced top-1 within 0.1 of configs/expected.json", "deterministic"),
    "F3": ("The LLM-description gain is specific: shuffled and random-word descriptions gain less.",
           "gain of 'F3 | EM-WO+P | T+D' over T exceeds the gain of each control, every condition", "statistical"),
    "F4": ("The gain survives an inductive split: mu_c and Sigma fitted on half A beat cosine on half B.",
           "'F4 | WO inductive A->B' > 'F4 | cosine | B', balanced", "statistical"),
}


def evidence_missing(compute):
    """True when the only failed step is the fetch step reporting missing inputs (exit code 3)."""
    bad = [s for s in compute.get("steps", []) if s["exit_code"] != 0]
    return len(bad) == 1 and bad[0]["step"] == "fetch" and bad[0]["exit_code"] == 3


def rel(p):
    return os.path.relpath(p, ROOT)


def git_info():
    def g(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = g("status", "--porcelain", "--untracked-files=no", ".")
    return {"url": "https://github.com/OmiMaka/MMAS_Project", "path_in_repo": "MMAS_Project",
            "commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            # strip() above eats the first line's leading status column, so split off the path by whitespace
            "tracked_files_modified": [] if not status else [ln.split(None, 1)[1] for ln in status.splitlines()]}


def hash_tree(folder, skip=("receipt.json",)):
    out = {}
    for base, _, files in os.walk(folder):
        for f in sorted(files):
            if f.endswith((".tmp", ".tmp.npz")) or f in skip:
                continue
            p = os.path.join(base, f)
            out[rel(p)] = sha256_content(p)
    return dict(sorted(out.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", default=os.path.join(ROOT, "experiments", "receipt.json"))
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    name = cfg["name"]
    paths = {k: os.path.join(ROOT, v) for k, v in cfg["paths"].items()}
    results = paths["results"]
    report_path = os.path.join(results, cfg.get("report_file", "verify_report.json"))
    report = json.load(open(report_path)) if os.path.exists(report_path) else {"status": {}, "checks": {}}
    compute = json.load(open(os.path.join(ROOT, "experiments", "compute.json")))["profiles"].get(name, {})

    gated = cfg.get("expect_pass", [])
    texts = dict(CLAIM_TEXT, **report.get("claims", {}))
    claims = []
    for cid, st in report.get("status", {}).items():
        text = texts.get(cid, (cid, "", "deterministic"))
        checks = report.get("checks", {}).get(cid, [])
        claims.append({
            "claim_id": cid, "text": text[0], "obligation": text[1], "checker_kind": text[2],
            "checker": f"{rel(report_path)}#status.{cid}",
            "status": "no_data" if st is None else ("pass" if st else "fail"),
            "gated": cid in gated, "checks_passed": sum(c["ok"] for c in checks), "checks_total": len(checks),
            "failed_checks": [f"{c['run']}: {c['detail']}" for c in checks if not c["ok"]],
        })

    for cid in gated:                                   # gated but never evaluated (e.g. inputs missing)
        if cid not in {c["claim_id"] for c in claims}:
            text = texts.get(cid, (cid, "", "deterministic"))
            claims.append({"claim_id": cid, "text": text[0], "obligation": text[1], "checker_kind": text[2],
                           "checker": f"{rel(report_path)}#status.{cid}", "status": "no_data", "gated": True,
                           "checks_passed": 0, "checks_total": 0, "failed_checks": []})

    replay_path = os.path.join(results, "replay_report.json")
    trace_path = os.path.join(results, "trace.jsonl")
    replay = None
    if os.path.exists(trace_path):
        rr = json.load(open(replay_path)) if os.path.exists(replay_path) else {}
        replay = {"trace": rel(trace_path), "trace_sha256": sha256_file(trace_path),
                  "trace_lines": rr.get("trace_lines"), "checked": rr.get("checked"), "stride": rr.get("stride"),
                  "mode": rr.get("mode"), "passed": bool(rr.get("passed")), "mismatches": len(rr.get("mismatches", []))}

    by_id = {c["claim_id"]: c for c in claims}
    reasons = []
    no_evidence = evidence_missing(compute)
    if not compute.get("all_steps_ok") and not no_evidence:
        reasons.append("a pipeline step failed or did not run")
    if replay is not None and not replay["passed"]:
        reasons.append("replay did not reproduce the trace")
    missing = [c for c in gated if by_id.get(c, {}).get("status", "no_data") == "no_data"]
    failed = [c for c in gated if by_id.get(c, {}).get("status") == "fail"]
    if failed:
        reasons.append(f"gated claim(s) failed: {', '.join(failed)}")
    if reasons:
        outcome = "refuse"
    elif no_evidence:
        outcome, reasons = "request_evidence", ["cached inputs missing or not pinned (fetch exited 3); nothing was evaluated"]
    elif missing:
        outcome, reasons = "request_evidence", [f"no data for gated claim(s): {', '.join(missing)}"]
    else:
        outcome, reasons = "act", [f"all gated claims passed ({', '.join(gated)}); steps ok"
                                   + ("; replay bit-exact" if replay else "")]

    data = {}
    if "cache" in paths and os.path.isdir(paths["cache"]):
        for f in sorted(os.listdir(paths["cache"])):
            if f.endswith((".npz", ".pt")):
                data[rel(os.path.join(paths["cache"], f))] = sha256_content(os.path.join(paths["cache"], f))
    for k in ("tables", "manifest", "expected", "runs"):
        if k in paths and os.path.isfile(paths[k]):
            data[rel(paths[k])] = sha256_file(paths[k])
        elif k in paths and os.path.isdir(paths[k]):
            data.update(hash_tree(paths[k]))

    section = {
        "profile": name, "description": cfg.get("description", ""), "scope": cfg.get("scope", ""),
        "config": rel(os.path.abspath(a.config)), "config_sha256": sha256_file(a.config),
        "compute": {k: compute.get(k) for k in ("finished_utc", "wall_time_s", "peak_rss_mb", "threads",
                                                "cpu_count", "all_steps_ok")},
        "evidence_missing": no_evidence,
        "inputs": data, "claims": claims, "hypothesis_verdict": report.get("verdict"), "replay": replay,
        "artifacts": hash_tree(results),
        "gate": {"outcome": outcome, "gated_claims": gated, "reasons": reasons},
    }

    receipt = json.load(open(a.out)) if os.path.exists(a.out) else {}
    lock = os.path.join(ROOT, "requirements.lock")
    receipt.update({
        "schema": SCHEMA, "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": "BindBeam: re-aiming zero-shot classifiers in multimodal binding spaces",
        "repository": git_info(),
        "environment": {"lockfile": rel(lock), "lockfile_sha256": sha256_file(lock) if os.path.exists(lock) else None,
                        "python": platform.python_version(), "platform": platform.platform(), "device": "cpu",
                        "compute_record": "experiments/compute.json"},
    })
    receipt.setdefault("profiles", {})[name] = section
    json.dump(receipt, open(a.out, "w"), indent=1)
    print(f"receipt [{name}]: gate = {outcome} ({'; '.join(reasons)}) -> {rel(a.out)}")


if __name__ == "__main__":
    main()
