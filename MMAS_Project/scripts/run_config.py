#!/usr/bin/env python
"""Run the pipeline described by a YAML config, record compute, and build the receipt.

  python scripts/run_config.py config/smoke.yaml            # synthetic, ~1 min, no downloads
  python scripts/run_config.py config/tables.yaml           # report statistics from cached per-run results, seconds
  python scripts/run_config.py config/cpu.yaml [--dry-run]  # full pipeline on cached embeddings

With `fresh: true` (smoke, tables) the results folder is emptied first, so every fit is recomputed; without it
(cpu) every step resumes from the results already on disk.
Each step calls one of the repository scripts with the paths from the config, in a fresh process, with the
BLAS thread count fixed by `threads:` (fixed threads make the floating-point sums, and so the trace, repeatable).
Afterwards it
  * writes one record for this profile into experiments/compute.json (wall time and peak memory per step),
  * builds this profile's section of experiments/receipt.json (scripts/make_receipt.py) and validates that section
    (scripts/validate_receipt.py --strict --profile <name>); validate all sections at the end of a reproduction,
  * exits non-zero if a step fails or a check listed in `expect_pass` did not pass.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root (MMAS_Project/)
EXPERIMENT_CMDS = {"diagnose", "evaluate", "failure", "calibrate", "report"}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")


def build_commands(cfg, paths):
    common = ["--runs", paths.get("runs"), "--cache", paths.get("cache"), "--results", paths["results"],
              "--policy", paths.get("policy")]
    out = []
    for step in cfg["steps"]:
        name, opts = (step, {}) if isinstance(step, str) else next(iter(step.items()))
        label = name + (f":{opts['split']}" if "split" in opts else "")
        if name == "synthesize":
            d = cfg["data"]
            cmd = ["scripts/make_synthetic.py", "--out", paths["cache"], "--C", str(d["classes"]),
                   "--D", str(d["dim"]), "--n", str(d["per_class"]), "--seed", str(d["seed"])]
        elif name == "fetch":
            cmd = ["scripts/fetch_cache.py", "--manifest", paths["manifest"], "--cache", paths["cache"]]
        elif name in EXPERIMENT_CMDS:
            extra = ["--split", opts["split"]] if "split" in opts else []
            if name == "calibrate" and "policy" in cfg:
                extra += ["--metric", cfg["policy"].get("calibrate_metric", "top1")]
            cmd = ["scripts/run_experiments.py", name, *common, *extra]
        elif name == "verify":
            cmd = ["verify.py", "--results", paths["results"], "--policy", paths["policy"]]
            if "expected" in paths:
                cmd += ["--expected", paths["expected"]]
        elif name == "replay":
            cmd = ["scripts/replay.py", os.path.join(paths["results"], "trace.jsonl"), "--runs", paths["runs"],
                   "--cache", paths["cache"], "--stride", str(opts.get("stride", 1))]
        elif name == "paper_stats":
            cmd = ["scripts/paper_stats.py", "--tables", paths["tables"], "--expected", paths["expected"],
                   "--out", paths["results"]]
        else:
            sys.exit(f"unknown step: {name}")
        out.append((label, cmd))
    return out


def run_step(cmd, env):
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, *cmd], cwd=ROOT, env=env)
    _, status, ru = os.wait4(proc.pid, 0)                # rusage of this child only
    proc.returncode = os.waitstatus_to_exitcode(status)
    peak_mb = ru.ru_maxrss / (1024.0 if sys.platform != "darwin" else 1024.0 ** 2)
    return proc.returncode, round(time.time() - t0, 2), round(peak_mb, 1)


def versions():
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "yaml"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    p.add_argument("--no-receipt", action="store_true", help="skip compute.json / receipt.json (used by tests)")
    a = p.parse_args()
    cfg_path = os.path.abspath(a.config)
    cfg = yaml.safe_load(open(cfg_path))
    paths = {k: os.path.join(ROOT, v) for k, v in cfg["paths"].items()}
    if cfg.get("fresh") and not a.dry_run and os.path.isdir(paths["results"]):
        shutil.rmtree(paths["results"])              # recompute everything instead of resuming
    os.makedirs(paths["results"], exist_ok=True)
    threads = str(cfg.get("threads", 1))
    env = dict(os.environ, PYTHONHASHSEED="0", **{v: threads for v in THREAD_VARS})

    commands = build_commands(cfg, paths)
    rel = lambda x: os.path.relpath(x, ROOT) if os.path.isabs(x) else x       # noqa: E731
    steps, t_start = [], time.time()
    for label, c in commands:
        print("$ python " + " ".join(rel(x) for x in c), flush=True)
        if a.dry_run:
            continue
        code, secs, peak = run_step(c, env)
        steps.append({"step": label, "command": "python " + " ".join(rel(x) for x in c), "exit_code": code,
                      "wall_time_s": secs, "peak_rss_mb": peak})
        if code != 0:
            print(f"[{cfg['name']}] step '{label}' failed with exit code {code}")
            break
    if a.dry_run:
        return

    total = round(time.time() - t_start, 2)
    record = {"profile": cfg["name"], "config": rel(cfg_path), "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "device": "cpu", "threads": int(threads), "cpu_count": os.cpu_count(),
              "platform": platform.platform(), "machine": platform.machine(), "versions": versions(),
              "wall_time_s": total, "peak_rss_mb": max((s["peak_rss_mb"] for s in steps), default=0.0),
              "steps": steps, "all_steps_ok": all(s["exit_code"] == 0 for s in steps) and len(steps) == len(commands)}

    report_path = os.path.join(paths["results"], cfg.get("report_file", "verify_report.json"))
    rep = json.load(open(report_path)) if os.path.exists(report_path) else {"status": {}}
    failed = [c for c in cfg.get("expect_pass", []) if not rep["status"].get(c)]
    record["expect_pass"] = cfg.get("expect_pass", [])
    record["expect_pass_failed"] = failed
    print(f"\n[{cfg['name']}] {len(steps)} step(s), {total:.1f} s, peak RSS {record['peak_rss_mb']:.0f} MB")
    print(f"[{cfg['name']}] expected to pass: {', '.join(cfg.get('expect_pass', []))}")
    print(f"[{cfg['name']}] " + ("all expected checks passed" if not failed else f"FAILED: {', '.join(failed)}"))

    ok = record["all_steps_ok"] and not failed
    if not a.no_receipt:
        comp_path = os.path.join(ROOT, "experiments", "compute.json")
        os.makedirs(os.path.dirname(comp_path), exist_ok=True)
        comp = json.load(open(comp_path)) if os.path.exists(comp_path) else {"profiles": {}}
        comp["profiles"][cfg["name"]] = record
        json.dump(comp, open(comp_path, "w"), indent=1)
        print(f"[{cfg['name']}] compute record -> experiments/compute.json")
        for c in (["scripts/make_receipt.py", "--config", cfg_path],
                  ["scripts/validate_receipt.py", "experiments/receipt.json", "--strict", "--profile", cfg["name"]]):
            print("$ python " + " ".join(rel(x) for x in c), flush=True)
            ok = subprocess.run([sys.executable, *c], cwd=ROOT, env=env).returncode == 0 and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
