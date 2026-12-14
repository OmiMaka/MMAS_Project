#!/usr/bin/env python
"""Deterministic replay of a trace written by scripts/run_experiments.py.

  python scripts/replay.py experiments/smoke/trace.jsonl --runs configs/runs_synthetic.json --cache cache_smoke
  python scripts/replay.py experiments/cpu/trace.jsonl --stride 7      # re-execute every 7th fit only
  python scripts/replay.py experiments/cpu/trace.jsonl --offline       # no refit: saved predictions only

For every trace line (or every --stride-th line) the replay
  1. re-executes the same fit through mmas.pipeline.predict_part (unless --offline),
  2. checks the input hash, the prediction hash and both metrics against the trace,
  3. checks that the prediction vector saved in predictions/*.npz has the traced hash,
  4. recomputes the metrics from the saved predictions and the labels.
It exits 1 on any mismatch and writes replay_report.json next to the trace.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmas import data as D                                              # noqa: E402
from mmas.anchors import build_anchors                                  # noqa: E402
from mmas.data import subset                                            # noqa: E402
from mmas.pipeline import (_halves, predict_part, read_trace, score,   # noqa: E402
                           settings_sha256, sha256_array)


def labels_for(bundle, entry):
    cond, seed = entry["tag"].split("|")
    seed = None if seed == "None" else int(seed)
    if entry["stage"] == "F4":
        return bundle.y[_halves(len(bundle.y), seed)[1]]
    return bundle.y[subset(bundle.y, cond, seed)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--runs", default=os.path.join(ROOT, "configs", "runs.json"))
    p.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    p.add_argument("--stride", type=int, default=1, help="replay every n-th trace line (1 = all)")
    p.add_argument("--offline", action="store_true", help="check saved predictions only, no refitting")
    a = p.parse_args()

    trace = read_trace(a.trace)
    tdir = os.path.dirname(os.path.abspath(a.trace))
    runs = {f"{r['dataset']}/{r['encoder']}": r for r in D.load_runs_config(a.runs)}
    by_run = defaultdict(list)
    for i, e in enumerate(trace):
        if i % a.stride == 0:
            by_run[e["run"]].append(e)

    problems, checked, t0 = [], 0, time.time()
    if any(e["settings_sha256"] != settings_sha256() for e in trace):
        problems.append("settings differ between the trace and mmas/geometry.py")
    for run, entries in sorted(by_run.items()):
        b = D.load_run(runs[run], a.cache) if run in runs else None
        if b is None:
            problems.append(f"{run}: bundle not found in {a.cache}")
            continue
        anchors = {"evaluate": build_anchors(b), "F3": build_anchors(b, controls=True), "F4": None}
        saved = {}
        for e in entries:
            where = f"{run} {e['stage']} {e['key']} {e['tag']}"
            if e["predictions"] not in saved:
                saved[e["predictions"]] = np.load(os.path.join(tdir, "predictions", e["predictions"]))
            pk = f"{e['key']}||{e['tag']}"
            if pk not in saved[e["predictions"]].files:
                problems.append(f"{where}: saved prediction missing")
                continue
            pred_saved = saved[e["predictions"]][pk]
            if sha256_array(pred_saved) != e["pred_sha256"]:
                problems.append(f"{where}: saved prediction does not match the traced hash")
            y = labels_for(b, e)
            if score(pred_saved, y) != {"top1": e["top1"], "mrec": e["mrec"]}:
                problems.append(f"{where}: metrics from saved predictions differ from the trace")
            if not a.offline:
                pred, y2, h = predict_part(b, e["stage"], e["key"], e["tag"], anchors[e["stage"]])
                if h != e["input_sha256"]:
                    problems.append(f"{where}: input hash differs")
                if sha256_array(pred) != e["pred_sha256"]:
                    diff = int(np.sum(pred != pred_saved))
                    problems.append(f"{where}: re-executed prediction differs on {diff} of {len(pred)} inputs")
                if score(pred, y2) != {"top1": e["top1"], "mrec": e["mrec"]}:
                    problems.append(f"{where}: re-executed metrics differ")
            checked += 1

    mode = "offline (saved predictions)" if a.offline else "re-executed"
    report = {"trace": os.path.relpath(a.trace, ROOT), "trace_lines": len(trace), "checked": checked,
              "stride": a.stride, "mode": mode, "mismatches": problems, "passed": not problems and checked > 0}
    # no wall time in the report: re-running the replay must rewrite identical bytes (timing is in compute.json)
    json.dump(report, open(os.path.join(tdir, "replay_report.json"), "w"), indent=1)
    print(f"replay ({mode}): {checked} of {len(trace)} trace lines checked, {len(problems)} mismatch(es), "
          f"{time.time() - t0:.1f} s")
    for msg in problems[:20]:
        print("  MISMATCH", msg)
    print("REPLAY " + ("PASSED" if report["passed"] else "FAILED"))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
