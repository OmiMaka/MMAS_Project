"""One code path for every prediction the experiments make, plus the deterministic trace.

`scripts/run_experiments.py` computes each result through `predict_part`, saves the prediction vector and
appends one line to `trace.jsonl`. `scripts/replay.py` reads the trace and calls the same `predict_part`
again, so a replay re-executes exactly the code that produced the numbers.

A trace line holds:
  stage            "evaluate" | "F3" | "F4"
  run, key, tag    e.g. "esc50/imagebind", "EM-WO+P | T", "IR50|1"
  input_sha256     SHA-256 of the exact inputs (embedding subset, anchor matrix, labels used for scoring)
  pred_sha256      SHA-256 of the int32 prediction vector
  top1, mrec       the metrics written to the result file
  seconds          wall time of the fit (informational; never compared by replay)
Nothing in this module reads labels except `score`, which is only called after prediction.
"""
import hashlib
import json
import os

import numpy as np

from . import __version__
from .anchors import build_anchors
from .data import subset
from .geometry import (ALPHA, EPS, GAMMA, K_NN, METHODS, TAU_DECIDE, TAU_ZS, fit, propagate, sinkhorn,
                       softmax, wo_scores)
from .metrics import mean_recall, top1

SETTINGS = {"epsilon": EPS, "gamma": GAMMA, "knn_k": K_NN, "alpha": ALPHA,
            "tau_decide": TAU_DECIDE, "tau_zs": TAU_ZS}


# ------------------------------------------------------------------ hashing
def sha256_array(*arrays):
    """Hash of dtype, shape and bytes of each array, in order (independent of file container)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_content(path):
    """For .npz files the zip container stores timestamps, so hash the arrays instead; other files by bytes."""
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=False)
        h = hashlib.sha256()
        for k in sorted(d.files):
            h.update(k.encode())
            h.update(sha256_array(d[k]).encode())
        return h.hexdigest()
    return sha256_file(path)


def settings_sha256():
    return hashlib.sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ the parts
F4_KEYS = ("F4 | cosine | B",
           "F4 | WO inductive A->B", "F4 | WO transductive B", "F4 | WO+P transductive B",
           "F4 | EM-WO inductive A->B", "F4 | EM-WO transductive B", "F4 | EM-WO+P transductive B")


def _halves(n, seed):
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def _transductive_wo(Z, S0, prior, smooth):
    M, Wi = fit(Z, S0, prior)
    L = wo_scores(Z, M, Wi)
    if not smooth:
        return L.argmax(1)
    Q0 = sinkhorn(L / L.std(), TAU_DECIDE) if prior == "balanced" else softmax(L / L.std() / TAU_DECIDE)
    return propagate(Z, Q0, Wi).argmax(1)


def predict_part(bundle, stage, key, tag, anchors=None):
    """Returns (pred int32, y used for scoring, input_sha256). `anchors` may be passed to avoid rebuilding them."""
    cond, seed = tag.split("|")
    seed = None if seed == "None" else int(seed)
    if stage in ("evaluate", "F3"):
        anchors = anchors or build_anchors(bundle, controls=(stage == "F3"))
        parts = key.split(" | ")
        method, anchor = parts[-2], parts[-1]
        ix = subset(bundle.y, cond, seed)
        Z, y, A = bundle.Z[ix], bundle.y[ix], anchors[anchor]
        pred = METHODS[method](Z, Z @ A.T)
        return pred.astype(np.int32), y, sha256_array(Z, A, y)
    if stage == "F4":
        a_ix, b_ix = _halves(len(bundle.y), seed)
        Za, Zb, yb = bundle.Z[a_ix], bundle.Z[b_ix], bundle.y[b_ix]
        Sa, Sb = Za @ bundle.T.T, Zb @ bundle.T.T
        if key == "F4 | cosine | B":
            pred = Sb.argmax(1)
        else:
            body = key.split(" | ")[1]                       # e.g. "EM-WO+P transductive B"
            prior = "em" if body.startswith("EM-") else "balanced"
            if "inductive" in body:
                M, Wi = fit(Za, Sa, prior)
                pred = wo_scores(Zb, M, Wi).argmax(1)
            else:
                pred = _transductive_wo(Zb, Sb, prior, smooth="+P" in body)
        return pred.astype(np.int32), yb, sha256_array(Za, Zb, bundle.T, yb)
    raise ValueError(stage)


def score(pred, y):
    return {"top1": top1(pred, y), "mrec": mean_recall(pred, y)}


# ------------------------------------------------------------------ trace and saved predictions
class Recorder:
    """Appends trace lines and keeps the prediction vectors of one result file in a .npz next to it."""

    def __init__(self, results_dir, prefix, run):
        self.trace_path = os.path.join(results_dir, "trace.jsonl")
        pdir = os.path.join(results_dir, "predictions")
        os.makedirs(pdir, exist_ok=True)
        self.pred_path = os.path.join(pdir, f"{prefix}_{run.replace('/', '_')}.npz")
        self.preds = dict(np.load(self.pred_path)) if os.path.exists(self.pred_path) else {}

    def record(self, entry, pred):
        self.preds[f"{entry['key']}||{entry['tag']}"] = pred
        tmp = self.pred_path[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, **self.preds)
        os.replace(tmp, self.pred_path)
        entry = dict(entry, pred_sha256=sha256_array(pred), code_version=__version__,
                     settings_sha256=settings_sha256(), predictions=os.path.basename(self.pred_path))
        with open(self.trace_path, "a") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry


def read_trace(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
