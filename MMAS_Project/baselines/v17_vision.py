# Restored verbatim from the v17 Colab notebook (git history, commit 4723b56); only the imports changed.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""v17_vision.py - the Table-2 imbalance protocol on image and video (ImageNet-1k, Places365, Kinetics-400 subset),
with TransCLIP and ZLaP (authors' code) next to cosine, WO+P and EM-WO+P. Templates only (no LLM descriptions exist
for these class sets). Built on v16_baselines.py; same subsamples (llm_lib.skew_idx, seeds 0-2) and metric.

Memory-only changes so that TransCLIP fits a 15 GB T4 on 50k images x 1000 classes (results are unchanged):
* its two chunked loops (Gaussian likelihood, covariance update) use a chunk size set per dataset instead of a fixed 2500
  (2500 is kept whenever it fits, i.e. on every audio set);
* for N > 20,000 its 3-NN affinity is computed in row blocks instead of one dense N x N matrix (same neighbours, same weights)."""
import sys, numpy as np, torch
import baselines.v16_baselines as B

BIG_N = 20000
_ORIG_BAM = None

def _bam_chunked(query_features, support_features, num_samples, n_neighbors=3, block=4096):
    """Zero-shot case of TransCLIP's build_affinity_matrix, computed in row blocks."""
    assert support_features is None
    q = query_features; N = q.size(0); dev = q.device; cols, vals = [], []
    for s in range(0, N, block):
        A = q[s:s + block] @ q.T
        top = A.topk(n_neighbors + 1, -1, largest=True).indices[:, 1:]      # drop the first hit (the sample itself), as theirs
        cols.append(top); vals.append(A.gather(1, top)); del A
    cols = torch.cat(cols).flatten().cpu(); vals = torch.cat(vals).flatten()
    rows = torch.arange(N).unsqueeze(1).repeat(1, n_neighbors).flatten()
    return torch.sparse_coo_tensor(torch.stack([rows, cols]).to(dev), vals.to(dev), size=(N, N), device=dev)

def transclip_big(Z, y, T, repo, force_chunked=False):
    global _ORIG_BAM
    B._transclip_solver(repo)
    TC = sys.modules["TransCLIP_solver.TransCLIP"]; TCU = sys.modules["TransCLIP_solver.TransCLIP_utils"]
    assert hasattr(TCU, "CHUNK"), "run the clone cell first (it patches TransCLIP's fixed chunk size)"
    if _ORIG_BAM is None: _ORIG_BAM = TC.build_affinity_matrix
    K, d = T.shape
    TCU.CHUNK = int(max(32, min(2500, 1.0e9 / (K * d * 4))))               # ~1 GB per chunk of (chunk x K x d) floats
    TC.build_affinity_matrix = _bam_chunked if (force_chunked or len(Z) > BIG_N) else _ORIG_BAM
    return B.transclip(Z, y, T, repo)

def methods(tc_repo, zl_repo, zlap_impl="official"):
    M = B.methods(tc_repo, zl_repo, zlap_impl)
    M["TransCLIP"] = lambda Z, y, T: transclip_big(Z, y, T, tc_repo)
    return M

# Table 1 of the paper (balanced; cosine re-run and WO+P), used to confirm the bundles are the same ones
EXPECT = {("imagenet", "imagebind"): {"cosine | T": 77.53, "WO+P | T": 80.41}, ("places365", "imagebind"): {"cosine | T": 46.08, "WO+P | T": 47.91},
          ("kinetics400", "imagebind"): {"cosine | T": 52.88, "WO+P | T": 60.23}, ("imagenet", "languagebind"): {"cosine | T": 78.73, "WO+P | T": 80.79},
          ("places365", "languagebind"): {"cosine | T": 44.75, "WO+P | T": 47.15}, ("kinetics400", "languagebind"): {"cosine | T": 63.68, "WO+P | T": 66.98}}

import os, json, time
import mmas.geometry as L
from mmas.data import skew_idx as _skew_idx
L.skew_idx = _skew_idx

def run_one(name, bundle, out_path, M, seeds=(0, 1, 2), irs=(10, 50)):
    """Like v16_baselines.run_one, but saves after every single subsample, so a Colab disconnect loses at most one fit."""
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"run": name, "parts": {}, "seconds": {}}
    Z, y, names, anchors = B.load_run(bundle); T = anchors["T"]
    res.update({"zlap_impl": B.ZLAP_IMPL, "N": int(len(y)), "C": int(T.shape[0])})
    subsets = [("balanced", None)] + [(f"IR{ir}", s) for ir in irs for s in seeds]
    print(f"{name}: N={len(y):,} C={T.shape[0]}  smallest class at 50x keeps {max(1, int(round(np.bincount(y).min() / 50)))} sample(s)", flush=True)
    for m, f in M.items():
        key = f"{m} | T"; P = res["parts"].setdefault(key, {})
        for cond, seed in subsets:
            tag = f"{cond}|{seed}"
            if tag in P: continue
            ix = np.arange(len(y)) if seed is None else L.skew_idx(y, int(cond[2:]), seed)
            t0 = time.time(); p = f(Z[ix], y[ix], T); P[tag] = 100 * float(np.mean(p == y[ix]))
            res["seconds"][key] = res["seconds"].get(key, 0) + time.time() - t0
            if seed is None: np.save(out_path.replace(".json", f"_{m}_balanced_correct.npy"), p == y[ix])
            json.dump(res, open(out_path, "w"), indent=1)
        agg = {c: float(np.mean([v for t, v in P.items() if t.split("|")[0] == c])) for c in ("balanced", "IR10", "IR50")}
        print(f"  {name:24s} {key:16s} bal {agg['balanced']:6.2f}  IR10 {agg['IR10']:6.2f}  IR50 {agg['IR50']:6.2f}   {res['seconds'][key]:.0f}s", flush=True)
    return res

def summarize(paths):
    rows = []
    for p in paths:
        r = json.load(open(p)); ds, enc = r["run"].split("/")
        for key, P in r["parts"].items():
            m = key.split(" | ")[0]
            row = {"dataset": ds, "encoder": enc, "method": m, "anchors": "T"}
            for c in ("balanced", "IR10", "IR50"):
                v = [x for t, x in P.items() if t.split("|")[0] == c]; row[c] = round(float(np.mean(v)), 2) if v else None
                if c != "balanced": row[c + "_sd"] = round(float(np.std(v)), 2) if v else None
            row["seconds"] = round(r["seconds"].get(key, 0), 1); row["zlap_impl"] = r.get("zlap_impl"); rows.append(row)
    return rows
