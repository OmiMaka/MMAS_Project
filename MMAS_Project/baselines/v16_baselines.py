# Restored verbatim from the v17 Colab notebook (git history, commit 4723b56); only the imports and the bundle loader (now .pt or .npz) changed.
"""v16_baselines.py - TransCLIP (NeurIPS'24) and ZLaP (CVPR'24) on the SAME cached ImageBind / LanguageBind embeddings,
anchors, subsamples and metric as our Table 2, so the numbers drop straight into the paper.

* TransCLIP: the authors' own solver (github.com/MaxZanella/transduction-for-vlms @ 6a9e8f3), zero-shot mode, their defaults.
* ZLaP: the authors' own transductive code (github.com/vladan-stojnic/ZLaP @ 89ab14b), README setting k=5, gamma=5, alpha=0.3.
  Only their FAISS k-NN search is replaced by an exact torch top-k (same inner-product neighbours), because faiss-gpu does not
  pip-install on Colab. A line-by-line scipy port (zlap_port) is also run on ESC-50 as a cross-check.
* Ours (cosine, WO+P, EM-WO+P) from llm_lib, as a sanity check that this notebook reproduces the paper's numbers.
Anchors: T = the papers' templates; T+D = unit(T + mean of the LLM description embeddings), exactly as in v11 / Table 2.
Conditions: balanced, IR10 and IR50 with seeds 0, 1, 2 (llm_lib.skew_idx), mean over seeds.
Labels are used only for scoring (TransCLIP's solver also reads them to count the classes and print its own accuracy)."""
import os, sys, json, time, types, importlib, numpy as np, torch
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import mmas.geometry as L                       # same functions as the notebook's llm_lib (unit, wop, em_wop)
from mmas.data import skew_idx as _skew_idx
L.skew_idx = _skew_idx

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (0, 1, 2); IRS = (10, 50)
ZLAP_K, ZLAP_GAMMA, ZLAP_ALPHA = 5, 5.0, 0.3
ZLAP_IMPL = None

# ------------------------------------------------------------------ data
def load_run(bundle, text_cache=None):
    from mmas.data import load_bundle                       # reads .pt and .npz bundles (unit rows, float64)
    b = load_bundle(bundle)
    Z, T, y, names = b.Z, b.T, b.y, list(b.names); anchors = {"T": T}
    if text_cache and os.path.exists(text_cache):          # same construction as llm_lib.build_anchor_scores 'templates + LLM'
        TX = torch.load(text_cache, map_location="cpu", weights_only=False)
        pooled = []
        for c, n in enumerate(names):
            parts = [TX[s][n].double().numpy() for s in TX if n in TX[s] and len(TX[s][n])]
            pooled.append(L.unit(np.concatenate(parts)).mean(0) if parts else T[c])
        T_all = L.unit(np.stack([L.unit(p) for p in pooled])); anchors["T+D"] = L.unit(T + T_all)
    return Z, y, names, anchors

# ------------------------------------------------------------------ TransCLIP (authors' solver)
_TC = None
def _transclip_solver(repo):
    global _TC
    if _TC is None:
        if DEV == "cpu":                                   # local CPU test only: their code calls .cuda() unconditionally
            torch.Tensor.cuda = lambda self, *a, **k: self; torch.nn.Module.cuda = lambda self, *a, **k: self
        sys.path.insert(0, os.path.abspath(repo))
        mod = importlib.import_module("TransCLIP_solver.TransCLIP")
        # their cls_acc only prints accuracy; float() of a 1-element array fails on recent NumPy, so use .item()
        mod.cls_acc = lambda out, tgt, topk=1: 100.0 * (out.argmax(1) == tgt).float().mean().item()
        _TC = mod.TransCLIP_solver
    return _TC

def transclip(Z, y, T, repo="_TransCLIP"):
    solve = _transclip_solver(repo)
    q = torch.tensor(Z, dtype=torch.float32, device=DEV); lab = torch.tensor(y, device=DEV)
    P = torch.tensor(T.T.copy(), dtype=torch.float32, device=DEV)        # (d, K) as their API expects
    z, _ = solve(None, None, None, None, q, lab, P, verbose=False)
    return z.argmax(1).cpu().numpy()

# ------------------------------------------------------------------ ZLaP (authors' code, exact k-NN instead of FAISS)
_ZL = None
def _exact_knn(X, Q, k):
    """Same contract as ZLaP's search_faiss(X, Q, k): for each row of Q, the k rows of X with largest inner product."""
    Xt = torch.tensor(X, device=DEV); out_i, out_s = [], []
    for s in range(0, len(Q), 4096):
        S = torch.tensor(Q[s:s + 4096], device=DEV) @ Xt.T; v, i = S.topk(k, dim=1)
        out_i.append(i.cpu().numpy()); out_s.append(v.cpu().numpy())
    return np.concatenate(out_i).astype(np.int64), np.concatenate(out_s).astype(np.float32)

def _zlap_module(repo):
    global _ZL
    if _ZL is None:
        sys.modules.setdefault("faiss", types.ModuleType("faiss"))   # only used by search_faiss, which we replace
        sys.path.insert(0, os.path.abspath(repo))
        _ZL = importlib.import_module("zlap"); _ZL.search_faiss = _exact_knn
        import inspect, cupyx.scipy.sparse.linalg as cl
        if "tol" not in inspect.signature(cl.cg).parameters:          # newer CuPy renamed tol -> rtol
            _ZL.dfs_search = lambda Lm, Y, tol=1e-6, maxiter=50, cast_to_numpy=True: (
                (lambda o: o.get() if cast_to_numpy else o)(cl.cg(Lm, Y, rtol=tol, maxiter=maxiter)[0]))
    return _ZL

def zlap(Z, T, repo="_ZLaP", k=ZLAP_K, gamma=ZLAP_GAMMA, alpha=ZLAP_ALPHA):
    m = _zlap_module(repo)
    return m.do_transductive_lp(Z.astype(np.float32), T.astype(np.float32), k, gamma, alpha).argmax(1)

def zlap_port(Z, T, k=ZLAP_K, gamma=ZLAP_GAMMA, alpha=ZLAP_ALPHA):
    """Line-by-line scipy port of ZLaP's do_transductive_lp (used for the CPU test and as a cross-check)."""
    import scipy.sparse as sp; from scipy.sparse.linalg import cg
    X = Z.astype(np.float32); clf = T.astype(np.float32); C = len(clf)
    ki, si = _exact_knn(X, X, min(k, len(X))); kt, st = _exact_knn(clf, X, min(k, C))
    knn = np.concatenate([np.concatenate([ki + C, kt], 1)], 0); sim = np.concatenate([si, st], 1)
    knn = np.concatenate([-np.ones((C, knn.shape[1]), knn.dtype), knn]); sim = np.concatenate([np.zeros((C, sim.shape[1]), sim.dtype), sim])
    sim[sim < 0] = 0; mk = knn < C; sim[mk] = sim[mk] ** gamma
    N = len(knn); rows = np.repeat(np.arange(N), knn.shape[1]); kf = knn.ravel(); sf = sim.ravel(); v = kf != -1
    W = sp.csr_matrix((sf[v], (rows[v], kf[v])), shape=(N, N)); W = W + W.T
    W = W - sp.diags(W.diagonal(), 0); Sr = np.asarray(W.sum(1)).ravel(); Sr[Sr == 0] = 1
    Dm = sp.diags(1.0 / np.sqrt(Sr), 0); Lp = sp.eye(N) - alpha * (Dm @ W @ Dm)
    out = np.zeros((len(X), C))
    for c in range(C):
        Y = np.zeros(N); Y[c] = 1; out[:, c] = cg(Lp, Y, rtol=1e-6, atol=0.0, maxiter=50)[0][C:]
    return out.argmax(1)

# ------------------------------------------------------------------ evaluation
OURS = {"cosine": lambda Z, y, T: (Z @ T.T).argmax(1),
        "WO+P": lambda Z, y, T: L.wop(Z, Z @ T.T),
        "EM-WO+P": lambda Z, y, T: L.em_wop(Z, Z @ T.T)}

def methods(tc_repo, zl_repo, zlap_impl="official"):
    """zlap_impl='official' uses the authors' CuPy code; if it cannot run here, falls back to the scipy port and says so."""
    M = dict(OURS)
    M["TransCLIP"] = lambda Z, y, T: transclip(Z, y, T, tc_repo)
    if zlap_impl == "official":
        try:
            rng = np.random.default_rng(0); Zt = L.unit(rng.normal(size=(60, 16))); Tt = L.unit(rng.normal(size=(3, 16)))
            zlap(Zt, Tt, zl_repo)
        except Exception as e:
            print("official ZLaP could not run here (", repr(e)[:200], ") -> using the scipy port"); zlap_impl = "port"
    M["ZLaP"] = (lambda Z, y, T: zlap(Z, T, zl_repo)) if zlap_impl == "official" else (lambda Z, y, T: zlap_port(Z, T))
    global ZLAP_IMPL; ZLAP_IMPL = zlap_impl; print("ZLaP implementation:", zlap_impl)
    return M

def run_one(name, bundle, text_cache, out_path, M, keep_balanced_preds=True):
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"run": name, "top1": {}, "seconds": {}}
    Z, y, names, anchors = load_run(bundle, text_cache); res["zlap_impl"] = ZLAP_IMPL; res["anchors"] = list(anchors)
    subsets = [("balanced", None)] + [(f"IR{ir}", s) for ir in IRS for s in SEEDS]
    preds = {}
    for a, T in anchors.items():
        for m, f in M.items():
            key = f"{m} | {a}"
            if key in res["top1"]: continue
            acc = {}; t0 = time.time()
            for cond, seed in subsets:
                ix = np.arange(len(y)) if seed is None else L.skew_idx(y, int(cond[2:]), seed)
                p = f(Z[ix], y[ix], T); acc.setdefault(cond, []).append(100 * float(np.mean(p == y[ix])))
                if seed is None and keep_balanced_preds: preds[key] = (p == y[ix])
            res["top1"][key] = {c: float(np.mean(v)) for c, v in acc.items()}; res["seconds"][key] = time.time() - t0
            json.dump(res, open(out_path, "w"), indent=1)
            r = res["top1"][key]; print(f"  {name:20s} {key:22s} bal {r['balanced']:6.2f}  IR10 {r['IR10']:6.2f}  IR50 {r['IR50']:6.2f}   {res['seconds'][key]:.0f}s", flush=True)
    if preds: np.savez_compressed(out_path.replace(".json", "_balanced_correct.npz"), **{k.replace(" | ", "__"): v for k, v in preds.items()})
    return res

# numbers in the paper (Table 2), used to confirm this notebook reproduces them
EXPECT = {("esc50", "imagebind"): {"cosine | T": 68.30, "EM-WO+P | T": 70.50, "WO+P | T": 79.10, "EM-WO+P | T+D": 75.90},
          ("us8k", "imagebind"): {"cosine | T": 48.91, "EM-WO+P | T": 51.73, "WO+P | T": 53.73, "EM-WO+P | T+D": 67.37},
          ("vggsound", "imagebind"): {"cosine | T": 27.59, "EM-WO+P | T": 30.03, "WO+P | T": 32.24, "EM-WO+P | T+D": 31.42},
          ("us8k", "languagebind"): {"cosine | T": 80.18, "EM-WO+P | T": 83.20, "WO+P | T": 84.24, "EM-WO+P | T+D": 86.39}}
