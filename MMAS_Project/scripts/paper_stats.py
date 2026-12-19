#!/usr/bin/env python
"""Recompute every aggregate the report quotes from the cached per-run results, and cross-check the tables.

  python scripts/paper_stats.py                       # artifacts/paper -> experiments/tables/paper_stats.json
  python scripts/run_config.py config/tables.yaml     # same, plus compute record, receipt and validation

Each claim below is a group of checks; a check compares a number recomputed here with the number written in the
report (artifacts/paper/expected.json holds nothing but those quoted numbers). Means of rounded table entries can
differ from the true mean by up to 0.05 and the report rounds again, so means use a 0.1 tolerance, differences of
two entries 0.15, and p-values from rounded deltas are compared as decisions at alpha = 0.05.
Claim X (cross-table consistency) lists cells that differ between two tables of the paper; it is informational.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEVELS = ("x1", "x10", "x50")
CLAIMS = {
    "T1": ("Balanced: BindBeam-Bal improves 20 of 21 encoder-benchmark pairs, +4.0 on average (+6.2 emergent, +3.1 direct).",
           "recompute Fig. 3 gains and means from balanced_pairs.csv", "statistical"),
    "T2": ("Imbalance, template anchors: the Table 1 means and runs-below-cosine counts.",
           "recompute from template_runs.csv (16 runs, 3 groups)", "deterministic"),
    "T3": ("At 50x BindBeam leads TransCLIP 11-5 and ties TransCLIP+EM 9-6-1 (Wilcoxon p = 0.42).",
           "recompute W-L-T, sign and Wilcoxon tests from delta50_template.csv; deltas agree with the per-run results in artifacts/paper/", "statistical"),
    "T4": ("LLM anchors: BindBeam is the only method never below cosine at 50x; 51 of 60 per-run comparisons favour it.",
           "recompute Table 2 from delta_llm.csv; deltas agree with the per-run results in artifacts/paper/", "statistical"),
    "T5": ("Ablation: re-estimated centres give the balanced gain, the full covariance the 50x gain, whitening the graph +0.4.",
           "recompute the steps quoted in the text from ablation.csv", "deterministic"),
    "T6": ("Anchors written by four open LLMs: +5.4 to +8.0 for cosine, BindBeam +3.1 to +4.0 on top of every writer.",
           "recompute from writers.csv", "deterministic"),
    "T7": ("Supplementary bound (not in the 6-page report): balanced pseudo-labels put at most 0.71-0.73 (10x) / 0.56-0.59 (50x) of the mass on true classes.",
           "evaluate the bound for C in {10, 50, 309, 1000} and C = 2", "deterministic"),
    "X": ("Cross-table consistency of the paper's per-run numbers (informational).",
          "compare the same cell where two tables report it", "deterministic"),
}


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def num(s):
    return float(str(s).replace("+", "").replace("<", ""))


class Checks:
    def __init__(self):
        self.items = defaultdict(list)

    def close(self, claim, what, got, want, tol):
        ok = abs(got - want) <= tol + 1e-9
        self.items[claim].append({"run": what, "ok": bool(ok), "detail": f"recomputed {got:.3f}, report {want} (tol {tol})"})

    def equal(self, claim, what, got, want):
        self.items[claim].append({"run": what, "ok": got == want, "detail": f"recomputed {got}, report {want}"})

    def pval(self, claim, what, got, want, exact=False):
        """want: float or '<0.001'. Tests on 0.1-rounded per-run deltas cannot reproduce the report's p-values
        (computed on unrounded deltas) digit for digit, so by default the check is the decision at alpha = 0.05.
        exact=True (tests on counts, e.g. the sign test) also requires the value itself to match."""
        w = float(want[1:]) / 2 if isinstance(want, str) else want
        ok = (got < 0.05) == (w < 0.05)
        if exact:
            ok = ok and (got < float(want[1:]) if isinstance(want, str) else abs(got - want) <= max(0.006, 0.06 * want))
        self.items[claim].append({"run": what, "ok": bool(ok),
                                  "detail": f"recomputed p = {got:.4g}, report {want} ({'value' if exact else 'decision at 0.05'})"})

    def wlt(self, claim, what, got, want):
        """Wins-losses-ties from rounded entries: a tie in the table may be a small win or loss in the report."""
        gw, gl, gt = map(int, got.split("-"))
        ww, wl, wt = map(int, want.split("-"))
        ok = gw <= ww <= gw + gt and gl <= wl <= gl + gt and gw + gl + gt == ww + wl + wt
        self.items[claim].append({"run": what, "ok": ok, "detail": f"recomputed {got}, report {want}"})


def wlt(d):
    d = np.round(np.asarray(d, float), 1)
    return f"{int((d > 0).sum())}-{int((d < 0).sum())}-{int((d == 0).sum())}"


def tests(d):
    d = np.round(np.asarray(d, float), 1)
    w, l = int((d > 0).sum()), int((d < 0).sum())
    sign = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
    wil = wilcoxon(d[d != 0]).pvalue if (d != 0).sum() else 1.0
    return float(sign), float(wil)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=os.path.join(ROOT, "artifacts", "paper"))
    ap.add_argument("--expected", default=os.path.join(ROOT, "artifacts", "paper", "expected.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "tables"))
    a = ap.parse_args()
    E = json.load(open(a.expected))
    K = Checks()
    T = lambda f: rows(os.path.join(a.tables, f))            # noqa: E731

    # ------------------------------------------------------------ T1: the 21 balanced pairs
    bp = T("balanced_pairs.csv")
    for r in bp:
        if r["cosine"]:
            K.close("T1", f"Fig.3 {r['dataset']}/{r['encoder']}", num(r["cw_bal"]) - num(r["cosine"]), num(r["gain_fig3"]), 0.15)
    g = np.array([num(r["gain_fig3"]) for r in bp])
    em = np.array([r["emergent"] == "1" for r in bp])
    sub = np.array([r["dataset"] not in ("esc10", "audioset") for r in bp])
    e1 = E["T1"]
    K.equal("T1", "pairs improved", f"{int((g > 0).sum())} of {len(g)}", e1["improved"])
    K.close("T1", "mean gain, 21 pairs", g.mean(), e1["mean_gain"], 0.1)
    K.close("T1", "mean gain, emergent", g[em].mean(), e1["emergent_mean"], 0.1)
    K.equal("T1", "n emergent / direct", f"{em.sum()}/{(~em).sum()}", e1["n_emergent_direct"])
    K.close("T1", "mean gain, direct", g[~em].mean(), e1["direct_mean"], 0.1)
    K.close("T1", "emergent without ESC-10, AudioSet", g[em & sub].mean(), e1["emergent_mean_sub"], 0.1)
    K.close("T1", "direct without ESC-10, AudioSet", g[~em & sub].mean(), e1["direct_mean_sub"], 0.1)
    K.pval("T1", "sign test, 20 of 21", binomtest(int((g > 0).sum()), len(g), 0.5).pvalue, e1["sign_p"], exact=True)
    single = [r for r in bp if r["metric"] == "top1"]
    red = np.mean([(num(r["cw_bal"]) - num(r["cosine"])) / (100 - num(r["cosine"])) for r in single])
    K.close("T1", "share of cosine errors removed, 19 single-label pairs", 100 * red, e1["errors_removed_pct"], 1.0)

    # ------------------------------------------------------------ T2: imbalance means (Table 2, Table 10)
    tr = [r for r in T("template_runs.csv") if r["group"] != "thermal"]
    acc = defaultdict(dict)                                  # acc[method][(group, ds, enc)] = [x1, x10, x50]
    for r in tr:
        acc[r["method"]][(r["group"], r["dataset"], r["encoder"])] = [num(r[l]) for l in LEVELS]
    for m, want in E["T2"]["mean16"].items():
        got = np.mean(list(acc[m].values()), axis=0)
        for i, l in enumerate(LEVELS):
            K.close("T2", f"Table 2 {m} {l}", got[i], want[i], 0.1)
    for grp, by_m in E["T2"]["groups"].items():
        for m, want in by_m.items():
            got = np.mean([v for k, v in acc[m].items() if k[0] == grp], axis=0)
            for i, l in enumerate(LEVELS):
                K.close("T2", f"Table 10 {grp} {m} {l}", got[i], want[i], 0.1)
    cos = acc["cosine"]
    for m, want in E["T2"]["below_cosine_x50"].items():
        K.equal("T2", f"{m} runs below cosine at 50x", sum(acc[m][k][2] < cos[k][2] for k in cos), want)
    K.equal("T2", "CW-Bal runs below cosine at 10x", sum(acc["CW-Bal"][k][1] < cos[k][1] for k in cos),
            E["T2"]["cwbal_below_x10"])
    d50 = [acc["CW-Bal"][k][2] - cos[k][2] for k in cos]
    K.close("T2", "CW-Bal mean loss at 50x", float(np.mean(d50)), E["T2"]["cwbal_mean_loss_x50"], 0.1)
    K.close("T2", "CW-Bal worst loss at 50x (ESC-50, CLAP; text says 'by 30')", min(d50), E["T2"]["cwbal_worst_loss_x50"], 0.5)
    tc = acc["TransCLIP"]
    for i, l in enumerate(LEVELS):
        K.wlt("T2", f"CW-EM vs TransCLIP wins-losses {l}", wlt([acc["CW-EM"][k][i] - tc[k][i] for k in tc]),
                E["T2"]["cwem_vs_transclip_wlt"][l])
    mean = lambda m, i: float(np.mean([v[i] for v in acc[m].values()]))           # noqa: E731
    K.close("T2", "cost of not knowing sizes (CW-Bal - CW-EM, 1x)", mean("CW-Bal", 0) - mean("CW-EM", 0), E["T2"]["cost_unknown"], 0.1)
    K.close("T2", "cost of assuming equal (CW-EM - CW-Bal, 50x)", mean("CW-EM", 2) - mean("CW-Bal", 2), E["T2"]["cost_equal"], 0.1)

    # ------------------------------------------------------------ T3: Table 20
    t20 = T("delta50_template.csv")
    for vs, want in E["T3"].items():
        rs = [r for r in t20 if r["vs"] == vs]
        d = [num(r["delta"]) for r in rs]
        sign, wil = tests(d)
        K.wlt("T3", f"vs {vs} W-L-T", wlt(d), want["wlt"])
        K.pval("T3", f"vs {vs} sign test", sign, want["sign_p"], exact=True)
        K.pval("T3", f"vs {vs} Wilcoxon", wil, want["wilcoxon_p"])
        if "mean" in want:
            K.close("T3", f"vs {vs} mean delta", float(np.mean(d)), want["mean"], 0.1)
        fav = sum(1 for r in rs if r["holm_significant"] == "1" and num(r["delta"]) > 0)
        ag = sum(1 for r in rs if r["holm_significant"] == "1" and num(r["delta"]) < 0)
        K.equal("T3", f"vs {vs} Holm-significant for/against", f"{fav}/{ag}", want["holm_for_against"])
        if vs in ("TransCLIP",):
            for r in rs:
                k = next(k for k in acc["CW-EM"] if (k[1], k[2]) == (r["dataset"], r["encoder"]))
                K.close("T3", f"Tab.20 vs Tabs.11-13 {r['dataset']}/{r['encoder']}",
                        acc["CW-EM"][k][2] - acc["TransCLIP"][k][2], num(r["delta"]), 0.15)

    # ------------------------------------------------------------ T4: LLM anchors (Tables 17-19)
    t19 = [r for r in T("delta_llm.csv") if r["level"] != "natural"]
    lvl = {"x1": "1", "x10": "10", "x50": "50"}
    tot_for = tot_against = 0
    for vs, by_l in E["T4"]["table17"].items():
        for l, want in by_l.items():
            d = [num(r["delta"]) for r in t19 if r["vs"] == vs and r["level"] == lvl[l]]
            K.wlt("T4", f"LLM vs {vs} {l} W-L-T", wlt(d), want["wlt"])
            K.close("T4", f"LLM vs {vs} {l} mean delta", float(np.mean(d)), want["mean"], 0.1)
            K.pval("T4", f"LLM vs {vs} {l} Wilcoxon", tests(d)[1], want["wilcoxon_p"])
            rs = [r for r in t19 if r["vs"] == vs and r["level"] == lvl[l]]
            fav = sum(1 for r in rs if r["holm_significant"] == "1" and num(r["delta"]) > 0)
            ag = sum(1 for r in rs if r["holm_significant"] == "1" and num(r["delta"]) < 0)
            K.equal("T4", f"LLM vs {vs} {l} Holm for/against", f"{fav}/{ag}", want["holm"])
            if l == "x50":
                tot_for, tot_against = tot_for + fav, tot_against + ag
    K.equal("T4", "50x: per-run comparisons significant for/against", f"{tot_for}/{tot_against}", E["T4"]["sig_50x"])
    lr = T("llm_runs.csv")
    D = {(r["dataset"], r["encoder"], r["level"], r["method"]): num(r["top1"]) for r in lr if r["anchors"] == "D"}
    for r in t19:
        if r["vs"] == "cosine":
            k = (r["dataset"], r["encoder"], r["level"])
            K.close("T4", f"Tab.19 vs Tab.18 {'/'.join(k)}", D[k + ("CW-EM",)] - D[k + ("cosine",)], num(r["delta"]), 0.15)

    # ------------------------------------------------------------ T5: ablation (Table 4)
    ab = {(r["sigma"], r["graph"], r["prior"]): [num(r[l]) for l in LEVELS] for r in T("ablation.csv")}
    e5 = E["T5"]
    K.close("T5", "EM: centres step at 1x", ab[("I", "none", "em")][0] - ab[("none", "none", "em")][0], e5["centres_x1"], 0.1)
    K.close("T5", "EM: centres step at 50x", ab[("I", "none", "em")][2] - ab[("none", "none", "em")][2], e5["centres_x50"], 0.1)
    for i, l in enumerate(LEVELS):
        K.close("T5", f"EM: full minus diagonal {l}", ab[("full", "none", "em")][i] - ab[("diag", "none", "em")][i], e5["full_minus_diag"][i], 0.1)
    K.close("T5", "EM: full covariance over the EM prior at 50x", ab[("full", "none", "em")][2] - ab[("none", "none", "em")][2], e5["full_over_prior_x50"], 0.1)
    K.close("T5", "EM: whitened minus raw graph at 50x", ab[("full", "whitened", "em")][2] - ab[("full", "raw", "em")][2], e5["whiten_graph_x50"], 0.1)
    K.close("T5", "equal sizes: pseudo-labels alone at 50x vs cosine", ab[("none", "none", "equal")][2] - e5["cosine"][2], e5["equal_first_row_x50"], 0.1)
    for name, key, i, want in (("CW-Bal 1x", "equal", 0, e5["total_bal_x1"]), ("CW-Bal 50x", "equal", 2, e5["total_bal_x50"]),
                               ("CW-EM 1x", "em", 0, e5["total_em_x1"]), ("CW-EM 50x", "em", 2, e5["total_em_x50"])):
        K.close("T5", f"total over cosine, {name}", ab[("full", "whitened", key)][i] - e5["cosine"][i], want, 0.15)

    # ------------------------------------------------------------ T6: writers (Table 16)
    wr = T("writers.csv")
    base = next(r for r in wr if r["writer"] == "templates")
    full = [r for r in wr if r["complete"] == "1" and r["writer"] != "templates"]
    gain_cos = [num(r["cos_x1"]) - num(base["cos_x1"]) for r in full]
    gain_em = [num(r["em_x1"]) - num(r["cos_x1"]) for r in full]
    gain_em50 = [num(r["em_x50"]) - num(r["cos_x50"]) for r in full]
    e6 = E["T6"]
    K.close("T6", "writers: smallest cosine gain", min(gain_cos), e6["cos_gain"][0], 0.1)
    K.close("T6", "writers: largest cosine gain", max(gain_cos), e6["cos_gain"][1], 0.1)
    K.close("T6", "writers: smallest BindBeam gain on top", min(gain_em), e6["em_on_top"][0], 0.1)
    K.close("T6", "writers: largest BindBeam gain on top", max(gain_em), e6["em_on_top"][1], 0.1)
    K.close("T6", "writers: BindBeam gain on top at 50x (mean)", float(np.mean(gain_em50)), e6["em_on_top_x50"], 0.3)
    sds = [num(r[c]) for r in full for c in r if c.endswith("_sd") and r[c]]
    K.close("T6", "writers: largest s.d. over generations", max(sds), e6["max_sd"], 0.1)
    best = max(full, key=lambda r: num(r["em_x1"]))
    K.equal("T6", "best writer", best["writer"], e6["best_writer"])
    K.close("T6", "best writer over template cosine", num(best["em_x1"]) - num(base["cos_x1"]), e6["best_over_template_cosine"], 0.1)

    # ------------------------------------------------------------ T7: Proposition 1
    def bound(C, rho):
        n = rho ** (-np.arange(C) / (C - 1))
        p = n / n.sum()
        return float(np.minimum(p, 1.0 / C).sum())
    for rho, (lo, hi) in ((10, E["T7"]["rho10"]), (50, E["T7"]["rho50"])):
        vals = [bound(C, rho) for C in (10, 50, 309, 1000)]
        K.close("T7", f"bound, rho={rho}, min over C", min(vals), lo, 0.006)
        K.close("T7", f"bound, rho={rho}, max over C", max(vals), hi, 0.006)
    K.close("T7", "bound, C=2, rho=50", bound(2, 50), E["T7"]["C2_rho50"], 0.006)

    # ------------------------------------------------------------ X: cross-table consistency (informational)
    allrows = T("template_runs.csv")
    tmpl = {(r["dataset"], r["encoder"], r["method"]): [num(r[l]) for l in LEVELS] for r in allrows}
    Tt = {(r["dataset"], r["encoder"], r["level"], r["method"]): num(r["top1"]) for r in lr if r["anchors"] == "T"}
    for (ds, enc, l, m), v in sorted(Tt.items()):
        if (ds, enc, m) in tmpl and l in ("1", "10", "50"):
            ref = tmpl[(ds, enc, m)][("1", "10", "50").index(l)]
            K.items["X"].append({"run": f"{ds}/{enc} {m} {l}x", "ok": abs(ref - v) < 1e-9,
                                 "detail": f"Tabs.11-14 {ref} vs Tab.18 {v}"})

    status = {c: (all(i["ok"] for i in K.items[c]) if K.items[c] else None) for c in CLAIMS}
    gated = [c for c in CLAIMS if c != "X"]
    verdict = ("every recomputed statistic matches the report" if all(status[c] for c in gated)
               else "some report numbers do not follow from the per-run tables: " + ", ".join(c for c in gated if not status[c]))
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "paper_stats.json")
    json.dump({"status": status, "verdict": verdict, "checks": dict(K.items), "claims": CLAIMS}, open(out, "w"), indent=1)
    for c in CLAIMS:
        items = K.items[c]
        print(f"{c:3s} {'PASS' if status[c] else 'FAIL'}  ({sum(i['ok'] for i in items)}/{len(items)})  {CLAIMS[c][0]}")
        for i in items:
            if not i["ok"]:
                print(f"      NO  {i['run']}: {i['detail']}")
    print(f"\n{verdict}\nsaved {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
