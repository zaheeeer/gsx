"""Analysis of the synthetic study and LaTeX tables for the paper.

Reads results/synthetic/*.csv, writes
  results/synthetic/key_numbers.json   every number quoted in the paper text
  <paper>/floats/tables/tab_*.tex      tables built from the result files

Usage: python tools/make_tables.py --paper ../gsx_paper
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "synthetic")
PROXIES = ["strong", "medium", "weak", "hard"]
GAMMAS = [0.8, 0.9, 0.95]
FAMS = ["rc", "fo", "gsx_noroute", "gsx_nodrop", "gsx_noverify", "gsx"]
SHOWN = ["rc", "gsx_nodrop", "gsx_noverify", "gsx"]  # columns of the main table
FAM_TEX = {"rc": "RC", "fo": "FO", "gsx_noroute": "NoRoute", "gsx_nodrop": "NoDrop",
           "gsx_noverify": "NoVerify", "gsx": "GSX"}
BOUND_TEX = {"hoeffding": "Hoeffding", "hb": "Hoeffding--Bentkus", "eb": "Empirical Bernstein",
             "betting_tu": "Betting, time-uniform bets", "betting": "Betting, horizon bets"}
SEL_TEX = {"fixed_sequence": "Fixed sequence", "bonferroni": "Bonferroni"}


def paired_ci(x, y):
    """Mean of x - y and its 95% t-interval over paired trials."""
    d = np.asarray(x, float) - np.asarray(y, float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(d.size)
    h = stats.t.ppf(0.975, d.size - 1) * se if d.size > 1 else np.inf
    return m, m - h, m + h


def cp_upper(k, n, level=0.95):
    return 1.0 if k >= n else float(stats.beta.ppf(level, k + 1, n - k))


def fmt(m, s, nd=1):
    """Cost as a percentage of the oracle-only cost, mean and standard deviation."""
    return f"{100 * m:.{nd}f}\\,$\\pm$\\,{100 * s:.{nd}f}"


def extra_numbers(q, x, key):
    """Sequential calibration (E6) against fixed calibration sizes, and asymmetric targets (E7).
    Returns the LaTeX of the asymmetric-target table."""
    e1 = q[q.exp == "E1_main"]
    seq_rows = []
    for proxy in PROXIES:
        for g in GAMMAS:
            for fam in ["rc", "gsx_noverify", "gsx"]:
                sel = dict(proxy=proxy, family=fam)
                seq = x[(x.exp == "E6_seq") & np.isclose(x.gamma_p, g)]
                seq = seq[(seq.proxy == proxy) & (seq.family == fam)]
                fixed = {2000: e1[(e1.proxy == proxy) & np.isclose(e1.gamma, g) &
                                  (e1.family == fam)].cost_norm.mean()}
                for n in (1000, 4000):
                    f = x[(x.exp == "E6_fixed") & np.isclose(x.gamma_p, g) & (x.n == n)]
                    fixed[n] = f[(f.proxy == proxy) & (f.family == fam)].cost_norm.mean()
                best_n = min(fixed, key=fixed.get)
                seq_rows.append({**sel, "gamma": g, "seq": float(seq.cost_norm.mean()),
                                 "seq_sd": float(seq.cost_norm.std(ddof=1)),
                                 "n_used_median": float(seq.n_used.median()),
                                 "violations": int(seq.violated.sum()), "queries": int(len(seq)),
                                 "fixed": {str(k): float(v) for k, v in fixed.items()},
                                 "best_fixed": float(fixed[best_n]), "best_n": int(best_n)})
    d = pd.DataFrame(seq_rows)
    d["gap_best"] = d.seq - d.best_fixed
    d["gap_2000"] = d.seq - d.fixed.map(lambda f: f["2000"])
    key["E6"] = {"rows": seq_rows,
                 "gap_best_mean": {f: float(v) for f, v in d.groupby("family").gap_best.mean().items()},
                 "gap_best_max": float(d.gap_best.max()), "gap_best_min": float(d.gap_best.min()),
                 "gap_2000_mean": {f: float(v) for f, v in d.groupby("family").gap_2000.mean().items()},
                 "gap_2000_min": float(d.gap_2000.min()),
                 "within_1pt_of_best": int((d.gap_best <= 0.01).sum()), "cells": int(len(d)),
                 "below_best": int((d.gap_best < 0).sum()),
                 "violations": int(d.violations.sum()), "queries": int(d.queries.sum()),
                 "n_used_median_range": [float(d.n_used_median.min()), float(d.n_used_median.max())],
                 "fixed_violations": int(x[x.exp == "E6_fixed"].violated.sum()),
                 "fixed_queries": int((x.exp == "E6_fixed").sum())}
    a = x[x.exp == "E7_asym"]
    fams = ["rc", "gsx_nodrop", "gsx_noverify", "gsx"]
    lines, key["E7"] = [], {"cells": {}, "violations": int(a.violated.sum()),
                            "queries": int(len(a))}
    for gp, gr in ((0.95, 0.8), (0.8, 0.95)):
        for proxy in PROXIES:
            c = {f: a[(a.proxy == proxy) & np.isclose(a.gamma_p, gp) & np.isclose(a.gamma_r, gr) &
                      (a.family == f)].sort_values("trial") for f in fams}
            means = {f: c[f].cost_norm.mean() for f in fams}
            order = sorted(fams, key=lambda f: means[f])
            best, bold = order[0], True
            for f in order[1:]:
                _, lo, hi = paired_ci(c[best].cost_norm.values, c[f].cost_norm.values)
                if not hi < 0:
                    bold = False
            m, lo, hi = paired_ci(c["gsx"].cost_norm.values, c["rc"].cost_norm.values)
            key["E7"]["cells"][f"{proxy}_{gp}_{gr}"] = {
                **{f: float(means[f]) for f in fams},
                "sd": {f: float(c[f].cost_norm.std(ddof=1)) for f in fams},
                "gsx_minus_rc": [float(m), float(lo), float(hi)],
                "winner": best if bold else None}
            cells = []
            for f in fams:
                txt = f"{100 * means[f]:.1f}"
                cells.append(f"\\textbf{{{txt}}}" if (bold and f == best) else txt)
            first = f"{gp:.2f} / {gr:.2f}" if proxy == PROXIES[0] else ""
            lines.append(f"{first} & {proxy} & " + " & ".join(cells) + " \\\\")
        if gp == 0.95:
            lines.append("\\midrule")
    # Captions stay within two lines at the column width; the unit sits in the header, and
    # the settings (N, n, delta) are those of the protocol in Section 6.1.
    head = ("\\begin{table}[t]\n"
            "\\caption{Asymmetric targets, mean of 200 draws. Bold: significantly cheapest "
            "design (paired 95\\% $t$-interval).}\n\\label{tab:asym}\n"
            "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
            " & & \\multicolumn{4}{c}{Cost (\\% of oracle-only)} \\\\\n"
            "\\cmidrule(l){3-6}\n"
            "$\\gamma_P/\\gamma_R$ & Proxy & RC & NoDrop & NoVerify & GSX \\\\\n\\midrule\n")
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"


def load():
    q = pd.read_csv(os.path.join(RES, "queries.csv"))
    opt = pd.read_csv(os.path.join(RES, "optima.csv"))
    wl = pd.read_csv(os.path.join(RES, "workloads.csv"))
    emp = pd.read_csv(os.path.join(RES, "empirical.csv"))
    bnd = pd.read_csv(os.path.join(RES, "boundary.csv"))
    return q, opt, wl, emp, bnd


def cell(q, exp, **kw):
    s = q[q.exp == exp]
    for k, v in kw.items():
        s = s[np.isclose(s[k], v)] if isinstance(v, float) else s[s[k] == v]
    return s.sort_values("trial")


def main_table(q, opt, key):
    lines, viol_max, wins = [], [], []
    savings = {}
    for proxy in PROXIES:
        for gamma in GAMMAS:
            costs = {f: cell(q, "E1_main", proxy=proxy, gamma=gamma, family=f) for f in FAMS}
            means = {f: costs[f].cost_norm.mean() for f in FAMS}
            for f in FAMS:
                viol_max.append((costs[f].violated.mean(), proxy, gamma, f,
                                 int(costs[f].violated.sum())))
            order = sorted(FAMS, key=lambda f: means[f])
            best, bold = order[0], True
            for f in order[1:]:
                _, lo, hi = paired_ci(costs[best].cost_norm.values, costs[f].cost_norm.values)
                if not hi < 0:
                    bold = False
            wins.append((proxy, gamma, best if bold else None))
            m, lo, hi = paired_ci(costs["gsx"].cost_norm.values, costs["rc"].cost_norm.values)
            savings[f"{proxy}_{gamma}"] = {"gsx": means["gsx"], "rc": means["rc"],
                                           "diff": m, "lo": lo, "hi": hi,
                                           "rel": -m / means["rc"]}
            o = opt[(opt.proxy == proxy) & np.isclose(opt.gamma, gamma) & (opt.family == "gsx")]
            cells = []
            for f in SHOWN:
                txt = f"{100 * means[f]:.1f}"
                cells.append(f"\\textbf{{{txt}}}" if (bold and f == best) else txt)
            first = proxy if gamma == GAMMAS[0] else ""
            lines.append(f"{first} & {gamma:.2f} & " + " & ".join(cells)
                         + f" & {100 * float(o.opt_cost_norm.iloc[0]):.1f} \\\\")
        if proxy != PROXIES[-1]:
            lines.append("\\midrule")
    key["main_violation_max"] = max(viol_max)[0]
    key["main_violation_max_cell"] = [str(x) for x in max(viol_max)[1:]]
    key["main_violation_cells_nonzero"] = sum(v[0] > 0 for v in viol_max)
    key["main_cells"] = len(viol_max)
    key["savings_vs_rc"] = savings
    key["bold_wins"] = [list(map(str, w)) for w in wins]
    # Section 6.1 defines Best and the settings; Figure 3 gives the standard deviations.
    head = ("\\begin{table}[t]\n"
            "\\caption{Synthetic corpora, mean of 200 draws. Bold: significantly cheapest "
            "design (paired 95\\% $t$-interval).}\n\\label{tab:main}\n"
            "\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n"
            " & & \\multicolumn{5}{c}{Cost (\\% of oracle-only)} \\\\\n"
            "\\cmidrule(l){3-7}\n"
            "Proxy & $\\gamma$ & RC & NoDrop & NoVerify & GSX & Best "
            "\\\\\n\\midrule\n")
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"


def cert_table(q, key):
    rows = []
    for bound in ["hoeffding", "hb", "eb", "betting_tu", "betting"]:
        for sel in ["fixed_sequence", "bonferroni"]:
            r = {}
            for fam in ["rc", "gsx"]:
                c = cell(q, "E2_cert", family=fam, bound=bound, selection=sel)
                r[fam] = (c.cost_norm.mean(), c.cost_norm.std(ddof=1), c.certified.mean(),
                          c.tested.mean(), c.cert_ms.median(), c.cert_ms.quantile(0.95),
                          c.violated.mean())
            rows.append((bound, sel, r))
            key[f"cert_{bound}_{sel}"] = {f: {"cost": v[0], "sd": v[1], "cert": v[2],
                                              "tested": v[3], "ms_median": v[4], "ms_p95": v[5],
                                              "viol": v[6]} for f, v in r.items()}
    # Test names are spelled out as group rows, so the caption needs no abbreviation key.
    out = ["\\begin{table}[t]",
           "\\caption{Certification ablation on the medium proxy at $\\gamma=0.9$ (mean $\\pm$ "
           "s.d. of 200 draws; time: median for GSX).}",
           "\\label{tab:cert}",
           "\\begin{tabular}{@{}lccr@{}}", "\\toprule",
           " & \\multicolumn{2}{c}{Cost (\\% of oracle-only)} & Time \\\\",
           "\\cmidrule(lr){2-3}",
           "Test and selection & RC & GSX & (ms) \\\\", "\\midrule"]
    for i, (bound, sel, r) in enumerate(rows):
        if sel == "fixed_sequence":
            if i:
                out.append("\\addlinespace")
            out.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{BOUND_TEX[bound]}}} \\\\")
        out.append(f"\\quad {SEL_TEX[sel]} & {fmt(r['rc'][0], r['rc'][1])} & "
                   f"{fmt(r['gsx'][0], r['gsx'][1])} & {r['gsx'][4]:.0f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def boundary_table(bnd, key):
    cols = [("gsx_opt_precision", "GSX, $w^P$"), ("rc_opt_recall", "RC, $w^R$"),
            ("bernoulli_0.9", "Bernoulli")]
    out = ["\\begin{table}[t]",
           "\\caption{Type-I error of each one-sided test at the null boundary "
           "($\\alpha=0.1$, $n=2{,}000$, 10{,}000 repetitions): rejection rate in percent, with "
           "the upper end of the two-sided 95\\% Clopper--Pearson interval in parentheses. HB: "
           "Hoeffding--Bentkus; EB: empirical Bernstein; Bet-TU and Bet-H: betting with "
           "time-uniform and with horizon bets. The populations "
           "are the per-record values $w$ of the best GSX and RC configurations on the medium "
           "corpus at $\\gamma=0.9$, and Bernoulli($0.9$).}",
           "\\label{tab:boundary}",
           "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
           "Test & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    short = {"hoeffding": "Hoeffding", "hb": "HB", "eb": "EB", "betting_tu": "Bet-TU",
             "betting": "Bet-H"}
    key["boundary"] = {}
    for bound in ["hoeffding", "hb", "eb", "betting_tu", "betting"]:
        cells = []
        for pop, _ in cols:
            r = bnd[(bnd.population == pop) & (bnd.bound == bound) & (bnd.n == 2000)].iloc[0]
            up = float(stats.beta.ppf(0.975, r.rejections + 1, r.reps - r.rejections))
            cells.append(f"{100 * r.rate:.2f} ({100 * up:.2f})")
            key["boundary"][f"{pop}_{bound}"] = {"rate": float(r.rate), "cp_upper": up,
                                                 "rej": int(r.rejections), "reps": int(r.reps)}
        out.append(f"{short[bound]} & " + " & ".join(cells) + " \\\\")
    rates = bnd[bnd.n.isin([500, 2000])]
    key["boundary_max_rate"] = float(rates.rate.max())
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def workload_table(wl, key, real_dir=None):
    # Group rows name the two blocks; Section 6.1 gives N, K, and the tuples per record.
    out = ["\\begin{table}[t]",
           "\\caption{Proxy output against the oracle output: tuple precision, recall, F1, score "
           "AUROC, and candidates per record.}",
           "\\label{tab:workloads}",
           "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
           "Proxy & Prec. & Rec. & F1 & AUROC & Cand. \\\\", "\\midrule",
           "\\multicolumn{6}{@{}l}{\\emph{Synthetic profiles}} \\\\"]
    key["workloads"] = {}
    for proxy in PROXIES:
        r = wl[wl.proxy == proxy].iloc[0]
        out.append(f"{proxy} & {r.proxy_precision:.3f} & {r.proxy_recall:.3f} & "
                   f"{r.proxy_f1:.3f} & {r.auroc:.3f} & {r.candidates_per_record:.2f} \\\\")
        key["workloads"][proxy] = {k: float(r[k]) for k in
                                   ["proxy_precision", "proxy_recall", "proxy_f1", "auroc",
                                    "candidates_per_record", "tuples_per_record",
                                    "gsx_family_size", "rc_family_size", "mean_extract_cost",
                                    "mean_verify_call_cost"]}
    rpath = os.path.join(real_dir, "workloads.csv") if real_dir else None
    out.append("\\midrule")
    out.append("\\multicolumn{6}{@{}l}{\\emph{Real workloads, Qwen2.5 proxies}} \\\\")
    if rpath and os.path.exists(rpath):
        rw = pd.read_csv(rpath)
        for w in ["absa_acs", "ner"]:
            for pid, ptex in PROXY_TEX.items():
                r = rw[rw.cache == f"{w}__{pid}"].iloc[0]
                out.append(f"{WL_TEX[w]} {ptex} & {r.proxy_precision:.3f} & {r.proxy_recall:.3f} & "
                           f"{r.proxy_f1:.3f} & {r.auroc:.3f} & {r.candidates_per_record:.2f} \\\\")
    else:
        out.append("\\multicolumn{6}{@{}l}{Real workloads: [PENDING].} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


PROXY_TEX = {"Qwen2_5-0_5B-Instruct": "0.5B", "Qwen2_5-1_5B-Instruct": "1.5B",
             "Qwen2_5-3B-Instruct": "3B"}
WL_TEX = {"absa_acs": "ABSA", "ner": "NER"}


def real_table(real_dir=None, key=None, summary=None):
    """Real workloads: cost of RC, NoVerify, and GSX with sequential calibration at two
    targets. Placeholders when the real results are missing."""
    fams = ["rc", "gsx_noverify", "gsx"]
    # The task is a group row, which leaves room to spell out NoVerify; Section 6.1 gives delta.
    head = ["\\begin{table}[t]",
            "\\setlength{\\tabcolsep}{4.5pt}",
            "\\caption{Real workloads, sequential calibration, mean of 100 draws. Bold: "
            "significantly cheapest (paired 95\\% $t$-interval).}",
            "\\label{tab:real}",
            "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
            " & \\multicolumn{6}{c}{Cost (\\% of oracle-only)} \\\\",
            "\\cmidrule(l){2-7}",
            " & \\multicolumn{3}{c}{$\\gamma=0.7$} & \\multicolumn{3}{c}{$\\gamma=0.8$} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
            "Proxy & RC & NoVerify & GSX & RC & NoVerify & GSX \\\\", "\\midrule"]
    qpath = os.path.join(real_dir, "queries.csv") if real_dir else None
    if not qpath or not os.path.exists(qpath):
        rows = []
        for wl in ["ABSA", "NER"]:
            rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{wl}}}}} \\\\")
            for p in ["0.5B", "1.5B", "3B"]:
                rows.append(f"{p} & [P] & [P] & [P] & [P] & [P] & [P] \\\\")
            if wl == "ABSA":
                rows.append("\\midrule")
        return "\n".join(head + rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    q = pd.read_csv(qpath)
    rows, cells_key = [], {}
    for w in ["absa_acs", "ner"]:
        rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{WL_TEX[w]}}}}} \\\\")
        for i, (pid, ptex) in enumerate(PROXY_TEX.items()):
            name = f"{w}__{pid}"
            cells = []
            for g in (0.7, 0.8):
                s = q[(q.cache == name) & (q.exp == "R4_seq") & np.isclose(q.gp, g)]
                v = {f: s[s.family == f].sort_values("trial").cost_norm.values for f in fams}
                means = {f: v[f].mean() for f in fams}
                order = sorted(fams, key=lambda f: means[f])
                best, bold = order[0], True
                for f in order[1:]:
                    if not paired_ci(v[best], v[f])[2] < 0:
                        bold = False
                for f in fams:
                    txt = f"{100 * means[f]:.1f}"
                    cells.append(f"\\textbf{{{txt}}}" if (bold and f == best) else txt)
                cells_key[f"{name}_{g}"] = {
                    **{f: float(means[f]) for f in fams},
                    "gsx_minus_rc": list(map(float, paired_ci(v["gsx"], v["rc"]))),
                    "gsx_minus_noverify": list(map(float, paired_ci(v["gsx"], v["gsx_noverify"]))),
                    "winner": best if bold else None}
            rows.append(f"{ptex} & " + " & ".join(cells) + " \\\\")
        if w == "absa_acs":
            rows.append("\\midrule")
    if key is not None:
        key["real_table"] = cells_key
    return "\n".join(head + rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def real_numbers(real_dir, key):
    """Numbers quoted in the real-workload section."""
    q = pd.read_csv(os.path.join(real_dir, "queries.csv"))
    out = {"queries": int(len(q)), "violations": int(q.violated.sum())}
    per = q.groupby(["exp", "cache", "gp", "gr", "n", "family"]).violated.mean()
    out["max_setting_violation_rate"] = float(per.max())
    agg = q.groupby(["exp", "cache", "gp", "gr", "n", "family"]).agg(
        cost=("cost_norm", "mean"), sd=("cost_norm", "std"), calib=("calib_share", "mean"),
        n_used=("n_used", "median") if "n_used" in q else ("n_distinct", "median"),
        cert=("certified", "mean")).reset_index()
    out["cells"] = agg.to_dict(orient="records")
    g = os.path.join(real_dir, "per_group.csv")
    if os.path.exists(g):
        d = pd.read_csv(g)
        d = d[d.gold_tuples >= 100].copy()
        d["below"] = (d.precision < d.gamma) | (d.recall < d.gamma)
        pg = []
        for (c, f, gm), t in d.groupby(["cache", "family", "gamma"]):
            tr = t.groupby("trial").agg(minP=("precision", "min"), minR=("recall", "min"),
                                         below=("below", "sum"))
            pg.append({"cache": c, "family": f, "gamma": float(gm),
                       "groups": int(t.group.nunique()),
                       "corpus_precision": float(t.corpus_precision.mean()),
                       "corpus_recall": float(t.corpus_recall.mean()),
                       "worst_precision_median": float(tr.minP.median()),
                       "worst_recall_median": float(tr.minR.median()),
                       "groups_below_median": float(tr.below.median())})
        out["per_group"] = pg
    # sequential calibration: designs, batched GSX, and the excess of GSX over RC
    seq = q[q.exp.isin(["R4_seq", "R4_seq_batched"])].copy()
    seq["design"] = np.where(seq.exp == "R4_seq_batched", "gsx_batched", seq.family)
    m = seq.groupby(["cache", "gp", "design"]).cost_norm.mean().unstack("design")
    out["seq_gsx_minus_rc"] = [float((m.gsx - m.rc).min()), float((m.gsx - m.rc).max())]
    out["seq_gsx_batched_minus_rc"] = [float((m.gsx_batched - m.rc).min()),
                                       float((m.gsx_batched - m.rc).max())]
    out["seq_noverify_minus_rc"] = {f"{c}_{g}": float(v) for (c, g), v in
                                    (m.gsx_noverify - m.rc).items()}
    out["seq_n_used_median"] = [float(seq.n_used.median()), float(seq.n_used.min()),
                                float(seq.n_used.max())]
    out["seq_calib_share"] = [float(seq.groupby(["cache", "gp", "design"]).calib_share.mean().min()),
                              float(seq.groupby(["cache", "gp", "design"]).calib_share.mean().max())]
    cert = q[q.exp != "R1_plugin"]
    out["certified_queries"] = int(len(cert))
    out["certified_violations"] = int(cert.violated.sum())
    out["certified_max_setting_rate"] = float(
        cert.groupby(["exp", "cache", "gp", "gr", "n", "family", "verify_mode"]).violated.mean().max())
    pl = q[q.exp == "R1_plugin"]
    out["plugin_queries"], out["plugin_violations"] = int(len(pl)), int(pl.violated.sum())
    out["plugin_max_setting_rate"] = float(pl.groupby(["cache", "gp", "family"]).violated.mean().max())
    asym = q[(q.exp == "R5_asym") & np.isclose(q.gp, 0.9) & np.isclose(q.gr, 0.7)]
    am = asym.groupby(["cache", "family"]).cost_norm.mean().unstack("family")
    out["asym_p_rc_minus_noverify"] = {c: float(v) for c, v in (am.rc - am.gsx_noverify).items()}
    o = os.path.join(real_dir, "optima_all.csv")
    if os.path.exists(o):
        op = pd.read_csv(o)
        g = op[op.family == "gsx"]
        piv = op.pivot_table(index=["cache", "gamma"], columns=["family", "verify_mode"],
                             values="opt_cost_norm")
        out["optima_gsx_with_band"] = int(g.uses_verify_band.sum())
        out["optima_gsx_cells"] = int(len(g))
        out["optima_gsx_minus_noverify_max"] = float(max(
            (piv[("gsx", "per_tuple")] - piv[("gsx_noverify", "per_tuple")]).abs().max(),
            (piv[("gsx", "batched")] - piv[("gsx_noverify", "per_tuple")]).abs().max()))
        gap = piv[("rc", "per_tuple")] - piv[("gsx_noverify", "per_tuple")]
        out["optima_noverify_below_rc"] = [int((gap > 1e-9).sum()), int(len(gap)), float(gap.max())]
        t = op.groupby("cache").proxy_token_ratio.first()
        out["proxy_token_ratio"] = [float(t.min()), float(t.max())]
    run = os.path.join(real_dir, "gpu_run", "manifest.json")
    if os.path.exists(run):
        man = json.load(open(run))
        gh = {k: v / 3600 for k, v in man["gpu_seconds"].items()}
        ratios, below = {}, {0.7: 0, 0.8: 0}
        nv = m.gsx_noverify
        for c in sorted(set(q.cache)):
            wl, pid = c.split("__")
            r = gh[f"proxy/{wl}/{pid}"] / gh[f"oracle/{wl}/Qwen2_5-7B-Instruct"]
            ratios[c] = r
            for gm in (0.7, 0.8):
                below[gm] += int(r < 1 - nv[(c, gm)])
        out["gpu_time_ratio"] = [float(min(ratios.values())), float(max(ratios.values()))]
        out["gpu_ratio_below_break_even"] = {str(k): v for k, v in below.items()}
        tr = {c: float(op.groupby("cache").proxy_token_ratio.first()[c]) for c in ratios}
        be = {f"{c}_{gm}": float((1 - nv[(c, gm)]) / tr[c]) for c in ratios for gm in (0.7, 0.8)}
        out["break_even_price_ratio"] = [float(min(be.values())), float(max(be.values()))]
        sm = json.load(open(os.path.join(real_dir, "gpu_run", "summary.json")))
        out["verify"] = {w: {"variant": sm[w]["verify_variant"], **sm[w]["verify_stats"],
                             "v1": sm[w]["verify_stats_v1_same_records"],
                             "cost_per_call": sm[w]["verify_cost_mean"],
                             "extract_cost": sm[w]["extract_cost_mean"]}
                         for w in ("absa_acs", "ner")}
    key["real"] = out


def other_numbers(q, opt, emp, key):
    e1 = q[q.exp == "E1_main"]
    for sel_df, name in ((e1, "certified"), (emp, "empirical")):
        for fam in ["rc", "gsx"]:
            s = sel_df[sel_df.family == fam]
            slack = np.minimum(s.precision - s.gamma, s.recall - s.gamma)
            key[f"{name}_{fam}"] = {"viol": float(s.violated.mean()),
                                    "viol_count": int(s.violated.sum()), "queries": int(len(s)),
                                    "slack_median": float(slack.median()),
                                    "cost_mean": float(s.cost_norm.mean())}
            per = s.groupby(["proxy", "gamma"]).violated.mean()
            key[f"{name}_{fam}"]["viol_max_cell"] = float(per.max())
            key[f"{name}_{fam}"]["viol_min_cell"] = float(per.min())
    for e in ["E2_rho", "E2_batched", "E3_n", "E3_N", "E3_K", "E4_delta"]:
        s = q[q.exp == e]
        g = s.groupby(["family", "bound", "rho", "verify_mode", "n", "N", "K", "delta"])
        agg = g.agg(cost=("cost_norm", "mean"), sd=("cost_norm", "std"),
                    calib=("calib_share", "mean"), viol=("violated", "mean"),
                    cert=("certified", "mean"), trials=("trial", "size")).reset_index()
        key[e] = agg.to_dict(orient="records")
    s = q[q.exp == "E4_delta"]
    key["E4_violations"] = {f"{f}_{d}": int(s[(s.family == f) & np.isclose(s.delta, d)]
                                         .violated.sum())
                            for f in ["rc", "gsx"] for d in (0.05, 0.1, 0.2)}
    ms = e1[e1.family == "gsx"].cert_ms
    key["cert_ms_gsx"] = {"median": float(ms.median()), "p95": float(ms.quantile(0.95)),
                          "p99": float(ms.quantile(0.99)), "mean": float(ms.mean())}
    ms = e1[e1.family == "rc"].cert_ms
    key["cert_ms_rc"] = {"median": float(ms.median()), "p95": float(ms.quantile(0.95)),
                         "p99": float(ms.quantile(0.99)), "mean": float(ms.mean())}
    key["calib_share_range"] = [float(e1.calib_share.min()), float(e1.calib_share.max())]
    key["optima"] = {f"{r.proxy}_{r.gamma}_{r.family}": float(r.opt_cost_norm)
                     for r in opt.itertuples()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--real", default=os.path.join(ROOT, "results", "real"),
                    help="folder with the real-workload results (queries.csv, workloads.csv)")
    ap.add_argument("--real-workloads", default=None,
                    help="folder whose workloads.csv fills the real rows of the workloads table "
                         "(default: --real)")
    args = ap.parse_args()
    q, opt, wl, emp, bnd = load()
    key = {}
    tdir = os.path.join(args.paper, "floats", "tables")
    os.makedirs(tdir, exist_ok=True)
    tables = {"tab_main.tex": main_table(q, opt, key), "tab_cert.tex": cert_table(q, key),
              "tab_workloads.tex": workload_table(wl, key, args.real_workloads or args.real),
              "tab_real.tex": real_table(args.real, key)}
    # The paper cites the null-boundary table as part of the artifact, not as a float.
    with open(os.path.join(RES, "tab_boundary.tex"), "w") as f:
        f.write("% Generated by gsx_artifact/tools/make_tables.py; artifact table, not in the "
                "paper.\n" + boundary_table(bnd, key))
    if os.path.exists(os.path.join(args.real, "queries.csv")):
        real_numbers(args.real, key)
    extra = os.path.join(RES, "extra.csv")
    if os.path.exists(extra):
        tables["tab_asym.tex"] = extra_numbers(q, pd.read_csv(extra), key)
    other_numbers(q, opt, emp, key)
    for name, txt in tables.items():
        with open(os.path.join(tdir, name), "w") as f:
            f.write("% Generated by gsx_artifact/tools/make_tables.py; do not edit by hand.\n"
                    + txt)
    with open(os.path.join(RES, "key_numbers.json"), "w") as f:
        json.dump(key, f, indent=1, default=float)
    print("tables:", ", ".join(tables), "| key numbers:", len(key))


if __name__ == "__main__":
    main()
