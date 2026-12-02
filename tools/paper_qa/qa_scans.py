"""QA scans required by the project rules. Run from the paper root after the official build
(pdflatex main; bibtex main; pdflatex main; pdflatex main), with the artifact checked out
next to the paper folder:

    python3 ../gsx_artifact/tools/paper_qa/qa_scans.py main.pdf main.log \
        ../gsx_artifact/results/synthetic/key_numbers.json

Prints one line per scan (PASS, FAIL, or REVIEW) followed by the hits.
"""
from __future__ import annotations

import glob
import json
import re
import subprocess
import sys

TEX = sorted(set(["main.tex", "preamble.tex", "frontmatter.tex"] + glob.glob("sections/*.tex")
                 + glob.glob("floats/**/*.tex", recursive=True)))
BANNED = [r"delv(e|es|ed|ing)", r"moreover", r"furthermore", r"underscor(e|es|ed|ing)",
          r"crucial(ly)?", r"comprehensive(ly|ness)?", r"robust(ly|ness)?",
          r"leverag(e|es|ed|ing)", r"showcas(e|es|ed|ing)", r"testaments?", r"landscapes?",
          r"realms?", r"pivotal(ly)?", r"pioneer(s|ed|ing)?", r"revolutioni[sz](e|es|ed|ing)",
          r"game[ -]changers?", r"tapestr(y|ies)", r"in conclusion", r"it is worth noting",
          r"in this section we will look at"]
OPINION = [r"we believe", r"we feel"]
DEMONSTRATIVE = re.compile(r"(?:^|[.!?]\s+)(This|These|Those|It|Here|There)\s+(is|are|was|were|shows?|"
                           r"means?|makes?|gives?|holds?|has|have|can|does|do|will|lets?|helps?|"
                           r"explains?|reflects?)\b")
EXPLETIVE_OK = re.compile(r"\b(There (is|are|was|were))\b")


def lines():
    for path in TEX:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                yield path, i, line.rstrip("\n")


def prose(line):
    """Drop LaTeX comments (an unescaped % starts a comment)."""
    return re.split(r"(?<!\\)%", line, maxsplit=1)[0]


def report(name, hits, review=False):
    status = "PASS" if not hits else ("REVIEW" if review else "FAIL")
    print(f"[{status}] {name}: {len(hits)} hit(s)")
    for h in hits[:40]:
        print("    ", h)


def main():
    pdf, log = sys.argv[1], sys.argv[2]
    key = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
    L = list(lines())
    hits = [f"{p}:{i}: {m.group(0)}" for p, i, t in L for pat in BANNED
            for m in re.finditer(r"\b" + pat + r"\b", prose(t), flags=re.I)]
    report("banned vocabulary", hits)
    hits = [f"{p}:{i}" for p, i, t in L if "—" in t or "---" in prose(t)
            or re.search(r"\s--\s", prose(t))]
    report("dashes (em-dash, ---, spaced --)", hits)
    hits = [f"{p}:{i}: {m.group(0)}" for p, i, t in L for pat in OPINION
            for m in re.finditer(pat, prose(t), flags=re.I)]
    report("opinion phrases", hits)
    hits = [f"{p}:{i}: {m.group(0).strip()}" for p, i, t in L
            for m in DEMONSTRATIVE.finditer(prose(t)) if not EXPLETIVE_OK.search(m.group(0))]
    report("sentence-initial demonstratives (clarity B, manual review)", hits, review=True)
    # abstract
    s = open("sections/00_abstract.tex", encoding="utf-8").read()
    body = s.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    hits = []
    if "\\cite" in body:
        hits.append("\\cite in abstract")
    plain = body.strip().replace("\\%", "%")
    if re.search(r"[\\$^_{}]", plain):
        hits.append("LaTeX markup or math left in the abstract plain text")
    words = len(plain.split())
    if not 150 <= words <= 250:
        hits.append(f"{words} words, outside 150 to 250")
    report(f"abstract ({words} words; plain text written to abstract_plain.txt)", hits)
    with open("abstract_plain.txt", "w", encoding="utf-8") as f:
        f.write(" ".join(plain.split()) + "\n")
    # log
    logtxt = open(log, encoding="latin-1").read()
    report("log: overfull hbox", re.findall(r"Overfull \\hbox \([\d.]+pt too wide\)[^\n]*", logtxt))
    report("log: undefined citations or references",
           re.findall(r"LaTeX Warning: (?:Citation|Reference)[^\n]*undefined[^\n]*", logtxt))
    report("log: image without description",
           re.findall(r"[^\n]*image without description[^\n]*", logtxt))
    text = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout
    report("PDF: '??' markers", [m.group(0) for m in re.finditer(r"\?\?", text)])
    # fonts
    hits = []
    for f in [pdf] + sorted(glob.glob("assets/*.pdf")):
        out = subprocess.run(["pdffonts", f], capture_output=True, text=True).stdout.splitlines()[2:]
        for row in out:
            cols = row.split()
            if "Type" in row and " 3 " in row.replace("Type 3", " 3 "):
                hits.append(f"{f}: Type 3 font: {row}")
            if len(cols) >= 5 and re.search(r"\bno\b\s+\S+\s+\S+\s+\d+\s+\d+\s*$", row):
                hits.append(f"{f}: not embedded: {row}")
    report("fonts: embedded, no Type 3 (PDF and every figure)", hits)
    pages = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    print("[INFO] " + [l for l in pages.splitlines() if l.startswith("Pages")][0].strip()
          + " in this build (stand-in fonts; the official template decides the length)")
    # numbers quoted in the text against the result records
    if key:
        alltext = "\n".join(prose(t) for _, _, t in L)
        exp = []
        s = key["savings_vs_rc"]
        rel = sorted(v["rel"] for v in s.values() if v["rel"] > 0)
        exp += [f"{100 * rel[0]:.1f}\\%", f"{100 * rel[-1]:.1f}\\%"]
        exp += [f"{100 * key['empirical_gsx']['viol_max_cell']:.1f}\\%",
                f"{100 * key['empirical_gsx']['viol']:.1f}\\%",
                f"{100 * key['empirical_rc']['viol']:.1f}\\%",
                f"{key['empirical_gsx']['viol_count']} of 2,400",
                f"{key['empirical_rc']['viol_count']} of 2,400",
                f"{key['certified_gsx']['slack_median']:.3f}",
                f"{key['certified_rc']['slack_median']:.3f}",
                f"{100 * key['main_violation_max']:.1f}\\%"]
        gsx = [v["gsx"] for v in s.values()]
        exp += [f"{100 * min(gsx):.1f}\\%", f"{100 * max(gsx):.1f}\\%"]
        exp += version2_numbers(key)
        exp += version3_numbers(key)
        hits = [e for e in exp if e not in alltext]
        report(f"numbers: {len(exp)} key results present in the text as computed", hits)


def _cell(rows, **kw):
    for r in rows:
        if all((abs(r[k] - v) < 1e-9 if isinstance(v, float) else r[k] == v) for k, v in kw.items()):
            return r
    raise KeyError(kw)


def version2_numbers(key):
    """Numbers added or changed in manuscript version 2, recomputed from the result records."""
    import csv
    import statistics
    p = lambda x: f"{100 * x:.1f}"  # noqa: E731
    out = []
    e6 = key.get("E6")
    if e6:
        out += [f"{100 * e6['gap_best_max']:.1f} points", f"in {e6['below_best']} of the 36",
                f"{e6['violations']} target in {e6['queries']:,} queries".replace("0 target", "no target"),
                f"from {e6['n_used_median_range'][0]:,.0f} to {e6['n_used_median_range'][1]:,.0f}"]
        rows = [r for r in e6["rows"] if r["family"] == "gsx"]
        for n in ("1000", "4000", "2000"):
            m = max(r["fixed"][n] - r["seq"] for r in rows)
            out.append(f"{100 * m:.1f} points more")
    e7 = key.get("E7")
    if e7:
        d = [-(c["gsx_minus_rc"][0]) for k, c in e7["cells"].items() if k.endswith("0.95_0.8")]
        out += [f"{100 * min(d):.1f} to {100 * max(d):.1f} points less than RC"]
    ex = key["E3_n"]
    g = {r["n"]: r for r in ex if r["family"] == "gsx"}
    out += [f"{g[500]['cost'] * 0 + 100 * g[500]['calib']:.1f}\\%", p(g[8000]["calib"]) + "\\%",
            p(g[500]["cost"] - g[500]["calib"]) + "\\%", p(g[8000]["cost"] - g[8000]["calib"]) + "\\%"]
    rc = {r["n"]: r for r in ex if r["family"] == "rc"}
    out.append(p(min(r["cost"] for r in rc.values())) + "\\%")
    en = {(r["family"], r["N"]): r for r in key["E3_N"]}
    out += [p(en[("gsx", 10000)]["cost"]) + "\\%", p(en[("gsx", 200000)]["cost"]) + "\\%",
            p(en[("rc", 10000)]["cost"]) + "\\%", p(en[("rc", 200000)]["cost"]) + "\\%"]
    ek = {(r["family"], r["bound"], r["K"]): r for r in key["E3_K"]}
    out += [p(ek[("gsx", "betting", 4)]["cost"]) + "\\%", p(ek[("gsx", "betting", 16)]["cost"]) + "\\%",
            p(ek[("rc", "betting", 4)]["cost"]) + "\\%", p(ek[("rc", "betting", 16)]["cost"]) + "\\%",
            p(ek[("gsx", "hoeffding", 4)]["cost"]) + "\\%", p(ek[("rc", "hoeffding", 4)]["cost"]) + "\\%"]
    ed = {(r["family"], r["delta"]): r for r in key["E4_delta"]}
    out += [p(ed[("gsx", d)]["cost"]) + "\\%" for d in (0.05, 0.1, 0.2)]
    out += [p(ed[("rc", d)]["cost"]) + "\\%" for d in (0.05, 0.1, 0.2)]
    c = key["cert_betting_fixed_sequence"]
    out += [p(c["gsx"]["cost"]) + "\\%", p(c["rc"]["cost"]) + "\\%",
            p(key["cert_betting_bonferroni"]["gsx"]["cost"]) + "\\%",
            p(key["cert_betting_bonferroni"]["rc"]["cost"]) + "\\%",
            p(key["cert_eb_fixed_sequence"]["gsx"]["cost"]) + "\\%",
            p(key["cert_eb_bonferroni"]["gsx"]["cost"]) + "\\%",
            p(key["cert_betting_tu_fixed_sequence"]["gsx"]["cost"]) + "\\%",
            p(key["cert_betting_tu_fixed_sequence"]["rc"]["cost"]) + "\\%",
            p(key["cert_hb_fixed_sequence"]["gsx"]["cost"]) + "\\%",
            p(key["cert_hb_fixed_sequence"]["gsx"]["cert"]) + "\\%"]
    t = list(csv.DictReader(open("../gsx_artifact/results/synthetic/timing.csv")))
    for fam in ("gsx", "rc"):
        v = sorted(float(r["cert_ms"]) for r in t if r["family"] == fam)
        import numpy as np
        out += [f"{np.median(v):.1f}\\,ms", f"{np.quantile(v, 0.95):.1f}\\,ms",
                f"{np.quantile(v, 0.99):.1f}\\,ms"]
    o = key["optima"]["medium_0.9_gsx"]
    s = key["savings_vs_rc"]["medium_0.9"]
    out += [p(o) + "\\%", f"{100 * (s['gsx'] - o):.1f}-point gap"]
    return out


def version3_numbers(key):
    """Real-workload numbers of version 3, recomputed from the result records."""
    import csv
    import numpy as np
    r = key.get("real")
    if not r:
        return []
    p1 = lambda x: f"{100 * x:.1f}"  # noqa: E731
    out = [f"{r['certified_violations']} of {r['certified_queries']:,}",
           f"at most {p1(r['certified_max_setting_rate'])}\\%",
           f"{r['plugin_violations']} of {r['plugin_queries']:,} queries",
           f"at most {p1(r['plugin_max_setting_rate'])}\\%",
           f"{p1(r['seq_gsx_minus_rc'][0])} to {p1(r['seq_gsx_minus_rc'][1])} points more than RC",
           f"between {p1(-r['seq_gsx_batched_minus_rc'][0])} points less and "
           f"{p1(r['seq_gsx_batched_minus_rc'][1])} points more",
           f"in {r['optima_noverify_below_rc'][0]} of the {r['optima_noverify_below_rc'][1]} combinations",
           f"by up to {p1(r['optima_noverify_below_rc'][2])} points",
           f"{r['proxy_token_ratio'][0]:.2f} to {r['proxy_token_ratio'][1]:.2f} here",
           f"between 0 and {r['break_even_price_ratio'][1]:.2f}",
           f"{r['gpu_time_ratio'][0]:.2f} to {r['gpu_time_ratio'][1]:.2f} of the oracle",
           f"in {r['gpu_ratio_below_break_even']['0.7']} of the 6 workload",
           f"{r['verify']['absa_acs']['tpr']:.2f} and {r['verify']['ner']['tpr']:.2f} of the oracle's own",
           f"{r['verify']['absa_acs']['fpr']:.2f} and {r['verify']['ner']['fpr']:.2f} of the other",
           f"{r['verify']['absa_acs']['v1']['tpr']:.2f} and {r['verify']['ner']['v1']['tpr']:.2f} of the oracle's tuples",
           f"{100 * r['verify']['absa_acs']['cost_per_call'] / r['verify']['absa_acs']['extract_cost']:.0f}\\% and "
           f"{100 * r['verify']['ner']['cost_per_call'] / r['verify']['ner']['extract_cost']:.0f}\\% of the cost"]
    assert r["optima_gsx_with_band"] == 0  # the text says no optimum uses a verification band
    nv = r["seq_noverify_minus_rc"]
    out += [f"{-100 * nv['absa_acs__Qwen2_5-1_5B-Instruct_0.7']:.1f} and "
            f"{-100 * nv['absa_acs__Qwen2_5-1_5B-Instruct_0.8']:.1f} points less than RC",
            f"{-100 * nv['absa_acs__Qwen2_5-0_5B-Instruct_0.7']:.1f} points less on the 0.5B"]
    others = [abs(v) for k, v in nv.items() if "1_5B" not in k.split("__")[1] or "absa" not in k]
    others = [abs(v) for k, v in nv.items()
              if k not in ("absa_acs__Qwen2_5-1_5B-Instruct_0.7", "absa_acs__Qwen2_5-1_5B-Instruct_0.8",
                           "absa_acs__Qwen2_5-0_5B-Instruct_0.7")]
    out.append(f"at most {p1(max(others))} points")
    a = r["asym_p_rc_minus_noverify"]
    out.append(f"{p1(a['absa_acs__Qwen2_5-0_5B-Instruct'])}, {p1(a['absa_acs__Qwen2_5-1_5B-Instruct'])}, "
               f"and {p1(a['ner__Qwen2_5-3B-Instruct'])} points less than RC")
    neg = sorted(-v for v in a.values() if v < 0)
    out.append(f"{p1(neg[0])} to {p1(neg[-1])} points more on the other three")
    rows = list(csv.DictReader(open("../gsx_artifact/results/synthetic/verify_sweep.csv")))
    def cell(tp, ratio_hi, fam):
        return [x for x in rows if abs(float(x["v_tp"]) - tp) < 1e-9 and float(x["gamma"]) == 0.95
                and (float(x["p_verify"]) > 200) == ratio_hi and x["family"] == fam]
    def diff(tp, hi):
        a_, b_ = cell(tp, hi, "gsx"), cell(tp, hi, "gsx_noverify")
        return 100 * (np.mean([float(x["cost_norm"]) for x in a_]) - np.mean([float(x["cost_norm"]) for x in b_]))
    lo = [diff(tp, False) for tp in (0.98, 0.96, 0.90, 0.88)]
    hi = [diff(tp, True) for tp in (0.98, 0.96, 0.90, 0.88)]
    out += [f"{-lo[0]:.1f} and {-lo[1]:.1f} points less than NoVerify",
            f"{min(lo[2:]):.1f} to {max(lo[2:]):.1f} points more",
            f"{min(hi):.1f} to {max(hi):.1f} points more at every J"]
    best = [100 * (float(cell(tp, True, "gsx_noverify")[0]["best_cost_norm"]) -
                   float(cell(tp, True, "gsx")[0]["best_cost_norm"])) for tp in (0.98, 0.96, 0.90, 0.88)]
    out.append(f"stayed {min(best):.1f} to {max(best):.1f} points lower")
    return out


if __name__ == "__main__":
    main()

