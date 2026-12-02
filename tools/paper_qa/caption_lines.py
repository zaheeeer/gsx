"""Caption length check: every caption must fit in two lines.

Run from the paper root:  python3 ../gsx_artifact/tools/paper_qa/caption_lines.py . /tmp/captions

Counts caption lines at the acmart sigconf float widths.

acmart (sigconf) sets caption label and text in bold at body size, with no
caption margin. Libertine is not installed here, so each caption is set in Times
Bold (narrower than Libertine Bold) and in Palatino Bold (wider), at 9 pt. A
caption passes when the Palatino count is at most two lines.
"""
import json, re, subprocess, sys, pathlib

COL, TXT = "241.1475pt", "506.295pt"   # \columnwidth, \textwidth of sigconf


def caption_of(path):
    s = pathlib.Path(path).read_text()
    i = s.index("\\caption{") + len("\\caption{")
    depth, j = 1, i
    while depth:
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        j += 1
    return s[i:j - 1], ("figure*" in s or "table*" in s)


def measure(items, fontpkg, workdir):
    doc = [r"\documentclass[9pt]{extarticle}", r"\usepackage[T1]{fontenc}",
           r"\usepackage{%s}" % fontpkg, r"\usepackage{amsmath}",
           r"\newcommand{\Prec}{\mathrm{Prec}}\newcommand{\Rec}{\mathrm{Rec}}",
           r"\newcommand{\Verify}{\textsc{Verify}}\newcommand{\Extract}{\textsc{Extract}}",
           r"\newcommand{\Accept}{\textsc{Accept}}\newcommand{\Drop}{\textsc{Drop}}",
           r"\renewcommand{\ref}[1]{4}",
           r"\newwrite\out\immediate\openout\out=lines.out",
           r"\newcommand\measure[3]{\setbox0\vbox{\hsize=#2\bfseries\noindent #3\par"
           r"\xdef\nl{\the\prevgraf}}\immediate\write\out{#1 \nl}}",
           r"\begin{document}"]
    for key, label, width, text in items:
        doc.append(r"\measure{%s}{%s}{%s: %s}" % (key, width, label, text))
    doc.append(r"\immediate\closeout\out\end{document}")
    tex = pathlib.Path(workdir) / "m.tex"
    tex.write_text("\n".join(doc))
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "m.tex"],
                       cwd=workdir, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:])
    out = (pathlib.Path(workdir) / "lines.out").read_text().split()
    return dict(zip(out[::2], map(int, out[1::2])))


if __name__ == "__main__":
    paper, workdir = sys.argv[1], sys.argv[2]
    pathlib.Path(workdir).mkdir(parents=True, exist_ok=True)
    order = [("floats/figures/fig_rule.tex", "Figure 1"), ("floats/figures/fig_validity.tex", "Figure 2"),
             ("floats/figures/fig_costbars.tex", "Figure 3"), ("floats/figures/fig_sensitivity.tex", "Figure 4"),
             ("floats/figures/fig_sequential.tex", "Figure 5"), ("floats/tables/tab_notation.tex", "Table 1"),
             ("floats/tables/tab_workloads.tex", "Table 2"), ("floats/tables/tab_main.tex", "Table 3"),
             ("floats/tables/tab_cert.tex", "Table 4"), ("floats/tables/tab_asym.tex", "Table 5"),
             ("floats/tables/tab_real.tex", "Table 6")]
    items = []
    for rel, label in order:
        text, wide = caption_of(pathlib.Path(paper) / rel)
        items.append((pathlib.Path(rel).stem, label, TXT if wide else COL, text))
    t = measure(items, "mathptmx", workdir)
    p = measure(items, "mathpazo", workdir)
    worst = 0
    for key, label, width, text in items:
        plain = re.sub(r"\\[a-zA-Z]+|[{}$~]", "", text)
        ok = "ok" if p[key] <= 2 else "TOO LONG"
        worst = max(worst, p[key])
        print(f"{label:9s} {key:16s} {'wide' if width == TXT else 'col '}  chars={len(plain):4d}  "
              f"times={t[key]}  palatino={p[key]}  {ok}")
    sys.exit(0 if worst <= 2 else 1)
