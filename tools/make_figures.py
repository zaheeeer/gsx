"""Figures for the paper: vector PDF with embedded TrueType fonts (and optional 600-dpi PNG).

Palette. Fills, bands, and zones use the six colors of the reference design
(#8F86B4, #B7ACCD, #DBCCE2, #D6A3B1, #E8CCAB, #A8C3B5). Those pastels are too light and
too gray to carry identity on thin marks (the dataviz palette validator fails them), so
lines and markers use darker "ink" steps of the same four hues, chosen with the
validator on all pairs in light mode: lightness band, chroma floor, contrast >= 3:1, and
normal-vision separation >= 15 pass; the protan separation of rose and sage is 7.8, in
the band that requires secondary encoding. Every figure supplies it: hue encodes the
design (GSX lavender, RC rose), line style encodes the method, and markers, hatches, and
legends repeat the identity.

Usage: python tools/make_figures.py --paper <paper folder> [--png]
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "synthetic")
COL_W, TEXT_W = 3.33, 7.0  # inches; acmart sigconf column and text widths

PASTEL = {"lavender": "#8F86B4", "lilac": "#B7ACCD", "mist": "#DBCCE2", "rose": "#D6A3B1",
          "peach": "#E8CCAB", "sage": "#A8C3B5"}
INK = {"lavender": "#6D59A7", "rose": "#BD5B7C", "ochre": "#C58525", "sage": "#056C4A"}
NAVY = "#36486B"
TEXT = "#222222"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": "#3A3A3A",
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E7E3EE", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6,
    "lines.markersize": 5, "savefig.pad_inches": 0.03, "hatch.linewidth": 0.6,
})

DESIGN = {  # entity -> ink, fill, marker, hatch
    "gsx": ("GSX", INK["lavender"], PASTEL["mist"], "o", ""),
    "rc": ("RC", INK["rose"], PASTEL["rose"], "s", "////"),
    "gsx_noverify": ("NoVerify", INK["ochre"], PASTEL["peach"], "^", "\\\\\\\\"),
    "gsx_nodrop": ("NoDrop", INK["sage"], PASTEL["sage"], "D", "...."),
}


def tag(ax, letter, x=-0.2, y=1.06):
    """Panel tag in the style of the reference design: a navy box with a white letter."""
    ax.text(x, y, letter, transform=ax.transAxes, ha="center", va="center", fontsize=9,
            fontweight="bold", color="white", zorder=10,
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.12", fc=NAVY, ec="none"))


def _save(fig, path, png):
    fig.savefig(path, bbox_inches="tight")
    if png:
        fig.savefig(path[:-4] + ".png", bbox_inches="tight", dpi=600)
    plt.close(fig)


def _zone(ax, lo, hi, face, hatch, hatch_ink):
    kw = dict(facecolor=face, edgecolor=hatch_ink, linewidth=0, hatch=hatch)
    try:
        r = Rectangle((lo, -0.08), hi - lo, 0.16, hatchcolor=hatch_ink, **kw)
    except (AttributeError, TypeError):  # matplotlib without hatchcolor
        r = Rectangle((lo, -0.08), hi - lo, 0.16, **kw)
    ax.add_patch(r)
    ax.add_patch(Rectangle((lo, -0.08), hi - lo, 0.16, fill=False, edgecolor=NAVY, linewidth=0.7))


def fig_rule(path, png=False):
    """Decision rule of a GSX configuration on one illustrative record."""
    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.62, 1.62)
    ax.axis("off")
    d, a = 0.35, 0.72
    _zone(ax, 0.0, d, PASTEL["peach"], "////", INK["ochre"])
    _zone(ax, d, a, PASTEL["mist"], "....", INK["lavender"])
    _zone(ax, a, 1.0, PASTEL["sage"], "", INK["sage"])
    for lo, hi, name in ((0.0, d, "DROP"), (d, a, "VERIFY"), (a, 1.0, "ACCEPT")):
        ax.text((lo + hi) / 2, -0.22, name, ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(0.0, -0.12, "0", ha="center", va="top", fontsize=9)
    ax.text(1.0, -0.12, "1", ha="center", va="top", fontsize=9)
    ax.text(d, 0.11, "$d$", ha="center", va="bottom", fontsize=9)
    ax.text(a, 0.11, "$a$", ha="center", va="bottom", fontsize=9)
    ax.text(0.5, -0.45, "proxy score $s(t)$ of a candidate tuple", ha="center", va="top",
            fontsize=9)
    cands = [(0.93, "FOOD#QUALITY, neg", 0.86, "right", 1.0),
             (0.64, "SERVICE#GENERAL, pos", 0.58, "center", 0.58),
             (0.14, "DRINKS#PRICES, pos", 0.30, "left", 0.0)]
    for s, lab, y, ha, xt in cands:
        ax.plot([s, s], [0.0, y - 0.03], color=NAVY, linewidth=0.7)
        ax.plot([s], [0.0], marker="o", color=NAVY, markersize=4.5, markeredgecolor="white",
                markeredgewidth=0.6)
        ax.text(xt, y, lab, ha=ha, va="bottom", fontsize=9)
    ax.add_patch(FancyBboxPatch((0.0, 1.13), 1.0, 0.46,
                                boxstyle="round,pad=0.01,rounding_size=0.04",
                                facecolor="#F5F2F9", edgecolor=NAVY, linewidth=0.8))
    ax.text(0.5, 1.47, "Record rule: EXTRACT the record", ha="center", va="center", fontsize=9)
    ax.text(0.5, 1.25, "if $\\mathrm{min}_t\\,s(t) < b$ or $m(x) > \\mu$", ha="center",
            va="center", fontsize=9)
    _save(fig, path, png)


def _ecdf(v):
    v = np.sort(np.asarray(v))
    return v, np.arange(1, v.size + 1) / v.size


def fig_validity(path, png=False):
    q = pd.read_csv(os.path.join(RES, "queries.csv"))
    emp = pd.read_csv(os.path.join(RES, "empirical.csv"))
    e1 = q[q.exp == "E1_main"]
    series = [(e1[e1.family == "gsx"], "GSX, certified", INK["lavender"], "-"),
              (e1[e1.family == "rc"], "RC, certified", INK["rose"], "-"),
              (emp[emp.family == "gsx"], "GSX, plug-in", INK["lavender"], (0, (4, 2))),
              (emp[emp.family == "rc"], "RC, plug-in", INK["rose"], (0, (1.2, 1.6)))]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.axvspan(-0.03, 0.0, color=PASTEL["rose"], alpha=0.25, linewidth=0)
    ax.text(-0.0285, 0.93, "target\nmissed", fontsize=9, ha="left", va="top", color=TEXT)
    for s, lab, color, ls in series:
        slack = np.minimum(s.precision - s.gamma, s.recall - s.gamma)
        x, y = _ecdf(slack)
        ax.step(x, y, where="post", color=color, linestyle=ls, label=lab, linewidth=1.7)
    ax.axvline(0.0, color="#3A3A3A", linewidth=0.8)
    ax.axhline(0.1, color=NAVY, linewidth=0.8, linestyle=(0, (1, 2)))
    ax.text(0.118, 0.115, "$\\delta=0.1$", fontsize=9, ha="right", va="bottom", color=NAVY)
    ax.set_xlim(-0.03, 0.12)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("realized slack $\\min(\\mathrm{Prec}-\\gamma,\\ \\mathrm{Rec}-\\gamma)$")
    ax.set_ylabel("fraction of queries")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=2.4,
              columnspacing=1.2, borderaxespad=0.2)
    _save(fig, path, png)


def _agg(s, by):
    """Mean cost, its standard deviation, and mean calibration cost, in percent of oracle-only."""
    g = s.groupby(by).agg(cost=("cost_norm", "mean"), sd=("cost_norm", "std"),
                          calib=("calib_share", "mean")).reset_index()
    g[["cost", "sd", "calib"]] *= 100.0
    return g


def _line(ax, g, x, ink, fill, marker, ls, label, band=True):
    if band:
        ax.fill_between(g[x], g.cost - g.sd, g.cost + g.sd, color=fill, alpha=0.55, linewidth=0)
    ax.plot(g[x], g.cost, color=ink, marker=marker, linestyle=ls, label=label,
            markerfacecolor=fill, markeredgecolor=ink, markeredgewidth=1.0, markersize=5.5)


def fig_sensitivity(path, png=False):
    q = pd.read_csv(os.path.join(RES, "queries.csv"))
    base = q[(q.exp == "E1_main") & (q.proxy == "medium") & np.isclose(q.gamma, 0.9)]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.05))
    g_ink, g_fill = INK["lavender"], PASTEL["mist"]
    r_ink, r_fill = INK["rose"], PASTEL["rose"]
    # (a) calibration draws n
    ax = axes[0]
    s = pd.concat([q[q.exp == "E3_n"], base[base.family.isin(["rc", "gsx"])]])
    _line(ax, _agg(s[s.family == "rc"], "n"), "n", r_ink, r_fill, "s", "-", "RC")
    _line(ax, _agg(s[s.family == "gsx"], "n"), "n", g_ink, g_fill, "o", "-", "GSX")
    gc = _agg(s[s.family == "gsx"], "n")
    ax.plot(gc.n, gc.calib, color=NAVY, marker="^", linestyle=(0, (1, 1.5)),
            markerfacecolor="white", markeredgecolor=NAVY, label="GSX calibration")
    ax.set_xscale("log", base=2)
    ax.set_xticks([500, 1000, 2000, 4000, 8000], ["500", "1k", "2k", "4k", "8k"])
    ax.minorticks_off()
    ax.set_xlabel("calibration draws $n$")
    ax.set_ylabel("cost (% of oracle-only)")
    ax.set_ylim(0, 65)
    tag(ax, "a", x=-0.27)
    # (b) corpus size N
    ax = axes[1]
    s = pd.concat([q[q.exp == "E3_N"], base[base.family.isin(["rc", "gsx"])]])
    _line(ax, _agg(s[s.family == "rc"], "N"), "N", r_ink, r_fill, "s", "-", "RC")
    _line(ax, _agg(s[s.family == "gsx"], "N"), "N", g_ink, g_fill, "o", "-", "GSX")
    ax.set_xscale("log")
    ax.set_xticks([10000, 20000, 50000, 100000, 200000], ["10k", "20k", "50k", "100k", "200k"])
    ax.minorticks_off()
    ax.set_xlabel("corpus records $N$")
    ax.set_ylim(0, 65)
    tag(ax, "b")
    # (c) tuple cap K: betting (solid) versus Hoeffding (dashed)
    ax = axes[2]
    s = q[q.exp == "E3_K"]
    for fam, ink, fill, mk in (("rc", r_ink, r_fill, "s"), ("gsx", g_ink, g_fill, "o")):
        _line(ax, _agg(s[(s.family == fam) & (s.bound == "betting")], "K"), "K", ink, fill, mk,
              "-", None)
        _line(ax, _agg(s[(s.family == fam) & (s.bound == "hoeffding")], "K"), "K", ink, fill,
              "D" if fam == "gsx" else "v", (0, (4, 2)), None, band=False)
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16], ["4", "8", "16"])
    ax.minorticks_off()
    ax.set_xlabel("tuple cap $K$")
    ax.set_ylim(0, 112)
    tag(ax, "c")
    handles = [Line2D([], [], color=g_ink, marker="o", markerfacecolor=g_fill, label="GSX"),
               Line2D([], [], color=r_ink, marker="s", markerfacecolor=r_fill, label="RC"),
               Line2D([], [], color=NAVY, marker="^", markerfacecolor="white",
                      linestyle=(0, (1, 1.5)), label="GSX calibration"),
               Line2D([], [], color="#555555", linestyle="-", label="betting test"),
               Line2D([], [], color="#555555", linestyle=(0, (4, 2)), label="Hoeffding test (c)"),
               Patch(facecolor=PASTEL["mist"], alpha=0.8, label="$\\pm$ 1 s.d.")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08),
               handlelength=2.2, columnspacing=1.1)
    fig.tight_layout(w_pad=1.2)
    _save(fig, path, png)


def fig_cost_bars(path, png=False):
    """Cost of four designs per proxy at each target (grouped bars, mean and s.d.)."""
    q = pd.read_csv(os.path.join(RES, "queries.csv"))
    e1 = q[q.exp == "E1_main"]
    proxies = ["strong", "medium", "weak", "hard"]
    fams = ["rc", "gsx_noverify", "gsx_nodrop", "gsx"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.05), sharey=True)
    w = 0.19
    for ax, gamma, letter in zip(axes, (0.8, 0.9, 0.95), "abc"):
        for j, fam in enumerate(fams):
            lab, ink, fill, _, hatch = DESIGN[fam]
            m = [100 * e1[(e1.proxy == p) & np.isclose(e1.gamma, gamma) &
                          (e1.family == fam)].cost_norm.mean() for p in proxies]
            sd = [100 * e1[(e1.proxy == p) & np.isclose(e1.gamma, gamma) &
                           (e1.family == fam)].cost_norm.std() for p in proxies]
            x = np.arange(len(proxies)) + (j - 1.5) * (w + 0.02)
            kw = dict(color=fill, edgecolor=ink, linewidth=0.9, hatch=hatch, label=lab)
            try:
                ax.bar(x, m, w, hatchcolor=ink, **kw)
            except (AttributeError, TypeError):
                ax.bar(x, m, w, **kw)
            ax.errorbar(x, m, yerr=sd, fmt="none", ecolor="#333333", elinewidth=0.8, capsize=1.8)
        ax.axhline(100, color=NAVY, linewidth=0.8, linestyle=(0, (4, 2)))
        ax.set_xticks(range(len(proxies)), proxies)
        ax.set_xlabel(f"proxy ($\\gamma={gamma}$)")
        ax.set_ylim(0, 112)
        tag(ax, letter, x=-0.12 if letter != "a" else -0.24)
    axes[0].set_ylabel("cost (% of oracle-only)")
    h, l = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color=NAVY, linestyle=(0, (4, 2))))
    l.append("oracle-only")
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08), handlelength=2.0)
    fig.tight_layout(w_pad=0.8)
    _save(fig, path, png)


def fig_sequential(path, png=False):
    """Excess cost of each fixed calibration size over sequential calibration (GSX)."""
    q = pd.read_csv(os.path.join(RES, "queries.csv"))
    x = pd.read_csv(os.path.join(RES, "extra.csv"))
    e1 = q[(q.exp == "E1_main") & (q.family == "gsx")]
    proxies, gammas = ["strong", "medium", "weak", "hard"], [0.8, 0.9, 0.95]
    series = {1000: ("$n=1{,}000$", INK["ochre"], PASTEL["peach"], "^"),
              2000: ("$n=2{,}000$", INK["lavender"], PASTEL["mist"], "o"),
              4000: ("$n=4{,}000$", INK["sage"], PASTEL["sage"], "s")}
    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    pos, labels = [], []
    for i, proxy in enumerate(proxies):
        for j, g in enumerate(gammas):
            pos.append(i * 4.0 + 1.15 * j)
            labels.append(f"{g:g}"[1:])  # .8, .9, .95
    ax.axhline(0.0, color=NAVY, linewidth=1.0, label="sequential")
    for n, (lab, ink, fill, mk) in series.items():
        ys = []
        for proxy in proxies:
            for g in gammas:
                seq = x[(x.exp == "E6_seq") & (x.proxy == proxy) & np.isclose(x.gamma_p, g) &
                        (x.family == "gsx")].cost_norm.mean()
                if n == 2000:
                    f = e1[(e1.proxy == proxy) & np.isclose(e1.gamma, g)].cost_norm.mean()
                else:
                    f = x[(x.exp == "E6_fixed") & (x.n == n) & (x.proxy == proxy) &
                          np.isclose(x.gamma_p, g) & (x.family == "gsx")].cost_norm.mean()
                ys.append(100 * (f - seq))
        ax.plot(pos, ys, linestyle="none", marker=mk, markersize=5.5, markerfacecolor=fill,
                markeredgecolor=ink, markeredgewidth=1.1, label=lab)
    ax.set_xticks(pos, labels)
    for i, proxy in enumerate(proxies):
        ax.text(i * 4.0 + 1.15, -0.13, proxy, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=9)
    ax.set_xlim(-0.7, pos[-1] + 0.7)
    ax.set_ylabel("fixed $n$ minus sequential\n(points of oracle-only cost)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=4, handlelength=1.3,
              columnspacing=0.8, handletextpad=0.4, borderaxespad=0.2)
    _save(fig, path, png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--png", action="store_true", help="also write 600-dpi PNG previews")
    args = ap.parse_args()
    out = os.path.join(args.paper, "assets")
    os.makedirs(out, exist_ok=True)
    fig_rule(os.path.join(out, "fig_rule.pdf"), args.png)
    fig_validity(os.path.join(out, "fig_validity.pdf"), args.png)
    fig_sensitivity(os.path.join(out, "fig_sensitivity.pdf"), args.png)
    fig_cost_bars(os.path.join(out, "fig_cost_bars.pdf"), args.png)
    if os.path.exists(os.path.join(RES, "extra.csv")):
        fig_sequential(os.path.join(out, "fig_sequential.pdf"), args.png)
    print("figures written to", out)


if __name__ == "__main__":
    main()
