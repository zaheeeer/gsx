"""Certification wall-clock time in one process with no other load (CPU only).

The cert_ms column of queries.csv is measured while several worker processes
share the CPU; this script measures the same quantity without contention.
Usage: python experiments/run_timing.py [--trials 200]
"""
from __future__ import annotations

import argparse
import os
import platform
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gsx import Grid, full_view, make_family, run_query  # noqa: E402
from gsx.synth import generate, spec_for  # noqa: E402
from experiments.run_synth import OUT_DIR, write_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()
    cache = generate(spec_for("medium", N=50000, K=8, seed=0))
    grid, fv = Grid.from_cache(cache), full_view(cache)
    rows = []
    for fam in ("rc", "gsx"):
        family = make_family(fam, grid)
        run_query(cache, family, 0.9, 0.9, 0.1, 2000, np.random.default_rng(0), fv=fv)  # warm-up
        for t in range(args.trials):
            r = run_query(cache, family, 0.9, 0.9, 0.1, 2000, np.random.default_rng(10_000 + t),
                          fv=fv)
            rows.append({"exp": "T_timing", "family": fam, "family_size": family.size,
                         "trial": t, "cert_ms": r["cert_ms"], "tested": r["tested"],
                         "python": platform.python_version(), "numpy": np.__version__})
    write_csv(os.path.join(OUT_DIR, "timing.csv"), rows)
    for fam in ("rc", "gsx"):
        ms = np.array([r["cert_ms"] for r in rows if r["family"] == fam])
        print(f"{fam}: median {np.median(ms):.1f} ms, p95 {np.quantile(ms, 0.95):.1f} ms, "
              f"p99 {np.quantile(ms, 0.99):.1f} ms, mean {ms.mean():.1f} ms")


if __name__ == "__main__":
    main()
