"""Synthetic experiments added in revision 2 (CPU only).

E6_seq    sequential calibration (time-uniform betting test, data-dependent stopping)
E6_fixed  fixed calibration sizes n in {1000, 4000}, the comparison points for E6_seq
          (n = 2000 is E1_main)
E7_asym   asymmetric targets (gamma_P, gamma_R) in {(0.95, 0.8), (0.8, 0.95)}
Usage: python experiments/run_extra.py [--trials 200]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gsx import Grid, full_view, make_family, run_query  # noqa: E402
from gsx.runner import run_query_sequential  # noqa: E402
from gsx.synth import generate, spec_for  # noqa: E402
from experiments.run_synth import OUT_DIR, _stable_seed, write_csv  # noqa: E402


def _job(args):
    exp, proxy, gp, gr, fam_name, trials = args[:6]
    n_fixed = args[6] if len(args) > 6 else 2000
    cache = generate(spec_for(proxy, N=50000, K=8, seed=0))
    grid, fv = Grid.from_cache(cache), full_view(cache)
    fam = make_family(fam_name, grid)
    rows = []
    for t in trials:
        if exp == "E6_seq":
            key = {"exp": "E6_seq", "proxy": proxy, "gamma": gp, "n": 0, "N": 50000, "K": 8,
                   "delta": 0.1}
            r = run_query_sequential(cache, fam, gp, gr, 0.1,
                                     np.random.default_rng(_stable_seed(key, t)), fv=fv)
        else:
            key = {"exp": exp, "proxy": proxy, "gamma": gp * 10 + gr, "n": n_fixed,
                   "N": 50000, "K": 8, "delta": 0.1}
            r = run_query(cache, fam, gp, gr, 0.1, n_fixed,
                          np.random.default_rng(_stable_seed(key, t)), fv=fv)
        rows.append({"exp": exp, "proxy": proxy, "gamma_p": gp, "gamma_r": gr,
                     "family": fam_name, "n": n_fixed if exp != "E6_seq" else 0, "trial": t,
                     **r})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()
    t0 = time.time()
    jobs = []
    for proxy in ("strong", "medium", "weak", "hard"):
        for g in (0.8, 0.9, 0.95):
            for fam in ("rc", "gsx_noverify", "gsx"):
                for s in range(0, args.trials, 50):
                    jobs.append(("E6_seq", proxy, g, g, fam, list(range(s, min(s + 50, args.trials)))))
                    for n in (1000, 4000):
                        jobs.append(("E6_fixed", proxy, g, g, fam,
                                     list(range(s, min(s + 50, args.trials))), n))
        for gp, gr in ((0.95, 0.8), (0.8, 0.95)):
            for fam in ("rc", "gsx_noverify", "gsx_nodrop", "gsx"):
                for s in range(0, args.trials, 50):
                    jobs.append(("E7_asym", proxy, gp, gr, fam,
                                 list(range(s, min(s + 50, args.trials)))))
    rows = []
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        for part in ex.map(_job, jobs):
            rows += part
    write_csv(os.path.join(OUT_DIR, "extra.csv"), rows)
    print(f"extra: {len(rows)} queries in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
