"""Two validity checks that complement run_synth.py (CPU only).

E0_boundary   type-I error of each one-sided bound when the true mean sits exactly
              on the null boundary, for w-values taken from real configurations of
              the synthetic corpus and for the Bernoulli distribution
E5_empirical  plug-in selection WITHOUT any confidence bound (a baseline with no
              guarantee); it reuses the calibration samples of E1_main, so every
              trial is paired with the certified run of the same trial

Usage: python experiments/run_checks.py [--reps 10000] [--trials 200]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gsx import Grid, full_view, make_family, population_optimum, run_query  # noqa: E402
from gsx.bounds import BOUNDS, reject  # noqa: E402
from gsx.policy import Config, evaluate, w_stats  # noqa: E402
from gsx.synth import generate, spec_for  # noqa: E402
from experiments.run_synth import OUT_DIR, _stable_seed, write_csv  # noqa: E402

ALPHA = 0.1
GAMMA = 0.9


def _w_populations():
    """Corpus w-values of the population-optimal GSX and RC configurations
    (medium proxy, gamma = 0.9), plus a Bernoulli population."""
    cache = generate(spec_for("medium", N=50000, K=8, seed=0))
    grid, fv = Grid.from_cache(cache), full_view(cache)
    pops = {}
    for fam in ("gsx", "rc"):
        cfg = population_optimum(cache, make_family(fam, grid), GAMMA, GAMMA)["config"]
        out = evaluate(fv, Config(*cfg))
        wp, wr = w_stats(out["tp"], out["fp"], out["fn"], cache.K, GAMMA, GAMMA)
        pops[f"{fam}_opt_precision"] = wp
        pops[f"{fam}_opt_recall"] = wr
    rng = np.random.default_rng(7)
    pops["bernoulli_0.9"] = (rng.random(200000) < 0.9).astype(float)
    return pops


def _boundary_job(args):
    name, pop, bound, n, reps, seed = args
    m0 = float(pop.mean())  # the true mean: H0 (mean <= m0) holds with equality
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(reps):
        y = pop[rng.integers(0, pop.size, n)]
        rej += bool(reject(bound, y, m0, ALPHA))
    return {"exp": "E0_boundary", "population": name, "bound": bound, "n": n, "alpha": ALPHA,
            "reps": reps, "rejections": rej, "rate": rej / reps, "true_mean": m0,
            "pop_sd": float(pop.std())}


def _empirical_job(args):
    proxy, gamma, fam_name, trials = args
    cache = generate(spec_for(proxy, N=50000, K=8, seed=0))
    grid, fv = Grid.from_cache(cache), full_view(cache)
    fam = make_family(fam_name, grid)
    # Same key as E1_main, so the calibration sample of trial t is the E1_main sample.
    key = {"exp": "E1_main", "proxy": proxy, "gamma": gamma, "n": 2000, "N": 50000, "K": 8,
           "delta": 0.1}
    rows = []
    for t in trials:
        rng = np.random.default_rng(_stable_seed(key, t))
        r = run_query(cache, fam, gamma, gamma, 0.1, 2000, rng, selection="empirical", fv=fv)
        rows.append({"exp": "E5_empirical", "proxy": proxy, "gamma": gamma, "family": fam_name,
                     "selection": "empirical", "n": 2000, "N": 50000, "K": 8, "trial": t, **r})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    t0 = time.time()
    pops = _w_populations()
    jobs, k = [], 0
    for name, pop in pops.items():
        for bound in BOUNDS:
            for n in (500, 2000):
                jobs.append((name, pop, bound, n, args.reps, 1000 + k))
                k += 1
    with ProcessPoolExecutor(args.workers) as ex:
        b_rows = list(ex.map(_boundary_job, jobs))
    write_csv(os.path.join(OUT_DIR, "boundary.csv"), b_rows)
    print(f"E0_boundary: {len(b_rows)} cells in {time.time() - t0:.0f} s")

    chunks = []
    for proxy in ("strong", "medium", "weak", "hard"):
        for gamma in (0.8, 0.9, 0.95):
            for fam in ("rc", "gsx"):
                for s in range(0, args.trials, 50):
                    chunks.append((proxy, gamma, fam, list(range(s, min(s + 50, args.trials)))))
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for part in ex.map(_empirical_job, chunks):
            rows.extend(part)
    write_csv(os.path.join(OUT_DIR, "empirical.csv"), rows)
    print(f"E5_empirical: {len(rows)} queries; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
