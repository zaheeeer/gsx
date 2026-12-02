"""E8: when does Verify pay? (synthetic, CPU only)

The medium proxy at gamma = 0.95 and 0.9, with the accuracy of Verify (yes-rate on oracle
tuples, yes-rate on other candidates) and its prompt length varied. The default corpus has
Verify at 0.96 / 0.08 (Youden's J 0.88) and a per-call cost of 0.38 extractions; the real
oracle measured about 0.88 / 0.23 (J 0.65) at 0.71 to 0.83 extractions. Every cell reports
the best cost with all labels known (no calibration) and the certified cost over 200 paired
draws, for GSX and for NoVerify.

Usage: python experiments/run_verify_sweep.py [--trials 200]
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
from gsx.synth import generate, spec_for  # noqa: E402
from experiments.run_synth import OUT_DIR, _stable_seed, write_csv  # noqa: E402

ACCURACY = [(0.98, 0.02), (0.96, 0.08), (0.90, 0.15), (0.88, 0.23)]  # (v_tp, v_fp)
PROMPT = [150, 320]  # Verify prompt tokens: per-call cost 0.38 and 0.74 of an extraction


def _cell(args):
    v_tp, v_fp, p_verify, gamma, trials = args
    cache = generate(spec_for("medium", N=50000, K=8, seed=0, v_tp=v_tp, v_fp=v_fp,
                              p_verify=p_verify))
    grid, fv = Grid.from_cache(cache), full_view(cache)
    ratio = float((cache.verify_base.mean() + cache.verify_inc.mean()) / cache.extract_cost.mean())
    rows = []
    for fam in ("gsx_noverify", "gsx"):
        family = make_family(fam, grid)
        best = population_optimum(cache, family, gamma, gamma)["cost_norm"]
        key = {"exp": "E8_verify", "proxy": "medium", "gamma": gamma, "n": 2000, "N": 50000,
               "K": 8, "delta": v_tp * 100 + v_fp + p_verify}  # same draws for both designs
        for t in range(trials):
            r = run_query(cache, family, gamma, gamma, 0.1, 2000,
                          np.random.default_rng(_stable_seed(key, t)), fv=fv)
            rows.append({"exp": "E8_verify", "v_tp": v_tp, "v_fp": v_fp, "youden_j": v_tp - v_fp,
                         "p_verify": p_verify, "verify_cost_ratio": ratio, "gamma": gamma,
                         "family": fam, "best_cost_norm": best, "trial": t, **r})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()
    t0 = time.time()
    jobs = [(a, b, p, g, args.trials) for a, b in ACCURACY for p in PROMPT for g in (0.95, 0.9)]
    rows = []
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        for part in ex.map(_cell, jobs):
            rows += part
    write_csv(os.path.join(OUT_DIR, "verify_sweep.csv"), rows)
    print(f"E8: {len(rows)} queries in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
