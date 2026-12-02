"""Synthetic study for RQ1 to RQ4.

Writes per-query rows to results/synthetic/queries.csv, population optima to
results/synthetic/optima.csv, and proxy-quality summaries to
results/synthetic/workloads.csv. Every number here describes the synthetic
generator in gsx/synth.py, not a real model.

Usage:
    python experiments/run_synth.py --trials 200 --workers 2
"""
from __future__ import annotations

import argparse
import csv
import functools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gsx import Grid, full_view, make_family, population_optimum, run_query  # noqa: E402
from gsx.synth import generate, spec_for  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results",
                       "synthetic")
DELTA = 0.1
N_DEFAULT, K_DEFAULT, n_DEFAULT = 50_000, 8, 2000
MAIN_FAMILIES = ("rc", "fo", "gsx_noverify", "gsx_nodrop", "gsx_noroute", "gsx")


def settings():
    """Every (experiment, workload, method) setting of the study."""
    rows = []
    base = dict(N=N_DEFAULT, K=K_DEFAULT, n=n_DEFAULT, delta=DELTA, bound="betting",
                selection="fixed_sequence", rho=0.3, verify_mode="per_tuple")
    # E1: RQ1 and RQ2, main comparison
    for proxy in ("strong", "medium", "weak", "hard"):
        for gamma in (0.8, 0.9, 0.95):
            for fam in MAIN_FAMILIES:
                rows.append(dict(base, exp="E1_main", proxy=proxy, gamma=gamma, family=fam))
    # E2: RQ3, certification ablation on the medium proxy at gamma = 0.9
    for fam in ("rc", "gsx"):
        for bound in ("hoeffding", "hb", "eb", "betting_tu", "betting"):
            for sel in ("fixed_sequence", "bonferroni"):
                rows.append(dict(base, exp="E2_cert", proxy="medium", gamma=0.9, family=fam,
                                 bound=bound, selection=sel))
    for rho in (0.1, 0.2, 0.5):
        rows.append(dict(base, exp="E2_rho", proxy="medium", gamma=0.9, family="gsx", rho=rho))
    for fam in ("gsx_noverify", "gsx"):
        rows.append(dict(base, exp="E2_batched", proxy="medium", gamma=0.9, family=fam,
                         verify_mode="batched"))
    # E3: RQ4, sensitivity on the medium proxy at gamma = 0.9
    for fam in ("rc", "gsx"):
        for n in (500, 1000, 4000, 8000):
            rows.append(dict(base, exp="E3_n", proxy="medium", gamma=0.9, family=fam, n=n))
        for N in (10_000, 20_000, 100_000, 200_000):
            rows.append(dict(base, exp="E3_N", proxy="medium", gamma=0.9, family=fam, N=N))
        for K in (4, 16):
            for bound in ("hoeffding", "betting"):
                rows.append(dict(base, exp="E3_K", proxy="medium", gamma=0.9, family=fam, K=K,
                                 bound=bound))
    for fam in ("rc", "gsx"):
        for bound in ("hoeffding", "betting"):
            rows.append(dict(base, exp="E3_K", proxy="medium", gamma=0.9, family=fam, bound=bound))
    # E4: RQ1, validity at three failure probabilities in an aggressive setting
    for delta in (0.05, 0.1, 0.2):
        for fam in ("rc", "gsx"):
            rows.append(dict(base, exp="E4_delta", proxy="strong", gamma=0.95, family=fam,
                             delta=delta, trials=500))
    for i, r in enumerate(rows):
        r["setting"] = i
    return rows


@functools.lru_cache(maxsize=8)
def _workload(proxy: str, N: int, K: int):
    cache = generate(spec_for(proxy, N=N, K=K, seed=0))
    return cache, Grid.from_cache(cache), full_view(cache)


def run_chunk(setting: dict, trials: list) -> list:
    cache, grid, fv = _workload(setting["proxy"], setting["N"], setting["K"])
    fam = make_family(setting["family"], grid)
    out = []
    for t in trials:
        rng = np.random.default_rng(_stable_seed(setting, t))
        r = run_query(cache, fam, setting["gamma"], setting["gamma"], setting["delta"],
                      setting["n"], rng, bound=setting["bound"], selection=setting["selection"],
                      rho=setting["rho"], verify_mode=setting["verify_mode"], fv=fv)
        out.append({**setting, "trial": t, **r})
    return out


def _stable_seed(setting: dict, trial: int) -> int:
    # Deterministic across processes. Families share the seed within an experiment
    # cell, so their calibration samples are paired.
    key = "|".join(str(setting[k]) for k in ("exp", "proxy", "gamma", "n", "N", "K", "delta"))
    h = 0
    for ch in key:
        h = (h * 131 + ord(ch)) % (2 ** 31 - 1)
    return int(np.random.SeedSequence([h, trial]).generate_state(1)[0])


def optimum_rows():
    rows = []
    for proxy in ("strong", "medium", "weak", "hard"):
        cache, grid, _ = _workload(proxy, N_DEFAULT, K_DEFAULT)
        for gamma in (0.8, 0.9, 0.95):
            for fam_name in MAIN_FAMILIES:
                opt = population_optimum(cache, make_family(fam_name, grid), gamma, gamma)
                rows.append({"proxy": proxy, "gamma": gamma, "family": fam_name,
                             "opt_cost_norm": opt["cost_norm"], "config": opt["config"]})
    return rows


def workload_rows():
    rows = []
    for proxy in ("strong", "medium", "weak", "hard"):
        cache, grid, _ = _workload(proxy, N_DEFAULT, K_DEFAULT)
        q = cache.proxy_quality()
        fam = make_family("gsx", grid)
        rows.append({"proxy": proxy, "N": cache.N, "K": cache.K, **q,
                     "gsx_family_size": fam.size,
                     "rc_family_size": make_family("rc", grid).size,
                     "mean_extract_cost": float(cache.extract_cost.mean()),
                     "mean_verify_call_cost": float((cache.verify_base[cache.cand_rec]
                                                     + cache.verify_inc).mean())})
    return rows


def write_csv(path: str, rows: list) -> None:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="", help="comma-separated experiment prefixes to run")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    sets = settings()
    if args.only:
        keep = tuple(args.only.split(","))
        sets = [s for s in sets if s["exp"].startswith(keep)]
    jobs = []
    chunk = 50
    for s in sets:
        trials = s.get("trials", args.trials)
        for start in range(0, trials, chunk):
            jobs.append((s, list(range(start, min(trials, start + chunk)))))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_chunk, s, tr) for s, tr in jobs]
        for i, fut in enumerate(as_completed(futs)):
            rows.extend(fut.result())
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(futs)} chunks, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["setting"], r["trial"]))
    suffix = "" if not args.only else "_" + args.only.replace(",", "_")
    write_csv(os.path.join(OUT_DIR, f"queries{suffix}.csv"), rows)
    if not args.only:
        write_csv(os.path.join(OUT_DIR, "optima.csv"), optimum_rows())
        write_csv(os.path.join(OUT_DIR, "workloads.csv"), workload_rows())
    print(f"done: {len(rows)} queries in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
