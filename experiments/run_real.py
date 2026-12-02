"""RQ1 to RQ4 on the real-workload caches built by colab/build_caches.py (CPU only).

Usage:
    python experiments/run_real.py --caches <dir with *.npz> --out results/real [--trials 200]

Experiments per cache (proxy x workload):
  R1_main      targets 0.6 to 0.9, n in {1000, 2000}, five designs, fixed sequence
  R1_plugin    plug-in selection (no guarantee) on the same draws as R1_main, n = 2000
  R3_batched   batched Verify accounting, n = 2000
  R4_seq       sequential calibration (time-uniform betting test)
  R4_seq_batched  the same for GSX with batched (prefix-cached) Verify accounting
  R5_asym      asymmetric targets (0.9, 0.7) and (0.7, 0.9)
  optima       cheapest configuration meeting both targets with all labels (no calibration)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gsx import Cache, Grid, full_view, make_family, population_optimum, run_query  # noqa: E402
from gsx.runner import run_query_sequential  # noqa: E402
from experiments.run_synth import write_csv  # noqa: E402

DELTA = 0.1
GAMMAS = (0.6, 0.7, 0.8, 0.9)
FAMS = ("rc", "fo", "gsx_noverify", "gsx_nodrop", "gsx")


def _seed(name: str, gp: float, gr: float, n: int, trial: int) -> int:
    h = 0
    for ch in f"{name}|{gp}|{gr}|{n}":
        h = (h * 131 + ord(ch)) % (2 ** 31 - 1)
    return int(np.random.SeedSequence([h, trial]).generate_state(1)[0])


def settings():
    rows = []
    for g in GAMMAS:
        for n in (1000, 2000):
            for fam in FAMS:
                rows.append(dict(exp="R1_main", gp=g, gr=g, n=n, family=fam,
                                 selection="fixed_sequence", verify_mode="per_tuple"))
    for g in (0.7, 0.8):
        for fam in ("rc", "gsx"):
            rows.append(dict(exp="R1_plugin", gp=g, gr=g, n=2000, family=fam,
                             selection="empirical", verify_mode="per_tuple"))
        for fam in ("gsx_noverify", "gsx_nodrop", "gsx"):
            rows.append(dict(exp="R3_batched", gp=g, gr=g, n=2000, family=fam,
                             selection="fixed_sequence", verify_mode="batched"))
        for fam in ("rc", "gsx_noverify", "gsx"):
            rows.append(dict(exp="R4_seq", gp=g, gr=g, n=0, family=fam,
                             selection="sequential", verify_mode="per_tuple"))
        rows.append(dict(exp="R4_seq_batched", gp=g, gr=g, n=0, family="gsx",
                         selection="sequential", verify_mode="batched"))
    for gp, gr in ((0.9, 0.7), (0.7, 0.9)):
        for fam in ("rc", "gsx_noverify", "gsx"):
            rows.append(dict(exp="R5_asym", gp=gp, gr=gr, n=2000, family=fam,
                             selection="fixed_sequence", verify_mode="per_tuple"))
    return rows


def run_cache(args):
    path, trials = args
    cache = Cache.load(path)
    grid, fv = Grid.from_cache(cache), full_view(cache)
    fams = {f: make_family(f, grid) for f in FAMS}
    rows, opt_rows = [], []
    for g in GAMMAS:
        for f in FAMS:
            opt = population_optimum(cache, fams[f], g, g)
            opt_rows.append({"cache": cache.name, "gamma": g, "family": f,
                             "opt_cost_norm": opt["cost_norm"], "config": opt["config"]})
    for s in settings():
        T = trials // 2 if s["selection"] == "sequential" else trials
        for t in range(T):
            # Plug-in and batched runs reuse the R1_main draws of the same target and n.
            rng = np.random.default_rng(_seed(cache.name, s["gp"], s["gr"], s["n"] or 2000, t))
            if s["selection"] == "sequential":
                r = run_query_sequential(cache, fams[s["family"]], s["gp"], s["gr"], DELTA, rng,
                                         n1=600, batch=200, n_max=8000,
                                         verify_mode=s["verify_mode"], fv=fv)
            else:
                r = run_query(cache, fams[s["family"]], s["gp"], s["gr"], DELTA, s["n"], rng,
                              selection=s["selection"], verify_mode=s["verify_mode"], fv=fv)
            rows.append({"cache": cache.name, "N": cache.N, "delta": DELTA, **s, "trial": t, **r})
    q = {"cache": cache.name, "N": cache.N, "K": cache.K, **cache.proxy_quality(),
         **{f"meta_{k}": v for k, v in cache.meta.items()},
         "oracle_only_cost": cache.oracle_only_cost()}
    print(f"[real] {cache.name}: {len(rows)} queries", flush=True)
    return rows, opt_rows, q


def run(cache_dir: str, out_dir: str, trials: int = 200, workers: int | None = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
    if not paths:
        raise SystemExit(f"no caches in {cache_dir}")
    rows, opt_rows, q_rows = [], [], []
    with ProcessPoolExecutor(workers or os.cpu_count() or 1) as ex:
        for r, o, q in ex.map(run_cache, [(p, trials) for p in paths]):
            rows += r
            opt_rows += o
            q_rows.append(q)
    write_csv(os.path.join(out_dir, "queries.csv"), rows)
    write_csv(os.path.join(out_dir, "optima.csv"), opt_rows)
    write_csv(os.path.join(out_dir, "workloads.csv"), q_rows)
    print(f"[real] wrote {len(rows)} queries to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", required=True)
    ap.add_argument("--out", default=os.path.join("results", "real"))
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()
    run(args.caches, args.out, args.trials)


if __name__ == "__main__":
    main()
