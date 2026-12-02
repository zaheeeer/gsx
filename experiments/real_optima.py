"""Best costs on the real workloads with all labels known and no calibration (CPU only).

For every cache and target, the cheapest configuration of RC, NoVerify, and GSX (per-tuple
and batched Verify accounting) that meets both targets on the whole corpus, whether that
GSX configuration uses a verification band, and the proxy-to-oracle token ratio t used for
the break-even price ratio of Section 6.6.

Usage: python experiments/real_optima.py --caches <dir> --out results/real
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gsx import Cache, Grid, make_family, population_optimum  # noqa: E402
from experiments.run_synth import write_csv  # noqa: E402

GAMMAS = (0.6, 0.7, 0.8, 0.9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", required=True)
    ap.add_argument("--out", default=os.path.join("results", "real"))
    args = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(args.caches, "*.npz"))):
        c = Cache.load(path)
        grid = Grid.from_cache(c)
        t = float(c.meta["proxy_weighted_tokens_per_record"]) / (c.oracle_only_cost() / c.N)
        for g in GAMMAS:
            for fam, mode in (("rc", "per_tuple"), ("gsx_noverify", "per_tuple"),
                              ("gsx", "per_tuple"), ("gsx", "batched")):
                o = population_optimum(c, make_family(fam, grid), g, g, verify_mode=mode)
                cfg = o["config"]
                rows.append({"cache": c.name, "gamma": g, "family": fam, "verify_mode": mode,
                             "opt_cost_norm": o["cost_norm"], "config": cfg,
                             "uses_verify_band": bool(cfg is not None and cfg[1] < cfg[0]),
                             "proxy_token_ratio": t})
        print(f"[optima] {c.name}", flush=True)
    write_csv(os.path.join(args.out, "optima_all.csv"), rows)


if __name__ == "__main__":
    main()
