"""Per-group precision and recall of certified outputs (M4): aspect categories for ABSA,
entity types for NER. Corpus-level targets give no per-group guarantee; this measures how
far groups fall from the corpus-level target.

Usage: python experiments/per_group.py --caches <dir> --out results/real [--trials 50]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gsx import Cache, Grid, make_family, take  # noqa: E402
from gsx.certify import select_fixed_sequence  # noqa: E402
from gsx.policy import candidate_actions, record_extract  # noqa: E402
from experiments.run_real import _seed  # noqa: E402
from experiments.run_synth import write_csv  # noqa: E402

MIN_GOLD = 100  # groups with fewer oracle tuples are reported but not summarized


def per_group(cache, groups, cfg, sampled):
    """tp, fp, fn per group when drawn records get the oracle output and cfg runs on the rest."""
    from gsx.cache import full_view
    fv = full_view(cache)
    cg = np.asarray(groups["cand_group"])
    gold_groups = groups["gold_groups"]
    names = sorted(set(cg.tolist()) | {g for gg in gold_groups for g in gg})
    tp = {g: 0 for g in names}
    fp = dict(tp)
    fn = dict(tp)
    if cfg is None:
        ext = np.ones(cache.N, dtype=bool)
        acc = np.zeros(cache.M, dtype=bool)
    else:
        ext = record_extract(fv, cfg.b, cfg.mu) | sampled
        acc, _ = candidate_actions(fv, cfg.a, cfg.d)
    acc = acc & ~ext[cache.cand_rec]
    for i, gg in enumerate(gold_groups):
        if ext[i]:
            for g in gg:
                tp[g] += 1
    hit = {}
    for j in np.flatnonzero(acc):
        g = cg[j]
        if cache.cand_gold[j]:
            tp[g] += 1
            key = (int(cache.cand_rec[j]), g)
            hit[key] = hit.get(key, 0) + 1
        else:
            fp[g] += 1
    for i, gg in enumerate(gold_groups):
        if ext[i]:
            continue
        for g in set(gg):
            fn[g] += gg.count(g) - hit.get((i, g), 0)
    return tp, fp, fn


def run(cache_dir, out_dir, trials=50, gammas=(0.7, 0.8), n=2000, delta=0.1):
    rows = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "*.npz"))):
        cache = Cache.load(path)
        with open(path[:-4] + "__groups.json") as f:
            groups = json.load(f)
        grid = Grid.from_cache(cache)
        for fam_name in ("rc", "gsx"):
            fam = make_family(fam_name, grid)
            for g in gammas:
                for t in range(trials):
                    rng = np.random.default_rng(_seed(cache.name, g, g, n, t))
                    idx = rng.integers(0, cache.N, size=n)
                    n1 = int(round(0.3 * n))
                    cfg, _ = select_fixed_sequence(take(cache, idx[:n1]), take(cache, idx[n1:]),
                                                   fam, g, g, "betting", delta)
                    sampled = np.zeros(cache.N, dtype=bool)
                    sampled[np.unique(idx)] = True
                    tp, fp, fn = per_group(cache, groups, cfg, sampled)
                    T, F, M = sum(tp.values()), sum(fp.values()), sum(fn.values())
                    for grp in tp:
                        gold = tp[grp] + fn[grp]
                        rows.append({"cache": cache.name, "family": fam_name, "gamma": g,
                                     "trial": t, "group": grp, "gold_tuples": gold,
                                     "precision": tp[grp] / (tp[grp] + fp[grp]) if tp[grp] + fp[grp] else 1.0,
                                     "recall": tp[grp] / gold if gold else 1.0,
                                     "corpus_precision": T / (T + F) if T + F else 1.0,
                                     "corpus_recall": T / (T + M) if T + M else 1.0})
        print(f"[per-group] {cache.name}", flush=True)
    write_csv(os.path.join(out_dir, "per_group.csv"), rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", required=True)
    ap.add_argument("--out", default=os.path.join("results", "real"))
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()
    run(args.caches, args.out, args.trials)


if __name__ == "__main__":
    main()
