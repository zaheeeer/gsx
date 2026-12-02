"""Build one gsx.Cache per (workload, proxy) from the shards of colab/gsx_gpu.py (CPU only).

Usage:
    python colab/build_caches.py --results <unzipped GSX_real_results folder> [--out <dir>]
Then:
    python experiments/run_real.py --caches <dir>/caches --out results/real
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from gsx_gpu import W_OUT, short  # noqa: E402
from prompts import WORKLOADS, verify_dir  # noqa: E402
from shards import read_shards  # noqa: E402


def _group(workload: str, t) -> str:
    """Group of a tuple for per-group analysis: the aspect category (ABSA) or the
    entity type (NER)."""
    return t[0] if workload == "absa_acs" else t[1]


def build(results_dir: str, out_dir: str | None = None, w_out: float = W_OUT) -> list:
    from gsx import Cache
    with open(os.path.join(results_dir, "manifest.json")) as f:
        man = json.load(f)
    # The settings of the last oracle phase that finished (runs of the first version of the
    # pipeline did not record them; their last configuration is used instead).
    cfg = dict(man["config"], **man.get("completed_oracle", {}))
    K, N = cfg["K"], cfg["N"]
    out_dir = os.path.join(out_dir or results_dir, "caches")
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for workload in cfg["workloads"]:
        corpus = WORKLOADS[workload]["corpus"]
        with open(os.path.join(results_dir, "data", corpus, "records.jsonl"), encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()][:N]
        gold = {r["id"]: r for r in read_shards(os.path.join(results_dir, "oracle", workload,
                                                             "extract"))}
        variant = man.get(f"verify_variant/{workload}") or cfg.get("verify_variant") or "v1"
        ver = {r["id"]: r for r in read_shards(os.path.join(results_dir, "oracle", workload,
                                                            verify_dir(variant)))}
        for pid in cfg["proxies"]:
            prox = {r["id"]: r for r in read_shards(os.path.join(results_dir, "proxy", workload,
                                                                 short(pid)))}
            ids = [r["id"] for r in recs if r["id"] in gold and r["id"] in ver and r["id"] in prox]
            gcount, m, ecost, vbase = [], [], [], []
            c_rec, c_score, c_gold, c_ver, c_inc = [], [], [], [], []
            missing_checks, proxy_tokens = 0, 0.0
            cand_group, gold_groups = [], []
            for i, rid in enumerate(ids):
                g = {(t[0], t[1]) for t in gold[rid]["tuples"][:K]}
                gold_groups.append(sorted(_group(workload, t) for t in g))
                checks = {(c[0], c[1]): (bool(c[2]), int(c[3])) for c in ver[rid]["checks"]}
                # Shared prefix of the record's verification calls (v2 prompts end with the
                # candidate); v1 prompts fall back to the empty-candidate prompt length.
                pre = ver[rid].get("prefix_tokens")
                base = float(pre) if pre is not None else float(ver[rid]["base_tokens"])
                gcount.append(len(g))
                m.append(float(prox[rid]["m"]))
                ecost.append(gold[rid]["in_tokens"] + w_out * gold[rid]["out_tokens"])
                vbase.append(base)
                proxy_tokens += prox[rid]["in_tokens"] + w_out * prox[rid]["out_tokens"]
                for f1, f2, s in sorted(prox[rid]["tuples"], key=lambda t: -t[2])[:K]:
                    if (f1, f2) not in checks:
                        missing_checks += 1
                        continue
                    yes, n_in = checks[(f1, f2)]
                    cand_group.append(_group(workload, (f1, f2)))
                    c_rec.append(i)
                    c_score.append(float(s))
                    c_gold.append((f1, f2) in g)
                    c_ver.append(yes)
                    c_inc.append(max(0.0, n_in - base) + w_out)
            name = f"{workload}__{short(pid)}"
            cache = Cache(gold_count=gcount, m_score=m, extract_cost=ecost, verify_base=vbase,
                          cand_rec=c_rec, cand_score=c_score, cand_gold=c_gold,
                          cand_verify=c_ver, verify_inc=c_inc, K=K, name=name,
                          meta={"workload": workload, "proxy": pid, "oracle": cfg["oracle"],
                                "verify_variant": variant,
                                "w_out": w_out, "records": len(ids),
                                "missing_checks": missing_checks,
                                "proxy_weighted_tokens_per_record":
                                    proxy_tokens / max(len(ids), 1)})
            path = os.path.join(out_dir, name + ".npz")
            cache.save(path)
            with open(os.path.join(out_dir, name + "__groups.json"), "w") as f:
                json.dump({"cand_group": cand_group, "gold_groups": gold_groups}, f)
            paths.append(path)
            q = cache.proxy_quality()
            print(f"[cache] {name}: N={cache.N} candidates={cache.M} AUROC={q['auroc']:.3f} "
                  f"proxy F1={q['proxy_f1']:.3f} missing checks={missing_checks}")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    build(args.results, args.out)


if __name__ == "__main__":
    main()
