"""Yes-rate of the first run's verification prompt (v1) on the oracle's own tuples, by the
number of oracle tuples in the sentence (Section 5 of the paper), and a check that no proxy
output holds a duplicate tuple.

Usage: python -I experiments/diagnose_verify_v1.py <unzipped first-run results folder>
"""
import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "colab"))
from shards import read_shards
res = sys.argv[1]
for wl in ("absa_acs", "ner"):
    gold = {r["id"]: r for r in read_shards(os.path.join(res, "oracle", wl, "extract"))}
    ver = {r["id"]: r for r in read_shards(os.path.join(res, "oracle", wl, "verify"))}
    by_k = collections.defaultdict(lambda: [0, 0])
    other = [0, 0]
    for rid, v in ver.items():
        g = {(t[0], t[1]) for t in gold[rid]["tuples"]}
        k = min(len(g), 5)
        for c in v["checks"]:
            if (c[0], c[1]) in g:
                by_k[k][0] += bool(c[2]); by_k[k][1] += 1
            else:
                other[0] += bool(c[2]); other[1] += 1
    print(wl, "yes-rate on oracle tuples by #oracle tuples in record:",
          {k: f"{a/b:.2f} (n={b})" for k, (a, b) in sorted(by_k.items())},
          f"| other candidates {other[0]/max(other[1],1):.2f} (n={other[1]})")
    # proxy duplicates check
    for pdir in sorted(os.listdir(os.path.join(res, "proxy", wl))):
        dup = tot = 0
        for r in read_shards(os.path.join(res, "proxy", wl, pdir)):
            keys = [(t[0], t[1]) for t in r["tuples"]]
            tot += 1; dup += len(keys) != len(set(keys))
        print("   proxy", pdir, "records with duplicate tuples:", dup, "of", tot)
