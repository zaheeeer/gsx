"""Runs the real Engine of colab/gsx_gpu.py on the numpy stand-ins in tests/fake_hf, end to
end through every phase, once per injected failure. Each run is a subprocess, so the
stand-in torch never mixes with other tests."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = r'''
import json, os, sys, tempfile
import gsx_gpu as g
from shards import Manifest
out = tempfile.mkdtemp()
def write(corpus, texts):
    os.makedirs(os.path.join(out, "data", corpus))
    with open(os.path.join(out, "data", corpus, "records.jsonl"), "w") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": f"{corpus}-{i:06d}", "text": t}) + "\n")
write("yelp", [f"The pasta {i} was cold and the waiter was kind." if i % 3 else
               f"The price of lunch {i} was high." for i in range(40)])
write("agnews", [f"Maria met Acme staff in Lisbon on day {i}." if i % 2 else
                 f"Prices fell on day {i} in the region." for i in range(40)])
cfg = dict(g.DEFAULTS, out=out, workloads=["absa_acs", "ner"],
           proxies=["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"],
           oracle="Qwen/Qwen2.5-7B-Instruct", N=40, pool=40, shard=16, batch_proxy=8,
           batch_oracle=8, batch_verify=8,
           check_records=int(os.environ.get("CHECK_RECORDS", "4")), determinism_records=6)
man = Manifest(os.path.join(out, "manifest.json"))
man.update("config", {k: v for k, v in cfg.items() if k != "out"})
for ph in (g.phase_proxies, g.phase_oracle, g.phase_summary, g.phase_package, g.phase_benchmark):
    ph(cfg, man)
m = json.load(open(os.path.join(out, "manifest.json")))
s = json.load(open(os.path.join(out, "summary.json")))
prefix = {k: v for k, v in m.items() if k.startswith("prefix_check/")}
print("RESULT " + json.dumps({"prefix": prefix, "summary": s,
                              "det": [m["determinism/absa_acs"], m["determinism/ner"]],
                              "bench": m["benchmark"]}))
'''


def run(flags="", version="4.57.0", check_records=4):
    env = dict(os.environ, FAKE_FLAGS=flags, FAKE_TRANSFORMERS_VERSION=version,
               CHECK_RECORDS=str(check_records),
               PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "tests", "fake_hf"),
                                           os.path.join(ROOT, "colab"), ROOT]))
    p = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):]), p.stdout


@pytest.mark.parametrize("flags,version,check", [("", "4.57.0", 4), ("", "4.46.0", 4),
                                                 ("oom", "4.57.0", 4), ("oom", "4.57.0", 8),
                                                 ("no_stop_strings", "4.57.0", 4),
                                                 ("bad_cache", "4.57.0", 4)])
def test_engine_end_to_end(flags, version, check):
    res, log = run(flags, version, check)
    flat = res["prefix"]
    # one check per model and prompt type: 2 proxies x 2 workloads, oracle x (2 extract +
    # 2 verify), and the pilot's 4 wordings x 2 workloads (a fresh run has no stored v1)
    assert len(flat) == 16, sorted(flat)
    assert sum("/pilot_" in k for k in flat) == 8
    for key, rec in flat.items():
        # cached and plain paths agree; the cache stays on unless the cached call fails
        if flags == "bad_cache":
            assert rec["enabled"] is False, (key, rec)
        else:
            assert rec["agreement"] == 1.0 and rec["enabled"] is True, (key, rec)
    s = res["summary"]
    for w in ("absa_acs", "ner"):
        assert s[w]["verify_variant"] == "v2a"  # the pilot's choice (v2a, v2b, v1 tie)
        assert s[w]["records"] == 40 and s[w]["oracle_ended_rate"] == 1.0
        assert s[w]["verify_yes_rate_on_oracle_tuples"] == 1.0
        assert s[w]["verify_yes_rate_on_other_candidates"] == 0.0
        strong = s[w]["proxies"]["Qwen2_5-1_5B-Instruct"]
        assert strong["precision"] == 1.0 and strong["recall"] == 1.0
    weak = s["absa_acs"]["proxies"]["Qwen2_5-0_5B-Instruct"]
    assert weak["recall"] < 1.0 and weak["precision"] < 1.0
    for d in res["det"]:
        assert d["agreement_batch1_no_cache"] == 1.0 and d["agreement_rerun"] == 1.0
    assert res["bench"]["extract_records_per_s"] > 0
    if flags == "oom":
        assert "batch size -> 4" in log
    if flags == "no_stop_strings":
        assert "without stop strings" in log
