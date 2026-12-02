"""Runs the generated Colab notebook, cell by cell, in a simulated Colab session.

Tests only. The models are the numpy stand-ins of tests/fake_hf and Google Drive is a
local folder (tests/colab_stub). The script rebuilds the situation of the second GPU
run and plays it through:

  run 1    a Drive folder as the first run left it: pools, proxy and oracle shards,
           first-run (v1) verification answers in oracle/<workload>/verify, the
           benchmark, the determinism checks, and a smoke folder with its zip
  stage 1  "Run all" with STAGE = 1: smoke test again (new marker), the pilot, the new
           verification, summary, and package, without touching finished work
  resume   one verification shard is lost (a disconnect); "Run all" again
  stage 2  "Run all" with STAGE = 2: more records; finished shards are reused and the
           partial last shard is redone at full size

Usage: python tests/notebook_e2e.py   (prints "NOTEBOOK E2E PASSED" at the end)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(ROOT, "tests", "fake_hf")
STUB = os.path.join(ROOT, "tests", "colab_stub")
COLAB = os.path.join(ROOT, "colab")
SHARD = 512
SIZES = {1: 1100, 2: 1200}  # stand-ins for 20,000 and 50,000: two full shards, then more
POOL = 1300
SMOKE_N = 48


def records(path, texts):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    corpus = os.path.basename(os.path.dirname(path))
    with open(path, "w") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": f"{corpus}-{i:06d}", "text": t}) + "\n")


def corpora(out, n):
    records(os.path.join(out, "data", "yelp", "records.jsonl"),
            [f"The pasta {i} was cold and the waiter was kind." if i % 3 else
             f"The price of lunch {i} was high." for i in range(n)])
    records(os.path.join(out, "data", "agnews", "records.jsonl"),
            [f"Maria met Acme staff in Lisbon on day {i}." if i % 2 else
             f"Prices fell on day {i} in the region." for i in range(n)])


def gsx(scripts, *args):
    env = dict(os.environ, PYTHONPATH=FAKE)
    p = subprocess.run([sys.executable, "-u", "gsx_gpu.py", *map(str, args)], cwd=scripts,
                       env=env, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        raise SystemExit(f"run-1 setup failed: {args}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p.stdout


def first_run(tmp, out):
    """The Drive folder after the first GPU run (old verification prompt, v1)."""
    scripts = os.path.join(tmp, "run1_code")
    os.makedirs(scripts)
    for name in ("prompts.py", "shards.py", "gsx_gpu.py"):
        shutil.copy(os.path.join(COLAB, name), scripts)
    corpora(out, POOL)
    n1 = SIZES[1]
    for phase in ("benchmark", "proxies", "oracle", "summary", "package"):
        gsx(scripts, "--out", out, "--N", n1, "--verify-variant", "v1", "--phase", phase)
    corpora(out + "_smoke", SMOKE_N)
    gsx(scripts, "--out", out, "--smoke", "--verify-variant", "v1", "--phase", "all")
    # The first run's code wrote neither the variant nor the prefix length, and its
    # manifest had no verification-variant entry: remove what this code added.
    for folder in (out, out + "_smoke"):
        for wl in ("absa_acs", "ner"):
            root = os.path.join(folder, "oracle", wl, "verify")
            for name in os.listdir(root):
                path = os.path.join(root, name)
                rows = [json.loads(line) for line in open(path) if line.strip()]
                with open(path, "w") as f:
                    for r in rows:
                        r.pop("variant", None)
                        r.pop("prefix_tokens", None)
                        f.write(json.dumps(r) + "\n")
        man = json.load(open(os.path.join(folder, "manifest.json")))
        man["config"].pop("verify_variant", None)
        man["config"].pop("pilot_records", None)
        assert not any(k.startswith("verify_variant/") for k in man)
        json.dump(man, open(os.path.join(folder, "manifest.json"), "w"), indent=2)


def run_notebook(nb, stage, out, work, label="", skip_small=False):
    """Execute every code cell as Colab would, with Drive and /content mapped to folders."""
    ns = {"__name__": "__main__"}
    buf = io.StringIO()
    try:
        _cells(nb, stage, out, work, skip_small, ns, buf)
    finally:
        if os.environ.get("GSX_E2E_LOGDIR"):
            with open(os.path.join(os.environ["GSX_E2E_LOGDIR"], f"notebook_{label}.log"), "w") as f:
                f.write(buf.getvalue())
    return buf.getvalue()


def _cells(nb, stage, out, work, skip_small, ns, buf):
    with contextlib.redirect_stdout(buf):
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if src.startswith("%%writefile "):
                first, body = src.split("\n", 1)
                with open(os.path.join(os.getcwd(), first.split()[1]), "w") as f:
                    f.write(body + "\n")
                continue
            if "%pip install" in src:
                continue  # package installation: unchanged since the first run
            src = src.replace('"/content/drive/MyDrive/GSX"', repr(out))
            src = src.replace('"/content/gsx"', repr(work))
            src = re.sub(r"^STAGE = \d", f"STAGE = {stage}", src, flags=re.M)
            src = src.replace("{1: 20000, 2: 50000}", repr(SIZES))
            src = re.sub(r"^SKIP_SMALLEST_PROXY = \w+", f"SKIP_SMALLEST_PROXY = {skip_small}", src,
                         flags=re.M)
            exec(compile(src, "<notebook cell>", "exec"), ns)


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def mtimes(folder):
    out = {}
    for d, _, files in os.walk(folder):
        for f in files:
            if f.startswith("shard_"):
                p = os.path.join(d, f)
                out[os.path.relpath(p, folder)] = os.path.getmtime(p)
    return out


def scenario_skip(nb):
    """Stage 1 without the 0.5B proxy, then a stage 2 that flips the switch by mistake: the
    run must stop before any model is loaded and before any shard is written."""
    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "drive", "GSX")
    work = os.path.join(tmp, "content_gsx")
    first_run(tmp, out)
    log1 = run_notebook(nb, 1, out, work, "skip_stage1", skip_small=True)
    assert "[pilot] ner: verification prompt v2a" in log1
    man = json.load(open(os.path.join(out, "manifest.json")))
    assert man["verify_proxies/ner"] == ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]
    s1 = json.load(open(os.path.join(out, "summary.json")))
    assert sorted(s1["ner"]["proxies"]) == ["Qwen2_5-1_5B-Instruct", "Qwen2_5-3B-Instruct"]
    # On reviews the stand-in 0.5B proxy adds a false candidate that the other two never
    # propose, so leaving it out must shrink the verified set; on news it adds nothing.
    for wl, fewer in (("absa_acs", True), ("ner", False)):
        v1 = {r["id"]: r for f in sorted(os.listdir(os.path.join(out, "oracle", wl, "verify")))
              for r in rows(os.path.join(out, "oracle", wl, "verify", f))}
        v2 = {r["id"]: r for f in sorted(os.listdir(os.path.join(out, "oracle", wl, "verify_v2a")))
              for r in rows(os.path.join(out, "oracle", wl, "verify_v2a", f))}
        n1 = sum(len(r["checks"]) for r in v1.values())
        n2 = sum(len(r["checks"]) for r in v2.values())
        assert (n2 < n1) if fewer else (n2 == n1), (wl, n1, n2)
    keep = mtimes(out)
    try:
        run_notebook(nb, 2, out, work, "skip_flipped", skip_small=False)
        raise AssertionError("stage 2 with a different proxy set was not stopped")
    except RuntimeError as exc:
        assert "failed with exit code" in str(exc)
    flipped = open(os.path.join(os.environ.get("GSX_E2E_LOGDIR", tmp), "notebook_skip_flipped.log")).read() \
        if os.environ.get("GSX_E2E_LOGDIR") else ""
    assert mtimes(out) == keep, "a shard was written before the guard stopped the run"
    if flipped:
        assert "keep the same proxies" in flipped
    sys.path[:0] = [COLAB, ROOT]
    from build_caches import build
    assert len(build(out)) == 4  # two proxies x two workloads
    print("scenario skip-smallest-proxy passed")


def main():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import make_notebook
    nb = json.load(open(make_notebook.build()))
    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "drive", "GSX")
    work = os.path.join(tmp, "content_gsx")
    first_run(tmp, out)
    assert os.path.exists(out + "_smoke/GSX_real_results_smoke.zip")
    before = mtimes(out)
    os.environ["PYTHONPATH"] = FAKE
    sys.path[:0] = [STUB, FAKE]

    # ---- stage 1
    log1 = run_notebook(nb, 1, out, work, "stage1")
    assert "self-test passed" in log1 and "smoke test passed" in log1, log1[-3000:]
    assert os.path.exists(out + "_smoke/smoke_v2.ok")
    assert "[pilot] absa_acs: verification prompt v2a" in log1, log1[-3000:]
    assert "[pilot] ner: verification prompt v2a" in log1
    for wl in ("absa_acs", "ner"):
        assert f"[proxy] {wl} Qwen2_5-3B-Instruct: done" in log1
        assert f"[oracle] {wl}: extraction done" in log1
        pilot = json.load(open(os.path.join(out, "checks", f"verify_pilot_{wl}.json")))
        assert pilot["records"] == 256 and pilot["variants"]["v1"]["source"] == "stored"
        assert pilot["chosen"] == "v2a"
        root = os.path.join(out, "oracle", wl, "verify_v2a")
        shards = sorted(os.listdir(root))
        assert [len(rows(os.path.join(root, s))) for s in shards] == [512, 512, 76], shards
        r = rows(os.path.join(root, shards[0]))[0]
        assert r["variant"] == "v2a" and 0 < r["prefix_tokens"] < r["base_tokens"]
        assert all(c[3] > r["prefix_tokens"] for c in r["checks"])
    after1 = mtimes(out)
    changed = sorted(k for k in before if after1.get(k) != before[k])
    assert changed == [], changed  # stage 1 rewrote no finished shard
    s1 = json.load(open(os.path.join(out, "summary.json")))
    for wl in ("absa_acs", "ner"):
        assert s1[wl]["records"] == SIZES[1] and s1[wl]["verify_variant"] == "v2a"
        assert s1[wl]["verify_stats"]["j"] > 0.9
        assert "verify_stats_v1_same_records" in s1[wl]
    names = zipfile.ZipFile(os.path.join(out, "GSX_real_results.zip")).namelist()
    assert any(n.startswith("oracle/ner/verify_v2a/") for n in names)
    assert "checks/verify_pilot_absa_acs.json" in names and "manifest.json" in names

    # ---- disconnect during the verification, then Run all again
    lost = os.path.join(out, "oracle", "ner", "verify_v2a", "shard_00001.jsonl")
    os.remove(lost)
    keep = mtimes(out)
    log_r = run_notebook(nb, 1, out, work, "resume")
    assert "smoke test v2 passed earlier" in log_r
    assert "[pilot]" not in log_r, "the pilot ran again"
    assert len(rows(lost)) == 512
    redone = sorted(k for k in keep if mtimes(out).get(k) != keep[k])
    assert redone == [], redone

    # ---- stage 2: more records
    keep = mtimes(out)
    log2 = run_notebook(nb, 2, out, work, "stage2")
    assert "[pilot]" not in log2
    for wl in ("absa_acs", "ner"):
        for sub in ("proxy/%s/Qwen2_5-0_5B-Instruct" % wl, "proxy/%s/Qwen2_5-3B-Instruct" % wl,
                    "oracle/%s/extract" % wl, "oracle/%s/verify_v2a" % wl):
            root = os.path.join(out, sub)
            counts = [len(rows(os.path.join(root, s))) for s in sorted(os.listdir(root))]
            assert counts == [512, 512, 176], (sub, counts)
            for s in ("shard_00000.jsonl", "shard_00001.jsonl"):
                k = os.path.relpath(os.path.join(root, s), out)
                assert mtimes(out)[k] == keep[k], f"{k} was recomputed"
    s2 = json.load(open(os.path.join(out, "summary.json")))
    assert all(s2[wl]["records"] == SIZES[2] for wl in ("absa_acs", "ner"))

    # ---- CPU side: caches from the returned folder
    sys.path[:0] = [COLAB, ROOT]
    from build_caches import build
    from gsx import Cache
    paths = build(out)
    assert len(paths) == 6
    c = Cache.load(paths[0])
    assert c.N == SIZES[2] and c.meta["verify_variant"] == "v2a"
    print("scenario default passed")
    scenario_skip(nb)
    print("NOTEBOOK E2E PASSED")


if __name__ == "__main__":
    main()
