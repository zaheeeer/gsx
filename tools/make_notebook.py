"""Build colab/GSX_real_data.ipynb from the tested source files.

The notebook embeds colab/prompts.py, colab/shards.py, and colab/gsx_gpu.py with
%%writefile, so the code that runs on Colab is byte-identical to the code under test.
Usage: python tools/make_notebook.py
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLAB = os.path.join(ROOT, "colab")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text.strip("\n"))}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _lines(text.strip("\n"))}


def _lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


INTRO = """
# GSX: real-workload runs on one GPU (Colab T4), second run

This notebook produces the real-data results of the paper. It runs three proxy models
(Qwen2.5-0.5B, 1.5B, and 3B Instruct) and the oracle (Qwen2.5-7B-Instruct, 4-bit) on two
workloads: aspect-category sentiment on Yelp review sentences, and named entities on AG News
sentences.

**Why a second run.** In the first run the oracle's verification prompt asked whether a
candidate line was "a correct output". The oracle often read that as "the whole output":
its yes-rate on its own extracted tuples fell from 0.82 to 0.63 (reviews) and from 0.65 to
0.39 (news) as a sentence held more tuples. The new prompts ask whether the line is *one of*
the correct lines. Before the long run, a pilot of about 10 minutes scores three new prompt
wordings and the old one on 256 sentences and keeps the best per workload.

**What to do.** To resume a run, use the same Google account and Drive folder: the
pipeline reuses every finished piece.

1. *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*.
2. **Stage 1** (`STAGE = 1` in cell 3, the default): the pilot, then the new verification
   for the 20,000 sentences per workload of the first run. About 3 to 3.5 GPU hours, or about
   2.5 with `SKIP_SMALLEST_PROXY = True`. If the pilot finds that no new wording beats the old
   one by more than its sampling noise, it keeps the stored answers and the verification
   takes no GPU time at all. When it finishes, the results are in
   `MyDrive/GSX/GSX_real_results.zip`.
3. **Stage 2** (optional; set `STAGE = 2` in cell 3, then *Run all*): extends both workloads
   to 50,000 sentences. About 15 more GPU hours (about 13 with `SKIP_SMALLEST_PROXY = True`),
   over several sessions. Decide after stage 1. At the end, download the zip again.

The smoke test (step 2) runs again once, because the verification code changed; it
reuses its earlier pieces and takes a few minutes. If any cell fails, execution stops
there and the cell shows the error. After a disconnect, reconnect and choose *Run all* again.
"""

GPU_CHECK = """
# 1. GPU and Python
import sys
import torch
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU, then run again"
props = torch.cuda.get_device_properties(0)
print(torch.cuda.get_device_name(0), f"{props.total_memory / 2**30:.1f} GB",
      "| torch", torch.__version__, "| CUDA", torch.version.cuda, "| Python", sys.version.split()[0])
"""

INSTALL = """
# 2. Packages (minimum versions only, so Colab's newer versions are kept)
%pip install -q "transformers>=4.45" "accelerate>=0.33" "bitsandbytes>=0.43.2" "datasets>=2.20"
import importlib.metadata as md
for p in ("torch", "transformers", "accelerate", "bitsandbytes", "datasets"):
    print(p, md.version(p))
if md.version("torch").split("+")[0] != torch.__version__.split("+")[0]:
    raise RuntimeError("pip changed torch: choose Runtime > Restart session, then Run all again")
"""

SETTINGS = """
# 3. Google Drive, settings, and the run helper
import os, subprocess, sys
from google.colab import drive
drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/GSX"   # results folder on your Drive; reuse it to resume a run
STAGE = 1                            # 1: new verification on 20,000 sentences; 2: 50,000
N = {1: 20000, 2: 50000}[STAGE]      # sentences per workload; finished pieces are reused
SKIP_SMALLEST_PROXY = False          # True: leave out the 0.5B proxy to save GPU time; keep the
                                     # same choice in both stages (the pipeline checks this)
PROXY_ARGS = (["--proxies", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]
              if SKIP_SMALLEST_PROXY else [])
try:  # optional: a Hugging Face token (Colab secret HF_TOKEN) avoids anonymous download limits
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    pass
os.makedirs("/content/gsx", exist_ok=True)
os.chdir("/content/gsx")


def gsx(*args):
    \"\"\"Run one pipeline phase, stream its output, and stop the notebook if it fails.\"\"\"
    p = subprocess.Popen([sys.executable, "-u", "gsx_gpu.py", *map(str, args)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"gsx_gpu.py {' '.join(map(str, args))} failed with exit code "
                           f"{p.returncode}; see the output above")
"""

SELF_TEST = """
# 5. CPU self-test of the pipeline code
gsx("--out", "/tmp/gsx_selftest", "--phase", "self_test")
"""

STEP2 = """
## Step 2: smoke test (a few minutes if an earlier smoke folder exists, 10 to 15 otherwise)

Runs every phase on 48 sentences per workload with a 0.5B proxy and a 1.5B stand-in
oracle, including the 4-bit loading path, the prefix-cache checks, the determinism check,
and packaging.
"""

SMOKE = """
# 6. Smoke test (skipped once the current version has passed)
marker = OUT + "_smoke/smoke_v2.ok"
if os.path.exists(marker):
    print("smoke test v2 passed earlier; delete", marker, "to repeat it")
else:
    gsx("--out", OUT, "--smoke", "--phase", "all")
    open(marker, "w").write("ok\\n")
    print("smoke test passed")
"""

STEP3 = """
## Step 3: full run

Each cell resumes where it stopped and skips finished pieces. The proxies phase loads one
model at a time. The oracle phase extracts, runs the verification pilot (once per
workload), verifies every proxy candidate with the chosen prompt, and checks determinism,
with one model load. In stage 1 only the pilot and the verification do new work.
"""

PREPARE = """
# 7. Sample the sentences (once; the pool is never resampled)
gsx("--out", OUT, "--N", N, *PROXY_ARGS, "--phase", "prepare")
"""

BENCH = """
# 8. Benchmark the oracle and print the estimated hours (runs once)
import json
man_path = os.path.join(OUT, "manifest.json")
if os.path.exists(man_path) and "benchmark" in json.load(open(man_path)):
    print(json.dumps(json.load(open(man_path))["benchmark"], indent=1))
else:
    gsx("--out", OUT, "--N", N, *PROXY_ARGS, "--phase", "benchmark")
"""

PROXIES = """
# 9. Proxies: 0.5B (unless SKIP_SMALLEST_PROXY), 1.5B, 3B on both workloads; in stage 1
#    every piece is already done and no model is loaded
gsx("--out", OUT, "--N", N, *PROXY_ARGS, "--phase", "proxies")
"""

ORACLE = """
# 10. Oracle: extraction (the reference), verification pilot, verification, determinism
gsx("--out", OUT, "--N", N, *PROXY_ARGS, "--phase", "oracle")
"""

FINISH = """
# 11. Summary statistics and the results file
gsx("--out", OUT, "--N", N, *PROXY_ARGS, "--phase", "summary")
gsx("--out", OUT, "--N", N, *PROXY_ARGS, "--phase", "package")
print("Results:", OUT + "/GSX_real_results.zip", "(README.md lists the CPU steps that follow)")
"""

HELP = """
## If something goes wrong

* **Out of GPU memory.** The pipeline halves the batch size by itself. If a phase still fails,
  rerun it with smaller batches, for example `gsx("--out", OUT, "--N", N, *PROXY_ARGS,
  "--phase", "oracle", "--batch-oracle", 16, "--batch-verify", 32)`.
* **Non-finite log-probabilities** from a proxy (fp16 overflow): rerun the proxies phase with
  `"--fp32-proxies"`.
* **Prefix cache.** Each prefix cache is checked against the plain path before use and is
  switched off automatically if the outputs disagree. To switch it off by hand, add
  `"--no-prefix-cache"`.
* **Downloads fail or are slow.** Add a Hugging Face token as the Colab secret `HF_TOKEN`
  (key icon on the left), allow notebook access, and rerun from the top.
* **Stage 2.** Set `STAGE = 2` in cell 3 and choose *Run all*. Finished pieces for the
  first 20,000 sentences are reused; the last piece of stage 1 (sentences 19,968 to
  19,999) is redone at full size.
* **Pilot.** Its table is in the output of cell 10 and in `checks/verify_pilot_*.json`. To
  force one prompt for both workloads, add `"--verify-variant", "v2a"` (or `v2b`, `v2c`,
  `v1`) to the oracle cell.
* **GPU time.** Every cell prints its progress and the remaining time per piece of 512
  sentences. You can stop at any point and continue later: finished pieces are kept.
"""


def build():
    files = {}
    for name in ("prompts.py", "shards.py", "gsx_gpu.py"):
        with open(os.path.join(COLAB, name), encoding="utf-8") as f:
            files[name] = f.read()
    cells = [md(INTRO), code(GPU_CHECK), code(INSTALL), code(SETTINGS)]
    for name, text in files.items():  # 4. pipeline code; a cell magic must be the first line
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                      "source": _lines(f"%%writefile {name}\n" + text.rstrip("\n"))})
    cells += [code(SELF_TEST), md(STEP2), code(SMOKE), md(STEP3), code(PREPARE), code(BENCH),
              code(PROXIES), code(ORACLE), code(FINISH), md(HELP)]
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU",
                       "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = os.path.join(COLAB, "GSX_real_data.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return path


if __name__ == "__main__":
    print(build())
