"""The generated notebook, run cell by cell in a simulated Colab session on the numpy
stand-ins (tests/notebook_e2e.py): first-run folder, stage 1, resume after a disconnect,
stage 2, and a stage 2 that changes the proxy set by mistake and must stop before any
GPU work."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_notebook_end_to_end():
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "notebook_e2e.py")],
                       capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0 and "NOTEBOOK E2E PASSED" in p.stdout, \
        p.stdout[-4000:] + p.stderr[-4000:]
