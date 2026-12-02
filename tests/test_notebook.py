"""The Colab notebook embeds the tested source files unchanged, and every cell compiles."""
import ast
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def test_notebook_embeds_sources_and_compiles():
    import make_notebook
    path = make_notebook.build()
    nb = json.load(open(path))
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    written = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.startswith("%%writefile "):
            name, body = src.split("\n", 1)
            written[name.split()[1]] = body
            ast.parse(body)
        else:
            assert "%%" not in src, "cell magics must start a cell"
            ast.parse("\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("%", "!"))))
    assert set(written) == {"prompts.py", "shards.py", "gsx_gpu.py"}
    for name, body in written.items():
        with open(os.path.join(ROOT, "colab", name), encoding="utf-8") as f:
            assert f.read().rstrip("\n") == body.rstrip("\n"), name
