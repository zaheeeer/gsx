"""Sharded, resumable storage on Google Drive (pure Python).

Each phase writes one JSONL file per shard. A shard is written to local disk
first, copied to Drive under a temporary name, read back and checked, and only
then renamed into place. A finished shard is never recomputed, so rerunning a
phase after a Colab disconnect resumes at the first missing shard.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time


def shard_path(root: str, idx: int) -> str:
    return os.path.join(root, f"shard_{idx:05d}.jsonl")


def shard_done(root: str, idx: int, expected_rows: int) -> bool:
    path = shard_path(root, idx)
    if not os.path.exists(path):
        return False
    try:
        return count_rows(path) == expected_rows
    except (OSError, json.JSONDecodeError):
        return False


def count_rows(path: str) -> int:
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                json.loads(line)
                n += 1
    return n


def write_shard(root: str, idx: int, rows: list) -> str:
    """Write rows atomically and verify the copy before publishing it."""
    os.makedirs(root, exist_ok=True)
    final = shard_path(root, idx)
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".jsonl", encoding="utf-8") as tmp:
        for r in rows:
            tmp.write(json.dumps(r, ensure_ascii=False) + "\n")
        local = tmp.name
    staged = final + ".tmp"
    shutil.copyfile(local, staged)
    if count_rows(staged) != len(rows):
        raise IOError(f"verification failed for {staged}")
    os.replace(staged, final)
    os.remove(local)
    return final


def read_shards(root: str) -> list:
    rows = []
    if not os.path.isdir(root):
        return rows
    for name in sorted(os.listdir(root)):
        if name.startswith("shard_") and name.endswith(".jsonl"):
            with open(os.path.join(root, name), encoding="utf-8") as f:
                rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield start // size, items[start:start + size]


class Manifest:
    """Small JSON log of phases, model revisions, timings, and settings."""

    def __init__(self, path: str):
        self.path = path
        self.data = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)

    def update(self, key: str, value) -> None:
        self.data[key] = value
        self.data["updated_unix"] = time.time()
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    def add_time(self, key: str, seconds: float) -> None:
        times = self.data.get("gpu_seconds", {})
        times[key] = times.get(key, 0.0) + float(seconds)
        self.update("gpu_seconds", times)
