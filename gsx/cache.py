"""Workload cache for offline evaluation of tuple-level extraction cascades.

A cache holds everything needed to evaluate any configuration of the operator
without calling a model again:

* per record x (a sentence): the size of the gold-algorithm output |O(x)|, the
  proxy missing-mass score m(x), the oracle EXTRACT cost, and the fixed cost of
  one oracle VERIFY call on x;
* per proxy candidate tuple t in C(x): the proxy score s(t), whether t is in
  O(x), the oracle VERIFY outcome V(x, t), and the per-tuple increment of a
  VERIFY call.

Costs are weighted token counts: input tokens plus w_out times output tokens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json

import numpy as np


@dataclass
class Cache:
    gold_count: np.ndarray
    m_score: np.ndarray
    extract_cost: np.ndarray
    verify_base: np.ndarray
    cand_rec: np.ndarray
    cand_score: np.ndarray
    cand_gold: np.ndarray
    cand_verify: np.ndarray
    verify_inc: np.ndarray
    K: int
    name: str = "workload"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.gold_count = np.asarray(self.gold_count, dtype=np.int64)
        self.m_score = np.asarray(self.m_score, dtype=np.float64)
        self.extract_cost = np.asarray(self.extract_cost, dtype=np.float64)
        self.verify_base = np.asarray(self.verify_base, dtype=np.float64)
        self.cand_rec = np.asarray(self.cand_rec, dtype=np.int64)
        self.cand_score = np.asarray(self.cand_score, dtype=np.float64)
        self.cand_gold = np.asarray(self.cand_gold, dtype=bool)
        self.cand_verify = np.asarray(self.cand_verify, dtype=bool)
        self.verify_inc = np.asarray(self.verify_inc, dtype=np.float64)
        self.K = int(self.K)
        self.N = int(self.gold_count.shape[0])
        self.M = int(self.cand_rec.shape[0])
        self._validate()
        self.cand_count = np.bincount(self.cand_rec, minlength=self.N).astype(np.int64)
        self.cand_start = np.concatenate(([0], np.cumsum(self.cand_count))).astype(np.int64)
        min_score = np.ones(self.N, dtype=np.float64)
        if self.M:
            np.minimum.at(min_score, self.cand_rec, self.cand_score)
        self.min_score = min_score

    def _validate(self) -> None:
        n, m = self.N, self.M
        for arr, nm in [(self.m_score, "m_score"), (self.extract_cost, "extract_cost"),
                        (self.verify_base, "verify_base")]:
            if arr.shape != (n,):
                raise ValueError(f"{nm} must have shape ({n},), got {arr.shape}")
        for arr, nm in [(self.cand_score, "cand_score"), (self.cand_gold, "cand_gold"),
                        (self.cand_verify, "cand_verify"), (self.verify_inc, "verify_inc")]:
            if arr.shape != (m,):
                raise ValueError(f"{nm} must have shape ({m},), got {arr.shape}")
        if m and (np.any(np.diff(self.cand_rec) < 0) or self.cand_rec.min() < 0
                  or self.cand_rec.max() >= n):
            raise ValueError("cand_rec must be non-decreasing record indices in [0, N)")
        if np.any(self.gold_count < 0) or np.any(self.gold_count > self.K):
            raise ValueError("gold_count must lie in [0, K]")
        counts = np.bincount(self.cand_rec, minlength=n)
        if np.any(counts > self.K):
            raise ValueError("a record has more than K candidates")
        gold_cands = np.bincount(self.cand_rec, weights=self.cand_gold.astype(float), minlength=n)
        if np.any(gold_cands > self.gold_count + 1e-9):
            raise ValueError("a record has more gold candidates than gold tuples")
        if m and (self.cand_score.min() < 0 or self.cand_score.max() > 1):
            raise ValueError("cand_score must lie in [0, 1]")
        if n and (self.m_score.min() < 0 or self.m_score.max() > 1):
            raise ValueError("m_score must lie in [0, 1]")
        for arr, nm in [(self.extract_cost, "extract_cost"), (self.verify_base, "verify_base"),
                        (self.verify_inc, "verify_inc")]:
            if arr.size and arr.min() < 0:
                raise ValueError(f"{nm} must be non-negative")

    # ------------------------------------------------------------------ io
    def save(self, path: str) -> None:
        np.savez_compressed(
            path, gold_count=self.gold_count, m_score=self.m_score,
            extract_cost=self.extract_cost, verify_base=self.verify_base,
            cand_rec=self.cand_rec, cand_score=self.cand_score, cand_gold=self.cand_gold,
            cand_verify=self.cand_verify, verify_inc=self.verify_inc,
            K=np.array(self.K), name=np.array(self.name), meta=np.array(json.dumps(self.meta)))

    @staticmethod
    def load(path: str) -> "Cache":
        z = np.load(path, allow_pickle=False)
        return Cache(gold_count=z["gold_count"], m_score=z["m_score"],
                     extract_cost=z["extract_cost"], verify_base=z["verify_base"],
                     cand_rec=z["cand_rec"], cand_score=z["cand_score"], cand_gold=z["cand_gold"],
                     cand_verify=z["cand_verify"], verify_inc=z["verify_inc"], K=int(z["K"]),
                     name=str(z["name"]), meta=json.loads(str(z["meta"])))

    # ------------------------------------------------------------ summaries
    def oracle_only_cost(self) -> float:
        return float(self.extract_cost.sum())

    def proxy_quality(self) -> dict:
        """Proxy agreement with the gold algorithm and score AUROC (no thresholds)."""
        tp = int(self.cand_gold.sum())
        prec = tp / self.M if self.M else 1.0
        gold_total = int(self.gold_count.sum())
        rec = tp / gold_total if gold_total else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        return {"proxy_precision": prec, "proxy_recall": rec, "proxy_f1": f1,
                "auroc": auroc(self.cand_score, self.cand_gold),
                "tuples_per_record": gold_total / self.N if self.N else 0.0,
                "candidates_per_record": self.M / self.N if self.N else 0.0}


@dataclass
class View:
    """Records selected by index (duplicates allowed) with their candidates."""
    rec_idx: np.ndarray
    gold_count: np.ndarray
    m_score: np.ndarray
    extract_cost: np.ndarray
    verify_base: np.ndarray
    min_score: np.ndarray
    cand_rec: np.ndarray
    cand_score: np.ndarray
    cand_gold: np.ndarray
    cand_verify: np.ndarray
    verify_inc: np.ndarray
    cand_vbase: np.ndarray
    K: int

    @property
    def n(self) -> int:
        return int(self.rec_idx.shape[0])


def take(cache: Cache, idx: np.ndarray) -> View:
    idx = np.asarray(idx, dtype=np.int64)
    starts = cache.cand_start[idx]
    counts = cache.cand_count[idx]
    total = int(counts.sum())
    local = np.repeat(np.arange(idx.shape[0], dtype=np.int64), counts)
    within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    cidx = np.repeat(starts, counts) + within
    return View(rec_idx=idx, gold_count=cache.gold_count[idx], m_score=cache.m_score[idx],
                extract_cost=cache.extract_cost[idx], verify_base=cache.verify_base[idx],
                min_score=cache.min_score[idx], cand_rec=local, cand_score=cache.cand_score[cidx],
                cand_gold=cache.cand_gold[cidx], cand_verify=cache.cand_verify[cidx],
                verify_inc=cache.verify_inc[cidx], cand_vbase=cache.verify_base[idx][local],
                K=cache.K)


def full_view(cache: Cache) -> View:
    return take(cache, np.arange(cache.N, dtype=np.int64))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum statistic (ties get mid-ranks)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < scores.size:
        j = i
        while j + 1 < scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_sum = ranks[labels].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
