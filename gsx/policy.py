"""Configurations of the tuple-level cascade and their evaluation.

A configuration theta = (a, d, b, mu) routes each record x and each proxy
candidate t in C(x):

* EXTRACT x with the oracle if min_t s(t) < b or m(x) > mu; the output is then
  the gold-algorithm output O(x);
* otherwise, per candidate: ACCEPT if s(t) >= a, VERIFY with the oracle if
  d <= s(t) < a (keep t iff V(x, t) = 1), DROP if s(t) < d.

Special cases: a = d = 0 accepts every candidate of a non-extracted record
(record-level cascade); d = a removes the VERIFY band; b = 0 and mu = 1 never
extracts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cache import View

VERIFY_MODES = ("per_tuple", "batched")


@dataclass(frozen=True)
class Config:
    a: float
    d: float
    b: float
    mu: float

    def __post_init__(self):
        if self.d > self.a:
            raise ValueError("d must not exceed a")

    def as_tuple(self):
        return (self.a, self.d, self.b, self.mu)


def candidate_actions(view: View, a: float, d: float):
    """Per-candidate accepted flag and verify-band flag for a non-extracted record."""
    s = view.cand_score
    band = (s >= d) & (s < a)
    accepted = (s >= a) | (band & view.cand_verify)
    return accepted, band


def record_extract(view: View, b: float, mu: float) -> np.ndarray:
    return (view.min_score < b) | (view.m_score > mu)


def pair_stats(view: View, a: float, d: float, verify_mode: str = "per_tuple"):
    """tp, fp and verify cost per record assuming no record is extracted."""
    if verify_mode not in VERIFY_MODES:
        raise ValueError(f"verify_mode must be one of {VERIFY_MODES}")
    n = view.n
    accepted, band = candidate_actions(view, a, d)
    tp = np.bincount(view.cand_rec, weights=(accepted & view.cand_gold).astype(float), minlength=n)
    fp = np.bincount(view.cand_rec, weights=(accepted & ~view.cand_gold).astype(float), minlength=n)
    if verify_mode == "per_tuple":
        vcost = np.bincount(view.cand_rec, weights=band * (view.cand_vbase + view.verify_inc),
                            minlength=n)
    else:
        k = np.bincount(view.cand_rec, weights=band.astype(float), minlength=n)
        inc = np.bincount(view.cand_rec, weights=band * view.verify_inc, minlength=n)
        vcost = np.where(k > 0, view.verify_base + inc, 0.0)
    return tp, fp, vcost


def evaluate(view: View, cfg: Config, verify_mode: str = "per_tuple") -> dict:
    """Per-record tp, fp, fn, cost and extraction flags for one configuration."""
    tp_r, fp_r, vcost = pair_stats(view, cfg.a, cfg.d, verify_mode)
    ext = record_extract(view, cfg.b, cfg.mu)
    gold = view.gold_count.astype(float)
    tp = np.where(ext, gold, tp_r)
    fp = np.where(ext, 0.0, fp_r)
    fn = gold - tp
    cost = np.where(ext, view.extract_cost, vcost)
    return {"tp": tp, "fp": fp, "fn": fn, "cost": cost, "extract": ext}


def w_stats(tp, fp, fn, K: int, gamma_p: float, gamma_r: float):
    """Rescaled per-record statistics in [0, 1].

    Corpus precision >= gamma_p  iff  mean(w_p) >= gamma_p, and corpus recall
    >= gamma_r  iff  mean(w_r) >= gamma_r (Lemma 1 and Lemma 2 of the paper).
    """
    z_p = (1.0 - gamma_p) * tp - gamma_p * fp
    z_r = (1.0 - gamma_r) * tp - gamma_r * fn
    w_p = z_p / K + gamma_p
    w_r = z_r / K + gamma_r
    return np.clip(w_p, 0.0, 1.0), np.clip(w_r, 0.0, 1.0)


def precision_recall(tp, fp, fn):
    tp_s, fp_s, fn_s = float(np.sum(tp)), float(np.sum(fp)), float(np.sum(fn))
    prec = tp_s / (tp_s + fp_s) if tp_s + fp_s > 0 else 1.0
    rec = tp_s / (tp_s + fn_s) if tp_s + fn_s > 0 else 1.0
    return prec, rec
