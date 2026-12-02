"""One query execution: sample, certify, execute, and measure.

The calibration sample is drawn uniformly with replacement from the corpus
(Assumption 1 of the paper). Every distinct sampled record is processed by the
oracle (EXTRACT, plus VERIFY of all its candidates), and its output is the
gold-algorithm output. The selected configuration processes the remaining
records. If no configuration is certified, the operator falls back to EXTRACT
on every record, which meets any target.
"""
from __future__ import annotations

import time

import numpy as np

from .cache import Cache, View, full_view, take
from .bounds import betting_tu_projection
from .certify import (build_sequence, family_aggregates, run_sequence, select_bonferroni,
                      select_empirical, select_fixed_sequence)
from .families import Family
from .policy import evaluate, precision_recall, w_stats


def calibration_cost(cache: Cache, distinct: np.ndarray, verify_mode: str,
                     needs_verify: bool = True) -> float:
    """Oracle cost of labeling the distinct drawn records: Extract on every record, and
    Verify on every candidate only when the family can send candidates to Verify."""
    view = take(cache, distinct)
    extract = float(view.extract_cost.sum())
    if not needs_verify:
        return extract
    if verify_mode == "per_tuple":
        verify = float((view.cand_vbase + view.verify_inc).sum())
    else:
        k = np.bincount(view.cand_rec, minlength=view.n)
        inc = np.bincount(view.cand_rec, weights=view.verify_inc, minlength=view.n)
        verify = float(np.where(k > 0, view.verify_base + inc, 0.0).sum())
    return extract + verify


def verify_read_cost(cache: Cache, s1: np.ndarray, s2: np.ndarray, tested: list,
                     verify_mode: str) -> float:
    """Verify cost of fixed-sequence certification when GSX verifies only what the tests
    read: every candidate of a selection-split record (the selection split scores every
    configuration), and a certification-split candidate only if some tested
    configuration keeps its record from Extract and puts its score in [d, a)."""
    in1 = np.zeros(cache.N, dtype=bool)
    in1[s1] = True
    in2 = np.zeros(cache.N, dtype=bool)
    in2[s2] = True
    c1 = in1[cache.cand_rec]
    c2 = in2[cache.cand_rec] & ~c1
    need = c1.copy()
    s = cache.cand_score
    for cfg in tested:
        if cfg.d >= cfg.a:
            continue
        kept = ~((cache.min_score < cfg.b) | (cache.m_score > cfg.mu))
        need |= c2 & kept[cache.cand_rec] & (s >= cfg.d) & (s < cfg.a)
    if verify_mode == "per_tuple":
        return float((cache.verify_base[cache.cand_rec] + cache.verify_inc)[need].sum())
    k = np.bincount(cache.cand_rec[need], minlength=cache.N)
    inc = np.bincount(cache.cand_rec[need], weights=cache.verify_inc[need], minlength=cache.N)
    return float(np.where(k > 0, cache.verify_base + inc, 0.0).sum())


def _outcome(cache, cfg, idx, calib, gamma_p, gamma_r, verify_mode, fv, extra):
    """Realized precision, recall, and cost when the drawn records get the oracle output
    and the deployed configuration (or oracle-only, if None) runs on the rest."""
    distinct = np.unique(idx)
    sampled = np.zeros(cache.N, dtype=bool)
    sampled[distinct] = True
    gold = cache.gold_count.astype(float)
    if cfg is None:
        tp, fp, fn = gold, np.zeros(cache.N), np.zeros(cache.N)
        deploy = float(cache.extract_cost[~sampled].sum())
        n_extract = int((~sampled).sum())
    else:
        fv = fv if fv is not None else full_view(cache)
        out = evaluate(fv, cfg, verify_mode)
        tp = np.where(sampled, gold, out["tp"])
        fp = np.where(sampled, 0.0, out["fp"])
        fn = np.where(sampled, 0.0, out["fn"])
        deploy = float(out["cost"][~sampled].sum())
        n_extract = int((out["extract"] & ~sampled).sum())
    prec, rec = precision_recall(tp, fp, fn)
    base = cache.oracle_only_cost()
    res = {
        "certified": cfg is not None,
        "a": cfg.a if cfg else np.nan, "d": cfg.d if cfg else np.nan,
        "b": cfg.b if cfg else np.nan, "mu": cfg.mu if cfg else np.nan,
        "precision": prec, "recall": rec,
        "violated": bool(prec < gamma_p - 1e-12 or rec < gamma_r - 1e-12),
        "cost_norm": (calib + deploy) / base, "calib_share": calib / base,
        "deploy_share": deploy / base, "extract_frac": n_extract / cache.N,
        "n_distinct": int(distinct.size)}
    res.update(extra)
    return res


def run_query(cache: Cache, family: Family, gamma_p: float, gamma_r: float, delta: float,
              n: int, rng: np.random.Generator, bound: str = "betting",
              selection: str = "fixed_sequence", rho: float = 0.3,
              verify_mode: str = "per_tuple", fv=None, lazy_verify: bool = True) -> dict:
    t0 = time.perf_counter()
    idx = rng.integers(0, cache.N, size=n)
    tested_cfgs = []
    if selection == "fixed_sequence":
        n1 = max(2, int(round(rho * n)))
        cfg, tested = select_fixed_sequence(take(cache, idx[:n1]), take(cache, idx[n1:]), family,
                                            gamma_p, gamma_r, bound, delta, verify_mode,
                                            tested_configs=tested_cfgs)
    elif selection == "bonferroni":
        cfg, tested = select_bonferroni(take(cache, idx), family, gamma_p, gamma_r, bound, delta,
                                        verify_mode)
    elif selection == "empirical":  # baseline without a guarantee
        cfg, tested = select_empirical(take(cache, idx), family, gamma_p, gamma_r, verify_mode)
    else:
        raise ValueError("selection must be 'fixed_sequence', 'bonferroni' or 'empirical'")
    t_cert = time.perf_counter() - t0
    distinct = np.unique(idx)
    if selection == "fixed_sequence" and lazy_verify:
        calib = float(cache.extract_cost[distinct].sum())
        if family.uses_verify:
            calib += verify_read_cost(cache, np.unique(idx[:n1]), np.unique(idx[n1:]),
                                      tested_cfgs, verify_mode)
    else:
        calib = calibration_cost(cache, distinct, verify_mode, family.uses_verify)
    return _outcome(cache, cfg, idx, calib, gamma_p, gamma_r, verify_mode, fv,
                    {"tested": tested, "cert_ms": 1000.0 * t_cert})


def _calib_split(cache: Cache, s1: np.ndarray, s2: np.ndarray, tested: list,
                 needs_verify: bool, verify_mode: str):
    """Calibration cost of the drawn records, and the part spent on certification-split
    records that are not in the selection split (with their count)."""
    d1 = np.unique(s1)
    distinct = np.unique(np.concatenate([s1, s2]))
    total = float(cache.extract_cost[distinct].sum())
    first = float(cache.extract_cost[d1].sum())
    if needs_verify:
        total += verify_read_cost(cache, d1, np.unique(s2), tested, verify_mode)
        first += verify_read_cost(cache, d1, np.empty(0, dtype=np.int64), [], verify_mode)
    return total, total - first, distinct.size - d1.size


def _projected_draws(view: View, cfg, gamma_p: float, gamma_r: float, delta: float,
                     t_max: int, verify_mode: str, optimism: float, observed: bool) -> float:
    out = evaluate(view, cfg, verify_mode)
    w_p, w_r = w_stats(out["tp"], out["fp"], out["fn"], view.K, gamma_p, gamma_r)
    return max(betting_tu_projection(w_p, gamma_p, delta, t_max, optimism=optimism,
                                     observed=observed),
               betting_tu_projection(w_r, gamma_r, delta, t_max, optimism=optimism,
                                     observed=observed))


def run_query_sequential(cache: Cache, family: Family, gamma_p: float, gamma_r: float,
                         delta: float, rng: np.random.Generator, n1: int = 600,
                         batch: int = 200, n_max: int = 8000, optimism: float = 1.0,
                         verify_mode: str = "per_tuple", fv=None) -> dict:
    """Sequential calibration (anytime-valid).

    The selection split (n1 draws) fixes the sequence. The certification split grows by
    batches; after each batch the whole sequence is re-tested with the time-uniform
    betting test, whose rejections hold at any data-dependent stopping time by Ville's
    inequality. Before drawing the next batch, GSX projects for every configuration left
    in the sequence how many certification draws the test needs to reject it: from the
    certification split for the configuration under test (optimistic by `optimism`
    standard errors), and from the selection split for the configurations not yet
    tested. Reaching configuration j needs the largest projection among the
    configurations up to j. Sampling continues while some j is projected to save more
    deployment cost than its extra draws cost. The rule reads only labels already
    bought, and it changes cost, never validity."""
    t0 = time.perf_counter()
    L_cap = n_max - n1
    s1 = rng.integers(0, cache.N, size=n1)
    view1 = take(cache, s1)
    seq = build_sequence(view1, family, gamma_p, gamma_r, verify_mode)
    # selection-split projections for configurations the tests have not reached
    proj1 = [_projected_draws(view1, c, gamma_p, gamma_r, delta, L_cap, verify_mode, 0.0, False)
             for c in seq]
    s2 = np.empty(0, dtype=np.int64)
    cfg, tested_cfgs, rounds = None, [], 0
    stop = "empty_sequence" if not seq else "n_max"
    while seq and s2.size + batch <= L_cap:
        s2 = np.concatenate([s2, rng.integers(0, cache.N, size=batch)])
        rounds += 1
        view2 = take(cache, s2)
        tested_cfgs = []
        cfg = run_sequence(view2, seq, gamma_p, gamma_r, "betting_tu", delta, verify_mode,
                           tested_cfgs)
        if cfg is not None and cfg == seq[-1]:
            stop = "sequence_exhausted"
            break
        nxt = len(tested_cfgs) - 1  # index of the first configuration not yet rejected
        need = np.array([_projected_draws(view2, seq[nxt], gamma_p, gamma_r, delta, L_cap,
                                          verify_mode, optimism, True)] + proj1[nxt + 1:])
        need = np.maximum.accumulate(need)
        if not np.isfinite(need).any():
            stop = "unreachable"
            break
        distinct = np.unique(np.concatenate([s1, s2]))
        U = cache.N - distinct.size
        lab = take(cache, distinct)
        dep_cur = (float(lab.extract_cost.mean()) if cfg is None
                   else float(evaluate(lab, cfg, verify_mode)["cost"].mean()))
        _, cal2, k2 = _calib_split(cache, s1, s2, tested_cfgs, family.uses_verify, verify_mode)
        cal_new = cal2 / k2 if k2 > 0 else float(lab.extract_cost.mean())
        best = -np.inf
        for j, nj in zip(range(nxt, len(seq)), need):
            if not np.isfinite(nj):
                break
            m_new = U * (1.0 - (1.0 - 1.0 / cache.N) ** max(0.0, nj - s2.size))
            dep_j = float(evaluate(lab, seq[j], verify_mode)["cost"].mean())
            best = max(best, (U - m_new) * (dep_cur - dep_j) - m_new * (cal_new - dep_j))
        if best <= 0:
            stop = "not_worth"
            break
    calib, _, _ = _calib_split(cache, s1, s2, tested_cfgs, family.uses_verify, verify_mode)
    idx = np.concatenate([s1, s2])
    return _outcome(cache, cfg, idx, calib, gamma_p, gamma_r, verify_mode, fv,
                    {"tested": len(tested_cfgs), "cert_ms": 1000.0 * (time.perf_counter() - t0),
                     "n_used": int(idx.size), "rounds": rounds, "stop": stop})


def population_optimum(cache: Cache, family: Family, gamma_p: float, gamma_r: float,
                       verify_mode: str = "per_tuple") -> dict:
    """Cheapest configuration meeting both targets on the whole corpus.

    Uses every label, so it is a reference point, not an executable plan; its
    cost excludes calibration.
    """
    fv = full_view(cache)
    mean_wp, mean_wr, mean_cost = family_aggregates(fv, family, gamma_p, gamma_r, verify_mode)
    ok = (mean_wp >= gamma_p - 1e-12) & (mean_wr >= gamma_r - 1e-12)
    if not ok.any():
        return {"cost_norm": 1.0, "config": None}
    flat = int(np.argmin(np.where(ok, mean_cost, np.inf)))
    i, r = divmod(flat, len(family.routes))
    total = mean_cost.ravel()[flat] * cache.N
    return {"cost_norm": total / cache.oracle_only_cost(),
            "config": (*family.pairs[i], *family.routes[r])}
