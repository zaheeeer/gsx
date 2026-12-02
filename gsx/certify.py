"""Certification: choose a configuration whose corpus precision and recall
meet the targets with probability at least 1 - delta.

For each configuration theta the null hypothesis is
    H_theta: Prec(theta) < gamma_p  or  Rec(theta) < gamma_r.
By the linearization lemma this is H_theta: mean(w_p) < gamma_p or
mean(w_r) < gamma_r, a union of two one-sided mean hypotheses. We reject
H_theta only when both one-sided tests reject (an intersection-union test,
valid at the level of each test).

Two selection procedures control the family-wise error rate at delta:

* bonferroni: test every configuration at level delta / |family| on the whole
  sample and pick the cheapest rejected one;
* fixed_sequence: on a selection split, order candidate configurations from
  conservative to aggressive; on an independent certification split, test them
  in that order at level delta and stop at the first non-rejection.

select_empirical is a baseline WITHOUT any guarantee: it picks the cheapest
configuration whose sample precision and recall meet the targets.
"""
from __future__ import annotations

import numpy as np

from .bounds import reject
from .cache import View
from .families import Family
from .policy import Config, evaluate, pair_stats, record_extract, w_stats


def family_aggregates(view: View, family: Family, gamma_p: float, gamma_r: float,
                      verify_mode: str = "per_tuple"):
    """Means of w_p, w_r and per-record cost for every configuration of a family.

    Returns arrays of shape (len(pairs), len(routes)).
    """
    n = view.n
    K = view.K
    gold = view.gold_count.astype(float)
    ext = np.stack([record_extract(view, b, mu) for (b, mu) in family.routes])  # (R, n)
    P, R = len(family.pairs), len(family.routes)
    mean_wp = np.empty((P, R))
    mean_wr = np.empty((P, R))
    mean_cost = np.empty((P, R))
    for i, (a, d) in enumerate(family.pairs):
        tp_r, fp_r, vcost = pair_stats(view, a, d, verify_mode)
        tp = np.where(ext, gold[None, :], tp_r[None, :])
        fp = np.where(ext, 0.0, fp_r[None, :])
        fn = gold[None, :] - tp
        cost = np.where(ext, view.extract_cost[None, :], vcost[None, :])
        z_p = (1.0 - gamma_p) * tp - gamma_p * fp
        z_r = (1.0 - gamma_r) * tp - gamma_r * fn
        mean_wp[i] = z_p.mean(axis=1) / K + gamma_p
        mean_wr[i] = z_r.mean(axis=1) / K + gamma_r
        mean_cost[i] = cost.mean(axis=1)
    return mean_wp, mean_wr, mean_cost


def test_config(view: View, cfg: Config, gamma_p: float, gamma_r: float, bound: str,
                level: float, verify_mode: str = "per_tuple") -> bool:
    out = evaluate(view, cfg, verify_mode)
    w_p, w_r = w_stats(out["tp"], out["fp"], out["fn"], view.K, gamma_p, gamma_r)
    return reject(bound, w_p, gamma_p, level) and reject(bound, w_r, gamma_r, level)


def _pareto_order(cost: np.ndarray, slack: np.ndarray, feasible: np.ndarray):
    """Indices of feasible points on the (low cost, high slack) frontier,
    ordered from the most expensive (most conservative) to the cheapest."""
    idx = np.flatnonzero(feasible)
    if idx.size == 0:
        return idx
    order = idx[np.lexsort((-slack[idx], cost[idx]))]  # by cost asc, then slack desc
    # Keep a point only if every cheaper point has strictly less slack.
    frontier = []
    best_slack = -np.inf
    for j in order:  # cheapest first
        if slack[j] > best_slack + 1e-15:
            frontier.append(j)
            best_slack = slack[j]
    return np.array(frontier[::-1], dtype=np.int64)  # most expensive first


def build_sequence(view_sel: View, family: Family, gamma_p: float, gamma_r: float,
                   verify_mode: str = "per_tuple", max_len: int = 60) -> list:
    """Configurations that meet both targets on the selection split, reduced to the
    cost and slack frontier, ordered from the most expensive to the cheapest."""
    mean_wp, mean_wr, mean_cost = family_aggregates(view_sel, family, gamma_p, gamma_r, verify_mode)
    cost = mean_cost.ravel()
    slack = np.minimum(mean_wp.ravel() - gamma_p, mean_wr.ravel() - gamma_r)
    seq = _pareto_order(cost, slack, slack >= 0)
    if seq.size > max_len:
        keep = np.unique(np.round(np.linspace(0, seq.size - 1, max_len)).astype(int))
        seq = seq[keep]
    R = len(family.routes)
    out = []
    for flat in seq:
        i, r = divmod(int(flat), R)
        (a, d), (b, mu) = family.pairs[i], family.routes[r]
        out.append(Config(a, d, b, mu))
    return out


def run_sequence(view_cert: View, seq: list, gamma_p: float, gamma_r: float, bound: str,
                 delta: float, verify_mode: str = "per_tuple", tested_configs: list | None = None):
    """Fixed-sequence testing: test in order at level delta, stop at the first
    non-rejection, return the last rejected configuration (or None)."""
    chosen = None
    for cfg in seq:
        if tested_configs is not None:
            tested_configs.append(cfg)
        if test_config(view_cert, cfg, gamma_p, gamma_r, bound, delta, verify_mode):
            chosen = cfg
        else:
            break
    return chosen


def select_fixed_sequence(view_sel: View, view_cert: View, family: Family, gamma_p: float,
                          gamma_r: float, bound: str, delta: float,
                          verify_mode: str = "per_tuple", max_len: int = 60,
                          tested_configs: list | None = None):
    """Returns (config or None, number of configurations tested). If tested_configs is a
    list, the tested configurations are appended to it in order."""
    seq = build_sequence(view_sel, family, gamma_p, gamma_r, verify_mode, max_len)
    log = [] if tested_configs is None else tested_configs
    start = len(log)
    chosen = run_sequence(view_cert, seq, gamma_p, gamma_r, bound, delta, verify_mode, log)
    return chosen, len(log) - start


def select_bonferroni(view: View, family: Family, gamma_p: float, gamma_r: float, bound: str,
                      delta: float, verify_mode: str = "per_tuple"):
    """Returns (config or None, number of configurations tested).

    Configurations whose point estimates miss a target are not tested; skipping
    a test can only remove rejections, so the family-wise error stays below
    delta.
    """
    mean_wp, mean_wr, mean_cost = family_aggregates(view, family, gamma_p, gamma_r, verify_mode)
    level = delta / family.size
    cost = mean_cost.ravel()
    ok = (mean_wp.ravel() > gamma_p) & (mean_wr.ravel() > gamma_r)
    R = len(family.routes)
    chosen, tested = None, 0
    for flat in np.flatnonzero(ok)[np.argsort(cost[ok], kind="stable")]:
        i, r = divmod(int(flat), R)
        (a, d), (b, mu) = family.pairs[i], family.routes[r]
        cfg = Config(a, d, b, mu)
        tested += 1
        if test_config(view, cfg, gamma_p, gamma_r, bound, level, verify_mode):
            chosen = cfg
            break  # configurations are visited by increasing estimated cost
    return chosen, tested


def select_empirical(view: View, family: Family, gamma_p: float, gamma_r: float,
                     verify_mode: str = "per_tuple"):
    """Plug-in baseline with no guarantee: cheapest configuration whose sample
    precision and recall meet the targets. Returns (config or None, tested)."""
    mean_wp, mean_wr, mean_cost = family_aggregates(view, family, gamma_p, gamma_r, verify_mode)
    ok = ((mean_wp >= gamma_p) & (mean_wr >= gamma_r)).ravel()
    if not ok.any():
        return None, family.size
    flat = int(np.flatnonzero(ok)[np.argmin(mean_cost.ravel()[ok])])
    i, r = divmod(flat, len(family.routes))
    (a, d), (b, mu) = family.pairs[i], family.routes[r]
    return Config(a, d, b, mu), family.size
