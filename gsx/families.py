"""Configuration grids and method families.

Grids come from quantiles of proxy outputs over the whole corpus. Proxy
outputs are available for every record before any oracle call, so the grid
does not depend on the calibration labels, which the validity argument needs.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .cache import Cache
from .policy import Config

SCORE_QS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
MIN_QS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
M_QS = (0.5, 0.7, 0.8, 0.9, 0.95)

FAMILIES = ("rc", "fo", "gsx_noverify", "gsx_nodrop", "gsx_noroute", "gsx")
FAMILY_LABELS = {
    "oracle": "Oracle only",
    "rc": "Record cascade",
    "fo": "Filter only",
    "gsx_noverify": "GSX without verify",
    "gsx_nodrop": "GSX without drop",
    "gsx_noroute": "GSX without extract",
    "gsx": "GSX (full)",
}


def _uniq(vals):
    out = sorted({round(float(v), 6) for v in vals})
    return out


@dataclass
class Grid:
    a_vals: list
    b_vals: list
    mu_vals: list

    @staticmethod
    def from_cache(cache: Cache) -> "Grid":
        s = cache.cand_score
        a_q = np.quantile(s, SCORE_QS) if s.size else np.array([])
        a_vals = _uniq([0.0, *a_q, 1.01])
        has = cache.cand_count > 0
        mins = cache.min_score[has]
        b_q = np.quantile(mins, MIN_QS) if mins.size else np.array([])
        b_vals = _uniq([0.0, *b_q, 1.01])
        mu_q = np.quantile(cache.m_score, M_QS)
        mu_vals = _uniq([*mu_q, 1.0])
        return Grid(a_vals=a_vals, b_vals=b_vals, mu_vals=mu_vals)


@dataclass
class Family:
    name: str
    pairs: list      # list of (a, d)
    routes: list     # list of (b, mu)

    @property
    def size(self) -> int:
        return len(self.pairs) * len(self.routes)

    @property
    def uses_verify(self) -> bool:
        """True if some configuration has a verification band (d < a)."""
        return any(d < a for a, d in self.pairs)

    def configs(self):
        return [Config(a, d, b, mu) for (a, d), (b, mu) in product(self.pairs, self.routes)]


def make_family(name: str, grid: Grid) -> Family:
    all_routes = [(b, mu) for b in grid.b_vals for mu in grid.mu_vals]
    no_route = [(0.0, 1.0)]
    all_pairs = [(a, d) for a in grid.a_vals for d in grid.a_vals if d <= a]
    if name == "rc":
        return Family(name, [(0.0, 0.0)], all_routes)
    if name == "fo":
        return Family(name, [(a, a) for a in grid.a_vals], no_route)
    if name == "gsx_noverify":
        return Family(name, [(a, a) for a in grid.a_vals], all_routes)
    if name == "gsx_nodrop":
        return Family(name, [(a, 0.0) for a in grid.a_vals], all_routes)
    if name == "gsx_noroute":
        return Family(name, all_pairs, no_route)
    if name == "gsx":
        return Family(name, all_pairs, all_routes)
    raise ValueError(f"unknown family {name!r}; expected one of {FAMILIES}")
