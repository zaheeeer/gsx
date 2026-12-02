"""Synthetic extraction workloads with controllable proxy quality.

Every number produced from these workloads describes the generator, not a
real model. The generator draws, per record:

* a latent difficulty u ~ N(0, 1);
* a gold output size g: zero with probability p_empty, else 1 + Poisson(lam_gold),
  capped at K;
* for each gold tuple, whether the proxy finds it (probability
  sigmoid(logit(det) - kappa * u)) and, if so, a score with logit
  N(mu_true - kappa * u, sd_score);
* Poisson(lam_fp) false candidates with score logit N(mu_false + 0.3 kappa u, sd_score);
* a missing-mass score with logit N(m_base + m_miss_shift * [proxy missed a
  gold tuple] + 0.5 kappa u, sd_m);
* oracle verification outcomes with P(V=1 | gold) = v_tp and P(V=1 | not gold) = v_fp;
* a sentence length in tokens and the resulting oracle costs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from .cache import Cache


@dataclass(frozen=True)
class SynthSpec:
    N: int = 50_000
    K: int = 8
    p_empty: float = 0.30
    lam_gold: float = 0.8
    det: float = 0.85
    lam_fp: float = 0.35
    mu_true: float = 1.6
    mu_false: float = -0.4
    sd_score: float = 1.0
    kappa: float = 0.6
    m_base: float = -1.8
    m_miss_shift: float = 1.6
    sd_m: float = 0.9
    v_tp: float = 0.96
    v_fp: float = 0.08
    len_mean: float = 22.0
    p_extract: int = 400
    p_verify: int = 150
    tuple_tokens: int = 10
    w_out: float = 4.0
    seed: int = 0


PROXIES = {
    "strong": dict(det=0.93, lam_fp=0.20, mu_true=2.2, mu_false=-0.8),
    "medium": dict(det=0.85, lam_fp=0.35, mu_true=1.6, mu_false=-0.4),
    "weak": dict(det=0.72, lam_fp=0.60, mu_true=1.0, mu_false=0.0),
    "hard": dict(det=0.55, lam_fp=0.90, mu_true=0.6, mu_false=0.1),
}


def spec_for(proxy: str, **overrides) -> SynthSpec:
    return replace(SynthSpec(**PROXIES[proxy]), **overrides)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    return np.log(p / (1.0 - p))


def generate(spec: SynthSpec) -> Cache:
    rng = np.random.default_rng(spec.seed)
    N, K = spec.N, spec.K
    u = rng.standard_normal(N)
    nonempty = rng.random(N) >= spec.p_empty
    g = np.where(nonempty, 1 + rng.poisson(spec.lam_gold, N), 0)
    g = np.minimum(g, K)

    # gold tuples and proxy detection
    g_rec = np.repeat(np.arange(N), g)
    p_det = _sigmoid(_logit(spec.det) - spec.kappa * u[g_rec])
    detected = rng.random(g_rec.size) < p_det
    det_rec = g_rec[detected]
    det_score = _sigmoid(rng.normal(spec.mu_true - spec.kappa * u[det_rec], spec.sd_score))
    n_det = np.bincount(det_rec, minlength=N)

    # false candidates, capped so that |C(x)| <= K
    f = rng.poisson(spec.lam_fp, N)
    f = np.minimum(f, K - n_det)
    f_rec = np.repeat(np.arange(N), f)
    f_score = _sigmoid(rng.normal(spec.mu_false + 0.3 * spec.kappa * u[f_rec], spec.sd_score))

    cand_rec = np.concatenate([det_rec, f_rec])
    cand_score = np.concatenate([det_score, f_score])
    cand_gold = np.concatenate([np.ones(det_rec.size, bool), np.zeros(f_rec.size, bool)])
    order = np.argsort(cand_rec, kind="stable")
    cand_rec, cand_score, cand_gold = cand_rec[order], cand_score[order], cand_gold[order]
    cand_score = np.clip(cand_score, 0.0, 1.0)

    v_prob = np.where(cand_gold, spec.v_tp, spec.v_fp)
    cand_verify = rng.random(cand_rec.size) < v_prob

    missed = (g - n_det) > 0
    m_score = _sigmoid(rng.normal(spec.m_base + spec.m_miss_shift * missed + 0.5 * spec.kappa * u,
                                  spec.sd_m))

    sigma = 0.5
    length = np.maximum(3, np.round(rng.lognormal(np.log(spec.len_mean) - sigma ** 2 / 2, sigma, N)))
    extract_cost = (spec.p_extract + length) + spec.w_out * (3 + spec.tuple_tokens * g)
    verify_base = spec.p_verify + length
    verify_inc = np.full(cand_rec.size, spec.tuple_tokens + spec.w_out * 1.0)

    meta = {"generator": "gsx.synth", **asdict(spec)}
    return Cache(gold_count=g, m_score=m_score, extract_cost=extract_cost,
                 verify_base=verify_base, cand_rec=cand_rec, cand_score=cand_score,
                 cand_gold=cand_gold, cand_verify=cand_verify, verify_inc=verify_inc, K=K,
                 name=f"synthetic-{spec.seed}", meta=meta)
