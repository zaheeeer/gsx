import numpy as np
import pytest

from gsx import Cache, Config, Grid, auroc, evaluate, full_view, make_family, take, w_stats
from gsx.bounds import BOUNDS, hb_pvalue, reject
from gsx.policy import precision_recall
from gsx.runner import population_optimum, run_query
from gsx.synth import generate, spec_for


def tiny_cache():
    # 3 records; record 0 has 2 candidates, record 1 none, record 2 one.
    return Cache(gold_count=[2, 1, 0], m_score=[0.1, 0.9, 0.2], extract_cost=[10.0, 12.0, 8.0],
                 verify_base=[3.0, 3.0, 3.0], cand_rec=[0, 0, 2], cand_score=[0.9, 0.4, 0.6],
                 cand_gold=[True, False, False], cand_verify=[True, True, False],
                 verify_inc=[1.0, 1.0, 1.0], K=4)


def test_cache_validation_rejects_bad_input():
    with pytest.raises(ValueError):
        Cache(gold_count=[0], m_score=[0.1], extract_cost=[1.0], verify_base=[1.0],
              cand_rec=[0, 0], cand_score=[0.5, 0.5], cand_gold=[True, False],
              cand_verify=[True, True], verify_inc=[1.0, 1.0], K=2)  # gold candidate > gold count
    with pytest.raises(ValueError):
        Cache(gold_count=[1], m_score=[0.1], extract_cost=[1.0], verify_base=[1.0],
              cand_rec=[0, 0, 0], cand_score=[0.5, 0.5, 0.5], cand_gold=[False] * 3,
              cand_verify=[True] * 3, verify_inc=[1.0] * 3, K=2)  # more than K candidates


def test_take_with_duplicates():
    c = tiny_cache()
    v = take(c, np.array([0, 2, 0, 1]))
    assert v.n == 4
    assert list(v.cand_rec) == [0, 0, 1, 2, 2]
    assert np.allclose(v.cand_score, [0.9, 0.4, 0.6, 0.9, 0.4])
    assert list(v.min_score) == [0.4, 0.6, 0.4, 1.0]


def test_evaluate_actions_and_costs():
    c = tiny_cache()
    v = full_view(c)
    # accept s >= 0.8, verify 0.5 <= s < 0.8, drop below 0.5; extract if m > 0.5
    out = evaluate(v, Config(a=0.8, d=0.5, b=0.0, mu=0.5))
    assert list(out["extract"]) == [False, True, False]
    assert list(out["tp"]) == [1.0, 1.0, 0.0]      # record 1 extracted -> gold
    assert list(out["fp"]) == [0.0, 0.0, 0.0]      # record 2 candidate verified as no
    assert list(out["fn"]) == [1.0, 0.0, 0.0]
    assert np.allclose(out["cost"], [0.0, 12.0, 4.0])  # verify of record 2: base 3 + inc 1
    batched = evaluate(v, Config(a=1.01, d=0.0, b=0.0, mu=1.0), verify_mode="batched")
    assert np.allclose(batched["cost"], [3.0 + 2.0, 0.0, 3.0 + 1.0])


def test_linearization_is_exact():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n, K = 50, 6
        gold = rng.integers(0, K + 1, n)
        tp = np.array([rng.integers(0, g + 1) for g in gold])
        fp = np.array([rng.integers(0, K - t + 1) for t in tp])
        fn = gold - tp
        g_p, g_r = rng.uniform(0.5, 0.99, 2)
        prec, rec = precision_recall(tp, fp, fn)
        w_p, w_r = w_stats(tp, fp, fn, K, g_p, g_r)
        assert (prec >= g_p) == (w_p.mean() >= g_p - 1e-12) or abs(prec - g_p) < 1e-9
        assert (rec >= g_r) == (w_r.mean() >= g_r - 1e-12) or abs(rec - g_r) < 1e-9


def test_w_range_needs_no_clipping():
    c = generate(spec_for("weak", N=3000, seed=3))
    fam = make_family("gsx", Grid.from_cache(c))
    fv = full_view(c)
    for cfg in fam.configs()[::97]:
        out = evaluate(fv, cfg)
        z_p = 0.1 * out["tp"] - 0.9 * out["fp"]
        z_r = 0.1 * out["tp"] - 0.9 * out["fn"]
        for z in (z_p, z_r):
            w = z / c.K + 0.9
            assert w.min() >= -1e-12 and w.max() <= 1 + 1e-12


def test_equivalence_partial_deferral_equals_record_cascade():
    """Proposition 1: accept/defer without drop or verify == record cascade on min score."""
    c = generate(spec_for("medium", N=4000, seed=5))
    fv = full_view(c)
    for a in (0.3, 0.5, 0.7, 0.9):
        for mu in (0.5, 0.8, 1.0):
            pd_out = evaluate(fv, Config(a=a, d=a, b=a, mu=mu))
            rc_out = evaluate(fv, Config(a=0.0, d=0.0, b=a, mu=mu))
            for key in ("tp", "fp", "fn", "cost", "extract"):
                assert np.array_equal(pd_out[key], rc_out[key])


def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    s = rng.random(200).round(2)
    y = rng.random(200) < 0.4
    pos, neg = s[y], s[~y]
    pair = ((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean()
    assert abs(auroc(s, y) - pair) < 1e-12


@pytest.mark.parametrize("bound", BOUNDS)
def test_bounds_are_valid_at_the_null_boundary(bound):
    rng = np.random.default_rng(11)
    alpha, n, reps = 0.1, 400, 1500
    m0 = 0.9
    rejections = 0
    for _ in range(reps):
        # mean exactly m0, mixture of atoms to mimic rescaled counts
        y = np.where(rng.random(n) < 0.5, m0, rng.choice([m0 - 0.1, m0 + 0.1], n))
        rejections += reject(bound, y, m0, alpha)
    rate = rejections / reps
    assert rate <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / reps)


@pytest.mark.parametrize("bound", BOUNDS)
def test_bounds_have_power(bound):
    rng = np.random.default_rng(12)
    y = np.clip(rng.normal(0.95, 0.02, 2000), 0, 1)
    assert reject(bound, y, 0.9, 0.05)


def test_hb_pvalue_monotone_in_mean():
    base = np.full(500, 0.93)
    assert hb_pvalue(base, 0.9) < hb_pvalue(base - 0.02, 0.9)


def test_end_to_end_validity_small():
    """The violation rate across repeated queries stays near or below delta."""
    c = generate(spec_for("medium", N=6000, seed=7))
    fam = make_family("gsx", Grid.from_cache(c))
    fv = full_view(c)
    rng = np.random.default_rng(13)
    delta, trials = 0.2, 120
    viol = 0
    for _ in range(trials):
        r = run_query(c, fam, 0.9, 0.9, delta, 1200, rng, bound="betting", fv=fv)
        viol += r["violated"]
    assert viol / trials <= delta + 3 * np.sqrt(delta * (1 - delta) / trials)


def test_population_optimum_meets_targets():
    c = generate(spec_for("strong", N=5000, seed=2))
    fam = make_family("rc", Grid.from_cache(c))
    opt = population_optimum(c, fam, 0.9, 0.9)
    assert opt["config"] is not None
    a, d, b, mu = opt["config"]
    out = evaluate(full_view(c), Config(a, d, b, mu))
    prec, rec = precision_recall(out["tp"], out["fp"], out["fn"])
    assert prec >= 0.9 - 1e-9 and rec >= 0.9 - 1e-9


def test_gold_on_drawn_records_never_lowers_margins():
    """Lemma 3: replacing outputs by the oracle output keeps both margin sums or raises them."""
    from gsx.policy import Config, evaluate
    from gsx.synth import generate, spec_for
    c = generate(spec_for("weak", N=3000, K=8, seed=5))
    fv = full_view(c)
    rng = np.random.default_rng(0)
    gold = c.gold_count.astype(float)
    for cfg in (Config(0.6, 0.3, 0.2, 0.9), Config(0.0, 0.0, 0.0, 1.0), Config(0.9, 0.9, 0.0, 1.0)):
        out = evaluate(fv, cfg)
        for gamma in (0.8, 0.95):
            zp = (1 - gamma) * out["tp"] - gamma * out["fp"]
            zr = (1 - gamma) * out["tp"] - gamma * out["fn"]
            mask = rng.random(c.N) < 0.3
            tp = np.where(mask, gold, out["tp"])
            fp = np.where(mask, 0.0, out["fp"])
            fn = np.where(mask, 0.0, out["fn"])
            assert ((1 - gamma) * tp - gamma * fp).sum() >= zp.sum() - 1e-9
            assert ((1 - gamma) * tp - gamma * fn).sum() >= zr.sum() - 1e-9


def test_plugin_selection_picks_cheapest_sample_feasible_config():
    from gsx import family_aggregates, select_empirical
    from gsx.cache import take
    from gsx.synth import generate, spec_for
    c = generate(spec_for("medium", N=4000, K=8, seed=2))
    fam = make_family("gsx_noverify", Grid.from_cache(c))
    view = take(c, np.random.default_rng(1).integers(0, c.N, 800))
    cfg, _ = select_empirical(view, fam, 0.85, 0.85)
    wp, wr, cost = family_aggregates(view, fam, 0.85, 0.85)
    ok = (wp >= 0.85) & (wr >= 0.85)
    assert cfg is not None and ok.any()
    i = [p for p in fam.pairs].index((cfg.a, cfg.d))
    r = [q for q in fam.routes].index((cfg.b, cfg.mu))
    assert ok[i, r] and np.isclose(cost[i, r], cost[ok].min())


def test_calibration_charges_verify_only_when_family_verifies():
    """Designs without a verification band pay Extract only during calibration."""
    from gsx.runner import calibration_cost
    from gsx.synth import generate, spec_for
    c = generate(spec_for("medium", N=2000, K=8, seed=3))
    grid = Grid.from_cache(c)
    for name, expect in (("rc", False), ("fo", False), ("gsx_noverify", False),
                         ("gsx_nodrop", True), ("gsx_noroute", True), ("gsx", True)):
        assert make_family(name, grid).uses_verify is expect, name
    idx = np.unique(np.random.default_rng(0).integers(0, c.N, 300))
    with_v = calibration_cost(c, idx, "per_tuple", True)
    without_v = calibration_cost(c, idx, "per_tuple", False)
    assert np.isclose(without_v, c.extract_cost[idx].sum()) and with_v > without_v


def test_lazy_verification_reads_less_and_keeps_decisions():
    """B1: verifying only what the tests read never raises the calibration cost, leaves
    designs without Verify at Extract-only cost, and does not change the decision."""
    from gsx import run_query
    from gsx.synth import generate, spec_for
    c = generate(spec_for("medium", N=6000, K=8, seed=4))
    grid, fv = Grid.from_cache(c), full_view(c)
    for name in ("gsx", "gsx_nodrop", "gsx_noverify", "rc"):
        fam = make_family(name, grid)
        for t in range(4):
            lazy = run_query(c, fam, 0.85, 0.85, 0.1, 1000, np.random.default_rng(t), fv=fv)
            eager = run_query(c, fam, 0.85, 0.85, 0.1, 1000, np.random.default_rng(t), fv=fv,
                              lazy_verify=False)
            assert (lazy["a"], lazy["d"], lazy["b"], lazy["mu"]) == \
                (eager["a"], eager["d"], eager["b"], eager["mu"]) or not lazy["certified"]
            assert lazy["calib_share"] <= eager["calib_share"] + 1e-12
            if not fam.uses_verify:
                assert np.isclose(lazy["calib_share"], eager["calib_share"])


def test_sequential_calibration_is_valid_and_stops():
    """B4: anytime-valid tests keep the guarantee under data-dependent stopping."""
    from gsx.runner import run_query_sequential
    from gsx.synth import generate, spec_for
    c = generate(spec_for("medium", N=6000, K=8, seed=1))
    grid, fv = Grid.from_cache(c), full_view(c)
    fam = make_family("gsx_noverify", grid)
    viol, used = 0, []
    for t in range(60):
        r = run_query_sequential(c, fam, 0.85, 0.85, 0.2, np.random.default_rng(100 + t),
                                 n1=300, batch=100, n_max=2000, fv=fv)
        viol += r["violated"]
        used.append(r["n_used"])
        assert 300 <= r["n_used"] <= 2000
        assert r["stop"] in ("empty_sequence", "n_max", "sequence_exhausted", "unreachable",
                             "not_worth")
    assert viol / 60 <= 0.2
    assert max(used) > 300  # it does sample past the selection split


def test_lazy_cost_equals_eager_when_every_candidate_is_read():
    from gsx.policy import Config
    from gsx.runner import calibration_cost, verify_read_cost
    from gsx.synth import generate, spec_for
    c = generate(spec_for("weak", N=3000, K=8, seed=2))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, c.N, size=900)
    everything = Config(np.inf, -np.inf, -np.inf, np.inf)
    for mode in ("per_tuple", "batched"):
        lazy = verify_read_cost(c, np.unique(idx[:300]), np.unique(idx[300:]), [everything], mode)
        eager = calibration_cost(c, np.unique(idx), mode) - c.extract_cost[np.unique(idx)].sum()
        assert np.isclose(lazy, eager)
        none = verify_read_cost(c, np.unique(idx[:300]), np.unique(idx[300:]), [], mode)
        s1_only = calibration_cost(c, np.unique(idx[:300]), mode) - \
            c.extract_cost[np.unique(idx[:300])].sum()
        assert np.isclose(none, s1_only)


def test_betting_projection_properties():
    from gsx.bounds import betting_tu, betting_tu_projection
    rng = np.random.default_rng(3)
    y = rng.choice([0.6, 1.0], size=300, p=[0.4, 0.6])   # mean 0.84
    assert betting_tu_projection(y, 0.95, 0.1, 5000) == np.inf       # mean below m0
    big = betting_tu_projection(y, 0.83, 0.1, 50000)
    small = betting_tu_projection(y, 0.78, 0.1, 50000)
    assert small <= big                                             # larger margin, fewer draws
    if betting_tu(y, 0.7, 0.1):
        assert betting_tu_projection(y, 0.7, 0.1, 5000) == y.size    # already rejected
    assert betting_tu_projection(y, 0.83, 0.1, 5000, optimism=1.0) <= \
        betting_tu_projection(y, 0.83, 0.1, 5000)

