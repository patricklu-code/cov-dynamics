"""Tests of the intraday resizing (A15) on synthetic data; one test on the stored A14 series when the data is present."""
from __future__ import annotations

import numpy as np
import pytest

from spdcov import trend as tr
from spdcov import trend_intraday as ti


def synth(T=90, K=4, n=4, seed=0):
    """Realised window matrices (T, K, n, n), window returns, and two causal forecasts built from them."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(T, K, 30, n)) * (1e-3 * (1.0 + np.arange(K))[None, :, None, None]) * np.exp(0.3 * rng.normal(size=(T, K, 1, 1)))
    cov = np.einsum("tksa,tksb->tkab", x, x)
    wret = x.sum(2)
    return cov, wret


def causal_forecasts(cov):
    """Forecast of row t from the rows before t: previous window; expanding mean of the same window of earlier days."""
    T, K, n, _ = cov.shape
    flat = cov.reshape(T * K, n, n)
    pers = np.full(flat.shape, np.nan)
    pers[1:] = flat[:-1]
    slot = np.full(cov.shape, np.nan)
    c = np.cumsum(cov, 0)
    slot[1:] = c[:-1] / np.arange(1, T)[:, None, None, None]
    return {"base_persistence": pers.reshape(cov.shape), "base_ewma": slot}


def book(cov, days, seed=1):
    """Weights and a daily forecast for the days: any past-only rule will do; here from the mean of the previous day."""
    rng = np.random.default_rng(seed)
    n = cov.shape[2]
    w = rng.normal(size=(len(days), n))
    Fd = np.stack([cov[j - 1].sum(0) for j in days])
    return w, Fd


def test_window_returns():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(3, 280, 2))
    for L, K in ((70, 4), (35, 8)):
        w = ti.window_returns(r, L)
        assert w.shape == (3, K, 2)
        assert np.allclose(w.sum(1), r.sum(1), atol=1e-12)
        assert np.allclose(w[1, 2], r[1, 2 * L:3 * L].sum(0), atol=1e-13)
    with pytest.raises(ValueError):
        ti.window_returns(r, 60)


def test_shares_sum_to_one_and_use_only_the_previous_days():
    cov, _ = synth()
    days = np.arange(60, 90)
    w, _ = book(cov, days)
    s = ti.shares(w, cov, days, 60)
    assert np.allclose(s.sum(1), 1.0) and (s > 0).all()
    a = 10
    j = days[a]
    g = np.einsum("a,ikab,b->k", w[a], cov[j - 60:j], w[a])
    assert np.allclose(s[a], g / g.sum())
    c2 = cov.copy()
    c2[j:] *= 7.0                                   # the day itself and everything later
    c2[:j - 60] *= 3.0                              # older than 60 days
    assert np.array_equal(ti.shares(w, c2, days, 60)[a], s[a])
    c3 = cov.copy()
    c3[j - 60, 0] *= 5.0                            # the oldest day that counts
    assert not np.allclose(ti.shares(w, c3, days, 60)[a], s[a])
    assert np.isnan(ti.shares(w[:1], cov, np.array([59]), 60)).all()        # fewer than 60 earlier days


def test_m_is_one_when_the_window_forecast_is_the_share_of_the_daily_forecast():
    cov, _ = synth()
    days = np.arange(60, 90)
    w, Fd = book(cov, days)
    share = ti.shares(w, cov, days, 60)
    Fk = share[:, :, None, None] * Fd[:, None]
    mu = ti.multipliers(w, Fd, Fk, share)
    assert mu["ok"].all() and np.allclose(mu["m"], 1.0, atol=1e-12)
    # twice the variance along w: m = 1/sqrt(2); a quarter of it: m = 2 (the clip); a hundredth: clipped to 2
    assert np.allclose(ti.multipliers(w, Fd, 2.0 * Fk, share)["m"], np.sqrt(0.5))
    assert np.allclose(ti.multipliers(w, Fd, 0.25 * Fk, share)["m"], 2.0)
    mu = ti.multipliers(w, Fd, 0.01 * Fk, share)
    assert np.allclose(mu["m"], 2.0) and np.allclose(mu["raw"], 10.0)
    assert np.allclose(ti.multipliers(w, Fd, 100.0 * Fk, share)["m"], 0.25)


def test_m_is_one_when_the_forecast_is_missing_or_not_positive():
    cov, _ = synth()
    days = np.arange(60, 90)
    w, Fd = book(cov, days)
    share = ti.shares(w, cov, days, 60)
    Fk = cov[days].copy()
    Fk[3, 1] = np.nan
    Fk[4, 2] = -Fk[4, 2]
    Fk[5, 0] = 0.0
    mu = ti.multipliers(w, Fd, Fk, share)
    for a, k in ((3, 1), (4, 2), (5, 0)):
        assert mu["m"][a, k] == 1.0 and not mu["ok"][a, k]
        assert np.isclose(mu["fv"][a, k], share[a, k] * mu["q"][a])
    assert mu["ok"].sum() == mu["ok"].size - 3
    assert (mu["m"] >= 0.25).all() and (mu["m"] <= 2.0).all()
    w0 = w.copy()
    w0[7] = 0.0                                     # zero weights: nothing defined, m = 1
    mu = ti.arm_multipliers(w0, Fd, cov, {}, days, 60)[0]["oracle_window"]
    assert (mu["m"][7] == 1.0).all() and not mu["ok"][7].any()


def test_no_look_ahead_in_the_multipliers():
    """Replacing every matrix and return after a window leaves every multiplier up to that window bit-identical.
    The window oracle uses the window it sizes (look-ahead by construction, exempt)."""
    cov, wret = synth()
    T, K = cov.shape[:2]
    days = np.arange(60, T)
    w, Fd = book(cov, days)
    base, share = ti.arm_multipliers(w, Fd, cov, causal_forecasts(cov), days, 60)
    rng = np.random.default_rng(5)
    for day, k in ((70, 0), (70, 2), (75, 3), (89, 1)):
        c2 = cov.copy().reshape(T * K, *cov.shape[2:])
        t0 = day * K + k
        c2[t0 + 1:] = c2[t0 + 1:] * rng.uniform(2.0, 9.0, size=(len(c2) - t0 - 1, 1, 1))
        c2 = c2.reshape(cov.shape)
        w2, Fd2 = book(c2, days, seed=2)            # later days get other weights and daily forecasts as well
        a = day - 60
        w2[:a + 1], Fd2[:a + 1] = w[:a + 1], Fd[:a + 1]
        new, share2 = ti.arm_multipliers(w2, Fd2, c2, causal_forecasts(c2), days, 60)
        assert np.array_equal(share2[:a + 1], share[:a + 1])
        for arm in ("none", "base_persistence", "base_ewma", "oracle_window"):
            m0, m1 = base[arm]["m"].reshape(-1), new[arm]["m"].reshape(-1)
            upto = a * K + k + 1
            assert np.array_equal(m0[:upto], m1[:upto]), arm
        for arm in ("base_persistence", "oracle_window"):
            assert not np.array_equal(base[arm]["m"].reshape(-1)[a * K + k + 1:], new[arm]["m"].reshape(-1)[a * K + k + 1:])
        # the window itself: forecast arms do not move, the window oracle does
        c3 = cov.copy()
        c3[day, k] *= 4.0
        new, _ = ti.arm_multipliers(w, Fd, c3, causal_forecasts(cov), days, 60)
        assert np.array_equal(new["base_persistence"]["m"][a, k], base["base_persistence"]["m"][a, k])
        assert np.array_equal(new["base_ewma"]["m"][a, k], base["base_ewma"]["m"][a, k])
        assert new["oracle_window"]["m"][a, k] != base["oracle_window"]["m"][a, k]


def grid(J=12, n=3, K=4, seed=3, gaps=(4, 9)):
    """A weekday grid with held days after the kept test days listed in `gaps`."""
    rng = np.random.default_rng(seed)
    pos, t = [], 0
    for j in range(J):
        pos.append(t)
        t += 2 if j in gaps else 1
    pos = np.array(pos)
    S = pos[-1] + 1
    slot = np.searchsorted(pos, np.arange(S), side="right") - 1
    w = rng.normal(size=(J, n))
    ovn = 0.01 * rng.normal(size=(S, n))
    wret = 0.005 * rng.normal(size=(J, K, n))
    sess = 0.01 * rng.normal(size=(S, n))
    sess[pos] = wret.sum(1)
    h = np.array([1e-4, 2e-4, 5e-5])
    return w, slot, pos, ovn, sess, wret, h


def test_no_resizing_equals_the_a14_accounting():
    w, slot, pos, ovn, sess, wret, h = grid()
    acc = ti.account(w, slot, pos, ovn, sess, wret, np.ones(wret.shape[:2]), h)
    wd = w[slot]
    dw = np.abs(np.diff(wd, axis=0, prepend=wd[:1]))                # the A14 lines of spdcov.trend.backtest
    assert np.allclose(acc["gross"], (wd * (ovn + sess)).sum(1), atol=1e-15)
    assert np.allclose(acc["cost"], (dw * h).sum(1), atol=1e-18)
    assert np.allclose(acc["turn"], dw.sum(1), atol=1e-15)
    assert np.allclose(acc["r_sess"], (w * sess[pos]).sum(1), atol=1e-15)
    assert acc["cost"][0] == 0.0                                    # the entry trade is not counted


def test_costs_are_zero_when_m_is_constant_and_weights_do_not_change():
    w, slot, pos, ovn, sess, wret, h = grid()
    w[:] = w[0]
    acc = ti.account(w, slot, pos, ovn, sess, wret, np.ones(wret.shape[:2]), h)
    assert (acc["cost"] == 0.0).all() and (acc["turn"] == 0.0).all()
    # a constant m other than one: the book goes from w to m w at 08:35 and back to w at 13:15, nothing between windows
    m = np.full(wret.shape[:2], 1.5)
    acc = ti.account(w, slot, pos, ovn, sess, wret, m, h)
    absw, absh = np.abs(w[0]).sum(), (np.abs(w[0]) * h).sum()
    exp_turn = np.zeros(len(slot))
    exp_turn[pos] += 0.5 * absw                                     # 08:35, booked on the day
    exp_turn[pos[:-1] + 1] += 0.5 * absw                            # 13:15, booked on the next weekday
    assert np.allclose(acc["turn"], exp_turn, atol=1e-14)
    assert np.allclose(acc["cost"], exp_turn / absw * absh, atol=1e-16)
    assert np.allclose(acc["r_sess"], 1.5 * (w * sess[pos]).sum(1))
    assert np.allclose(acc["r_ovn"], (w * ovn[pos]).sum(1))        # the overnight leg is w for every arm


def test_account_by_hand():
    w = np.array([[1.0, -2.0], [0.5, 1.0]])
    pos, slot = np.array([0, 2]), np.array([0, 0, 1])
    ovn = np.array([[0.01, 0.0], [0.0, 0.01], [-0.01, 0.02]])
    wret = np.array([[[0.01, 0.0], [0.0, 0.01]], [[0.02, 0.0], [0.0, -0.01]]])
    sess = np.array([[0.01, 0.01], [0.03, 0.0], [0.02, -0.01]])
    m = np.array([[0.5, 2.0], [1.0, 0.25]])
    h = np.array([0.001, 0.002])
    a = ti.account(w, slot, pos, ovn, sess, wret, m, h)
    assert np.allclose(a["gross"], [0.01 + 0.5 * 0.01 + 2.0 * -0.02, 1.0 * 0.03 - 2.0 * 0.01, (-0.005 + 0.02) + 0.01 + 0.25 * -0.01])
    # day 0: 08:35 |0.5-1| and |2-0.5| between windows, times |w| = (1, 2); day 1 (held): back from 2 w to w; day 2: w0 -> w1, then |0.25-1|
    assert np.allclose(a["turn"], [2.0 * 3.0, 1.0 * 3.0, 0.5 + 3.0 + 0.75 * 1.5])
    assert np.allclose(a["cost"], [2.0 * 0.005, 1.0 * 0.005, 0.5 * 0.001 + 3.0 * 0.002 + 0.75 * 0.0025])


def test_measures_and_bootstrap():
    w, slot, pos, ovn, sess, wret, h = grid(J=80, gaps=(10, 30, 31, 60))
    rng = np.random.default_rng(0)
    m = np.clip(np.exp(0.4 * rng.normal(size=wret.shape[:2])), 0.25, 2.0)
    q = np.full(len(pos), 1e-4)
    bucket = np.searchsorted(pos, np.arange(len(slot)), side="left")

    def part(mm):
        a = ti.account(w, slot, pos, ovn, sess, wret, mm, h)
        return {**a, "v_sess": q, "q": q, "m": mm, "raw": mm, "ok": np.ones(mm.shape, bool)}

    none, arm = part(np.ones(m.shape)), part(m)
    ms = ti.measures([arm])
    net = arm["gross"] - arm["cost"]
    assert np.isclose(ms["sharpe_net"], net.mean() / net.std() * np.sqrt(261))
    assert np.isclose(ms["rv_over_fc"], np.sqrt((arm["r_sess"] ** 2).sum() / q.sum()))
    assert np.isclose(ms["turnover"], arm["turn"].mean() * 261) and np.isclose(ms["m_mean"], m.mean())
    assert np.isclose(ms["share_at_lower_clip"], (m <= 0.25).mean()) and np.isclose(ms["share_at_upper_clip"], (m >= 2.0).mean())
    idx = tr.block_indices([len(pos)], 20, 300, 0)
    b0 = ti.boot_stats([arm], [bucket], None)
    assert np.isclose(b0["sharpe_net"], ms["sharpe_net"]) and np.isclose(b0["sharpe_gross"], ms["sharpe_gross"])
    assert np.isclose(b0["var_z"], ms["var_z"]) and np.isclose(b0["cost_per_year"], ms["cost_per_year"])
    same = ti.paired([arm], [arm], [bucket], idx)
    assert all(v["diff"] == 0.0 and v["lo"] == 0.0 and v["hi"] == 0.0 for v in same.values())
    p = ti.paired([arm], [none], [bucket], idx)
    assert p["turnover"]["lo"] > 0 and p["cost_per_year"]["diff"] > 0
    assert p["sharpe_net"]["lo"] <= p["sharpe_net"]["diff"] <= p["sharpe_net"]["hi"]
    tab = ti.paired_table({"none": [none], "base_har_arith": [arm], "base_ewma": [arm], "oracle_window": [arm]}, [bucket], n_boot=100)
    assert set(tab[tab.ref == "base_har_arith"].arm) == {"base_ewma"} and set(tab[tab.ref == "none"].arm) == {"base_har_arith", "base_ewma", "oracle_window"}


def test_fifths():
    x = np.random.default_rng(0).normal(size=873)
    f = ti.fifths(x)
    assert np.bincount(f).tolist() == [174, 175, 174, 175, 175] or sorted(np.bincount(f).tolist()) == [174, 174, 175, 175, 175]
    assert x[f == 0].max() <= x[f == 1].min() and x[f == 3].max() <= x[f == 4].min()
    d = ti.by_fifth(x, {"a": x}, {"b": x})
    assert d["a"].is_monotonic_increasing and np.isclose(d["key_mean"], d["a"]).all() and d["days"].sum() == 873


@pytest.mark.skipif(not (ti.A14_FINAL / "dev_tick" / "returns.npz").exists() or not tr.PRICES.exists(), reason="A14 files or data not on this machine")
def test_no_resizing_arm_equals_the_stored_a14_series():
    run = ti.run_period("dev", 70)
    c = run["checks"]
    assert c["none_vs_A14"]["dates_equal"] and c["weights_vs_A14_max_abs_diff"] == 0.0
    for k in ("gross", "cost", "turn", "r_sess", "v_sess", "net", "r_ovn"):
        assert c["none_vs_A14"][k] < 1e-10, (k, c["none_vs_A14"][k])
    assert c["window_returns_vs_A14_session_max_abs_diff"] < 1e-9
    assert (run["arms"]["none"]["m"] == 1.0).all()
