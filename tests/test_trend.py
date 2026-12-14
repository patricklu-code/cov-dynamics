"""Tests of the trend study (A14): prices chained inside one instrument, signals, no lookahead, sizing, costs,
measures. Synthetic data only."""
import numpy as np
import pandas as pd

from spdcov import trend as tr


# ------------------------------------------------------------------ helpers

def make_inputs(seed: int = 0, W: int = 330, H: int = 150, n: int = 4) -> tr.Inputs:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=W).to_numpy().astype("datetime64[D]")
    keep = np.ones(W, bool)
    keep[np.arange(17, W, 37)] = False                       # dropped weekdays
    kept = np.flatnonzero(keep)
    T = len(kept)
    vol = np.array([0.01, 0.02, 0.005, 0.015])[:n]
    A = rng.standard_normal((n, n)) * 0.3 + np.eye(n)
    cov = np.empty((T, n, n))
    for j in range(T):
        x = (rng.standard_normal((40, n)) @ A.T) * vol / np.sqrt(40) * (1 + 0.5 * np.sin(j / 9.0))
        cov[j] = x.T @ x
    sess = rng.standard_normal((W, n)) * vol + 0.0005
    ovn = rng.standard_normal((W, n)) * vol * 0.8
    has = np.ones((W, n), bool)
    has[50, 1] = False
    sess[50, 1] = ovn[50, 1] = 0.0
    fc = {"base_har_arith": np.full((T, n, n), np.nan), "base_ewma": np.full((T, n, n), np.nan), "base_persistence": np.full((T, n, n), np.nan)}
    for j in range(200, T):
        fc["base_har_arith"][j] = cov[j - 5:j].mean(0)
        fc["base_ewma"][j] = cov[j - 20:j].mean(0)
        fc["base_persistence"][j] = cov[j - 1]
    return tr.Inputs(dates, ovn, sess, has, rng.standard_normal((H, n)) * vol, np.ones((H, n), bool), kept, cov, fc,
                     np.array([1e-4, 2e-4, 5e-5, 1e-4])[:n], [f"R{i}" for i in range(n)])


# ------------------------------------------------------------------ prices

def test_chain_takes_the_new_contracts_own_previous_price():
    days = pd.bdate_range("2021-03-01", periods=4)
    # contract 1: 100 -> 101 | 102 -> 103 ; contract 2 trades 10 points higher; roll to 2 on day 2
    tab = {(days[0], 1): (100.0, 101.0, False, 280, 280), (days[1], 1): (102.0, 103.0, False, 280, 280),
           (days[1], 2): (112.0, 113.0, False, 280, 280), (days[2], 2): (114.0, 115.0, False, 280, 280),
           (days[3], 2): (116.0, 117.0, False, 280, 280)}
    chosen = {days[0]: 1, days[1]: 1, days[2]: 2, days[3]: 2}
    out = tr.chain(days, chosen, tab)
    assert np.isclose(out["ovn"][1], np.log(102 / 101))
    assert np.isclose(out["ovn"][2], np.log(114 / 113))            # not log(114 / 103): no return crosses the roll
    assert out["flags"][2] & tr.BIT["roll"] and not out["flags"][3] & tr.BIT["roll"]
    assert np.allclose(out["sess"], np.log([101 / 100, 103 / 102, 115 / 114, 117 / 116]))
    assert out["flags"][0] & tr.BIT["first"] and out["ovn"][0] == 0


def test_chain_fallbacks_and_missing_days():
    days = pd.bdate_range("2021-03-01", periods=5)
    row = lambda a, b: (a, b, False, 280, 280)
    # day 1 has no price; day 2 chains from day 0. Day 3 rolls to contract 2, which has no price on day 2: the old
    # contract's overnight return is used. Day 4 rolls to contract 3 with nothing else available: another contract.
    tab = {(days[0], 1): row(100.0, 101.0), (days[2], 1): row(102.0, 103.0), (days[3], 1): row(104.0, 105.0), (days[3], 2): row(50.0, 51.0),
           (days[3], 9): row(10.0, 11.0), (days[4], 3): row(70.0, 71.0), (days[4], 9): row(12.0, 13.0)}
    chosen = {days[0]: 1, days[2]: 1, days[3]: 2, days[4]: 3}
    out = tr.chain(days, chosen, tab)
    assert out["flags"][1] & tr.BIT["no_price"] and out["ovn"][1] == 0 and out["sess"][1] == 0
    assert np.isclose(out["ovn"][2], np.log(102 / 101))
    assert out["flags"][3] & tr.BIT["roll_old"] and np.isclose(out["ovn"][3], np.log(104 / 103))
    assert out["flags"][4] & tr.BIT["roll_other"] and np.isclose(out["ovn"][4], np.log(12 / 11))
    stale = lambda c, d: 49.0 if c == 2 else None
    out = tr.chain(days, chosen, tab, stale=stale)
    assert out["flags"][3] & tr.BIT["roll_prev_stale"] and np.isclose(out["ovn"][3], np.log(50 / 49))


def test_window_table_follows_the_panel_rule():
    idx = pd.DatetimeIndex([pd.Timestamp(f"2021-02-08 {m}", tz="America/Chicago") for m in ("08:20", "08:33", "08:36", "13:14", "13:15")])
    bars = pd.DataFrame({"ts": idx, "iid": 7, "px": [9.0, 10.0, 11.0, 12.0, 13.0], "vol": 1.0, "rank": 0})
    tab, rank0 = tr.window_table(bars)
    r = tab.iloc[0]
    assert r.p0835 == 10.0 and r.p1315 == 12.0 and not r.late_open and r.last_k == 280 and r.n == 2
    assert rank0.iloc[0] == 7


# ------------------------------------------------------------------ signals

def test_vol_and_ewma_recursions():
    rng = np.random.default_rng(1)
    r = rng.standard_normal(300) * 0.01
    s = tr.ewma_vol(r, 32, 10)
    assert np.isnan(s[:9]).all() and np.isclose(s[9], np.sqrt((r[:10] ** 2).mean()))
    a = 2 / 33
    assert np.isclose(s[10] ** 2, (1 - a) * s[9] ** 2 + a * r[10] ** 2)
    x = np.exp(np.cumsum(r))
    e = tr.ewma(x, 8)
    assert np.isclose(e[0], x[0]) and np.isclose(e[5], pd.Series(x).ewm(span=8, adjust=False).mean()[5])


def test_kalman_recovers_a_known_slope():
    rng = np.random.default_rng(2)
    t = np.arange(600)
    y = 3.0 + 0.05 * t + rng.standard_normal(600)
    var = tr.llt_fit(y)
    _, slope, sd = tr.llt_filter(y, *var)
    assert abs(slope[-1] - 0.05) < 0.005
    assert slope[-1] / sd[-1] > 5
    _, slope, _ = tr.llt_filter(-y, *tr.llt_fit(-y))
    assert abs(slope[-1] + 0.05) < 0.005


def test_kalman_signal_is_near_zero_on_a_random_walk():
    last, mean_abs = [], []
    for seed in range(40):
        y = np.cumsum(np.random.default_rng(100 + seed).standard_normal(400))
        z = tr.kalman_signal(y)
        assert np.isnan(z[:59]).all() and np.isfinite(z[59:]).all()
        last.append(z[-1])
        mean_abs.append(np.abs(z[59:]).mean())
    assert abs(np.mean(last)) < 0.45                       # no direction on average (standard error about 0.2)
    assert 0.5 < np.mean(mean_abs) < 2.0                   # scaled to about one in absolute value
    # with a drift of one standard deviation a day the signal is clearly positive
    y = np.cumsum(np.random.default_rng(7).standard_normal(400) + 1.0)
    assert np.nanmean(tr.kalman_signal(y)[200:]) > 0.5


def test_kalman_signal_uses_the_past_only():
    y = np.cumsum(np.random.default_rng(3).standard_normal(300))
    a = tr.kalman_signal(y)
    y2 = y.copy()
    y2[200:] += np.random.default_rng(4).standard_normal(100) * 5
    b = tr.kalman_signal(y2)
    assert np.array_equal(a[:200], b[:200], equal_nan=True) and not np.array_equal(a[200:], b[200:])


def test_signals_are_capped_and_have_the_stated_sign():
    r = np.full(400, 0.01) + np.random.default_rng(5).standard_normal(400) * 0.002
    s = tr.root_signals(r)
    for k, v in s["members"].items():
        assert np.nanmax(np.abs(v)) <= tr.CAP, k
        assert np.nanmean(v[250:]) > 0, k                  # a rising price gives positive signals
    assert np.abs(s["combined"][np.isfinite(s["combined"])]).max() <= tr.CAP
    assert np.isnan(s["members"]["mom_126"][:126]).all() and np.isfinite(s["members"]["mom_126"][126:]).all()
    assert np.isnan(s["members"]["ewmac_32_128"][:128]).all()
    s2 = tr.root_signals(-r)
    assert np.allclose(s2["members"]["mom_21"][30:], -s["members"]["mom_21"][30:])
    # momentum: return over L days over vol times root L
    L, t = 21, 300
    assert np.isclose(s["members"]["mom_21"][t], np.clip(r[t - L + 1:t + 1].sum() / (s["vol"][t] * np.sqrt(L)), -2, 2))


def test_signals_identical_for_every_risk_model():
    inp = make_inputs()
    a = tr.backtest(inp)
    inp2 = make_inputs()
    inp2.forecasts = {m: f * 3.0 for m, f in inp.forecasts.items()}
    inp2.cov = inp.cov * 1.0
    b = tr.backtest(inp2)
    assert np.array_equal(a["signal"], b["signal"])
    prep = tr.prepare(inp)
    for key in tr.FAMILIES + ["combined"]:
        assert prep["sig_prev"][key].shape == inp.ovn.shape


# ------------------------------------------------------------------ no lookahead

def test_weights_do_not_depend_on_the_future():
    inp = make_inputs()
    a = tr.backtest(inp)
    cut = 250                                                # kept-day index of the first changed day
    d0 = inp.kept[cut]
    rng = np.random.default_rng(99)
    inp2 = make_inputs()
    inp2.ovn[d0:] = rng.standard_normal(inp2.ovn[d0:].shape) * 0.03
    inp2.sess[d0:] = rng.standard_normal(inp2.sess[d0:].shape) * 0.03
    inp2.cov[cut:] = inp2.cov[cut:][::-1] * 2.5
    for m in inp2.forecasts:                                 # the row of day `cut` is made from matrices before it: kept
        inp2.forecasts[m][cut + 1:] = inp2.forecasts[m][cut + 1:][::-1] * 0.4
    b = tr.backtest(inp2)
    assert a["L"] == b["L"]
    k = cut - inp.first_test
    for (rule, m), ra in a["res"].items():
        rb = b["res"][(rule, m)]
        upto = k if m == "oracle" else k + 1                 # the oracle uses the matrix of the day itself
        assert np.array_equal(ra["w"][:upto], rb["w"][:upto]), (rule, m)
        assert not np.array_equal(ra["w"][k + 2:], rb["w"][k + 2:]), (rule, m)
    # and the returns before the cut are unchanged
    n_before = int((a["dates"] < inp.dates[d0]).sum())
    assert np.array_equal(a["res"][("B", "base_har_arith")]["gross"][:n_before], b["res"][("B", "base_har_arith")]["gross"][:n_before])


def test_daily_ewma_and_scale_factors_use_earlier_days_only():
    rng = np.random.default_rng(6)
    r = rng.standard_normal((60, 3)) * 0.01
    S = tr.daily_ewma(r)
    assert np.isnan(S[:20]).all() and np.allclose(S[20], r[:20].T @ r[:20] / 20)
    assert np.allclose(S[21], 0.94 * S[20] + 0.06 * np.outer(r[20], r[20]))
    cov = np.tile(np.diag([1e-4, 2e-4, 4e-4]), (60, 1, 1))
    k = tr.scale_factors(r, cov, window=30)
    assert np.isnan(k[:20]).all()
    assert np.allclose(k[45], (r[15:45] ** 2).sum(0) / (30 * np.array([1e-4, 2e-4, 4e-4])))
    r2 = r.copy()
    r2[45:] = 9.0
    assert np.array_equal(tr.scale_factors(r2, cov, window=30)[:46], k[:46], equal_nan=True)
    assert np.array_equal(tr.daily_ewma(r2)[:46], S[:46], equal_nan=True)


# ------------------------------------------------------------------ sizing, holding, costs

def test_sizing_rules():
    inp = make_inputs()
    prep = tr.prepare(inp)
    bt = tr.backtest(inp, prep)
    j = np.arange(inp.first_test, len(inp.kept))
    mats = tr.model_matrices(inp, prep["r_kept"], prep["k"])
    target = tr.TARGET ** 2 / tr.ANN_TARGET
    for m, (Fs, Fc) in mats.items():
        vol = np.sqrt(np.einsum("tii->ti", Fc))
        wa, wb, wc = (bt["res"][(r, m)]["w"] for r in "ABC")
        assert np.allclose(wa, prep["L"] * bt["signal"] / vol)
        assert np.allclose(tr.quad(wb, Fc), target) and np.allclose(tr.quad(wc, Fc), target)
        assert np.allclose(wb / wb[:, :1], wa / wa[:, :1])                    # B is A rescaled
        x = np.linalg.solve(Fc, (bt["signal"] * vol)[..., None])[..., 0]
        assert np.allclose(wc / wc[:, :1], x / x[:, :1])
        assert np.allclose(bt["res"][("B", m)]["v_c2c"], target)
    # scaling: close-to-close matrix = D^(1/2) F D^(1/2); daily_ewma is divided by the same factors for the session
    k = prep["k"][j]
    assert np.allclose(mats["oracle"][1], inp.cov[j] * np.sqrt(k)[:, :, None] * np.sqrt(k)[:, None, :])
    assert np.allclose(mats["daily_ewma"][0] * np.sqrt(k)[:, :, None] * np.sqrt(k)[:, None, :], mats["daily_ewma"][1])
    assert list(mats) == [m for m in tr.MODELS if m in mats] and "daily_ewma" in mats and "oracle" in mats


def test_leverage_constant_gives_ten_percent_before_the_test_days():
    inp = make_inputs()
    prep = tr.prepare(inp)
    j = np.arange(22, inp.first_test)
    Fc = tr.scale(tr.har_standin(inp.cov[:inp.first_test])[j], prep["k"][j])
    w = tr.size("A", prep["sig_prev"]["combined"][inp.kept[j]], Fc, prep["L"])
    vol = np.sqrt(tr.ANN_TARGET * tr.quad(w, Fc))
    assert np.isclose(vol[vol > 0].mean(), 0.10)
    F = tr.har_standin(inp.cov)
    assert np.allclose(F[30], (inp.cov[29] + inp.cov[25:30].mean(0) + inp.cov[8:30].mean(0)) / 3)


def test_weights_are_held_on_days_without_a_forecast_and_costs_follow_the_change():
    inp = make_inputs()
    bt = tr.backtest(inp)
    r = bt["res"][("B", "base_har_arith")]
    kept_test = set(inp.kept[inp.first_test:].tolist())
    span = np.arange(inp.kept[inp.first_test], inp.kept[-1] + 1)
    dropped = np.array([t not in kept_test for t in span])
    assert dropped.any() and (r["turn"][dropped] == 0).all() and (r["cost"][dropped] == 0).all()
    assert r["turn"][0] == 0 and r["cost"][0] == 0                               # the entry trade is not counted
    assert len(r["gross"]) == len(span) and len(r["r_sess"]) == len(kept_test)
    # the day's gross return is the held weight times the day's close-to-close return; the cost is half-spread times change
    t = int(np.flatnonzero(dropped)[0])
    w_held = r["w"][bt["bucket"][t] - 1]
    assert np.isclose(r["gross"][t], w_held @ (inp.ovn + inp.sess)[span[t]])
    assert np.isclose(r["cost"][1], np.abs(r["w"][1] - r["w"][0]) @ inp.half_spread)
    assert np.isclose(r["r_sess"][5], r["w"][5] @ inp.sess[inp.kept[inp.first_test + 5]])
    # weight of kept test day j uses the signal at the previous weekday's close
    prep = tr.prepare(inp)
    ret = np.concatenate([inp.hist_ret, inp.ovn + inp.sess])
    sp = tr.signal_panel(ret, np.concatenate([inp.hist_ok, inp.has_price]))
    d = inp.kept[inp.first_test + 5]
    assert np.array_equal(bt["signal"][5], sp["combined"][len(inp.hist_ret) + d - 1])
    assert np.array_equal(prep["sig_prev"]["combined"][d], sp["combined"][len(inp.hist_ret) + d - 1])


def test_signal_panel_carries_the_last_value_over_days_without_a_price():
    inp = make_inputs()
    ret = np.concatenate([inp.hist_ret, inp.ovn + inp.sess])
    ok = np.concatenate([inp.hist_ok, inp.has_price])
    sp = tr.signal_panel(ret, ok)
    t = len(inp.hist_ret) + 50
    assert not ok[t, 1] and sp["combined"][t, 1] == sp["combined"][t - 1, 1]
    alone = tr.root_signals(ret[ok[:, 1], 1])["combined"]
    assert np.isclose(sp["combined"][-1, 1], alone[-1])


# ------------------------------------------------------------------ measures and bootstrap

def test_measures_on_known_numbers():
    rng = np.random.default_rng(8)
    n = 400
    g = rng.standard_normal(n) * 0.006 + 0.0004
    v = np.full(300, 0.006 ** 2)
    part = {"gross": g, "cost": np.full(n, 1e-5), "turn": np.full(n, 0.2), "r_sess": g[:300] * 0.5, "v_sess": v * 0.25, "r_c2c": g[:300], "v_c2c": v,
            "rv_sess": v * 0.25, "lev": np.ones(300), "maxw": np.full(300, 0.3)}
    m = tr.measures([part])
    assert np.isclose(m["sharpe_gross"], g.mean() / g.std() * np.sqrt(261))
    assert m["sharpe_net"] < m["sharpe_gross"]
    assert np.isclose(m["turnover"], 0.2 * 261) and np.isclose(m["cost_per_year"], 1e-5 * 261)
    assert abs(m["rv_over_target_c2c"] - 1) < 0.15 and np.isclose(m["rv_over_target_sess"], m["rv_over_target_c2c"])
    assert np.isclose(m["qlike_rv_sess"], 0.0) and np.isclose(m["var_z_c2c"], (g[:300] / 0.006).var())
    z2 = (g[:300] / 0.006) ** 2
    assert np.isclose(m["qlike_c2c"], (z2 - np.log(z2) - 1).mean())
    assert np.isclose(m["max_drawdown"], tr.max_drawdown(g - 1e-5)) and m["worst_day"] == (g - 1e-5).min()
    assert tr.max_drawdown(np.array([0.1, -0.2, -0.1, 0.5])) == 0.30000000000000004 or np.isclose(tr.max_drawdown(np.array([0.1, -0.2, -0.1, 0.5])), 0.3)


def test_block_bootstrap_is_paired_and_stays_inside_each_period():
    idx = tr.block_indices([100, 60], block=20, n_boot=50, seed=0)
    assert idx.shape == (50, 160)
    assert idx[:, :100].max() < 100 and idx[:, 100:].min() >= 100 and idx[:, 100:].max() < 160
    assert np.array_equal(idx, tr.block_indices([100, 60], block=20, n_boot=50, seed=0))
    d = np.diff(idx[:, :20], axis=1) % 100
    assert (d == 1).all()                                                       # consecutive days inside a block
    inp = make_inputs()
    bt = tr.backtest(inp)
    by_key = {k: [v] for k, v in bt["res"].items()}
    pt = tr.paired_table(by_key, [bt["bucket"]], n_boot=200)
    assert len(pt) and (pt.lo <= pt["diff"] + 1e-12).mean() > 0.9
    same = tr.paired([bt["res"][("B", "base_ewma")]], [bt["res"][("B", "base_ewma")]], [bt["bucket"]], tr.block_indices([len(bt["kept_dates"])], n_boot=100))
    assert all(v["diff"] == 0 and v["lo"] == 0 and v["hi"] == 0 for v in same.values())
    # the sample statistic of the bootstrap code equals the measure
    m = tr.measures([bt["res"][("B", "base_ewma")]])
    s = tr.boot_stats([bt["res"][("B", "base_ewma")]], [bt["bucket"]], None)
    for k in ("sharpe_net", "qlike_sess", "var_z_sess", "turnover", "qlike_c2c", "var_z_c2c"):
        assert np.isclose(m[k], s[k]), k
    assert bt["bucket"].max() == len(bt["kept_dates"]) - 1 and (np.diff(bt["bucket"]) >= 0).all()
