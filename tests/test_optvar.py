"""Tests of the options variance trade (A20, spdcov/optvar.py) on synthetic inputs. No market data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from spdcov import optvar as ov

DAY = 1.0 / 365.0
MIN = 1.0 / ov.YEAR_MINUTES


# ------------------------------------------------------------------ Black-76

def test_put_call_parity_and_known_values():
    F, K, T, s, r = np.meshgrid([80.0, 100.0, 125.0], [90.0, 100.0, 110.0], [0.5 * DAY, 30 * DAY, 1.0], [0.05, 0.3, 1.2], [0.0, 0.04], indexing="ij")
    c, p = ov.price(F, K, T, s, 1, r), ov.price(F, K, T, s, "P", r)
    assert np.allclose(c - p, np.exp(-r * T) * (F - K), rtol=0, atol=1e-10)
    assert np.allclose(ov.delta(F, K, T, s, "C", r) - ov.delta(F, K, T, s, -1, r), np.exp(-r * T), atol=1e-12)
    assert (c >= np.exp(-r * T) * np.maximum(F - K, 0) - 1e-12).all() and (p >= 0).all()
    # at the money, r = 0: F (2 N(sigma sqrt(T) / 2) - 1); N(0.1) = 0.539827837277029
    assert ov.price(100.0, 100.0, 1.0, 0.2, 1) == pytest.approx(100.0 * (2 * 0.539827837277029 - 1), abs=1e-10)
    assert ov.price(100.0, 100.0, 1.0, 0.2, -1) == pytest.approx(7.9655674554058, abs=1e-10)
    # Hull, option on a future: F = K = 20, r = 9%, T = 4 months, sigma = 25%: put 1.12
    assert ov.price(20.0, 20.0, 4 / 12, 0.25, "put", 0.09) == pytest.approx(1.12, abs=5e-3)
    # at expiry and at zero volatility: intrinsic value, delta a step, no gamma or vega
    assert ov.price(105.0, 100.0, 0.0, 0.2, 1) == 5.0 and ov.price(105.0, 100.0, 1.0, 0.0, -1) == 0.0
    assert ov.delta(105.0, 100.0, 0.0, 0.2, 1) == 1.0 and ov.delta(105.0, 100.0, -1.0, 0.2, -1) == 0.0
    assert ov.gamma(105.0, 100.0, 0.0, 0.2) == 0.0 and ov.vega(105.0, 100.0, 0.0, 0.2) == 0.0
    assert np.isnan(ov.price(np.nan, 100.0, 1.0, 0.2)) and np.isnan(ov.price(-1.0, 100.0, 1.0, 0.2))
    assert ov.straddle_price(100.0, 100.0, 1.0, 0.2) == pytest.approx(2 * 7.9655674554058, abs=1e-9)
    with pytest.raises(ValueError):
        ov.price(100.0, 100.0, 1.0, 0.2, "x")


def test_greeks_by_finite_differences():
    F, K, T, s = np.meshgrid([95.0, 100.0, 104.0], [100.0], [0.5 * DAY, 7 * DAY, 30 * DAY], [0.1, 0.4], indexing="ij")
    r = 0.03
    h = 1e-4 * F
    for cp in (1, -1):
        d_fd = (ov.price(F + h, K, T, s, cp, r) - ov.price(F - h, K, T, s, cp, r)) / (2 * h)
        g_fd = (ov.delta(F + h, K, T, s, cp, r) - ov.delta(F - h, K, T, s, cp, r)) / (2 * h)
        v_fd = (ov.price(F, K, T, s + 1e-5, cp, r) - ov.price(F, K, T, s - 1e-5, cp, r)) / 2e-5
        assert np.allclose(ov.delta(F, K, T, s, cp, r), d_fd, atol=1e-5)
        assert np.allclose(ov.gamma(F, K, T, s, r), g_fd, rtol=1e-3, atol=1e-8)
        assert np.allclose(ov.vega(F, K, T, s, r), v_fd, rtol=1e-4, atol=1e-7)
    assert np.allclose(ov.straddle_delta(F, K, T, s, r), (ov.straddle_price(F + h, K, T, s, r) - ov.straddle_price(F - h, K, T, s, r)) / (2 * h), atol=1e-5)
    assert np.allclose(ov.straddle_gamma(F, K, T, s, r), 2 * ov.gamma(F, K, T, s, r)) and np.allclose(ov.straddle_vega(F, K, T, s, r), 2 * ov.vega(F, K, T, s, r))


def test_implied_vol_round_trip():
    T, s, k = np.meshgrid(np.array([0.5, 1.0, 7.0, 30.0, 365.0]) * DAY, [0.05, 0.2, 0.6, 1.5], np.linspace(-2.5, 2.5, 11), indexing="ij")
    F = 100.0
    K = F * np.exp(-k * s * np.sqrt(T))                      # strikes up to 2.5 standard deviations from the money
    for r in (0.0, 0.05):
        for kind, px in (("straddle", ov.straddle_price(F, K, T, s, r)), ("call", ov.price(F, K, T, s, 1, r)), ("put", ov.price(F, K, T, s, -1, r))):
            iv = ov.implied_vol(px, F, K, T, kind, r)
            assert iv.shape == s.shape and np.isfinite(iv).all()
            assert np.allclose(iv, s, rtol=1e-6, atol=0), (kind, np.abs(iv / s - 1).max())
    assert ov.implied_vol(ov.straddle_price(100.0, 100.0, 0.5 * DAY, 0.3), 100.0, 100.0, 0.5 * DAY) == pytest.approx(0.3, rel=1e-10)
    assert ov.implied_vol(ov.price(100.0, 101.0, 30 * DAY, 0.3, -1), 100.0, 101.0, 30 * DAY, -1) == pytest.approx(0.3, rel=1e-10)


def test_implied_vol_failures():
    F, K, T = 100.0, 103.0, 30 * DAY
    assert np.isnan(ov.implied_vol(2.9, F, K, T))                                   # a straddle below its intrinsic value 3
    assert np.isnan(ov.implied_vol(3.0, F, K, T))                                   # at intrinsic: no time value
    assert np.isnan(ov.implied_vol(2.5, F, K, T, "put")) and np.isnan(ov.implied_vol(0.0, F, K, T, "call"))
    assert np.isnan(ov.implied_vol(250.0, F, K, T))                                 # above the price at the upper bound
    assert np.isnan(ov.implied_vol(ov.straddle_price(F, K, T, 0.5), F, K, T, hi=0.4))            # outside the bracket
    assert np.isnan(ov.implied_vol(ov.straddle_price(F, 100.0, T, 0.01), F, 100.0, T, lo=0.02))
    assert np.isnan(ov.implied_vol(5.0, F, K, 0.0)) and np.isnan(ov.implied_vol(5.0, F, K, -DAY)) and np.isnan(ov.implied_vol(np.nan, F, K, T))
    px = np.array([[np.nan, 5.0], [2.0, ov.straddle_price(F, K, T, 0.25)]])
    iv = ov.implied_vol(px, F, K, T)
    assert iv.shape == (2, 2) and np.isnan(iv[0, 0]) and np.isnan(iv[1, 0]) and np.isfinite(iv[0, 1]) and iv[1, 1] == pytest.approx(0.25, rel=1e-9)


# ------------------------------------------------------------------ time

def test_year_fraction():
    t0 = pd.Timestamp("2025-03-03 08:35", tz="America/Chicago")
    assert ov.year_fraction(t0, t0 + pd.Timedelta(days=365)) == pytest.approx(1.0, abs=1e-15)
    assert ov.year_fraction(t0, t0 + pd.Timedelta(hours=12)) == pytest.approx(0.5 / 365)
    assert ov.year_fraction(t0, t0 + pd.Timedelta(minutes=70)) == pytest.approx(70 / (365 * 1440))
    assert ov.year_fraction(t0, t0 - pd.Timedelta(days=1)) == pytest.approx(-1 / 365)
    assert ov.year_fraction(t0, t0.tz_convert("UTC")) == 0.0
    assert ov.year_fraction(pd.Timestamp("2025-03-03 14:35"), t0) == 0.0             # a stamp without a zone is UTC
    # elapsed time, not wall-clock time: the Sunday the clocks go forward has 23 hours
    a, b = pd.Timestamp("2025-03-07 15:00", tz="America/Chicago"), pd.Timestamp("2025-03-10 15:00", tz="America/Chicago")
    assert ov.year_fraction(a, b) == pytest.approx((3 * 1440 - 60) / (365 * 1440))
    idx = pd.DatetimeIndex([t0, t0 + pd.Timedelta(days=2), pd.NaT])
    out = ov.year_fraction(idx, t0 + pd.Timedelta(days=3))
    assert np.allclose(out[:2], [3 / 365, 1 / 365]) and np.isnan(out[2])
    assert np.isnan(ov.year_fraction(t0, pd.NaT))


# ------------------------------------------------------------------ choice of the option

def _defs():
    """Session ends 13:15 Chicago on 2025-06-06. Expiries: 12:30 the same day (inside the session), 13:15 (at its end),
    15:00 the same day, 15:00 the next Monday. Strikes 95, 100, 105 each, calls and puts."""
    exps = ["2025-06-06 12:30", "2025-06-06 13:15", "2025-06-06 15:00", "2025-06-09 15:00"]
    rows = [{"expiry": pd.Timestamp(e, tz="America/Chicago"), "strike": k, "cp": cp, "id": f"{j}{cp}{int(k)}", "underlying": "U1"}
            for j, e in enumerate(exps) for k in (95.0, 100.0, 105.0) for cp in ("C", "P")]
    return pd.DataFrame(rows)


SESSION_END = pd.Timestamp("2025-06-06 13:15", tz="America/Chicago")


def test_choice_of_expiry():
    d = _defs()
    first = d["id"].str[0]
    c = ov.choose_option(d, 100.2, SESSION_END)
    # the 12:30 and the 13:15 expiries are skipped; 15:00 the same day, after the session, is taken
    assert c == {"expiry": pd.Timestamp("2025-06-06 20:00", tz="UTC"), "strike": 100.0, "call_id": "2C100", "put_id": "2P100"}
    assert ov.choose_option(d[first != "2"], 100.2, SESSION_END)["call_id"] == "3C100"
    none = ov.choose_option(d[first.isin(["0", "1"])], 100.2, SESSION_END)
    assert none == {"expiry": None, "strike": None, "call_id": None, "put_id": None}
    assert ov.choose_option(d, 100.2, SESSION_END.tz_convert("UTC")) == c               # the zone of the stamp does not matter
    assert ov.choose_option(d, 100.2, SESSION_END, underlying="U2")["expiry"] is None and ov.choose_option(d, 100.2, SESSION_END, underlying="U1") == c
    nomid = ov.choose_option(d, np.nan, SESSION_END)
    assert nomid["strike"] is None and nomid["call_id"] is None and nomid["expiry"] == c["expiry"]


def test_choice_of_strike_ties_and_missing_side():
    d = _defs()
    pick = lambda mid, dd=d: ov.choose_option(dd, mid, SESSION_END)
    assert pick(102.5)["strike"] == 100.0 and pick(97.5)["strike"] == 95.0              # a tie goes to the lower strike
    assert pick(102.6)["strike"] == 105.0 and pick(102.4)["strike"] == 100.0 and pick(105.0)["strike"] == 105.0
    assert pick(50.0)["strike"] == 95.0 and pick(500.0)["strike"] == 105.0
    noput = d[d["id"] != "2P100"]
    c = pick(100.2, noput)
    assert c["strike"] == 100.0 and c["call_id"] == "2C100" and c["put_id"] is None     # no other strike or expiry is tried
    assert pick(104.0, noput)["put_id"] == "2P105"
    # the same expiry, strike and side listed twice: the lowest id
    twice = pd.concat([d, d[d["id"] == "2C100"].assign(id="1zz")], ignore_index=True)
    assert pick(100.2, twice)["call_id"] == "1zz"


def test_choose_windows_matches_choose_option():
    d2 = _defs().assign(root="A", day="d2")
    d = pd.concat([_defs().assign(root="A", day="d1"), d2[d2["id"] != "2P100"], _defs().assign(root="B", day="d1")], ignore_index=True)
    win = pd.DataFrame({"root": ["A", "A", "A", "B", "C"], "day": ["d1", "d2", "d1", "d1", "d1"], "S0": [100.2, 100.2, 104.0, np.nan, 100.0],
                        "session_end": [SESSION_END] * 3 + [SESSION_END + pd.Timedelta(hours=2), SESSION_END]})
    ch = ov.choose_windows(win, d)
    none = lambda v: None if pd.isna(v) else v
    for i, w in win.iterrows():
        one = ov.choose_option(d[(d["root"] == w["root"]) & (d["day"] == w["day"])], w["S0"], w["session_end"])
        assert none(ch.loc[i, "expiry"]) == one["expiry"] and none(ch.loc[i, "strike"]) == one["strike"]
        assert none(ch.loc[i, "call_id"]) == one["call_id"] and none(ch.loc[i, "put_id"]) == one["put_id"]
    assert pd.isna(ch.loc[1, "put_id"]) and ch.loc[1, "call_id"] == "2C100"
    assert ch.loc[3, "expiry"] == pd.Timestamp("2025-06-09 20:00", tz="UTC") and pd.isna(ch.loc[4, "expiry"])
    static = ov.choose_windows(win.iloc[:1], _defs().assign(root="A"))                  # definitions without a day column
    assert static.loc[0, "call_id"] == "2C100"


# ------------------------------------------------------------------ one window

def _flat_quotes(S, K, T, sigma, spread=0.0):
    """(bid, ask) of the call and of the put at Black-76 mid with a relative spread."""
    out = []
    for cp in (1, -1):
        mid = np.atleast_1d(ov.price(S, K, T, sigma, cp))
        out.append((mid * (1 - spread / 2), mid * (1 + spread / 2)))
    return out


def _grid(n=70, start="2025-03-03 14:35"):
    return pd.date_range(start, periods=n + 1, freq="1min", tz="UTC")


@pytest.mark.parametrize("days", [30.0, 0.5])
def test_zero_move_loses_theta(days):
    t = _grid()
    expiry = t[0] + pd.Timedelta(days=days)
    S = np.full(71, 100.0)
    T0, T1 = ov.year_fraction(t[0], expiry), ov.year_fraction(t[-1], expiry)
    q0, q1 = _flat_quotes(100.0, 100.0, T0, 0.2), _flat_quotes(100.0, 100.0, T1, 0.2)
    out = ov.window_trade(t, S, S, 100.0, expiry, *[(a[0], b[0]) for a, b in q0], *[(a[0], b[0]) for a, b in q1])
    assert out["iv0"] == pytest.approx(0.2, rel=1e-9) and out["iv1"] == pytest.approx(0.2, rel=1e-9)
    assert out["win_years"] == pytest.approx(70 * MIN) and out["b"] == pytest.approx(0.04 * 70 * MIN, rel=1e-9)
    assert out["dollar_gamma"] == pytest.approx(0.5 * ov.straddle_gamma(100.0, 100.0, T0, 0.2) * 1e4, rel=1e-9)
    assert out["pnl_hedge"] == 0.0 and out["cost"] == 0.0 and out["pnl"] < 0
    exact = -2 * np.sqrt(T0) / (np.sqrt(T0) + np.sqrt(T1))       # decay of an at-the-money straddle over dollar gamma * b; -1 far from expiry
    assert out["pnl_b"] == pytest.approx(exact, rel=1e-3)
    assert out["pnl_var"] == pytest.approx(out["pnl_b"] * out["b"], rel=1e-12)
    if days == 30.0:                                           # the loss is theta = dollar gamma * b: about -1 in units of b
        assert out["pnl_b"] == pytest.approx(-1.0, abs=2e-3) and out["pnl"] == pytest.approx(-out["dollar_gamma"] * out["b"], rel=2e-3)


def _bs_paths(sigma, N, n, seed):
    rng = np.random.default_rng(seed)
    step = -0.5 * sigma ** 2 * MIN + sigma * np.sqrt(MIN) * rng.normal(size=(N, n))
    return 100.0 * np.exp(np.concatenate([np.zeros((N, 1)), np.cumsum(step, 1)], 1))


@pytest.mark.parametrize("mult,target", [(1.0, 0.0), (2.0, 3.0)])
def test_black_scholes_world(mult, target):
    """Implied vol 20% at both ends, true vol 20% (mean profit 0) or 40% (realised 4 b minus b = 3 b), 30 days to expiry."""
    N, n, iv = 12000, 70, 0.2
    S = _bs_paths(mult * iv, N, n, seed=int(mult))
    tau = 30 * DAY - np.arange(n + 1) * MIN
    q0, q1 = _flat_quotes(S[:, 0], 100.0, tau[0], iv), _flat_quotes(S[:, -1], 100.0, tau[-1], iv)
    res = {he: ov.hedged_straddle(S, S, tau, np.full(N, 100.0), *q0, *q1, hedge_every=he) for he in (1, 5)}
    for he, o in res.items():
        se = o["pnl_b"].std() / np.sqrt(N)
        assert abs(o["pnl_b"].mean() - target) < 4 * se + 0.01 * target, (he, o["pnl_b"].mean(), se)
        assert np.allclose(o["pnl_var"], o["pnl_b"] * o["b"]) and np.allclose(o["b"], iv ** 2 * n * MIN)
        # the profit is the hedged realised variance minus the break-even, path by path (gamma hardly moves in 70 minutes)
        assert np.corrcoef(o["pnl_var"], o["rv_hedge"] - o["b"])[0, 1] > 0.99
    d = res[5]["pnl_b"] - res[1]["pnl_b"]
    assert abs(d.mean()) < 4 * d.std() / np.sqrt(N)                                  # five-minute hedging: the same mean
    assert res[5]["pnl_b"].std() > 1.5 * res[1]["pnl_b"].std()                       # and a larger variance
    assert res[1]["pnl_b"].std() == pytest.approx(mult ** 2 * np.sqrt(2 / 70), rel=0.1)
    same = ov.hedged_straddle(S[:50] - 0.01, S[:50] + 0.01, tau, np.full(50, 100.0), *[(a[:50], b[:50]) for a, b in q0], *[(a[:50], b[:50]) for a, b in q1], S_mid=S[:50])
    assert np.allclose(same["pnl"], res[5]["pnl"][:50], rtol=1e-9, atol=1e-12) and (same["cost_fut"] > 0).all()      # a mid passed in


def test_hedge_path_and_costs_by_hand():
    n, iv, K = 70, 0.25, 100.0
    S = _bs_paths(0.5, 1, n, seed=7)[0]
    t = _grid(n)
    expiry = t[0] + pd.Timedelta(days=3)
    T = ov.year_fraction(t, expiry)
    half_f = np.linspace(0.005, 0.02, n + 1)                 # a futures half-spread that changes through the window
    q0, q1 = _flat_quotes(S[0], K, T[0], iv, 0.04), _flat_quotes(S[-1], K, T[-1], 0.27, 0.06)
    out = ov.window_trade(t, S - half_f, S + half_f, K, expiry, *[(a[0], b[0]) for a, b in q0], *[(a[0], b[0]) for a, b in q1])
    mid0, mid1 = ov.straddle_price(S[0], K, T[0], iv), ov.straddle_price(S[-1], K, T[-1], 0.27)
    assert out["iv0"] == pytest.approx(iv, rel=1e-9) and out["iv1"] == pytest.approx(0.27, rel=1e-9)
    assert out["pnl_opt"] == pytest.approx(mid1 - mid0, rel=1e-9)
    pos, hedge, cost = 0.0, 0.0, 0.0
    for k in range(0, n, 5):                                  # re-hedge at 0, 5, .., 65 at the start vol, the mid and the time left then
        new = -(ov.delta(S[k], K, T[k], out["iv0"], 1) + ov.delta(S[k], K, T[k], out["iv0"], -1))
        cost += abs(new - pos) * half_f[k]
        pos = new
        hedge += pos * (S[min(k + 5, n)] - S[k])
    cost += abs(pos) * half_f[n]                              # the hedge is closed at the end, at the touch
    assert out["pnl_hedge"] == pytest.approx(hedge, rel=1e-9) and out["cost_fut"] == pytest.approx(cost, rel=1e-9)
    assert out["cost_opt"] == pytest.approx(0.5 * 0.04 * mid0 + 0.5 * 0.06 * mid1, rel=1e-9)
    assert out["cost"] == pytest.approx(out["cost_opt"] + out["cost_fut"]) and out["cost"] > 0
    assert out["pnl"] == pytest.approx(mid1 - mid0 + hedge, rel=1e-8)
    assert out["cost_b"] == pytest.approx(out["cost"] / (out["dollar_gamma"] * out["b"])) and out["cost_var"] == pytest.approx(out["cost"] / out["dollar_gamma"])
    with pytest.raises(ValueError):
        ov.window_trade(t[::2], S[::2], S[::2], K, expiry, (1, 1), (1, 1), (1, 1), (1, 1))


def test_costs_have_the_right_sign_for_long_and_short():
    win = pd.DataFrame({"root": "A", "day": [1, 2, 3, 4], "slot": 0, "b": 1e-5, "pnl": [2.0, 2.0, -1.0, -1.0], "cost": 0.5,
                        "pnl_var": [4.0, 4.0, -2.0, -2.0], "cost_var": 1.0, "pnl_b": [0.4, 0.4, -0.2, -0.2], "cost_b": 0.1,
                        "z_m": [1.5, -1.5, 0.5, -0.5], "x_m": 0.0, "f_m": 1e-5})
    t = ov.per_trade(win, ["m"])
    assert np.allclose(t["gross_b"], [0.6, -0.6, -0.1, 0.1]) and np.allclose(t["net_b"], [0.45, -0.75, -0.15, 0.05])
    assert np.allclose(t["gross"] - t["net"], np.abs(t["z"]) * 0.5) and (t["net_b"] < t["gross_b"]).all() and (t["net_var"] < t["gross_var"]).all()
    assert t["net"].to_numpy()[:2].sum() == pytest.approx(-2 * 1.5 * 0.5)            # long plus short of the same size: twice the cost
    assert t["traded"].all() and (t["reason"] == "traded").all() and list(ov.per_trade(win)["model"].unique()) == ["m"]
    none = ov.per_trade(win.assign(z_m=[np.nan, 1.0, 1.0, 1.0], skip=["", "", "no_history", ""], pnl_b=[0.4, 0.4, -0.2, np.nan]), ["m"])
    assert list(none["reason"]) == ["no_position", "traded", "no_history", "no_profit"] and list(none["traded"]) == [False, True, False, False]
    c = ov.skip_counts(none)
    assert c.loc[("A", "m"), "windows"] == 4 and c.loc[("A", "m"), "traded"] == 1 and c.loc[("A", "m"), "no_history"] == 1


def test_missing_quotes_in_a_window():
    n = 20
    S = _bs_paths(0.3, 3, n, seed=3)
    tau = 5 * DAY - np.arange(n + 1) * MIN
    K = np.full(3, 100.0)
    q0, q1 = _flat_quotes(S[:, 0], 100.0, tau[0], 0.3, 0.02), _flat_quotes(S[:, -1], 100.0, tau[-1], 0.3, 0.02)
    full = ov.hedged_straddle(S * 0.9999, S * 1.0001, tau, K, *q0, *q1)
    q1[1][0][0] = np.nan                                     # window 0: no put bid at the end
    Sb, Sa = S * 0.9999, S * 1.0001
    Sb[1, 7], Sa[1, 7], Sb[1, 10] = np.nan, np.nan, np.nan   # window 1: no futures quote at minutes 7 and 10 (a hedge minute)
    Sb[2, -1] = np.nan                                       # window 2: no futures quote at the end
    o = ov.hedged_straddle(Sb, Sa, tau, K, *q0, *q1)
    assert np.isnan(o["pnl"][0]) and np.isnan(o["pnl_b"][0]) and not o["ok1"][0] and o["ok0"][0]
    assert np.isfinite([o["iv0"][0], o["b"][0], o["dollar_gamma"][0], o["pnl_hedge"][0]]).all()      # what is known at the start stays
    assert np.isfinite(o["pnl"][1]) and o["iv0"][1] == full["iv0"][1]
    S1 = 0.5 * (Sb[1] + Sa[1])
    dl = lambda s, k: -ov.straddle_delta(s, 100.0, tau[k], o["iv0"][1])
    pos = [dl(S1[0], 0), dl(S1[5], 5), dl(S1[9], 10), dl(S1[15], 15)]              # minute 10 is hedged at the quote of minute 9
    hedge = pos[0] * (S1[5] - S1[0]) + pos[1] * (S1[9] - S1[5]) + pos[2] * (S1[15] - S1[9]) + pos[3] * (S1[20] - S1[15])
    assert o["pnl_hedge"][1] == pytest.approx(hedge, rel=1e-9)
    assert np.isnan(o["pnl"][2]) and np.isnan(o["cost"][2]) and np.isfinite(o["iv0"][2])
    one_sided = ov.hedged_straddle(S, S, tau, K, (np.zeros(3), q0[0][1]), q0[1], *q1)             # a zero bid is not a quote
    assert np.isnan(one_sided["iv0"]).all() and not one_sided["ok0"].any()


# ------------------------------------------------------------------ signal

def test_position_formula_clip_and_minimum_history():
    rng = np.random.default_rng(0)
    x = rng.normal(size=150)
    z = ov.position(x)
    assert np.isnan(z[:20]).all() and np.isfinite(z[20:]).all()                     # fewer than 20 earlier days: no position
    for t in (20, 45, 60, 61, 149):
        h = x[max(0, t - 60):t]                               # the 60 earlier days, never day t
        med = np.median(h)
        s = 1.4826 * np.median(np.abs(h - med))
        assert z[t] == pytest.approx(np.clip((x[t] - med) / s, -2, 2), rel=1e-12)
    y = x.copy()
    y[100], y[101] = 50.0, -50.0
    zy = ov.position(y)
    assert zy[100] == 2.0 and zy[101] == -2.0 and np.nanmax(np.abs(z)) <= 2.0       # the clip
    # holes: the 60 earlier days are days of the calendar; 20 of them must hold a value
    h = x.copy()
    h[30:75] = np.nan
    zh, why = ov.position_why(h)
    n = ov.earlier_med_mad(h)[2]
    assert n[75] == 15 and n[94] == 19 and n[95] == 20
    assert np.isnan(zh[30:95]).all() and np.isfinite(zh[95:]).all()
    assert (why[30:75] == "no_x").all() and (why[75:95] == "short_history").all() and (why[95:] == "").all() and (why[:20] == "short_history").all()
    # s = 0: no position
    c = np.r_[np.ones(40), 3.0, 1.0]
    zc, wc = ov.position_why(c)
    assert np.isnan(zc[40]) and np.isnan(zc[41]) and wc[40] == "zero_scale"
    # a column is a series of its own; other look-back lengths
    X = rng.normal(size=(90, 3))
    Z = ov.position(X)
    assert all(np.array_equal(Z[:, j], ov.position(X[:, j]), equal_nan=True) for j in range(3))
    z5 = ov.position(x, lookback=30, min_days=5)
    assert np.isnan(z5[:5]).all() and z5[5] == pytest.approx(np.clip((x[5] - np.median(x[:5])) / (1.4826 * np.median(np.abs(x[:5] - np.median(x[:5])))), -2, 2))
    assert z5[100] == pytest.approx(np.clip((x[100] - np.median(x[70:100])) / (1.4826 * np.median(np.abs(x[70:100] - np.median(x[70:100])))), -2, 2))


def test_signal_uses_no_same_day_or_later_information():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 4))
    z = ov.position(x)
    med, s, _ = ov.earlier_med_mad(x)
    y = x.copy()
    y[80:] = 10.0 * rng.normal(size=(40, 4)) + 3.0            # change day 80 and every later day
    zy = ov.position(y)
    med_y, s_y, _ = ov.earlier_med_mad(y)
    assert np.array_equal(z[:80], zy[:80], equal_nan=True)
    assert np.array_equal(med[:81], med_y[:81], equal_nan=True) and np.array_equal(s[:81], s_y[:81], equal_nan=True)   # day 80's own x is not in its med, s
    assert not np.array_equal(med[81:], med_y[81:])
    rv = np.abs(rng.normal(size=100)) + 0.1
    f = ov.earlier_mean(rv)
    assert np.isnan(f[:20]).all() and f[20] == pytest.approx(rv[:20].mean()) and f[99] == pytest.approx(rv[39:99].mean())
    rv2 = rv.copy()
    rv2[70:] *= 5.0
    assert np.array_equal(f[:71], ov.earlier_mean(rv2)[:71], equal_nan=True)         # the reference of day 70 does not see day 70
    assert np.isnan(ov.log_ratio([1.0, 0.0, -1.0, np.nan, 2.0], [1.0, 1.0, 1.0, 1.0, 0.0])[1:]).all() and ov.log_ratio(np.e, 1.0) == pytest.approx(1.0)


def test_add_signals_groups_reference_and_oracle():
    rng = np.random.default_rng(2)
    win = pd.DataFrame([{"root": r, "day": d, "slot": k} for r in ("A", "B") for d in range(70) for k in (0, 1)])
    win["rv"] = np.exp(rng.normal(size=len(win))) * 1e-5
    win["b"] = np.exp(0.3 * rng.normal(size=len(win))) * 1e-5
    win["fc"] = np.exp(0.5 * rng.normal(size=len(win))) * 1e-5
    win.loc[(win["root"] == "B") & (win["slot"] == 1) & (win["day"] == 60), "fc"] = np.nan
    out = ov.add_signals(win.sample(frac=1.0, random_state=0), {"m": "fc"})
    assert list(out[["root", "day", "slot"]].itertuples(index=False, name=None)) == sorted(zip(win["root"], win["day"], win["slot"]))
    g = out[(out["root"] == "B") & (out["slot"] == 1)]
    assert np.array_equal(g["z_m"].to_numpy(), ov.position(ov.log_ratio(g["fc"], g["b"])), equal_nan=True)
    assert np.array_equal(g["f_ref"].to_numpy(), ov.earlier_mean(g["rv"].to_numpy()), equal_nan=True)
    assert np.array_equal(g["z_oracle"].to_numpy(), ov.position(np.log(g["rv"] / g["b"]).to_numpy()), equal_nan=True)
    assert g["z_ref"].isna().to_numpy()[:40].all() and g["z_ref"].notna().to_numpy()[40:].all()        # 20 days for the mean, 20 more for med and s
    assert list(g["why_ref"])[:40] == ["no_forecast"] * 20 + ["short_history"] * 20 and list(g["why_m"])[:20] == ["short_history"] * 20
    assert list(g["why_m"])[60] == "no_forecast" and np.isnan(g["z_m"].to_numpy()[60]) and list(g["why_m"])[61] == ""
    with pytest.raises(ValueError):
        ov.add_signals(win, {"ref": "fc"})
    with pytest.raises(ValueError):
        ov.add_signals(pd.concat([win, win.iloc[:1]]), {"m": "fc"})


# ------------------------------------------------------------------ liquidity rule

def _quote_rows(root, n, n_bad, spread, bad="nan"):
    mid = np.full(n, 2.0)
    q = {c: mid * (1 - spread / 2) if "bid" in c else mid * (1 + spread / 2) for c in ov.QUOTE_COLS}
    d = pd.DataFrame({"root": root, **q})
    if n_bad:
        d.loc[d.index[:n_bad], "p_bid1"] = np.nan if bad == "nan" else 0.0
    return d


def test_liquidity_rule_on_a_toy_table():
    q = pd.concat([_quote_rows("OK", 10, 1, 0.05), _quote_rows("FEW", 10, 2, 0.05), _quote_rows("WIDE", 10, 0, 0.12),
                   _quote_rows("ZERO_BID", 10, 2, 0.05, bad="zero"), _quote_rows("EDGE", 10, 0, 0.125)], ignore_index=True)
    liq = ov.liquidity_rule(q)
    assert liq.loc["OK", "share"] == pytest.approx(0.9) and liq.loc["OK", "spread"] == pytest.approx(0.05) and liq.loc["OK", "passes"]
    assert liq.loc["FEW", "share"] == pytest.approx(0.8) and not liq.loc["FEW", "passes"]
    assert liq.loc["WIDE", "share"] == 1.0 and liq.loc["WIDE", "spread"] == pytest.approx(0.12) and not liq.loc["WIDE", "passes"]
    assert liq.loc["ZERO_BID", "share"] == pytest.approx(0.8) and not liq.loc["ZERO_BID", "passes"]
    assert liq.loc["EDGE", "spread"] == 0.125 and ov.liquidity_rule(q, max_spread=0.125).loc["EDGE", "passes"] == False       # noqa: E712  below, not at
    assert ov.liquidity_rule(q, min_share=0.95).loc["OK", "passes"] == False and list(liq["windows"]) == [10] * 5            # noqa: E712
    # the spread is the straddle's: (call spread + put spread) / (call mid + put mid), median over starts and ends
    one = pd.DataFrame({"root": ["X"] * 3, "c_bid0": [1.0, 1.0, 1.0], "c_ask0": [1.2, 1.2, 1.2], "p_bid0": [3.0, 3.0, 3.0], "p_ask0": [3.2, 3.2, 3.2],
                        "c_bid1": [1.0, 1.0, np.nan], "c_ask1": [1.1, 1.1, 1.1], "p_bid1": [3.0, 3.0, 3.0], "p_ask1": [3.1, 3.1, 3.1]})
    l1 = ov.liquidity_rule(one)
    assert l1.loc["X", "share"] == pytest.approx(2 / 3) and l1.loc["X", "spread"] == pytest.approx(0.4 / 4.2)
    assert ov.two_sided([1.0, 0.0, np.nan, 2.0, 1.0], [1.1, 1.0, 1.0, 1.9, 1.0]).tolist() == [True, False, False, False, True]


# ------------------------------------------------------------------ measures

def _toy_trades():
    """Two models, four days. Model a trades on every day (two trades on day 1), model b from day 2."""
    rows = [("a", 1, 1.0, 0.5, 0.1), ("a", 1, -2.0, -0.25, 0.1), ("a", 2, 0.5, -1.0, 0.2), ("a", 3, 1.0, 2.0, 0.1), ("a", 4, -1.0, -1.0, 0.1),
            ("b", 2, 1.0, -1.0, 0.2), ("b", 3, -1.0, 2.0, 0.1), ("b", 4, 2.0, -1.0, 0.1), ("b", 1, np.nan, 0.5, 0.1)]
    t = pd.DataFrame(rows, columns=["model", "day", "z", "long_b", "cost_b"])
    t["root"], t["slot"] = "A", np.arange(len(t))
    for u in ("_var", ""):
        t["long" + u], t["cost" + u] = 2 * t["long_b"], 2 * t["cost_b"]
    for u in ("_b", "_var", ""):
        t["gross" + u] = t["z"] * t["long" + u]
        t["net" + u] = t["gross" + u] - t["z"].abs() * t["cost" + u]
    t["traded"] = t["gross_b"].notna()
    return t


def test_sharpe_and_rank_correlation_on_toy_inputs():
    assert ov.sharpe([1.0, 2.0, 3.0]) == pytest.approx(2.0 / np.sqrt(2.0 / 3.0) * np.sqrt(252.0))
    assert ov.sharpe([0.01, -0.01]) == 0.0 and np.isnan(ov.sharpe([1.0, 1.0])) and np.isnan(ov.sharpe([]))
    assert ov.sharpe([1.0, 2.0, 3.0], ann=1.0) == pytest.approx(2.0 / np.sqrt(2.0 / 3.0))
    assert ov.rank_corr([1, 2, 3, 4], [10, 20, 25, 1000]) == pytest.approx(1.0) and ov.rank_corr([1, 2, 3, 4], [4, 3, 2, -9]) == pytest.approx(-1.0)
    assert ov.rank_corr([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(1 - 6 * 4 / (5 * 24))
    assert ov.rank_corr([2, 2, -2, 0.3], [1, 3, 2, 5]) == pytest.approx(spearmanr([2, 2, -2, 0.3], [1, 3, 2, 5])[0])
    assert np.isnan(ov.rank_corr([1, 2], [2, 1])) and np.isnan(ov.rank_corr([1, 1, 1], [1, 2, 3]))


def test_measures_on_toy_trades():
    t = _toy_trades()
    grid = ov.day_grid(t)
    assert list(grid["day"]) == [2, 3, 4]                     # the common days start when model b has its first trade
    m = ov.measures(t)
    assert m.loc["a", "trades"] == 3 and m.loc["b", "trades"] == 3 and m.loc["a", "days"] == 3
    ga, na = np.array([-0.5, 2.0, 1.0]), np.array([-0.5 - 0.1, 2.0 - 0.1, 1.0 - 0.1])
    assert m.loc["a", "mean_gross"] == pytest.approx(ga.mean()) and m.loc["a", "mean_net"] == pytest.approx(na.mean())
    assert m.loc["a", "sharpe_gross"] == pytest.approx(ga.mean() / ga.std() * np.sqrt(252)) and m.loc["a", "sharpe_net"] == pytest.approx(na.mean() / na.std() * np.sqrt(252))
    assert m.loc["a", "cost_per_trade"] == pytest.approx(0.1) and m.loc["a", "mean_abs_z"] == pytest.approx(2.5 / 3) and m.loc["a", "mean_long"] == pytest.approx(0.0)
    assert m.loc["a", "rank_corr"] == pytest.approx(spearmanr([0.5, 1.0, -1.0], [-1.0, 2.0, -1.0])[0])
    assert m.loc["b", "mean_gross"] == pytest.approx((-1.0 - 2.0 - 2.0) / 3)
    own = ov.measures(t, common=False)                        # every day of the table; model a has two trades on day 1
    assert own.loc["a", "trades"] == 5 and own.loc["a", "days"] == 4
    da = np.array([0.5 + 0.5, -0.5, 2.0, 1.0])                # the daily sum over roots and windows
    assert own.loc["a", "sharpe_gross"] == pytest.approx(da.mean() / da.std() * np.sqrt(252))
    assert own.loc["b", "sharpe_gross"] == pytest.approx(ov.sharpe([0.0, -1.0, -2.0, -2.0]))       # a day without a trade counts as zero
    assert ov.measures(t, unit="var").loc["a", "mean_gross"] == pytest.approx(2 * ga.mean())
    d = ov.daily_sums(t, "gross_b", common=False)
    assert np.allclose(d["a"], da) and np.allclose(d["b"], [0.0, -1.0, -2.0, -2.0])


def test_rank_correlation_in_resamples():
    rng = np.random.default_rng(3)
    a = np.clip(rng.normal(size=200), -1, 1)                  # ties at the clip
    b = 0.3 * a + rng.normal(size=200)
    W = rng.integers(0, 4, size=(6, 200)).astype(float)
    W[0] = 1.0
    got = ov._rank_corr_weighted(a, b, W)
    for j in range(6):
        rep = np.repeat(np.arange(200), W[j].astype(int))
        assert got[j] == pytest.approx(spearmanr(a[rep], b[rep])[0], abs=1e-12)


def test_block_indices_is_the_trend_study_bootstrap():
    idx = ov.block_indices([50, 33], 20, 40, 0)
    assert idx.shape == (40, 83) and (idx[:, :50] < 50).all() and (idx[:, 50:] >= 50).all()
    assert (np.diff(idx[:, :20], axis=1) % 50 == 1).all()     # circular blocks of consecutive days
    assert np.array_equal(idx, ov._block_indices([50, 33], 20, 40, 0))
    pytest.importorskip("numba")
    from spdcov import trend as tr
    assert np.array_equal(ov._block_indices([70, 41, 20], 20, 300, 0), tr.block_indices([70, 41, 20], 20, 300, 0))
    assert np.array_equal(ov.block_indices([70, 41]), tr.block_indices([70, 41], 20, 5000, 0))


def _random_trades(T=120, per_day=6, seed=0):
    rng = np.random.default_rng(seed)
    n = T * per_day
    long_b = rng.normal(size=n)
    parts = []
    for m, k in (("strong", 0.5), ("weak", 0.05), (ov.REF, 0.0)):
        z = np.clip(k * long_b + rng.normal(size=n), -2, 2)
        d = pd.DataFrame({"model": m, "root": "A", "day": np.repeat(np.arange(T), per_day), "slot": np.tile(np.arange(per_day), T), "z": z,
                          "long_b": long_b, "cost_b": 0.05})
        d["gross_b"], d["net_b"] = d["z"] * d["long_b"], d["z"] * d["long_b"] - d["z"].abs() * d["cost_b"]
        d["traded"] = True
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_paired_bootstrap():
    t = _random_trades()
    m = ov.measures(t)
    p = ov.paired_table(t, n_boot=400).set_index(["model", "ref", "stat"])
    assert set(p.index.get_level_values("model")) == {"strong", "weak"} and set(p.index.get_level_values("ref")) == {ov.REF}
    for stat in ov.STATS:
        for mo in ("strong", "weak"):
            row = p.loc[(mo, ov.REF, stat)]
            assert row["diff"] == pytest.approx(m.loc[mo, stat] - m.loc[ov.REF, stat], rel=1e-9, abs=1e-12)
            assert row["lo"] <= row["hi"]
        assert p.loc[("strong", ov.REF, stat), "lo"] > 0                             # a real difference is found
    assert p.loc[("strong", ov.REF, "rank_corr"), "diff"] > p.loc[("weak", ov.REF, "rank_corr"), "diff"]
    again = ov.paired_table(t, n_boot=400).set_index(["model", "ref", "stat"])
    assert np.array_equal(p.to_numpy(), again.to_numpy())                            # seed 0: the same numbers
    own = ov.paired_table(t, [("strong", None), ("strong", "weak")], n_boot=200).set_index(["model", "ref", "stat"])
    assert own.loc[("strong", "", "sharpe_gross"), "diff"] == pytest.approx(m.loc["strong", "sharpe_gross"])
    assert own.loc[("strong", "", "sharpe_gross"), "lo"] < m.loc["strong", "sharpe_gross"] < own.loc[("strong", "", "sharpe_gross"), "hi"]
    # a resample that is the sample gives the sample's statistics; two periods are resampled inside each
    grid = ov.day_grid(t)
    arr = ov._arrays(t, grid, "b")["strong"]
    same, point = ov.boot_stats(arr, len(grid), np.arange(len(grid))[None]), ov.boot_stats(arr, len(grid), None)
    assert all(same[k][0] == pytest.approx(point[k], rel=1e-12) for k in ov.STATS)
    two = pd.concat([t.assign(period="p1"), t[t["day"] < 50].assign(period="p2")], ignore_index=True)
    g2 = ov.day_grid(two)
    assert len(g2) == 170 and list(g2.groupby("period", sort=False).size()) == [120, 50]
    assert len(ov.paired_table(two, n_boot=50)) == 2 * len(ov.STATS)


# ------------------------------------------------------------------ a small hand-built quote table

def _ts(hm, day="2025-06-06"):
    return pd.Timestamp(f"{day} {hm}", tz="UTC")


EA, EB, EC = _ts("14:15"), _ts("20:00"), _ts("20:00", "2025-06-09")           # EA expires inside the session (it ends 14:20)


def _hand_tables():
    """Four roots, one day, two windows each (14:00-14:10 and 14:10-14:20 UTC), the same futures path: 100.2 until
    14:00, 100.5 at 14:10 (half way between the strikes 100 and 101), 100.9 at 14:20; futures spread 0.10.
    X: quoted; the put has no row at 14:00 (rows at 13:58 and 13:59), the call's last row before 14:20 is at 14:18.
    Y: the call's only early row is at 13:57; at 14:20 the put's row has no bid (a two-sided row at 14:19).
    Z: only the expiry inside the session is quoted. W: no put at the strike 100."""
    minutes = pd.date_range(_ts("13:55"), _ts("14:20"), freq="1min")
    mid = np.interp(np.arange(len(minutes)), [0, 5, 15, 25], [100.2, 100.2, 100.5, 100.9])
    f = pd.DataFrame({"ts": minutes, "bid": mid - 0.05, "ask": mid + 0.05, "mid": mid})
    fut = pd.concat([f[f["ts"] != _ts("14:05")].assign(root="X")] + [f.assign(root=r) for r in "YZW"], ignore_index=True)
    win = pd.DataFrame([{"root": r, "day": "d1", "slot": k, "start": _ts(a), "end": _ts(b), "rv": 2e-6, "fc": 3e-6}
                        for r in "XYZW" for k, (a, b) in enumerate([("14:00", "14:10"), ("14:10", "14:20")])])
    q = [("X", "14:00", EB, 100, "C", 0.50, 0.54), ("X", "13:58", EB, 100, "P", 0.90, 0.99), ("X", "13:59", EB, 100, "P", 0.30, 0.34),
         ("X", "14:10", EB, 100, "C", 0.70, 0.74), ("X", "14:10", EB, 100, "P", 0.20, 0.24),
         ("X", "14:18", EB, 100, "C", 1.00, 1.04), ("X", "14:20", EB, 100, "P", 0.10, 0.14),
         ("X", "14:00", EB, 99, "C", 1.30, 1.34), ("X", "14:00", EB, 99, "P", 0.05, 0.09), ("X", "14:00", EB, 101, "C", 0.10, 0.14),
         ("X", "14:00", EB, 101, "P", 0.90, 0.94), ("X", "14:00", EA, 100, "C", 0.25, 0.27), ("X", "14:00", EA, 100, "P", 0.05, 0.07),
         ("X", "14:10", EA, 100, "C", 0.52, 0.54), ("X", "14:10", EA, 100, "P", 0.01, 0.03), ("X", "14:00", EC, 100, "C", 1.50, 1.60),
         ("X", "14:00", EC, 100, "P", 1.30, 1.40),
         ("Y", "13:57", EB, 100, "C", 0.50, 0.54), ("Y", "14:00", EB, 100, "P", 0.30, 0.34), ("Y", "14:10", EB, 100, "C", 0.70, 0.74),
         ("Y", "14:10", EB, 100, "P", 0.20, 0.24), ("Y", "14:20", EB, 100, "C", 1.00, 1.04), ("Y", "14:19", EB, 100, "P", 0.10, 0.14),
         ("Y", "14:20", EB, 100, "P", 0.00, 0.14),
         ("Z", "14:00", EA, 100, "C", 0.25, 0.27), ("Z", "14:00", EA, 100, "P", 0.05, 0.07), ("Z", "14:10", EA, 100, "C", 0.52, 0.54),
         ("Z", "14:10", EA, 100, "P", 0.01, 0.03),
         ("W", "14:00", EB, 100, "C", 0.50, 0.54), ("W", "14:10", EB, 100, "C", 0.70, 0.74), ("W", "14:20", EB, 100, "C", 1.00, 1.04),
         ("W", "14:00", EB, 101, "P", 0.90, 0.94)]
    quotes = pd.DataFrame([{"root": r, "day": "d1", "ts": _ts(t), "expiry": e, "strike": float(k), "cp": cp, "bid": b, "ask": a} for r, t, e, k, cp, b, a in q])
    return win, quotes, fut


def test_hand_built_quote_table():
    """The rule of the first run: a quote at most two minutes old (max_stale=2). The rule in force is in the tests below."""
    win, quotes, fut = _hand_tables()
    w = ov.window_table(win, quotes, fut, max_stale=2).set_index(["root", "slot"])
    assert list(w["status"]) == ["missing_side", "missing_side", "ok", "ok", "no_quote_start", "one_sided_end", "no_expiry", "no_expiry"]     # W, X, Y, Z
    x0, x1 = w.loc[("X", 0)], w.loc[("X", 1)]
    # X, first window: the expiry inside the session is skipped; strike 100; the put is read from its 13:59 row
    assert x0["expiry"] == EB and x0["strike"] == 100.0 and x0["S0"] == pytest.approx(100.2) and x0["session_end"] == _ts("14:20")
    assert [x0[c] for c in ov.QUOTE_COLS] == [0.50, 0.54, 0.30, 0.34, 0.70, 0.74, 0.20, 0.24] and x0["stale0"] == 1 and x0["stale1"] == 0
    assert x0["mid0"] == pytest.approx(0.84) and x0["mid1"] == pytest.approx(0.94) and x0["pnl_opt"] == pytest.approx(0.10) and x0["cost_opt"] == pytest.approx(0.08)
    T0 = 360 * MIN
    assert x0["T0"] == pytest.approx(T0) and x0["iv0"] == pytest.approx(ov.implied_vol(0.84, 100.2, 100.0, T0), rel=1e-12) and 0.2 < x0["iv0"] < 0.8
    assert x0["b"] == pytest.approx(x0["iv0"] ** 2 * 10 * MIN) and x0["dollar_gamma"] == pytest.approx(0.5 * ov.straddle_gamma(100.2, 100.0, T0, x0["iv0"]) * 100.2 ** 2)
    # the same window by hand: the futures minute 14:05 is missing and takes the 14:04 quote
    t = pd.date_range(_ts("14:00"), _ts("14:10"), freq="1min")
    S = np.interp(np.arange(11), [0, 10], [100.2, 100.5])
    S[5] = S[4]
    one = ov.window_trade(t, S - 0.05, S + 0.05, 100.0, EB, (0.50, 0.54), (0.30, 0.34), (0.70, 0.74), (0.20, 0.24))
    for k in ("pnl_hedge", "pnl", "cost_fut", "cost", "pnl_b", "cost_b", "pnl_var"):
        assert x0[k] == pytest.approx(one[k], rel=1e-9)
    d0, d5 = ov.straddle_delta(100.2, 100.0, T0, x0["iv0"]), ov.straddle_delta(S[5], 100.0, T0 - 5 * MIN, x0["iv0"])
    assert x0["pnl_hedge"] == pytest.approx(-d0 * (S[5] - S[0]) - d5 * (S[10] - S[5]), rel=1e-9)
    assert x0["cost_fut"] == pytest.approx(0.05 * (abs(d0) + abs(d5 - d0) + abs(d5)), rel=1e-9)
    # X, second window: 100.5 is half way between 100 and 101: the lower strike; the call at the end is read from 14:18
    assert x1["strike"] == 100.0 and [x1[c] for c in ov.QUOTE_COLS] == [0.70, 0.74, 0.20, 0.24, 1.00, 1.04, 0.10, 0.14] and x1["stale0"] == 0 and x1["stale1"] == 2
    # Y: a row three minutes old is not used; a row without a bid is the quote, the older two-sided row is not used
    y0, y1 = w.loc[("Y", 0)], w.loc[("Y", 1)]
    assert np.isnan(y0["c_bid0"]) and y0["p_bid0"] == 0.30 and np.isnan(y0["b"]) and np.isnan(y0["stale0"])
    assert y1["p_bid1"] == 0.0 and y1["stale1"] == 0 and np.isnan(y1["pnl"]) and np.isfinite(y1["b"])
    # Z: no expiry after the session end; W: the put of the nearest strike is not listed
    assert pd.isna(w.loc[("Z", 0), "expiry"]) and w.loc[("W", 0), "strike"] == 100.0 and w.loc[("W", 0), "call_listed"] and not w.loc[("W", 0), "put_listed"]
    # other limits of the age of a quote
    w0 = ov.window_table(win, quotes, fut, max_stale=0).set_index(["root", "slot"])
    assert list(w0.loc["X", "status"]) == ["no_quote_start", "no_quote_end"]
    w3 = ov.window_table(win, quotes, fut, max_stale=3).set_index(["root", "slot"])
    assert w3.loc[("Y", 0), "status"] == "ok" and w3.loc[("Y", 0), "stale0"] == 3 and w3.loc[("Y", 0), "iv0"] == pytest.approx(x0["iv0"])
    assert w3.loc[("Y", 0), "pnl_opt"] == pytest.approx(0.10) and w3.loc[("X", 0), "p_bid0"] == 0.30          # the latest row inside the limit, not the oldest
    # the futures quote at the end follows the same rule
    late = lambda hms: fut[~((fut["root"] == "X") & fut["ts"].isin([_ts(h) for h in hms]))]
    f2 = ov.window_table(win, quotes, late(["14:19", "14:20"]), max_stale=2).set_index(["root", "slot"])
    assert f2.loc[("X", 1), "status"] == "ok" and f2.loc[("X", 1), "S1"] == pytest.approx(100.5 + 0.8 * 0.4) and f2.loc[("X", 1), "fut_stale1"] == 2
    f3 = ov.window_table(win, quotes, late(["14:18", "14:19", "14:20"]), max_stale=2).set_index(["root", "slot"])
    assert f3.loc[("X", 1), "status"] == "no_futures" and f3.loc[("X", 0), "status"] == "ok"
    nomid = ov.window_table(win, quotes, fut.drop(columns="mid"), max_stale=2).set_index(["root", "slot"])
    assert nomid.loc[("X", 0), "pnl"] == pytest.approx(x0["pnl"], rel=1e-9)
    # definitions passed in: a listed strike without quotes is still the nearest one
    defs = pd.DataFrame([{"root": "X", "expiry": EB, "strike": k, "cp": cp} for k in (100.0, 100.3) for cp in ("C", "P")])
    wd = ov.window_table(win[win["root"] == "X"], quotes, fut, defs=defs).set_index("slot")
    assert wd.loc[0, "strike"] == 100.3 and wd.loc[0, "status"] == "no_quote_start" and wd.loc[1, "strike"] == 100.3
    with pytest.raises(ValueError):
        ov.window_table(win, pd.concat([quotes, quotes.iloc[:1]]), fut)                      # two rows for an option and minute
    with pytest.raises(ValueError):
        ov.window_table(win, quotes.assign(ts=quotes["ts"] + pd.Timedelta(seconds=30)), fut)   # not a minute stamp
    with pytest.raises(ValueError):
        ov.window_table(win.assign(end=win["end"] + pd.Timedelta(seconds=30)), quotes, fut)


def test_standing_quotes_of_any_age():
    """A20/A21 note 2 (g): the quote at a time is the last record at or before it, whatever its age, from the evening
    before on; for the options and for the future, at the boundaries and at the hedge minutes."""
    win, quotes, fut = _hand_tables()
    assert ov.MAX_STALE is None and ov.EVENING == 17 * 60
    w = ov.window_table(win, quotes, fut).set_index(["root", "slot"])
    old = ov.window_table(win, quotes, fut, max_stale=2).set_index(["root", "slot"])
    assert list(w["status"]) == ["missing_side", "missing_side", "ok", "ok", "ok", "one_sided_end", "no_expiry", "no_expiry"]         # W, X, Y, Z
    y0 = w.loc[("Y", 0)]
    # Y: the call's row of 13:57 stands at 14:00 (three minutes old); the row without a bid at 14:20 is still the quote there
    assert y0["c_bid0"] == 0.50 and y0["stale0"] == 3 and y0["iv0"] == pytest.approx(old.loc[("X", 0), "iv0"]) and w.loc[("Y", 1), "p_bid1"] == 0.0
    cols = [c for c in w.columns if c not in ("stale0", "stale1")]
    pd.testing.assert_frame_equal(w.loc[["W", "X", "Z"], cols], old.loc[["W", "X", "Z"], cols])            # nothing else moves
    # an option row of any age: the put of X only at 13:55, the call's last row before 14:20 at 14:00 (the 14:10 and 14:18 rows removed)
    isx = (quotes["root"] == "X") & (quotes["expiry"] == EB) & (quotes["strike"] == 100)
    q2 = quotes[~(isx & (quotes["cp"] == "P") & quotes["ts"].isin([_ts("13:58"), _ts("13:59")]))]
    q2 = pd.concat([q2, quotes[isx & (quotes["cp"] == "P") & (quotes["ts"] == _ts("13:59"))].assign(ts=_ts("13:55"))], ignore_index=True)
    q2 = q2[~((q2["root"] == "X") & (q2["expiry"] == EB) & (q2["strike"] == 100) & (q2["cp"] == "C") & q2["ts"].isin([_ts("14:10"), _ts("14:18")]))]
    a = ov.window_table(win, q2, fut).set_index(["root", "slot"])
    assert a.loc[("X", 0), "status"] == "ok" and a.loc[("X", 0), "stale0"] == 5 and a.loc[("X", 0), "p_bid0"] == 0.30
    assert a.loc[("X", 0), "c_bid1"] == 0.50 and a.loc[("X", 0), "stale1"] == 10 and a.loc[("X", 1), "stale1"] == 20 and a.loc[("X", 1), "c_bid1"] == 0.50
    assert a.loc[("X", 0), "iv0"] == pytest.approx(w.loc[("X", 0), "iv0"])
    # the future: no record after 14:12; the quote of 14:12 stands at every later hedge minute and at the end
    late = fut[~((fut["root"] == "X") & (fut["ts"] > _ts("14:12")))]
    f = ov.window_table(win, quotes, late).set_index(["root", "slot"])
    S12 = 100.5 + 0.2 * 0.4
    assert f.loc[("X", 1), "status"] == "ok" and f.loc[("X", 1), "S1"] == pytest.approx(S12) and f.loc[("X", 1), "fut_stale1"] == 8
    assert f.loc[("X", 1), "fut_stale0"] == 0 and f.loc[("X", 0), "fut_stale1"] == 0
    t = pd.date_range(_ts("14:10"), _ts("14:20"), freq="1min")
    S = np.minimum(np.interp(np.arange(11), [0, 10], [100.5, 100.9]), S12)
    x1 = w.loc[("X", 1)]
    one = ov.window_trade(t, S - 0.05, S + 0.05, 100.0, EB, (x1["c_bid0"], x1["c_ask0"]), (x1["p_bid0"], x1["p_ask0"]), (x1["c_bid1"], x1["c_ask1"]),
                          (x1["p_bid1"], x1["p_ask1"]))
    for k in ("pnl_hedge", "cost_fut", "pnl_b", "rv_hedge"):
        assert f.loc[("X", 1), k] == pytest.approx(one[k], rel=1e-9)
    # a futures record without a mid is the quote at its minute: no price at the start or at the end, the last mid inside the window
    def no_bid(hm):
        g = fut.copy()
        g.loc[(g["root"] == "X") & (g["ts"] == _ts(hm)), ["bid", "mid"]] = np.nan
        return ov.window_table(win, quotes, g).set_index(["root", "slot"])
    assert list(no_bid("14:10").loc["X", "status"]) == ["no_futures", "no_futures"] and list(no_bid("14:00").loc["X", "status"]) == ["no_futures", "ok"]
    inside = no_bid("14:15")
    assert inside.loc[("X", 1), "status"] == "ok" and inside.loc[("X", 1), "pnl_opt"] == x1["pnl_opt"] and inside.loc[("X", 1), "pnl_hedge"] != x1["pnl_hedge"]
    # from the evening before on: 17:00 Chicago of the day before is 22:00 UTC; the row of the session of the day before is no quote
    only = lambda ts: pd.concat([quotes[~(isx & (quotes["cp"] == "P") & (quotes["ts"] < _ts("14:05")))],
                                 quotes[isx & (quotes["cp"] == "P") & (quotes["ts"] == _ts("13:59"))].assign(ts=ts)], ignore_index=True)
    e = ov.window_table(win, only(_ts("22:00", "2025-06-05")), fut).set_index(["root", "slot"])
    assert e.loc[("X", 0), "status"] == "ok" and e.loc[("X", 0), "stale0"] == 16 * 60 and e.loc[("X", 0), "p_bid0"] == 0.30
    for ts in (_ts("21:59", "2025-06-05"), _ts("14:00", "2025-06-05")):
        assert ov.window_table(win, only(ts), fut).set_index(["root", "slot"]).loc[("X", 0), "status"] == "no_quote_start"
    assert ov._stamp(ov._evening_before(ov._ns([_ts("14:00"), pd.Timestamp("2025-01-06 14:35", tz="UTC"), pd.Timestamp("2025-03-10 13:35", tz="UTC")]))).tolist() == [
        _ts("22:00", "2025-06-05"), pd.Timestamp("2025-01-05 23:00", tz="UTC"), pd.Timestamp("2025-03-09 22:00", tz="UTC")]     # summer, winter, the Monday after the clocks change
    # a boundary table: one row per option and boundary with the quote that stands there and its age
    b = quotes[quotes["root"] == "X"].assign(age=0.0)
    b = b[~(isx[quotes["root"] == "X"] & (b["cp"] == "P") & (b["ts"] < _ts("14:00")))]
    b = pd.concat([b, quotes[isx & (quotes["cp"] == "P") & (quotes["ts"] == _ts("13:59"))].assign(ts=_ts("14:00"), age=1.0)], ignore_index=True)
    g = ov.window_table(win[win["root"] == "X"], b, fut).set_index("slot")
    assert g.loc[0, "stale0"] == 1 and g.loc[0, "p_bid0"] == 0.30 and g.loc[0, "pnl_b"] == pytest.approx(w.loc[("X", 0), "pnl_b"], rel=1e-12)
    assert g.loc[1, "stale1"] == 2                                                   # the call's row of 14:18 (age 0 in the table) read at 14:20


def test_stub_quotes():
    """A20/A21 note 2 (h): no trade on a start quote wider than 25% of the straddle's mid, none on an end quote wider than 50%."""
    win, quotes, fut = _hand_tables()
    assert (ov.WIDE_START, ov.WIDE_END) == (0.25, 0.50)
    isx = (quotes["root"] == "X") & (quotes["expiry"] == EB) & (quotes["strike"] == 100)

    def with_quote(ts, call, put):
        q = quotes.copy()
        for cp, (bid, ask) in (("C", call), ("P", put)):
            at = isx & (q["cp"] == cp) & (q["ts"] == _ts(ts))
            assert at.sum() == 1
            q.loc[at, ["bid", "ask"]] = bid, ask
        return ov.window_table(win, q, fut).set_index(["root", "slot"])

    base = ov.window_table(win, quotes, fut).set_index(["root", "slot"])
    # the start of the second window (14:10), prices that are exact in binary: mid 1, spread 0.25 is a quarter of the mid and trades
    at = with_quote("14:10", (0.5, 0.625), (0.375, 0.5))
    assert at.loc[("X", 1), "mid0"] == 1.0 and at.loc[("X", 1), "spread0"] == 0.25 and at.loc[("X", 1), "status"] == "ok"
    over = with_quote("14:10", (0.5, 0.625), (0.359375, 0.515625))
    assert over.loc[("X", 1), "mid0"] == 1.0 and over.loc[("X", 1), "spread0"] == 0.28125
    assert over.loc[("X", 1), "status"] == "wide_start" and np.isfinite(over.loc[("X", 1), "b"]) and np.isfinite(over.loc[("X", 1), "pnl_b"])
    # the same quote is the end of the first window: 28% of the mid is no stub at the end; half the mid is not above it; more is
    assert over.loc[("X", 0), "status"] == "ok" and over.loc[("X", 0), "spread1"] / over.loc[("X", 0), "mid1"] == 0.28125
    half = with_quote("14:10", (0.5, 0.75), (0.25, 0.5))
    assert half.loc[("X", 0), "spread1"] == 0.5 and half.loc[("X", 0), "mid1"] == 1.0
    assert half.loc[("X", 0), "status"] == "ok" and half.loc[("X", 1), "status"] == "wide_start"
    stub = with_quote("14:10", (0.60, 0.80), (0.01, 0.59))
    assert stub.loc[("X", 0), "status"] == "wide_end" and stub.loc[("X", 0), "b"] == base.loc[("X", 0), "b"] and stub.loc[("X", 1), "status"] == "wide_start"
    # every model alike, counted by reason; the liquidity rule still sees a two-sided quote
    trades, counts, wt, liq = ov.trade_table(win, stub_quotes := quotes.assign(bid=np.where(isx & (quotes["ts"] == _ts("14:10")) & (quotes["cp"] == "P"), 0.01, quotes["bid"]),
                                                                              ask=np.where(isx & (quotes["ts"] == _ts("14:10")) & (quotes["cp"] == "P"), 0.99, quotes["ask"])),
                                             fut, {"m": "fc"}, liquid_only=False, details=True)
    for mo in ("m", ov.REF, ov.ORACLE):
        assert counts.loc[("X", mo), "wide_end"] == 1 and counts.loc[("X", mo), "wide_start"] == 1
    assert liq.loc["X", "share"] == 1.0 and wt.set_index(["root", "slot"]).loc[("X", 1), "skip"] == "wide_start"
    assert set(trades.loc[trades["root"] == "X", "reason"]) == {"wide_start", "wide_end"} and len(stub_quotes) == len(quotes)
    # an end quote that is one-sided is one_sided_end, not wide_end; a wide start comes after a one-sided start
    one = with_quote("14:10", (0.0, 0.80), (0.01, 0.59))
    assert list(one.loc["X", "status"]) == ["one_sided_end", "one_sided_start"]


def test_quote_table_is_the_first_half_of_window_table(monkeypatch):
    """A20/A21 note 2 (j): quote_table gives the choice of the option, the quotes and the status from quotes alone, and
    calls nothing that prices: no implied volatility, no hedged straddle, no signal."""
    win, quotes, fut = _hand_tables()
    full = ov.window_table(win, quotes, fut)
    stub = quotes.assign(ask=np.where((quotes["root"] == "X") & (quotes["ts"] == _ts("14:10")) & (quotes["cp"] == "P") & (quotes["strike"] == 100)
                                      & (quotes["expiry"] == EB), 0.99, quotes["ask"]))
    full2 = ov.window_table(win, stub, fut)

    def never(*a, **k):
        raise AssertionError("quote_table must not price anything")
    for name in ("hedged_straddle", "implied_vol", "straddle_gamma", "straddle_delta", "price", "add_signals", "per_trade", "position_why", "log_ratio",
                 "window_table", "trade_table", "measures", "paired_table"):
        monkeypatch.setattr(ov, name, never)
    bare = win[["root", "day", "slot", "start", "end"]]                                 # no realised variance, no forecast
    qt, qt2 = ov.quote_table(bare, quotes, fut), ov.quote_table(bare, stub, fut)
    assert list(qt["status"]) == list(full["status"]) and list(qt2["status"]) == list(full2["status"]) and "wide_end" in set(qt2["status"])
    shared = ["root", "day", "slot", "expiry", "cls", "primary", "S0", "strike", "call_listed", "put_listed", *ov.QUOTE_COLS, "stale0", "stale1",
              "fut_stale0", "fut_stale1", "mid0", "mid1", "spread0", "spread1"]
    pd.testing.assert_frame_equal(qt[shared], full[shared])
    assert not {"iv0", "b", "pnl", "pnl_b", "cost_b", "dollar_gamma", "rv", "fc"} & set(qt.columns)
    assert qt.set_index(["root", "slot"]).loc[("X", 1), "S1"] == pytest.approx(100.9)
    # the liquidity rule of trade_table is liquidity_rule on this table
    monkeypatch.undo()
    _, _, wt, liq = ov.trade_table(win, stub, fut, {"m": "fc"}, liquid_only=False, details=True)
    pd.testing.assert_frame_equal(ov.liquidity_rule(qt2[qt2["primary"].to_numpy(bool)], roots=sorted(pd.unique(qt2["root"]))), liq)
    # a window whose quotes are fine can still have no implied volatility: quote_table says ok, window_table says why not
    deep = quotes.copy()
    isx = (deep["root"] == "X") & (deep["expiry"] == EB) & (deep["strike"] == 100)
    call, put = isx & (deep["cp"] == "C") & (deep["ts"] == _ts("14:00")), isx & (deep["cp"] == "P") & (deep["ts"] == _ts("13:59"))
    assert call.sum() == 1 and put.sum() == 1
    deep.loc[call, ["bid", "ask"]] = 0.05, 0.15                                        # a straddle at 0.155, below its intrinsic value 0.2
    deep.loc[put, ["bid", "ask"]] = 0.05, 0.06
    assert ov.quote_table(bare, deep, fut).set_index(["root", "slot"]).loc[("X", 0), "status"] == "wide_start"
    deep.loc[call, ["bid", "ask"]] = 0.09, 0.10
    assert ov.quote_table(bare, deep, fut).set_index(["root", "slot"]).loc[("X", 0), "status"] == "ok"
    assert ov.window_table(win, deep, fut).set_index(["root", "slot"]).loc[("X", 0), "status"] == "bad_iv"


def test_boundary_table_gives_the_same_trades_as_the_records():
    """The data build's boundary tables (one row per option and boundary: the standing quote and its age) against the
    records themselves, on a world in which one row in twelve is missing: the same table, column by column."""
    from experiments.o_synth import make_world
    w = make_world(n_roots=2, n_days=40, n_slots=3, L=20, seed=11, drop=0.08)
    win, q, fut = w["windows"], w["quotes"], w["fut"]
    stamps = pd.concat([win[["root", "day", "start"]].rename(columns={"start": "ts"}), win[["root", "day", "end"]].rename(columns={"end": "ts"})]).drop_duplicates()
    opts = q[["root", "day", "expiry", "strike", "cp"]].drop_duplicates()
    grid = opts.merge(stamps, on=["root", "day"]).sort_values("ts", kind="stable")
    rec = q.rename(columns={"ts": "rec_ts"}).sort_values("rec_ts", kind="stable")
    b = pd.merge_asof(grid, rec, left_on="ts", right_on="rec_ts", by=["root", "day", "expiry", "strike", "cp"])      # pandas, not the code under test
    b = b[b["rec_ts"].notna()].assign(age=lambda d: (d["ts"] - d["rec_ts"]).dt.total_seconds() / 60.0)
    assert (b["age"] > 0).mean() > 0.05 and b["age"].max() == 60.0 and len(b) > len(q)
    a_ = ov.window_table(win, q, fut)
    b_ = ov.window_table(win, b.drop(columns="rec_ts"), fut)
    pd.testing.assert_frame_equal(a_, b_)
    assert (a_["stale0"] > 0).sum() > 20 and (a_["status"] == "ok").mean() > 0.9
    exact = ov.window_table(win, q, fut, max_stale=0)
    assert (exact["status"] == "ok").sum() < (a_["status"] == "ok").sum() and set(exact["status"]) >= {"no_quote_start", "no_quote_end"}
    same = (exact["status"] == "ok").to_numpy()
    assert np.allclose(exact.loc[same, "pnl_b"], a_.loc[same, "pnl_b"], rtol=1e-12, atol=0)         # a quote of the very minute is read the same way


def test_hand_built_counts_by_reason():
    win, quotes, fut = _hand_tables()
    trades, counts, wt, liq = ov.trade_table(win, quotes, fut, {"m": "fc"}, liquid_only=False, details=True, max_stale=2)
    assert len(trades) == 8 * 3 and not trades["traded"].any() and set(trades["model"]) == {"m", ov.REF, ov.ORACLE}
    c = counts.fillna(0)
    assert c.loc[("X", "m"), "short_history"] == 2 and c.loc[("X", ov.REF), "no_forecast"] == 2 and c.loc[("X", ov.ORACLE), "short_history"] == 2
    for mo in ("m", ov.REF, ov.ORACLE):                        # a window without a trade has the same reason for every model
        assert c.loc[("Y", mo), "no_quote_start"] == 1 and c.loc[("Y", mo), "one_sided_end"] == 1
        assert c.loc[("Z", mo), "no_expiry"] == 2 and c.loc[("W", mo), "missing_side"] == 2 and c.loc[("X", mo), "windows"] == 2
    assert (c.drop(columns="windows").sum(axis=1) == c["windows"]).all() and (c["traded"] == 0).all() and list(c.columns[:2]) == ["windows", "traded"]
    # the liquidity rule: X has both windows quoted, median spread over mid 0.08 / 0.94; the others have no window quoted at both ends
    assert liq.loc["X", "passes"] and liq.loc["X", "share"] == 1.0 and liq.loc["X", "spread"] == pytest.approx(0.08 / 0.94)
    assert not liq.loc[["Y", "Z", "W"], "passes"].any() and liq.loc["Y", "share"] == 0.0
    t2, c2 = ov.trade_table(win.assign(no_history=(win["root"] == "X") & (win["slot"] == 0)), quotes, fut, {"m": "fc"}, max_stale=2)
    r = t2.set_index(["root", "slot", "model"])["reason"]
    assert r[("X", 0, "m")] == "no_history" and r[("X", 0, ov.ORACLE)] == "no_history" and r[("X", 1, "m")] == "short_history"
    assert r[("Y", 0, "m")] == "illiquid_root" and r[("Z", 1, ov.REF)] == "illiquid_root" and c2.loc[("W", "m"), "illiquid_root"] == 2
    # tables given per root
    by_root = lambda d: {k: g.drop(columns="root") for k, g in d.groupby("root")}
    t3, c3 = ov.trade_table(win, by_root(quotes), by_root(fut), {"m": "fc"}, liquid_only=False, max_stale=2)
    pd.testing.assert_frame_equal(t3, trades)


# ------------------------------------------------------------------ tidy inputs -> per-trade table

@pytest.fixture(scope="module")
def world():
    from experiments.o_synth import make_world
    return make_world(n_roots=2, n_days=75, n_slots=2, L=20, seed=5, expiry_weekdays=(0, 2, 4))


MODELS = {"good": "f_good", "poor": "f_poor"}
KW = dict(lookback=30, min_days=10)


def test_trade_table_end_to_end(world):
    trades, counts, win, liq = ov.trade_table(world["windows"], world["quotes"], world["fut"], MODELS, details=True, **KW)
    assert len(win) == 2 * 75 * 2 and liq["passes"].all() and (liq["spread"] - 0.03).abs().max() < 1e-9
    assert set(win["status"]) <= {"ok", "no_expiry"} and (win["status"] == "ok").mean() > 0.95
    ok = win[win["status"] == "ok"]
    assert (ov._ns(ok["expiry"]) > ov._ns(ok["session_end"])).all()                  # never an expiry inside the session
    assert (np.abs(np.log(ok["S0"] / ok["strike"])) <= 0.5 * 0.002 + 1e-12).all()   # the nearest strike of a 0.1% or 0.2% grid
    assert np.allclose(ok["b"], ok["iv0"] ** 2 * 20 * MIN) and np.allclose(ok["pnl_var"], ok["pnl"] / ok["dollar_gamma"])
    assert (ok["stale0"] == 0).all() and (ok["stale1"] == 0).all()
    assert list(trades["model"].unique()) == ["good", "poor", ov.REF, ov.ORACLE] and len(trades) == 4 * len(win)
    t = trades[trades["traded"]]
    assert np.allclose(t["net_b"], t["gross_b"] - t["z"].abs() * t["cost_b"]) and (t["cost_b"] > 0).all() and t["z"].abs().max() <= 2.0
    assert counts["windows"].eq(150).all() and counts.loc[("R1", "good"), "traded"] == t[(t["root"] == "R1") & (t["model"] == "good")].shape[0]
    m = ov.measures(trades)
    assert m.loc[ov.ORACLE, "mean_gross"] > 0 and m.loc[ov.ORACLE, "rank_corr"] > 0.2 and (m["mean_net"] < m["mean_gross"]).all()
    # one window recomputed alone from the tidy tables
    w = ok.iloc[len(ok) // 2]
    fut, q = world["fut"], world["quotes"]
    f = fut[(fut["root"] == w["root"]) & (fut["ts"] >= w["start"]) & (fut["ts"] <= w["end"])].sort_values("ts")
    q = q[(q["root"] == w["root"]) & (q["expiry"] == w["expiry"]) & (q["strike"] == w["strike"])]
    leg = lambda cp, ts: tuple(q.loc[(q["cp"] == cp) & (q["ts"] == ts), ["bid", "ask"]].iloc[0])
    one = ov.window_trade(f["ts"], f["bid"].to_numpy(), f["ask"].to_numpy(), w["strike"], w["expiry"], leg("C", w["start"]), leg("P", w["start"]),
                          leg("C", w["end"]), leg("P", w["end"]))
    for k in ("iv0", "dollar_gamma", "b", "pnl", "cost", "pnl_b", "cost_b"):
        assert one[k] == pytest.approx(w[k], rel=1e-8)


def test_trade_table_missing_quotes_and_liquidity(world):
    """A missing row is a missing quote here (max_stale=0: the world writes a row at every boundary); under the rule in
    force the older row would stand (test_boundary_table_gives_the_same_trades_as_the_records)."""
    q, fut, windows = world["quotes"], world["fut"], world["windows"]
    KW = dict(lookback=30, min_days=10, max_stale=0)
    win0 = ov.window_table(windows, q, fut)
    r1 = win0[(win0["status"] == "ok") & (win0["root"] == "R1")]
    a, b, c = r1[r1["slot"] == 1].iloc[10], r1[r1["slot"] == 0].iloc[20], r1[r1["slot"] == 1].iloc[30]
    assert len({a["day"], b["day"], c["day"]}) == 3
    is_leg = lambda w, cp: (q["root"] == w["root"]) & (q["expiry"] == w["expiry"]) & (q["strike"] == w["strike"]) & (q["cp"] == cp)
    drop_end = is_leg(a, "P") & (q["ts"] == a["end"])                                # the put has no row at the end of window a
    drop_start = is_leg(b, "C") & (q["ts"] == b["start"])                            # the call has none at the start of window b
    drop_side = is_leg(c, "P") & (q["day"] == c["day"])                              # the put of window c has no row that day
    q2 = q[~(drop_end | drop_start | drop_side)].copy()
    wide = (q2["root"] == "R2").to_numpy()
    q2.loc[wide, "bid"] = q2.loc[wide, "bid"] * 0.9                                   # R2: quoted spread above 10% of the mid
    q2.loc[wide, "ask"] = q2.loc[wide, "ask"] * 1.1
    trades, counts, win, liq = ov.trade_table(windows, q2, fut, MODELS, details=True, **KW)
    key = lambda w: win[(win["root"] == w["root"]) & (win["day"] == w["day"]) & (win["slot"] == w["slot"])].iloc[0]
    wa, wb, wc = key(a), key(b), key(c)
    assert wa["status"] == "no_quote_end" and np.isnan(wa["pnl"]) and wa["b"] == pytest.approx(a["b"])       # b is known at the start
    assert wb["status"] == "no_quote_start" and np.isnan(wb["b"])
    assert wc["status"] == "missing_side" and wc["call_listed"] and not wc["put_listed"] and wc["strike"] == c["strike"]
    assert liq.loc["R1", "passes"] and liq.loc["R1", "share"] < 1.0 and not liq.loc["R2", "passes"] and liq.loc["R2", "spread"] > 0.10
    assert set(trades.loc[trades["traded"], "root"]) == {"R1"} and (trades.loc[trades["root"] == "R2", "reason"] == "illiquid_root").all()
    assert counts.loc[("R2", "good"), "illiquid_root"] == 150 and counts.loc[("R1", "good"), "no_quote_end"] >= 1
    ta = trades[(trades["root"] == "R1") & (trades["day"] == a["day"]) & (trades["slot"] == a["slot"])]
    assert (ta["reason"] == "no_quote_end").all() and ta["x"].notna().sum() >= 3     # the signal exists, the trade has no profit
    both, _ = ov.trade_table(windows, q2, fut, MODELS, liquid_only=False, **KW)
    assert set(both.loc[both["traded"], "root"]) == {"R1", "R2"}
    empty = ov.window_table(windows, q, fut.iloc[:0])
    assert (empty["status"] == "no_futures").all()
    # the rule in force: the row of the window's start stands at its end (20 minutes old); a missing start has nothing before it that day
    cur = ov.window_table(windows, q2, fut)
    key = lambda w: cur[(cur["root"] == w["root"]) & (cur["day"] == w["day"]) & (cur["slot"] == w["slot"])].iloc[0]
    assert key(a)["status"] == "ok" and key(a)["stale1"] == 20 and key(a)["p_bid1"] == key(a)["p_bid0"] and key(c)["status"] == "missing_side"
    assert key(b)["status"] == ("no_quote_start" if b["slot"] == 0 else "ok")


def test_trade_table_uses_no_later_day(world):
    win, fut, q = world["windows"], world["fut"], world["quotes"]
    base, _ = ov.trade_table(win, q, fut, MODELS, **KW)
    days = np.sort(win["day"].unique())
    cut = days[50]
    cut_ts = win.loc[win["day"] == cut, "start"].min()
    late = (win["day"] >= cut).to_numpy()
    win2 = win.copy()
    for c in ("rv", "f_good", "f_poor"):
        win2.loc[late, c] = win2.loc[late, c] * 7.0
    fut2, q2 = fut.copy(), q.copy()
    lf, lq = (fut2["ts"] >= cut_ts).to_numpy(), (q2["ts"] >= cut_ts).to_numpy()
    for c in ("bid", "ask", "mid"):
        fut2.loc[lf, c] = fut2.loc[lf, c] * 1.003
    for c in ("bid", "ask"):
        q2.loc[lq, c] = q2.loc[lq, c] * 1.5
    new, _ = ov.trade_table(win2, q2, fut2, MODELS, **KW)
    before = (base["day"] < cut).to_numpy()
    assert base.loc[before, "traded"].sum() > 200
    pd.testing.assert_frame_equal(base[before], new[before])                         # nothing before the cut moves
    assert not np.allclose(base.loc[~before, "z"].fillna(0), new.loc[~before, "z"].fillna(0))
    # the oracle's z of a day uses that day's realised variance (look-ahead by construction); no other model's z does
    win3 = win.copy()
    on3 = (win3["day"] == cut).to_numpy()
    win3.loc[on3, "rv"] = win3.loc[on3, "rv"] * 7.0
    new3, _ = ov.trade_table(win3, q, fut, MODELS, **KW)
    on = (base["day"] == cut).to_numpy()
    zs = lambda t, mo: t.loc[on & (t["model"] == mo).to_numpy(), "z"].to_numpy()
    for mo in ("good", "poor", ov.REF):
        assert np.array_equal(zs(base, mo), zs(new3, mo), equal_nan=True)
    assert not np.array_equal(zs(base, ov.ORACLE), zs(new3, ov.ORACLE), equal_nan=True)
    # a window flagged as without history is not traded, and the trades of the other days do not change
    flag = win.assign(no_history=(win["day"] == days[60]).to_numpy())
    newf, cf = ov.trade_table(flag, q, fut, MODELS, **KW)
    on60 = (newf["day"] == days[60]).to_numpy()
    assert (newf.loc[on60, "reason"] == "no_history").all() and cf["no_history"].eq(2).all()
    pd.testing.assert_frame_equal(base[~on60].drop(columns="reason"), newf[~on60].drop(columns="reason"))


# ------------------------------------------------------------------ the A20 note: expiry class, primary sample

def _chi(s):
    return pd.Timestamp(s, tz="America/Chicago")


def test_expiry_class_and_primary_sample():
    mon, tue, wed = _chi("2025-06-02 10:00"), _chi("2025-06-03 10:00"), _chi("2025-06-04 10:00")
    thu, fri, sat, sun = _chi("2025-06-05 08:35"), _chi("2025-06-06 12:05"), _chi("2025-06-07 09:00"), _chi("2025-06-08 18:00")
    assert [t.day_of_week for t in (mon, thu, fri, sat, sun)] == [0, 3, 4, 5, 6]
    cases = [(thu, "2025-06-05 15:00", 0, True), (thu, "2025-06-06 09:00", 1, True), (thu, "2025-06-07 09:00", 2, False),
             (thu, "2025-06-09 15:00", 4, False),                                    # Thursday to Monday: not the next weekday
             (fri, "2025-06-06 15:00", 0, True), (fri, "2025-06-07 08:00", 1, True), (fri, "2025-06-08 17:00", 2, True),
             (fri, "2025-06-09 15:00", 3, True),                                     # Friday to Monday counts
             (fri, "2025-06-10 15:00", 4, False), (fri, "2025-06-20 15:00", 4, False),
             (wed, "2025-06-06 15:00", 2, False), (tue, "2025-06-06 15:00", 3, False), (mon, "2025-06-06 15:00", 4, False),
             (mon, "2025-06-03 15:00", 1, True), (mon, "2025-06-09 15:00", 4, False),
             (sat, "2025-06-09 10:00", 2, True), (sun, "2025-06-09 10:00", 1, True), (sun, "2025-06-10 10:00", 2, False)]
    for trade, expiry, c, p in cases:
        assert ov.expiry_class(trade, _chi(expiry)) == (float(c), p), (trade, expiry)
    cls, prim = ov.expiry_class(pd.Series([t for t, *_ in cases]), pd.Series([_chi(e) for _, e, *_ in cases]))
    assert cls.tolist() == [float(c) for *_, c, _ in cases] and prim.tolist() == [p for *_, p in cases]
    # the days are calendar days in Chicago: 02:00 UTC of the 6th is the evening of the 5th there
    late = pd.Timestamp("2025-06-06 02:00", tz="UTC")
    assert ov.expiry_class(thu, late) == (0.0, True) and ov.expiry_class(thu, late, tz="UTC") == (1.0, True)
    assert ov.expiry_class(thu, _chi("2025-06-09 15:00"), cap=2) == (2.0, False) and ov.expiry_class(thu, _chi("2025-06-09 15:00"), cap=9) == (4.0, False)
    c, p = ov.expiry_class(thu, pd.NaT)
    assert np.isnan(c) and p is False and ov.expiry_class(thu, _chi("2025-06-04 15:00"))[1] is False


def _class_table(days=400, seed=3):
    rng = np.random.default_rng(seed)
    win = pd.DataFrame([{"root": r, "day": d, "slot": k} for r in ("A", "B") for d in range(days) for k in (0, 1)])
    win["cls"] = (4 - win["day"] % 5).astype(float)                                  # a weekly expiry: classes 4, 3, 2, 1, 0
    n = len(win)
    win["rv"] = np.exp(rng.normal(size=n)) * 1e-5
    win["b"] = np.exp(0.3 * rng.normal(size=n) + 0.5 * win["cls"]) * 1e-5            # b depends on the class
    win["fc"] = np.exp(0.5 * rng.normal(size=n)) * 1e-5
    none = (win["day"] % 37 == 5).to_numpy()                                         # days without an option
    win.loc[none, ["cls", "b"]] = np.nan
    return win


def test_class_rule_is_the_position_rule_inside_the_class():
    win = _class_table()
    out = ov.add_signals(win.sample(frac=1.0, random_state=1), {"m": "fc"})
    assert out[["root", "day", "slot"]].equals(win.sort_values(["root", "day", "slot"])[["root", "day", "slot"]].reset_index(drop=True))
    for root, slot in (("A", 0), ("B", 1)):
        rs = out[(out["root"] == root) & (out["slot"] == slot)]
        # the reference's forecast: the mean of the slot's realised variance over the earlier 60 days, whatever their class
        assert np.array_equal(rs["f_ref"].to_numpy(), ov.earlier_mean(rs["rv"].to_numpy()), equal_nan=True)
        for c in range(5):
            g = rs[rs["cls"] == c]
            assert len(g) >= 75
            assert np.array_equal(g["z_m"].to_numpy(), ov.position(ov.log_ratio(g["fc"], g["b"])), equal_nan=True)
            assert np.array_equal(g["z_oracle"].to_numpy(), ov.position(ov.log_ratio(g["rv"], g["b"])), equal_nan=True)
            assert np.array_equal(g["z_ref"].to_numpy(), ov.position(ov.log_ratio(g["f_ref"], g["b"])), equal_nan=True)
            x, t = ov.log_ratio(g["fc"], g["b"]), 70                                 # one window by hand: the 60 earlier windows of the class
            med = np.median(x[t - 60:t])
            s = 1.4826 * np.median(np.abs(x[t - 60:t] - med))
            assert g["z_m"].to_numpy()[t] == pytest.approx(np.clip((x[t] - med) / s, -2, 2), rel=1e-12)
            assert list(g["why_m"])[:20] == ["short_history"] * 20 and g["z_m"].notna().to_numpy()[20:].all()
        assert rs.loc[rs["cls"].isna(), ["z_m", "z_ref", "z_oracle"]].isna().all().all() and (rs.loc[rs["cls"].isna(), "why_m"] == "no_b").all()
    # without the class (A20 as first written) the history is the slot's
    for flat in (ov.add_signals(win, {"m": "fc"}, by_class=False), ov.add_signals(win.drop(columns="cls"), {"m": "fc"})):
        g = flat[(flat["root"] == "A") & (flat["slot"] == 0)]
        assert np.array_equal(g["z_m"].to_numpy(), ov.position(ov.log_ratio(g["fc"], g["b"])), equal_nan=True)
    assert not np.array_equal(flat["z_m"].to_numpy(), out["z_m"].to_numpy(), equal_nan=True)


def test_class_rule_uses_no_later_window_and_no_other_class():
    win = _class_table()
    base = ov.add_signals(win, {"m": "fc"})
    zcols = ["z_m", "z_ref", "z_oracle"]
    # another class: change b and the forecast of every window of class 2 (not the realised variance, which the
    # reference's forecast averages over all classes)
    other = win.copy()
    c2 = (other["cls"] == 2).to_numpy()
    other.loc[c2, "b"] = other.loc[c2, "b"] * np.exp(np.random.default_rng(0).normal(size=c2.sum()))
    other.loc[c2, "fc"] = other.loc[c2, "fc"] * 3.0
    new = ov.add_signals(other, {"m": "fc"})
    k2 = (base["cls"] == 2).to_numpy()
    pd.testing.assert_frame_equal(base.loc[~k2, zcols], new.loc[~k2, zcols])
    assert not np.allclose(base.loc[k2, "z_m"].fillna(0), new.loc[k2, "z_m"].fillna(0))
    # the realised variance of another class moves the reference's forecast (the slot's mean) and nothing else
    rv2 = win.copy()
    rv2.loc[c2, "rv"] = rv2.loc[c2, "rv"] * 5.0
    new = ov.add_signals(rv2, {"m": "fc"})
    pd.testing.assert_frame_equal(base.loc[~k2, ["z_m", "z_oracle"]], new.loc[~k2, ["z_m", "z_oracle"]])
    assert not np.allclose(base.loc[~k2, "f_ref"].fillna(0), new.loc[~k2, "f_ref"].fillna(0))
    # a later window: change everything from day 300 on
    late = win.copy()
    on = (late["day"] >= 300).to_numpy()
    for c in ("rv", "b", "fc"):
        late.loc[on, c] = late.loc[on, c] * 7.0
    late.loc[on, "cls"] = (late.loc[on, "cls"] + 1) % 5
    new = ov.add_signals(late, {"m": "fc"})
    before = (base["day"] < 300).to_numpy()
    pd.testing.assert_frame_equal(base.loc[before, zcols + ["f_ref"]], new.loc[before, zcols + ["f_ref"]])
    assert not np.allclose(base.loc[~before, "z_m"].fillna(0), new.loc[~before, "z_m"].fillna(0))
    # a window's own values: only the oracle's z of that window moves
    own = win.copy()
    one = ((own["root"] == "A") & (own["slot"] == 0) & (own["day"] == 350)).to_numpy()
    own.loc[one, "rv"] = own.loc[one, "rv"] * 9.0
    new = ov.add_signals(own, {"m": "fc"})
    at = ((base["root"] == "A") & (base["slot"] == 0) & (base["day"] == 350)).to_numpy()
    assert base.loc[at, "z_m"].equals(new.loc[at, "z_m"]) and base.loc[at, "z_ref"].equals(new.loc[at, "z_ref"])
    assert not base.loc[at, "z_oracle"].equals(new.loc[at, "z_oracle"])


@pytest.fixture(scope="module")
def friday_world():
    """Friday expiries only (09:30 and 15:00): Thursday and Friday are the primary sample, Monday to Wednesday the rest."""
    from experiments.o_synth import make_world
    return make_world(n_roots=2, n_days=200, n_slots=2, L=20, seed=11, expiry_weekdays=(4,), am_series=True)


def test_primary_sample_liquidity_and_measures(friday_world):
    wd_, q, fut = friday_world["windows"], friday_world["quotes"], friday_world["fut"]
    trades, counts, win, liq = ov.trade_table(wd_, q, fut, MODELS, details=True, **KW)
    wday = pd.to_datetime(win["start"]).dt.tz_convert("America/Chicago").dt.day_of_week.to_numpy()
    has = win["cls"].notna().to_numpy()
    assert np.array_equal(win["cls"].to_numpy()[has], (4 - wday[has]).astype(float)) and np.array_equal(win["primary"].to_numpy(), has & (wday >= 3))
    exp_local = pd.to_datetime(win["expiry"]).dt.tz_convert("America/Chicago")
    assert (exp_local[has].dt.day_of_week == 4).all() and (ov._ns(win["expiry"])[has] > ov._ns(win["session_end"])[has]).all()
    # (d) the denominator of the liquidity rule: the windows with an option of the primary sample
    n_prim = win[win["primary"]].groupby("root").size()
    assert liq["windows"].equals(n_prim.rename("windows")) and liq["passes"].all() and (liq["windows"] < 0.45 * 400).all()
    sc = ov.sample_counts(win)
    assert (sc["windows"] == 400).all() and sc["primary"].equals(n_prim.rename("primary")) and (sc["rest"] == sc["option"] - sc["primary"]).all()
    assert (sc[[f"c{c}" for c in range(5)]].sum(axis=1) == sc["option"]).all() and (sc["c0"] + sc["c1"] == sc["primary"]).all()
    assert (sc["primary_ok"] <= sc["ok"]).all() and sc["off_panel"].isna().all()
    # R1: no quote at any window start from Monday to Wednesday; R2: none at the start of every fourth primary window
    key = pd.MultiIndex.from_frame(win[["root", "start"]].assign(start=lambda d: ov._ns(d["start"])))
    r1_rest = key[(win["root"] == "R1").to_numpy() & has & ~win["primary"].to_numpy()]
    r2 = np.flatnonzero((win["root"] == "R2").to_numpy() & win["primary"].to_numpy())
    r2_prim = key[r2[::4]]
    qk = pd.MultiIndex.from_arrays([q["root"].to_numpy(), ov._ns(q["ts"])])
    q2 = q[~(qk.isin(r1_rest) | qk.isin(r2_prim))]
    t2, c2, w2, l2 = ov.trade_table(wd_, q2, fut, MODELS, details=True, **KW)
    assert w2["cls"].equals(win["cls"]) and w2["primary"].equals(win["primary"])       # the options are still listed
    assert l2.loc["R1", "passes"] and l2.loc["R1", "share"] == liq.loc["R1", "share"] and l2.loc["R1", "windows"] == n_prim["R1"]
    old = ov.liquidity_rule(w2[w2["cls"].notna()])                                    # over every window with an option R1 would fail
    assert old.loc["R1", "share"] < 0.5 and not old.loc["R1", "passes"]
    assert not l2.loc["R2", "passes"] and l2.loc["R2", "share"] < 0.80
    a = t2[(t2["root"] == "R1") & (t2["model"] == "good")]
    assert (a.loc[~a["primary"] & a["cls"].notna(), "reason"] == "no_quote_start").all() and a.loc[a["primary"], "traded"].sum() > 60
    assert (t2.loc[t2["root"] == "R2", "reason"] == "illiquid_root").all()            # all its windows, primary or not
    # (e) the counts are by root and model, one reason per window
    assert c2.loc[("R2", "good"), "illiquid_root"] == 400 and c2.loc[("R1", "good"), "no_quote_start"] >= len(r1_rest) // 2
    assert (c2.drop(columns="windows").sum(axis=1) == 400).all() and c2.index.names == ["root", "model"]
    assert ov.liquidity_rule(_quote_rows("OK", 10, 0, 0.05), roots=["OK", "NONE"]).loc["NONE"].tolist()[0] == 0
    assert not ov.liquidity_rule(_quote_rows("OK", 10, 0, 0.05), roots=["OK", "NONE"]).loc["NONE", "passes"]
    # (b) the measures: the primary sample by default, the rest and the classes apart
    m, rest, every = ov.measures(trades), ov.measures(trades, sample="rest", common=False), ov.measures(trades, sample="all", common=False)
    m0 = ov.measures(trades, common=False)
    tr = trades[trades["traded"]]
    for mo in ("good", ov.ORACLE):
        g = tr[tr["model"] == mo]
        assert m0.loc[mo, "trades"] == g["primary"].sum() and rest.loc[mo, "trades"] == (~g["primary"]).sum() and every.loc[mo, "trades"] == len(g)
    by = ov.measures_by(trades, "cls", common=False)
    assert sorted(by.index.get_level_values("cls").unique()) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert by.loc[(0.0, "good"), "trades"] + by.loc[(1.0, "good"), "trades"] == ov.measures(trades, common=False).loc["good", "trades"]
    g0 = tr[(tr["model"] == "good") & (tr["cls"] == 0)]
    assert by.loc[(0.0, "good"), "mean_gross"] == pytest.approx(g0["gross_b"].mean()) and by.loc[(0.0, "good"), "rank_corr"] == pytest.approx(spearmanr(g0["z"], g0["long_b"])[0])
    by_root = ov.measures_by(trades, "root", sample="primary")
    assert by_root.loc[("R1", "good"), "trades"] + by_root.loc[("R2", "good"), "trades"] >= m.loc["good", "trades"]
    # a day on which the sample has no trade is a day with zero profit
    tp = ov.in_sample(trades)
    grid = ov.day_grid(tp)
    gp = tp[tp["traded"] & (tp["model"] == "good") & tp["day"].isin(grid["day"])]
    d = gp.groupby("day")["gross_b"].sum().reindex(grid["day"], fill_value=0.0)
    assert m.loc["good", "days"] == len(grid) and len(grid) > 2 * gp["day"].nunique() and m.loc["good", "sharpe_gross"] == pytest.approx(ov.sharpe(d.to_numpy()))
    assert np.array_equal(ov.sample_mask(trades), trades["primary"].to_numpy()) and ov.sample_mask(trades, "all").all()
    assert np.array_equal(ov.sample_mask(trades, "rest"), (~trades["primary"] & trades["cls"].notna()).to_numpy())
    with pytest.raises(ValueError):
        ov.sample_mask(trades, "later")
    with pytest.raises(ValueError):
        ov.sample_mask(trades, np.ones(3, bool))
    assert ov.sample_mask(trades.drop(columns=["primary", "cls"])).all()


def test_oracle_has_no_mean_position_in_any_class():
    """Friday expiries: the market's charge over b falls as the expiry nears, so with one history per slot the oracle
    is short on expiry days and long early in the week; inside the class its mean position is near zero (about 320
    positions per class here; the largest of the five means was 0.10 or less with the seeds 11, 12 and 13)."""
    from experiments.o_synth import make_world
    w = make_world(n_roots=2, n_days=500, n_slots=2, L=20, seed=11, expiry_weekdays=(4,), am_series=True)
    by_class, _ = ov.trade_table(w["windows"], w["quotes"], w["fut"], MODELS, liquid_only=False)
    flat, _ = ov.trade_table(w["windows"], w["quotes"], w["fut"], MODELS, liquid_only=False, by_class=False)
    mz = lambda t: t[(t["model"] == ov.ORACLE) & t["z"].notna()].groupby("cls")["z"]
    a, b = mz(by_class).mean(), mz(flat).mean()
    assert len(a) == 5 and mz(by_class).size().min() > 300 and a.abs().max() < 0.2
    assert b[0.0] < -1.0 and b[4.0] > 0.25


def _with_underlyings():
    win, quotes, fut = _hand_tables()
    q = quotes.assign(underlying=quotes["root"] + "M5", on_panel=True)
    xb, xc = ((q["root"] == "X") & (q["expiry"] == e) for e in (EB, EC))
    q.loc[xb, "on_panel"] = False                             # X's chosen expiry is written on a future that is not the panel's
    q.loc[xc, "underlying"] = "XU5"
    f = fut.assign(symbol=fut["root"] + "M5")
    xu = f[f["root"] == "X"].assign(symbol="XU5")
    for c in ("bid", "ask", "mid"):
        xu[c] = xu[c] + 1.0
    return win, quotes, fut, q, pd.concat([xu, f], ignore_index=True), xb


def test_the_future_under_the_option_and_the_panel_contract():
    win, quotes, fut, q, f2, xb = _with_underlyings()
    base = ov.window_table(win, quotes, fut).set_index(["root", "slot"])
    w = ov.window_table(win, q, f2).set_index(["root", "slot"])
    assert list(w["status"]) == list(base["status"])
    assert w.loc[("X", 0), "underlying"] == "XM5" and w.loc[("X", 0), "on_panel"] == False and w.loc[("Y", 1), "on_panel"] == True       # noqa: E712
    assert w.loc[("X", 0), "S0"] == pytest.approx(100.2) and w.loc[("X", 0), "pnl"] == pytest.approx(base.loc[("X", 0), "pnl"], rel=1e-12)
    assert pd.isna(w.loc[("Z", 0), "on_panel"]) and pd.isna(w.loc[("Z", 0), "underlying"])           # no expiry, no future
    sc = ov.sample_counts(w.reset_index())
    assert sc["option"].tolist() == [2, 2, 2, 0] and sc["c0"].tolist() == [2, 2, 2, 0] and sc["primary"].tolist() == [2, 2, 2, 0]     # W, X, Y, Z
    assert sc.loc["X", "off_panel"] == 1.0 and sc.loc["Y", "off_panel"] == 0.0 and sc.loc["W", "off_panel_primary"] == 0.0 and np.isnan(sc.loc["Z", "off_panel"])
    # the options written on the other future: the window reads that future (one point higher: the strike 101)
    q3 = q.copy()
    q3.loc[xb, "underlying"] = "XU5"
    w3 = ov.window_table(win, q3, f2).set_index(["root", "slot"])
    assert w3.loc[("X", 0), "S0"] == pytest.approx(101.2) and w3.loc[("X", 0), "strike"] == 101.0
    assert w3.loc[("X", 0), "status"] == "ok" and w3.loc[("X", 0), "stale1"] == 10          # the strike 101 has rows at 14:00 only: they stand at 14:10
    assert ov.window_table(win, q3, f2, max_stale=2).set_index(["root", "slot"]).loc[("X", 0), "status"] == "no_quote_end"
    assert w3.loc[("Y", 0), "S0"] == pytest.approx(100.2)
    # a futures table without symbols is the table of the root's one future
    w4 = ov.window_table(win, q3, fut).set_index(["root", "slot"])
    assert w4.loc[("X", 0), "S0"] == pytest.approx(100.2) and w4.loc[("X", 0), "underlying"] == "XU5"
    # a future that is not in the table
    q5 = q.copy()
    q5.loc[xb, "underlying"] = "XZ5"
    assert list(ov.window_table(win, q5, f2).set_index("root").loc["X", "status"]) == ["no_futures", "no_futures"]
    # two futures under one expiry of a root and day: refused
    q6 = q.copy()
    q6.loc[q6.index[xb][0], "underlying"] = "XU5"
    with pytest.raises(ValueError, match="one future"):
        ov.window_table(win, q6, f2)
    # the definitions may carry the future: it is then known without a quote row of the expiry
    defs = q[["root", "day", "expiry", "strike", "cp", "underlying", "on_panel"]].drop_duplicates()
    wd = ov.window_table(win, quotes, f2, defs=defs).set_index(["root", "slot"])
    assert list(wd["status"]) == list(w["status"]) and wd.loc[("X", 0), "underlying"] == "XM5" and wd.loc[("X", 0), "on_panel"] == False     # noqa: E712
    assert wd.loc[("X", 0), "pnl"] == pytest.approx(w.loc[("X", 0), "pnl"], rel=1e-12)
    none = ov.window_table(win, quotes[quotes["root"] != "X"], f2, defs=defs).set_index(["root", "slot"])
    assert none.loc[("X", 0), "underlying"] == "XM5" and none.loc[("X", 0), "status"] == "no_quote_start" and none.loc[("X", 0), "S0"] == pytest.approx(100.2)
    trades, counts, wt, liq = ov.trade_table(win, q, f2, {"m": "fc"}, liquid_only=False, details=True)
    assert {"cls", "primary", "on_panel"} <= set(trades.columns) and trades.loc[trades["root"] == "X", "on_panel"].eq(False).all()
