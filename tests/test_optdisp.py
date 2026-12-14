"""Tests of the index-against-sectors trade (spdcov/optdisp.py, experiments/d_trade.py; A22, Part 2). Simulated data only."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import d_synth as ds
from experiments import d_trade as dt
from spdcov import optdisp as od
from spdcov import optvar as ov

SECTORS, INDEX = od.SECTORS, od.INDEX
FUNDS = SECTORS + [INDEX]
n = len(SECTORS)
DAYS, TRAIN = 200, 30
OUTCOME = {"iv1", "pnl", "pnl_opt", "pnl_hedge", "pnl_var", "pnl_b", "cost_fut", "cost_var", "cost_b", "rv_hedge", "payoff", "cost", "rvx_hedge", "S1x"}
ADOPTED = {"unit": "bI", "signal": "diff"}                                        # the A22 note (with the window table made with signal_leg="start")


def eq(a, b, tol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.array_equal(np.isnan(a), np.isnan(b))) and bool(np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True))


@pytest.fixture(scope="module")
def world():
    w = ds.make_world(n_days=DAYS, seed=3)
    windows, wt, order = od._sorted(w["windows"], w["panel"]["w"])
    assert (order == np.arange(len(order))).all()
    legs, chosen = od.leg_stage(windows, w["quotes"], w["fut"], wt, SECTORS, INDEX, max_stale=0)
    win, arr = od.trade_windows(legs, windows, wt, SECTORS, INDEX)
    return {"w": w, "windows": windows, "wt": wt, "legs": legs, "chosen": chosen, "win": win, "arr": arr}


@pytest.fixture(scope="module")
def world_s(world):
    """The same market with the window table of the A22 note: the signal's leg and the two-thirds rule at the start."""
    win, arr = od.trade_windows(world["legs"], world["windows"], world["wt"], SECTORS, INDEX, signal_leg="start")
    return dict(world, win=win, arr=arr)


# ------------------------------------------------------------------ matrices

def test_cross_term_and_leg():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 11, 11))
    M, w = A @ A.transpose(0, 2, 1), rng.normal(size=(5, 11)) * 0.1
    x = od.cross_term(M, w)
    by_hand = np.array([sum(w[t, i] * w[t, j] * M[t, i, j] for i in range(11) for j in range(11) if i != j) for t in range(5)])
    assert np.allclose(x, by_hand)
    leg = rng.random((5, 11)) < 0.7
    out = np.where(~leg, w ** 2 * np.einsum("tii->ti", M), 0.0).sum(1)            # a sector out of the leg keeps its own variance
    assert np.allclose(od.cross_term(M, w, leg), by_hand + out)
    assert np.allclose(od.cross_term(M, w, np.zeros((5, 11), bool)), np.einsum("ti,tij,tj->t", w, M, w))
    assert np.isclose(od.cross_term(M[0], w[0]), by_hand[0])                        # one matrix
    assert np.isnan(od.cross_term(np.full((11, 11), np.nan), w[0]))


def test_var_only_and_average_correlation():
    rng = np.random.default_rng(1)
    s, t = rng.uniform(0.5, 2.0, 11), rng.uniform(0.5, 2.0, 11)
    R = np.full((11, 11), 0.3) + 0.7 * np.eye(11)
    R2 = np.full((11, 11), 0.6) + 0.4 * np.eye(11)
    F, Cbar = R * np.outer(s, s), R2 * np.outer(t, t)
    V = od.var_only(F, Cbar)
    assert np.allclose(np.diag(V), np.diag(F)) and np.allclose(V / np.outer(s, s), R2)            # the model's variances, Cbar's correlations
    w = rng.uniform(0.01, 0.3, 11)
    assert np.isclose(od.avg_corr(F, w), 0.3) and np.isclose(od.avg_corr(V, w), 0.6)
    assert np.isnan(od.var_only(F, np.full((11, 11), np.nan))).all()
    assert np.allclose(od.var_only(np.stack([F, 2 * F]), np.stack([Cbar, Cbar]))[1], 2 * V)        # stacks of matrices


def test_earlier_mean_matrix_looks_back_only():
    rng = np.random.default_rng(2)
    T, K = 4 * 90, 4
    slot = np.tile(np.arange(K), T // K)
    C = rng.normal(size=(T, 3, 3))
    m = od.earlier_mean_matrix(C, slot)
    for t in (4 * 19 + 1, 4 * 20 + 1, 4 * 75 + 2, T - 1):
        prev = np.flatnonzero((slot == slot[t]) & (np.arange(T) < t))[-60:]
        if len(prev) < 20:
            assert np.isnan(m[t]).all()
        else:
            assert np.allclose(m[t], C[prev].mean(0))
    assert np.isnan(m[:4 * 20]).all() and np.isfinite(m[4 * 20:]).all()
    C2 = C.copy()
    C2[200:] += 5.0                                                              # the window itself and later ones do not enter
    assert eq(od.earlier_mean_matrix(C2, slot)[:201], m[:201])
    assert eq(od.earlier_mean_matrix(C, slot, lookback=10, min_days=5)[4 * 5], C[np.arange(5) * 4].mean(0))


def test_weight_share_counts_sizes():
    w = np.array([0.5, 0.3, -0.1, 0.1])
    assert np.isclose(od.weight_share(w, [True, True, False, False]), 0.8)
    assert np.isclose(od.weight_share(w, [False, False, True, True]), 0.2)      # the negative weight counts with its size
    assert np.isclose(od.weight_share(np.stack([w, w]), np.ones((2, 4), bool)), 1.0).all()


# ------------------------------------------------------------------ the common expiry

def _defs(rows):
    return pd.DataFrame([{"root": r, "day": d, "expiry": pd.Timestamp(e, tz="America/New_York").tz_convert("UTC"), "strike": 100.0, "cp": "C"} for r, d, e in rows])


def test_common_expiry_rule():
    sectors = ["A", "B", "C"]
    days = ["2025-03-03", "2025-03-04", "2025-03-07"]                             # Monday, Tuesday, Friday
    windows = pd.DataFrame({"day": np.repeat(days, 2), "slot": [0, 1] * 3,
                            "end": [pd.Timestamp(f"{d} {t}", tz="America/New_York").tz_convert("UTC") for d in days for t in ("10:45", "14:15")]})
    fri, wed, nxt = "2025-03-07 16:00", "2025-03-05 16:00", "2025-03-14 16:00"
    rows = [(s, d, fri) for s in sectors for d in days] + [(s, d, nxt) for s in sectors for d in days]
    rows += [("A", "2025-03-03", wed), ("A", "2025-03-04", wed), ("SPY", "2025-03-03", "2025-03-03 16:00"), ("SPY", "2025-03-03", fri)]
    rows += [("A", "2025-03-04", "2025-03-04 09:30")]                                              # before the session end: not an expiry to trade
    w = np.tile([0.5, 0.3, 0.2], (6, 1))
    c = od.common_expiry(_defs(rows), windows, w, sectors).set_index("day")
    day = lambda s: int(np.datetime64(s, "D").astype(np.int64))
    assert list(c["expiry_day"]) == [day("2025-03-07")] * 3                       # A's Wednesday holds 0.5 of the weight: not enough
    assert list(c["first_day"]) == [day("2025-03-05"), day("2025-03-05"), day("2025-03-07")] and np.isclose(c["first_share"].iloc[0], 0.5)
    assert np.allclose(c["share"], 1.0) and list(c["sectors"]) == [3, 3, 3]
    w2 = np.tile([0.7, 0.2, 0.1], (6, 1))                                         # now A alone holds two thirds: its Wednesday is the expiry
    assert list(od.common_expiry(_defs(rows), windows, w2, sectors)["expiry_day"]) == [day("2025-03-05"), day("2025-03-05"), day("2025-03-07")]
    w3 = np.tile([0.5, -0.3, 0.2], (6, 1))                                        # sizes, not signed weights
    assert list(od.common_expiry(_defs(rows), windows, w3, sectors)["expiry_day"]) == [day("2025-03-07")] * 3
    # on the Friday the same day's 16:00 expiry is after the session (14:15) and is taken; a sector that lists only the later one is out
    rows2 = [r for r in rows if not (r[0] == "C" and r[2] == fri)]
    c2 = od.common_expiry(_defs(rows2), windows, w, sectors).set_index("day")
    assert c2.loc["2025-03-07", "expiry_day"] == day("2025-03-07") and np.isclose(c2.loc["2025-03-07", "share"], 0.8) and c2.loc["2025-03-07", "sectors"] == 2
    rows3 = [r for r in rows if r[0] == "A"]                                        # A alone (0.5) never reaches two thirds
    assert (od.common_expiry(_defs(rows3), windows, w, sectors)["expiry_day"] == ov.NAT).all()
    kept = od.keep_expiry(_defs(rows), c.reset_index())
    assert set(kept["expiry"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")) == {"2025-03-07"} and "SPY" in set(kept["root"])


def test_the_market_takes_the_common_friday(world):
    win, legs, chosen = world["win"], world["legs"], world["chosen"]
    e = pd.to_datetime(win["expiry"]).dt.tz_convert(od.TZ)
    has = win["expiry"].notna().to_numpy()
    assert has.mean() > 0.95 and (e[has].dt.day_of_week == 4).all() and (e[has].dt.strftime("%H:%M") == "16:00").all()
    # every fund of a window has the window's expiry or none (the index's daily option and XLE's Wednesday are never taken)
    le = legs.merge(win[["day", "slot", "expiry"]], on=["day", "slot"], suffixes=("", "_win"))
    same = (le["expiry"] == le["expiry_win"]) | le["expiry"].isna()
    assert same.all()
    assert (legs.loc[legs["root"] == "XLRE", "expiry"].isna()).mean() > 0.5        # monthly only: out of the leg in most weeks
    wd = pd.to_datetime(chosen["day"]).dt.day_of_week.to_numpy()
    later = (chosen["first_day"] != chosen["expiry_day"]).to_numpy()[:-10]
    wd = wd[:-10]                                                                 # (the last days of the market have no later expiry listed)
    assert (chosen["expiry_day"].to_numpy()[:-10] != ov.NAT).all()
    assert later[wd <= 2].all() and not later[wd >= 3].any()                      # Monday to Wednesday XLE's Wednesday comes first and is passed over
    cls = win.loc[has, "cls"].to_numpy()
    assert np.array_equal(cls, np.minimum((e[has].dt.normalize().dt.tz_localize(None) - pd.to_datetime(win.loc[has, "day"])).dt.days.to_numpy(), 4))
    assert np.array_equal(win.loc[has, "primary"].to_numpy(bool), np.isin(pd.to_datetime(win.loc[has, "day"]).dt.day_of_week, [3, 4]))


# ------------------------------------------------------------------ the trade of a window

def _by_hand(w, fund, day, start, end, expiry, strike):
    """One fund's hedged straddle of one window straight from the market's tables and optvar.hedged_straddle."""
    q = w["quotes"]
    q = q[(q["root"] == fund) & (q["day"] == day) & (q["expiry"] == expiry)]
    f = w["fut"]
    f = f[(f["root"] == fund) & (f["ts"] >= start) & (f["ts"] <= end)].sort_values("ts")
    assert len(f) == 71
    listed = np.unique(q["strike"])
    assert np.isclose(np.abs(listed - f["mid"].iloc[0]).min(), abs(strike - f["mid"].iloc[0]))        # the strike nearest the fund's mid
    def at(ts, cp):
        r = q[(q["ts"] == ts) & np.isclose(q["strike"], strike) & (q["cp"] == cp)]
        assert len(r) == 1
        return np.array([r["bid"].iloc[0]]), np.array([r["ask"].iloc[0]])
    tau = ov._years(ov._ns(f["ts"]), np.int64(pd.Timestamp(expiry).value))[None]
    return ov.hedged_straddle(f["bid"].to_numpy()[None], f["ask"].to_numpy()[None], tau, np.array([strike]), at(start, "C"), at(start, "P"),
                              at(end, "C"), at(end, "P"), 0.0, ov.HEDGE_EVERY, S_mid=f["mid"].to_numpy()[None])


def test_trade_is_the_sum_of_its_legs(world):
    w, win, arr, wt, legs = world["w"], world["win"], world["arr"], world["wt"], world["legs"]
    ok = np.flatnonzero((win["status"] == "ok").to_numpy() & (arr["leg"].sum(1) >= 9))
    lk = legs.set_index(["root", "day", "slot"])
    for t in ok[[5, len(ok) // 2, len(ok) - 3]]:
        row = win.iloc[t]
        pay, B, cost, rvx = 0.0, 0.0, 0.0, 0.0
        for i, fund in enumerate(FUNDS):
            if i < n and not arr["leg"][t, i]:
                continue
            lr = lk.loc[(fund, row["day"], row["slot"])]
            o = _by_hand(w, fund, row["day"], row["start"], row["end"], row["expiry"], lr["strike"])
            size = 1.0 if i == n else -wt[t, i] ** 2
            pay, B, rvx = pay + size * o["pnl_var"][0], B + size * o["b"][0], rvx + size * o["rv_hedge"][0]
            cost += abs(size) * o["cost_var"][0]
            assert np.isclose(o["b"][0], arr["b"][t, i]) and np.isclose(o["pnl_var"][0], arr["pnl_var"][t, i])
            assert np.isclose(o["b"][0], o["iv0"][0] ** 2 * 70 / ov.YEAR_MINUTES)             # b: the implied variance of the window, in calendar time
        assert np.isclose(row["payoff"], pay) and np.isclose(row["B"], B) and np.isclose(row["cost"], cost) and np.isclose(row["rvx_hedge"], rvx)
        assert np.isclose(row["bI"], arr["b"][t, n]) and np.isclose(row["sum_w2b"], row["bI"] - B)
        assert row["cost"] > 0 and row["leg_n"] == arr["leg"][t].sum() and np.isclose(row["leg_share"], od.weight_share(wt[t], arr["leg"][t]))
    full = arr["leg"].all(1) & (win["status"] == "ok").to_numpy()
    assert full.any()
    s = wt * np.sqrt(arr["b"][:, :n])
    assert eq(win.loc[full, "implied_corr"], (win["B"].to_numpy() / (s.sum(1) ** 2 - (s ** 2).sum(1)))[full])
    assert 0.2 < win.loc[full, "implied_corr"].median() < 0.9


def _one_day(world, pick=None):
    """A day whose last window trades with at least ten sectors: its windows, quotes, fund quotes and weights."""
    win, arr = world["win"], world["arr"]
    good = (win["slot"] == 3).to_numpy() & (win["status"] == "ok").to_numpy() & (arr["leg"].sum(1) >= 10)
    t = np.flatnonzero(good)[len(np.flatnonzero(good)) // 2 if pick is None else pick]
    day = win["day"].iloc[t]
    rows = np.flatnonzero((win["day"] == day).to_numpy())
    q = world["w"]["quotes"]
    f = world["w"]["fut"]
    lo, hi = win["start"].iloc[rows[0]], win["end"].iloc[rows[-1]]
    return t, rows, world["windows"].iloc[rows].reset_index(drop=True), q[q["day"] == day].reset_index(drop=True), f[(f["ts"] >= lo) & (f["ts"] <= hi)].reset_index(drop=True)


def _run_day(world, rows, windows, quotes, fut):
    legs, _ = od.leg_stage(windows, quotes, fut, world["wt"][rows], SECTORS, INDEX, max_stale=0)
    return od.trade_windows(legs, windows, world["wt"][rows], SECTORS, INDEX)


def _sel(world, t, quotes, fund, end, cp=None):
    row = world["win"].iloc[t]
    k = world["legs"].set_index(["root", "day", "slot"]).loc[(fund, row["day"], row["slot"]), "strike"]
    m = (quotes["root"] == fund) & (quotes["ts"] == (row["end"] if end else row["start"])) & (quotes["expiry"] == row["expiry"]) & np.isclose(quotes["strike"], k)
    return m if cp is None else m & (quotes["cp"] == cp)


def _spread(q, m, share):
    mid = 0.5 * (q.loc[m, "bid"] + q.loc[m, "ask"])
    q.loc[m, "bid"], q.loc[m, "ask"] = mid * (1 - share / 2), mid * (1 + share / 2)


def test_leg_rules(world):
    t, rows, windows, quotes, fut = _one_day(world)
    base, barr = _run_day(world, rows, windows, quotes, fut)
    full = world["win"].iloc[rows]
    assert eq(base["B"], full["B"]) and eq(base["payoff"], full["payoff"]) and list(base["status"]) == list(full["status"])      # a day alone: the same trade
    wt, b0 = world["wt"][t], barr
    col = {f: i for i, f in enumerate(FUNDS)}
    last = len(rows) - 1

    def changed(fund, why, edit):
        q = quotes.copy()
        q = edit(q)
        win, arr = _run_day(world, rows, windows, q, fut)
        i = col[fund]
        assert arr["status"][last, i] == why and not arr["leg"][last, i] and b0["leg"][last, i]
        w2 = wt[i] ** 2
        assert win["status"].iloc[last] == "ok" and win["leg_n"].iloc[last] == base["leg_n"].iloc[last] - 1
        # the sector leaves the payoff, B and the cost alike
        assert np.isclose(win["B"].iloc[last], base["B"].iloc[last] + w2 * b0["b"][last, i])
        assert np.isclose(win["payoff"].iloc[last], base["payoff"].iloc[last] + w2 * b0["pnl_var"][last, i])
        assert np.isclose(win["cost"].iloc[last], base["cost"].iloc[last] - w2 * b0["cost_var"][last, i])
        assert eq(win["B"].iloc[:last - 1], base["B"].iloc[:last - 1])
        return win, arr

    changed("XLF", "no_quote_end", lambda q: q[~_sel(world, t, q, "XLF", True, "C")].reset_index(drop=True))
    def one_sided(q):
        q.loc[_sel(world, t, q, "XLY", True, "P"), "bid"] = np.nan
        return q
    changed("XLY", "one_sided_end", one_sided)
    def wide(fund, end, share):
        def f(q):
            _spread(q, _sel(world, t, q, fund, end), share)
            return q
        return f
    win, arr = changed("XLV", "wide_start", wide("XLV", False, 0.30))
    assert not arr["leg0"][last, col["XLV"]] and np.isclose(win["B0"].iloc[last], base["B0"].iloc[last] + wt[col["XLV"]] ** 2 * b0["b"][last, col["XLV"]])
    win, arr = changed("XLP", "wide_end", wide("XLP", True, 0.60))
    assert arr["leg0"][last, col["XLP"]] and np.isclose(win["B0"].iloc[last], base["B0"].iloc[last])                  # known only at the end
    # inside the limits the sector stays: 24% at the start, 45% at the end
    for fund, end, share in (("XLV", False, 0.24), ("XLP", True, 0.45)):
        win, arr = _run_day(world, rows, windows, wide(fund, end, share)(quotes.copy()), fut)
        assert arr["leg"][last, col[fund]] and arr["status"][last, col[fund]] == "ok"
    # the index: no trade
    q = quotes.copy()
    q.loc[_sel(world, t, q, INDEX, True, "C"), "ask"] = np.nan
    win, arr = _run_day(world, rows, windows, q, fut)
    assert win["status"].iloc[last] == "index_one_sided_end" and arr["leg"][last].sum() == base["leg_n"].iloc[last]
    win, arr = _run_day(world, rows, windows, wide(INDEX, False, 0.30)(quotes.copy()), fut)
    assert win["status"].iloc[last] == "index_wide_start"
    # two large sectors out: the leg holds less than two thirds of the weight
    q = quotes[~(_sel(world, t, quotes, "XLK", True, "C") | _sel(world, t, quotes, "XLF", True, "P"))].reset_index(drop=True)
    win, arr = _run_day(world, rows, windows, q, fut)
    assert win["status"].iloc[last] == "thin_leg" and win["leg_share"].iloc[last] < 2 / 3 and win["leg0_share"].iloc[last] > 0.9
    # no option at all on the day
    win, arr = _run_day(world, rows, windows, quotes.iloc[:0], fut)
    assert (win["status"] == "no_expiry").all() and not arr["leg"].any()
    wbad = world["wt"][rows].copy()
    wbad[last, 3] = np.nan
    legs, _ = od.leg_stage(windows, quotes, fut, world["wt"][rows], SECTORS, INDEX, max_stale=0)
    assert od.trade_windows(legs, windows, wbad, SECTORS, INDEX)[0]["status"].iloc[last] == "no_weights"


# ------------------------------------------------------------------ signals

def _trades(world, **kw):
    return od.trades_from_windows(world["win"], world["arr"], world["w"]["panel"], world["wt"], **kw)


def test_a_sample_without_a_trade_gives_an_empty_paired_table(world):
    """`s4` has no trade in its primary sample: the frozen bootstrap cannot draw from no day, the driver writes no rows."""
    trades, _, _ = _trades(world)
    pairs = [("m_true", "m_flat"), (ov.ORACLE, None)]
    full = dt.paired(trades, pairs, 50)
    assert len(full) == 2 * len(ov.STATS) and full.equals(ov.paired_table(trades, pairs, n_boot=50)) and "sharpe_gross" in dt._pmd(full)
    none = trades.assign(traded=np.where(trades["primary"].to_numpy(bool), False, trades["traded"].to_numpy(bool)))
    with pytest.raises(ValueError):
        ov.paired_table(none, pairs, n_boot=50)
    empty = dt.paired(none, pairs, 50)
    assert len(empty) == 0 and list(empty.columns) == ["model", "ref", "stat", "diff", "lo", "hi"] and dt._pmd(empty).startswith("none")
    assert len(dt.paired(none, pairs, 50, sample="rest")) == 2 * len(ov.STATS)
    m = ov.measures(none)
    assert (m["trades"] == 0).all() and m["sharpe_gross"].isna().all()


def test_signal_as_written(world):
    panel, wt, arr = world["w"]["panel"], world["wt"], world["arr"]
    trades, counts, win = _trades(world)
    B, leg = win["B"].to_numpy(), arr["leg"]
    usable = np.isfinite(B) & (win["leg_share"].to_numpy() >= 2 / 3 - 1e-9)
    f = {ov.ORACLE: od.cross_term(panel["C"], wt, leg), ov.REF: od.cross_term(panel["Cbar"], wt, leg),
         "m_corr": od.cross_term(panel["F"]["m_corr"], wt, leg), "m_corr" + od.VARONLY: od.cross_term(od.var_only(panel["F"]["m_corr"], panel["Cbar"]), wt, leg)}
    for m, fm in f.items():
        assert eq(win["f_" + m], fm)
        with np.errstate(invalid="ignore", divide="ignore"):
            x = np.where(usable & (fm > 0) & (B > 0), np.log(fm / B), np.nan)
        assert eq(win["x_" + m], x)
    assert eq(win["x_m_flat" + od.VARONLY], win["x_m_corr" + od.VARONLY])                      # the same variances: the same var-only signal
    assert not eq(win["x_m_flat"], win["x_m_corr"])
    # z by hand: the 60 earlier windows of the same slot and class, at least 20 with an x, median and 1.4826 MAD, clipped at 2
    x, z = win["x_" + ov.ORACLE].to_numpy(), win["z_" + ov.ORACLE].to_numpy()
    seen = 0
    for slot, cls in ((0, 0.0), (2, 1.0), (3, 4.0)):
        g = np.flatnonzero((win["slot"] == slot).to_numpy() & (win["cls"] == cls).to_numpy())
        for j in (10, 21, len(g) - 2, len(g) - 1):
            prev = x[g[max(0, j - 60):j]]
            prev = prev[np.isfinite(prev)]
            if len(prev) < 20 or not np.isfinite(x[g[j]]):
                assert np.isnan(z[g[j]])
                continue
            med = np.median(prev)
            s = 1.4826 * np.median(np.abs(prev - med))
            assert np.isclose(z[g[j]], np.clip((x[g[j]] - med) / s, -2, 2))
            seen += 1
    assert seen >= 5
    # per trade: units of B, net = gross - |z| cost
    t = trades[trades["traded"]]
    assert len(t) and np.allclose(t["long_b"], t["long_var"] / t["b"]) and np.allclose(t["net_b"], t["gross_b"] - t["z"].abs() * t["cost_b"])
    o = t[t["model"] == ov.ORACLE].merge(win[["day", "slot", "B", "payoff", "cost"]].rename(columns={"cost": "cost_win"}), on=["day", "slot"])
    assert np.allclose(o["b"], o["B"]) and np.allclose(o["long_b"], o["payoff"] / o["B"]) and np.allclose(o["cost_b"], o["cost_win"] / o["B"])
    assert (t["root"] == od.TRADE).all() and set(trades["model"]) == set(panel["F"]) | {m + od.VARONLY for m in panel["var_only"]} | {ov.REF, ov.ORACLE}
    assert (counts["windows"] == len(win)).all()
    # the oracle makes money before costs; the reference has no forecast in the first 20 days
    m = ov.measures(trades, sample="all")
    assert m.loc[ov.ORACLE, "mean_gross"] > 0 and m.loc[ov.ORACLE, "sharpe_gross"] > 3 and m.loc[ov.ORACLE, "rank_corr"] > 0.3
    c = counts.groupby(level="model").sum()
    assert c.loc[ov.REF, "no_forecast"] > 0 and c.loc[ov.ORACLE, "short_history"] >= 5 * 4 * 20 - 40


def test_signal_does_not_look_ahead(world):
    panel, win0 = world["w"]["panel"], world["win"]
    _, _, win = _trades(world)
    cut = 4 * 150
    rng = np.random.default_rng(5)
    p2 = {"F": {m: F.copy() for m, F in panel["F"].items()}, "C": panel["C"].copy(), "Cbar": panel["Cbar"].copy(), "var_only": panel["var_only"]}
    for a in list(p2["F"].values()) + [p2["C"], p2["Cbar"]]:
        a[cut:] *= rng.uniform(0.2, 5.0, size=(len(a) - cut, 1, 1))
    w2 = win0.copy()
    w2.loc[cut:, ["B", "B0", "bI", "payoff"]] *= 3.0
    _, _, win2 = od.trades_from_windows(w2, world["arr"], p2, world["wt"])
    for m in (ov.ORACLE, ov.REF, "m_corr", "m_flat" + od.VARONLY):
        assert eq(win2["z_" + m].iloc[:cut], win["z_" + m].iloc[:cut]) and not eq(win2["z_" + m].iloc[cut:], win["z_" + m].iloc[cut:])


def test_no_trade_when_f_or_B_is_not_positive(world):
    panel, win0 = world["w"]["panel"], world["win"]
    trades, _, win = _trades(world)
    r = int(np.flatnonzero(np.isfinite(win["z_" + ov.ORACLE].to_numpy()) & (win["skip"] == "").to_numpy())[-5])
    w2 = win0.copy()
    w2.loc[r, ["B", "B0"]] = -abs(w2.loc[r, "B"]) * 0.1
    t2, c2, win2 = od.trades_from_windows(w2, world["arr"], panel, world["wt"])
    assert win2["skip"].iloc[r] == "B_not_positive" and np.isnan(win2["x_" + ov.ORACLE].iloc[r])
    row = t2[(t2["day"] == win["day"].iloc[r]) & (t2["slot"] == win["slot"].iloc[r])]
    assert (row["reason"] == "B_not_positive").all() and not row["traded"].any()
    assert c2.groupby(level="model").sum()["B_not_positive"].eq(1).all()
    # in units of b_I with the difference as the signal the window trades
    t3, _, win3 = od.trades_from_windows(w2, world["arr"], panel, world["wt"], unit="bI", signal="diff")
    assert win3["skip"].iloc[r] == "" and np.isclose(win3["x_" + ov.ORACLE].iloc[r], (win3["f_" + ov.ORACLE].iloc[r] - w2.loc[r, "B"]) / w2.loc[r, "bI"])
    row = t3[(t3["day"] == win["day"].iloc[r]) & (t3["slot"] == win["slot"].iloc[r]) & (t3["model"] == ov.ORACLE)]
    assert row["traded"].all() and np.isclose(row["long_b"].iloc[0], w2.loc[r, "payoff"] / w2.loc[r, "bI"])
    # the log needs B > 0 whatever the unit
    assert od.trades_from_windows(w2, world["arr"], panel, world["wt"], unit="bI")[2]["skip"].iloc[r] == "B_not_positive"
    # f not positive: no trade for that signal only
    p2 = dict(panel, C=panel["C"].copy())
    d = np.diag(np.diag(p2["C"][r]))
    p2["C"][r] = 2 * d - p2["C"][r]                                                # the cross term changes sign
    t4, _, win4 = od.trades_from_windows(win0, world["arr"], p2, world["wt"])
    assert win4["f_" + ov.ORACLE].iloc[r] < 0 and win4["why_" + ov.ORACLE].iloc[r] == "f_not_positive" and win4["skip"].iloc[r] == ""
    row = t4[(t4["day"] == win["day"].iloc[r]) & (t4["slot"] == win["slot"].iloc[r])].set_index("model")
    assert row.loc[ov.ORACLE, "reason"] == "f_not_positive" and bool(row.loc["m_corr", "traded"])


def test_units_and_signals(world):
    _, _, wB = _trades(world)
    tI, _, wI = _trades(world, unit="bI")
    tD, _, wD = _trades(world, unit="bI", signal="diff")
    assert eq(wI["z_" + ov.ORACLE], wB["z_" + ov.ORACLE])                          # the unit does not touch the signal
    ok = (wI["skip"] == "").to_numpy()
    assert np.allclose(wI.loc[ok, "pnl_b"], wI.loc[ok, "payoff"] / wI.loc[ok, "bI"]) and np.allclose(wI.loc[ok, "cost_b"], wI.loc[ok, "cost"] / wI.loc[ok, "bI"])
    assert np.allclose(wB.loc[ok, "pnl_b"] * wB.loc[ok, "B"], wI.loc[ok, "pnl_b"] * wI.loc[ok, "bI"])
    usable = np.isfinite(wD["B"]) & (wD["leg_share"] >= 2 / 3 - 1e-9)
    assert eq(wD["x_" + ov.ORACLE], np.where(usable, (wD["f_" + ov.ORACLE] - wD["B"]) / wD["bI"], np.nan))
    both = ok & np.isfinite(wD["x_" + ov.ORACLE].to_numpy()) & np.isfinite(wB["x_" + ov.ORACLE].to_numpy())
    assert both.sum() > 500 and np.corrcoef(wD["x_" + ov.ORACLE][both], wB["x_" + ov.ORACLE][both])[0, 1] > 0.8
    for bad in ({"unit": "b"}, {"signal": "ratio"}, {"signal_leg": "end"}):
        with pytest.raises(ValueError):
            _trades(world, **bad)
    # without the class rule the history is the slot's
    _, _, wN = _trades(world, by_class=False)
    assert np.isfinite(wN["z_" + ov.ORACLE]).sum() > np.isfinite(wB["z_" + ov.ORACLE]).sum() and not eq(wN["z_" + ov.ORACLE], wB["z_" + ov.ORACLE])


def test_start_leg_signal_does_not_read_end_quotes(world, world_s):
    """As written the sectors of f and B are those quoted at both ends, so the signal reads the end quote; with
    signal_leg="start" it does not."""
    w, wt = world["w"], world["wt"]
    _, _, base = _trades(world)
    _, _, base_s = _trades(world_s)
    z = np.isfinite(base["z_" + ov.ORACLE].to_numpy()) & (base["slot"] == 3).to_numpy() & (world["arr"]["leg"].sum(1) >= 10)
    t = int(np.flatnonzero(z)[-3])
    q = w["quotes"]
    q2 = q[~_sel(world, t, q, "XLF", True, "C")].reset_index(drop=True)             # XLF cannot be closed at the end of window t
    legs, _ = od.leg_stage(world["windows"], q2, w["fut"], wt, SECTORS, INDEX, max_stale=0)
    win2, arr2 = od.trade_windows(legs, world["windows"], wt, SECTORS, INDEX)
    win2s, arr2s = od.trade_windows(legs, world["windows"], wt, SECTORS, INDEX, signal_leg="start")
    assert not arr2["leg"][t, SECTORS.index("XLF")] and arr2["leg0"][t, SECTORS.index("XLF")]
    _, _, both = od.trades_from_windows(win2, arr2, w["panel"], wt)
    _, _, start = od.trades_from_windows(win2s, arr2s, w["panel"], wt)
    for m in (ov.ORACLE, "m_corr", ov.REF):
        assert not np.isclose(both["x_" + m].iloc[t], base["x_" + m].iloc[t])        # as written: the signal moved with the end quote
        assert eq(start["x_" + m], base_s["x_" + m]) and eq(start["z_" + m], base_s["z_" + m])
    assert not np.isclose(start["payoff"].iloc[t], base_s["payoff"].iloc[t]) and np.isclose(start["B0"].iloc[t], base_s["B0"].iloc[t])
    assert eq(np.delete(both["x_" + ov.ORACLE].to_numpy(), t), np.delete(base["x_" + ov.ORACLE].to_numpy(), t))
    with pytest.raises(ValueError, match="made with signal_leg"):                    # the table's status belongs to its own leg rule
        od.trades_from_windows(world["win"], world["arr"], w["panel"], wt, signal_leg="start")
    with pytest.raises(ValueError):
        od.trade_windows(world["legs"], world["windows"], wt, SECTORS, INDEX, signal_leg="end")


def test_rules_of_the_note(world, world_s):
    """The A22 note: x = (f - B) / b_I on the sectors quoted at the start, the two-thirds rule on that leg, profit and
    cost per b_I, the payoff on the sectors of that leg that can be closed, the others counted."""
    w, wt, panel = world["w"], world["wt"], world["w"]["panel"]
    win0, arr0 = world_s["win"], world_s["arr"]
    assert (win0["signal_leg"] == "start").all() and eq(win0["B_signal"], win0["B0"]) and eq(world["win"]["B_signal"], world["win"]["B"])
    assert np.array_equal(win0["not_closed"], (arr0["leg0"] & ~arr0["leg"]).sum(1)) and (arr0["leg"] <= arr0["leg0"]).all()
    trades, counts, win = _trades(world_s, **ADOPTED)
    leg0 = arr0["leg0"]
    usable = np.isfinite(win["B0"].to_numpy()) & (win["leg0_share"].to_numpy() >= 2 / 3 - 1e-9)
    for m, M in ((ov.ORACLE, panel["C"]), (ov.REF, panel["Cbar"]), ("m_corr", panel["F"]["m_corr"])):
        f = od.cross_term(M, wt, leg0)
        assert eq(win["f_" + m], f) and eq(win["x_" + m], np.where(usable, (f - win["B0"]) / win["bI"], np.nan))
    ok = (win["skip"] == "").to_numpy()
    assert ok.sum() > 0.9 * len(win) and not (win["skip"] == "B_not_positive").any()
    assert np.allclose(win.loc[ok, "pnl_b"], win.loc[ok, "payoff"] / win.loc[ok, "bI"]) and np.allclose(win.loc[ok, "cost_b"], win.loc[ok, "cost"] / win.loc[ok, "bI"])
    assert np.allclose(win.loc[ok, "b"], win.loc[ok, "bI"])
    # a window whose start leg holds two thirds trades even when the sectors that can be closed hold less; as written it does not
    thin = (world["win"]["status"] == "thin_leg").to_numpy() & (win0["status"] == "ok").to_numpy()
    lost = (win0["not_closed"] > 0).to_numpy() & ok
    assert thin.sum() > 0 and (win0["leg_share"][thin] < 2 / 3).all() and lost.sum() > 20 and np.allclose(win.loc[lost, "payoff"], (arr0["pnl_var"][:, n] - np.where(arr0["leg"], wt ** 2 * arr0["pnl_var"][:, :n], 0).sum(1))[lost])
    t, rows, windows, quotes, fut = _one_day(world)
    last = len(rows) - 1
    q = quotes[~(_sel(world, t, quotes, "XLK", True, "C") | _sel(world, t, quotes, "XLF", True, "P"))].reset_index(drop=True)     # two large sectors cannot be closed
    legs, _ = od.leg_stage(windows, q, fut, wt[rows], SECTORS, INDEX, max_stale=0)
    as_written = od.trade_windows(legs, windows, wt[rows], SECTORS, INDEX)[0]
    note, arr = od.trade_windows(legs, windows, wt[rows], SECTORS, INDEX, signal_leg="start")
    assert as_written["status"].iloc[last] == "thin_leg" and note["status"].iloc[last] == "ok"
    assert note["leg_share"].iloc[last] < 2 / 3 and note["leg0_share"].iloc[last] > 0.9 and note["not_closed"].iloc[last] == 2
    i, j = SECTORS.index("XLK"), SECTORS.index("XLF")
    base = od.trade_windows(od.leg_stage(windows, quotes, fut, wt[rows], SECTORS, INDEX, max_stale=0)[0], windows, wt[rows], SECTORS, INDEX, signal_leg="start")
    add = lambda c: wt[t, i] ** 2 * base[1][c][last, i] + wt[t, j] ** 2 * base[1][c][last, j]
    assert np.isclose(note["payoff"].iloc[last], base[0]["payoff"].iloc[last] + add("pnl_var")) and np.isclose(note["B0"].iloc[last], base[0]["B0"].iloc[last])
    assert np.isclose(note["cost"].iloc[last], base[0]["cost"].iloc[last] - add("cost_var"))
    # the same two sectors without a quote at the START: the leg of the signal is thin, no trade
    q = quotes[~(_sel(world, t, quotes, "XLK", False, "C") | _sel(world, t, quotes, "XLF", False, "P"))].reset_index(drop=True)
    legs, _ = od.leg_stage(windows, q, fut, wt[rows], SECTORS, INDEX, max_stale=0)
    assert od.trade_windows(legs, windows, wt[rows], SECTORS, INDEX, signal_leg="start")[0]["status"].iloc[last] == "thin_leg"
    # no index quote at the end: the window is dropped for every signal alike
    q = quotes.copy()
    q.loc[_sel(world, t, q, INDEX, True, "C"), "ask"] = np.nan
    legs, _ = od.leg_stage(world["windows"], pd.concat([w["quotes"][w["quotes"]["day"] != world["win"]["day"].iloc[t]], q], ignore_index=True), w["fut"], wt,
                           SECTORS, INDEX, max_stale=0)
    win2, arr2 = od.trade_windows(legs, world["windows"], wt, SECTORS, INDEX, signal_leg="start")
    t2, _, w2 = od.trades_from_windows(win2, arr2, panel, wt, **ADOPTED)
    row = t2[(t2["day"] == win2["day"].iloc[t]) & (t2["slot"] == win2["slot"].iloc[t])]
    assert win2["status"].iloc[t] == "index_one_sided_end" and (row["reason"] == "index_one_sided_end").all() and len(row) == len(set(t2["model"]))
    assert np.isfinite(w2["x_" + ov.ORACLE].iloc[t])                                # its x still enters the history of later windows
    # the windows left by the class rule, from the leg alone
    ready = od.history_ready(win, usable)
    z = np.isfinite(win["z_" + ov.ORACLE].to_numpy())
    assert np.array_equal(z, ready & usable) and 0 < ready.sum() < len(win)
    m = ov.measures(trades, sample="all")
    assert m.loc[ov.ORACLE, "sharpe_gross"] > 3 and m.loc[ov.ORACLE, "rank_corr"] > 0.3


def test_trade_table_is_its_parts(world):
    w = world["w"]
    trades, counts, win, legs, arr, chosen = od.trade_table(w["windows"], w["quotes"], w["fut"], w["panel"], max_stale=0, details=True)
    t0, c0, w0 = _trades(world)
    assert len(trades) == len(t0) and eq(trades["gross_b"], t0["gross_b"]) and eq(trades["net_b"], t0["net_b"]) and list(trades["reason"]) == list(t0["reason"])
    assert counts.equals(c0) and eq(win["B"], world["win"]["B"])
    st = od.period_stats(win)
    ok = (win["status"] == "ok").to_numpy()
    assert st.loc["all", "windows"] == ok.sum() and np.isclose(st.loc["all", "B_over_bI_mean"], (win["B"] / win["bI"])[ok].mean())
    assert np.isclose(st.loc["all", "unexplained"], 1 - win.loc[ok, "wCw"].sum() / win.loc[ok, "rv_index"].sum()) and 0.005 < st.loc["all", "unexplained"] < 0.03
    assert st.loc["primary", "windows"] == (ok & win["primary"].to_numpy(bool)).sum()
    # the rows may come in any order
    perm = np.random.default_rng(0).permutation(len(w["windows"]))
    p2 = {"w": w["panel"]["w"][perm], "F": {m: F[perm] for m, F in w["panel"]["F"].items()}, "C": w["panel"]["C"][perm], "Cbar": w["panel"]["Cbar"][perm],
          "var_only": w["panel"]["var_only"]}
    t2, _ = od.trade_table(w["windows"].iloc[perm], w["quotes"], w["fut"], p2, max_stale=0)
    assert eq(t2["gross_b"], trades["gross_b"])
    lc = od.leg_counts(arr, SECTORS, INDEX)
    assert (lc.sum(axis=1) == len(win)).all() and lc.loc["XLRE", "no_expiry"] > lc.loc["XLK", "no_expiry"]


def test_payoff_identity_black_scholes():
    it = ds.identity_table(n=400).reset_index()
    one = it[it["hedge (min)"] == 1]
    far = one[one["to expiry"] == "30 days"]
    assert (far["sd_error"] < 0.01).all() and (far["error"].abs() < 0.005).all() and (far["corr"] > 0.999).all()
    hi = far[far["true / implied"] == 1.5]
    assert ((hi["payoff"] - 0.5).abs() < 0.06).all()                                # realised 1.5 times implied: the trade earns half of B
    near = one[one["to expiry"].str.startswith("2.9")]
    assert (near["sd_error"] < 0.25).all() and (near["sd_error"] > far["sd_error"].max()).all()      # gamma drifts near the expiry
    five = it[(it["hedge (min)"] == 5) & (it["to expiry"] == "30 days")]
    assert (five["sd_error_hedge_grid"] < 0.01).all() and (five["sd_error"] > 0.2).all() and (five["error"].abs() < 0.08).all()


def test_identity_check_on_quotes(world):
    """A22 note 2 (i): each leg's payoff against its realised variance less b, the trade's against the realised cross
    term less B, with no forecast and without the two-thirds rule; every number recomputed by hand from the leg table."""
    w, wt, legs, windows, win0 = world["w"], world["wt"], world["legs"], world["windows"], world["win"]
    C, N = w["panel"]["C"], len(windows)
    R = np.zeros((N, n + 1, n + 1))
    R[:, :n, :n] = np.where(np.eye(n, dtype=bool)[None], C, C / 0.95)
    R[:, n, n] = w["rv"][:, n]
    tab, by_fund = od.identity_check(legs, windows, wt, R, SECTORS, INDEX)
    samples = ["class 0", "class 1", "class 2", "class 3", "class 4", "primary", "rest", "all"]
    assert sorted(tab.index) == sorted((s, r) for s in samples for r in od.IDENTITY_ROWS) and list(by_fund.index) == [(f, s) for s in samples for f in FUNDS]
    # the index leg, by hand
    g = legs[(legs["root"] == INDEX) & (legs["status"] == "ok")].merge(windows[["day", "slot"]].assign(t=np.arange(N)), on=["day", "slot"])
    y, x, xh = g["pnl_var"] / g["b"], (R[g["t"], n, n] - g["b"]) / g["b"], (g["rv_hedge"] - g["b"]) / g["b"]
    row = tab.loc[("all", "index leg")]
    assert row["n"] == len(g) and np.isclose(row["corr"], np.corrcoef(y, x)[0, 1]) and np.isclose(row["slope"], np.polyfit(x, y, 1)[0])
    assert np.isclose(row["intercept"], np.polyfit(x, y, 1)[1]) and np.isclose(row["mean_y"], y.mean()) and np.isclose(row["rank_corr"], ov.rank_corr(x, y))
    assert np.isclose(tab.loc[("all", "index leg, hedge grid"), "corr"], np.corrcoef(y, xh)[0, 1])
    assert np.isclose(by_fund.loc[(INDEX, "all"), "corr"], row["corr"]) and by_fund.loc[(INDEX, "all"), "n"] == len(g)
    k = legs[(legs["root"] == "XLK") & (legs["status"] == "ok")].merge(windows[["day", "slot"]].assign(t=np.arange(N)), on=["day", "slot"])
    assert np.isclose(by_fund.loc[("XLK", "all"), "corr"], np.corrcoef(k["pnl_var"] / k["b"], (R[k["t"], 0, 0] - k["b"]) / k["b"])[0, 1])
    sec = legs[(legs["root"] != INDEX) & (legs["status"] == "ok")]
    assert tab.loc[("all", "sector legs"), "n"] == len(sec) and tab.loc[("primary", "index leg"), "n"] + tab.loc[("rest", "index leg"), "n"] == len(g)
    # the trade, by hand: every window with the index and one sector, whatever the weight of the leg
    arr = world["arr"]
    trade = (arr["status"][:, n] == "ok") & arr["leg"].any(1)
    own = np.where(arr["leg"], wt ** 2 * np.einsum("tii->ti", R)[:, :n], 0.0).sum(1)
    bI = win0["bI"].to_numpy()
    yt = (win0["payoff"] / bI).to_numpy()[trade]
    xt = ((np.einsum("ti,tij,tj->t", wt, R[:, :n, :n], wt) - own - win0["B"].to_numpy()) / bI)[trade]
    row = tab.loc[("all", "trade")]
    assert row["n"] == trade.sum() >= (win0["status"] == "ok").sum() and np.isclose(row["corr"], np.corrcoef(yt, xt)[0, 1]) and np.isclose(row["slope"], np.polyfit(xt, yt, 1)[0])
    assert np.isclose(tab.loc[("all", "trade, hedge grid"), "corr"], np.corrcoef(yt, ((win0["rvx_hedge"] - win0["B"]) / bI).to_numpy()[trade])[0, 1])
    # on this market the legs do what they should: the hedge-grid variance is what a leg is paid, the one-minute one less exactly
    assert tab.loc[("all", "index leg, hedge grid"), "corr"] > tab.loc[("all", "index leg"), "corr"] > 0.5
    assert tab.loc[("all", "trade, hedge grid"), "corr"] > 0.3 and 0.5 < tab.loc[("all", "index leg, hedge grid"), "slope"] < 1.5
    f = od.fit_line([1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 3.0, np.nan])
    assert f["n"] == 2 and np.isnan(f["corr"]) and np.isnan(f["slope"]) and f["mean_y"] == 1.5
    with pytest.raises(ValueError, match="one realised matrix"):
        od.identity_check(legs, windows, wt, R[:, :n, :n], SECTORS, INDEX)


# ------------------------------------------------------------------ quotes alone

def _never(name):
    def f(*a, **k):
        raise AssertionError(f"the quotes-only path reached {name}")
    return f


# what the quotes-only path must never reach: the value of an option at the end, the hedge, the payoff, signals, measures
OV_PRICING = ("trade_table", "window_table", "window_trade", "hedged_straddle", "straddle_delta", "delta", "add_signals", "position_why", "position",
              "earlier_mean", "earlier_med_mad", "log_ratio", "per_trade", "skip_counts", "measures", "measures_by", "paired_table", "daily_sums",
              "boot_stats", "sharpe", "rank_corr")
OD_PRICING = ("trade_table", "trades_from_windows", "signal_terms", "add_signals", "cross_term", "var_only", "avg_corr", "earlier_mean_matrix", "period_stats")


def test_quote_stage_has_no_payoff(world, world_s, monkeypatch):
    w = world["w"]
    for name in OV_PRICING:
        assert callable(getattr(ov, name)), name
        monkeypatch.setattr(ov, name, _never("optvar." + name))
    for name in OD_PRICING:
        assert callable(getattr(od, name)), name
        monkeypatch.setattr(od, name, _never("optdisp." + name))
    win, legs, arr, chosen = od.quote_stage(w["windows"], w["quotes"], w["fut"], w["panel"]["w"], max_stale=0)
    assert not set(win.columns) & OUTCOME and not set(legs.columns) & OUTCOME and set(arr) == {"leg", "leg0", "index0", "status", "b"}
    assert not [c for c in win.columns if c.startswith(("f_", "x_", "z_", "why_"))]
    # the same legs and statuses as the priced path, but for the reasons that need the path or the end value
    full = world["arr"]["status"]
    needs_price = np.isin(full, ["bad_iv", "no_gamma", "no_profit"])
    assert needs_price.mean() < 0.01 and (arr["status"][~needs_price] == full[~needs_price]).all()
    same = ~needs_price.any(1)
    assert np.array_equal(arr["leg"][same], world["arr"]["leg"][same]) and list(win["status"][same]) == list(world["win"]["status"][same])
    assert eq(win["leg_share"][same], world["win"]["leg_share"][same]) and chosen.equals(world["chosen"])
    # the terms of the start are those of the priced path: implied volatility, dollar gamma, b, B, the option half-spreads
    pl = world["legs"]
    assert list(legs["root"]) == list(pl["root"]) and list(legs["slot"]) == list(pl["slot"])
    for c in ("iv0", "dollar_gamma", "b", "T0", "win_years"):
        assert eq(legs[c], pl[c], 1e-10), c
    assert eq(legs["cost_opt_var"], pl["cost_opt"] / pl["dollar_gamma"], 1e-10)
    assert eq(arr["b"], world["arr"]["b"], 1e-10) and eq(win["bI"], world["win"]["bI"], 1e-10) and eq(win["B0"], world["win"]["B0"], 1e-10)
    assert eq(win["B"][same], world["win"]["B"][same], 1e-10) and eq(win["cost_opt"][same], world["win"]["cost_opt"][same], 1e-10)
    ok = (world["win"]["status"] == "ok").to_numpy()
    assert (world["win"]["cost_opt"][ok] < world["win"]["cost"][ok]).all() and (world["win"]["cost_opt"][ok] > 0).all()        # the hedges cost something too
    ws = od.quote_stage(w["windows"], w["quotes"], w["fut"], w["panel"]["w"], max_stale=0, signal_leg="start")[0]
    assert list(ws["status"][same]) == list(world_s["win"]["status"][same]) and eq(ws["B_signal"], ws["B0"])


# ------------------------------------------------------------------ the driver

MAP = {"har_matrix": "m_flat", "har_geocorr": "m_noise", "fin_riem_ar_xs": "m_corr", "r3_rob_slot": "m_corr", "r3_avg": "m_true"}


def _write_forecast(path: Path, w: dict, series: str) -> np.ndarray:
    win, panel = w["windows"], w["panel"]
    days = pd.DatetimeIndex(pd.unique(win["day"]))
    date = win["day"].dt.strftime("%Y-%m-%d").to_numpy().astype(str)
    slot = win["slot"].to_numpy()
    test = np.flatnonzero(np.repeat(np.arange(len(days)), 4) >= TRAIN)
    text = lambda c: pd.to_datetime(win[c]).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00").to_numpy().astype(str)[test]
    F = np.stack([panel["F"][MAP[m]][test] for m in dt.MODELS])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, roots=np.array(SECTORS), models=np.array(dt.MODELS), date=date[test], slot=slot[test], fold=np.zeros(len(test), int), test=test,
             start_utc=text("start"), end_utc=text("end"), all_date=date, all_slot=slot, window_minutes=70, windows_per_day=4, series=series,
             period=series[:2], w=panel["w"][test], F=F, C=panel["C"][test], all_C=panel["C"], fvar=np.einsum("mtii->mti", F),
             rvar=np.einsum("tii->ti", panel["C"][test]), all_rvar=np.einsum("tii->ti", panel["C"]))
    return test


def _write_period(d: Path, w: dict, period: str) -> np.ndarray:
    win = w["windows"]
    days = pd.DatetimeIndex(pd.unique(win["day"]))
    D, N = len(days), len(win)
    test = _write_forecast(d / "forecasts_opt" / f"{period}_tick_w70.npz", w, f"{period}_tick_w70")
    side = d / "side"
    side.mkdir(parents=True, exist_ok=True)
    order = [3, 0, 11, 1, 2, 4, 5, 6, 7, 8, 9, 10]                                 # the side files need not keep the order of the funds
    fut = w["fut"]
    cube = lambda c: np.stack([fut.loc[fut["root"] == FUNDS[i], c].to_numpy().reshape(D, 281) for i in order], 2)
    names = np.array([FUNDS[i] for i in order])
    dates = np.array(list(days.strftime("%Y-%m-%d")), dtype=str)
    np.savez(side / f"{period}_minute_quotes.npz", mid=cube("mid"), bid=cube("bid"), ask=cube("ask"), age_s=np.zeros((D, 281, 12)), minutes=np.arange(281),
             dates=dates, funds=names)
    C = w["panel"]["C"]
    eye = np.eye(n, dtype=bool)
    raw = np.where(eye[None], C, C / 0.95)
    cov = np.zeros((N, 12, 12))
    cov[:, :n, :n] = raw
    cov[:, n, n] = w["rv"][:, n]
    np.savez(side / f"{period}_cov12_w70.npz", cov=cov[:, order][:, :, order], day=np.repeat(np.arange(D), 4), slot=win["slot"].to_numpy(), dates=dates, funds=names)
    np.savez(side / f"{period}_weights.npz", w=w["panel"]["w"][::4], dates=dates, funds=np.array(SECTORS))
    out = d / "sopt_quotes" / period
    out.mkdir(parents=True, exist_ok=True)
    q = w["quotes"]
    for f in FUNDS:
        g = q[q["root"] == f]
        friday = (pd.to_datetime(g["expiry"]).dt.tz_convert(od.TZ).dt.day_of_week == 4).to_numpy()
        pd.DataFrame({"day": g["day"].dt.strftime("%Y-%m-%d").to_numpy(), "stamp": "x", "ts_utc": g["ts"].to_numpy(), "expiry": g["expiry"].to_numpy(),
                      "strike": g["strike"].to_numpy(), "cp": g["cp"].to_numpy(), "bid": g["bid"].to_numpy(), "ask": g["ask"].to_numpy(),
                      "age_min": 0.0, "sector_rank": np.where(friday, 1, 0).astype("int8")}).to_parquet(out / f"{f}_bounds.parquet", index=False)
    return test


@pytest.fixture(scope="module")
def files(world, tmp_path_factory):
    d = tmp_path_factory.mktemp("disp")
    test = _write_period(d, world["w"], "s4")
    for p in ("s1", "s2", "s3"):
        _write_forecast(d / "forecasts_opt" / f"{p}_tick_w70.npz", world["w"], f"{p}_tick_w70")
        for name in ("minute_quotes", "cov12_w70", "weights"):
            shutil.copy(d / "side" / f"s4_{name}.npz", d / "side" / f"{p}_{name}.npz")
        shutil.copytree(d / "sopt_quotes" / "s4", d / "sopt_quotes" / p)
    return d, test


def _point(monkeypatch, d):
    monkeypatch.setattr(dt, "FORECASTS", d / "forecasts_opt")
    monkeypatch.setattr(dt, "QUOTES", d / "sopt_quotes")
    monkeypatch.setattr(dt, "SIDE", d / "side")
    monkeypatch.setattr(dt, "OUT", d / "results")
    monkeypatch.setattr(dt, "KEEP", d / "keep")
    monkeypatch.setattr(dt, "FREEZE", d / "FREEZE.md")
    monkeypatch.setattr(dt, "OTHER", [])


def test_series_names_and_guard(files, monkeypatch):
    d, _ = files
    _point(monkeypatch, d)
    assert [dt.period_of(f"s{k}_tick_w70") for k in (1, 2, 3, 4)] == ["s1", "s2", "s3", "s4"]
    for bad in ("tick_w70", "hold_tick_w70", "s5_tick_w70", "s4_tick_half", "s4_tick_w70x"):
        with pytest.raises(ValueError):
            dt.period_of(bad)
        with pytest.raises(SystemExit, match="refused"):
            dt.guard(bad, None)
    h = dt.code_hash()
    assert len(h) == 64 and dt.guard("s4_tick_w70", None) == h and dt.guard("s2_tick_w70", h) == h and dt.guard("s4_tick_w70", h.upper() + " ") == h
    for series in ("s1_tick_w70", "s2_tick_w70", "s3_tick_w70"):
        with pytest.raises(SystemExit, match="not the development period"):
            dt.guard(series, None)
        with pytest.raises(SystemExit, match="not the development period"):
            dt.main(["--series", series])
        with pytest.raises(SystemExit, match="not the development period"):
            dt.main(["--series", series, "--check"])                                # the check reads forecasts: guarded as well
        with pytest.raises(SystemExit, match="does not match"):
            dt.main(["--series", series, "--frozen", "0" * 64])
        with pytest.raises(SystemExit, match="no FREEZE.md"):
            dt.main(["--series", series, "--frozen", h])                           # the right hash, but nothing has been frozen
    with pytest.raises(SystemExit, match="does not match"):
        dt.main(["--series", "s4_tick_w70", "--frozen", "0" * 64])
    with pytest.raises(SystemExit, match="refused"):
        dt.main(["--pool"])
    assert not (d / "results").exists() and not (d / "keep").exists()
    # the hash is of the four code files, in order, and of nothing else
    import hashlib
    hh = hashlib.sha256()
    for f in dt.CODE:
        hh.update(Path(f).read_bytes())
    assert hh.hexdigest() == h and [Path(f).name for f in dt.CODE] == ["optvar.py", "optdisp.py", "o_trade.py", "d_trade.py"]


def test_loader_reads_the_assumed_layout(files, world, monkeypatch, capsys):
    d, test = files
    _point(monkeypatch, d)
    w = world["w"]
    fc = dt.load_forecasts("s4_tick_w70")
    windows, info = dt.build_windows(fc)
    assert info["test_windows"] == len(test) == 4 * (DAYS - TRAIN) and info["L"] == 70 and info["K"] == 4
    ref = w["windows"].iloc[test]
    assert np.array_equal(ov._ns(windows["start"]), ov._ns(ref["start"])) and np.array_equal(ov._ns(windows["end"]), ov._ns(ref["end"]))
    assert np.array_equal(ov._ns(windows["session_end"]), ov._ns(ref["session_end"])) and list(windows["row"]) == list(test)
    panel = dt.build_panel(fc)
    assert eq(panel["Cbar"], w["panel"]["Cbar"][test]) and eq(panel["F"]["r3_avg"], w["panel"]["F"]["m_true"][test]) and panel["var_only"] == ["r3_rob_slot", "har_matrix"]
    fut = dt.load_fund_quotes("s4", windows)
    for f in ("XLK", "XLC", "SPY"):
        a = fut[fut["root"] == f].sort_values("ts")
        b = w["fut"][(w["fut"]["root"] == f) & w["fut"]["ts"].isin(a["ts"])].sort_values("ts")
        assert len(a) == 281 * (DAYS - TRAIN) == len(b) and np.allclose(a["mid"], b["mid"]) and np.allclose(a["bid"], b["bid"])
    real = dt.load_realised("s4", windows, panel["w"])
    assert np.allclose(real["rv_index"], ref["rv_index"]) and np.allclose(real["wCw"], ref["wCw"])
    q, missing = dt.load_options("s4", windows, log=lambda s: None)
    assert missing == [] and set(q["root"]) == set(FUNDS) and (q["age"] == 0).all()
    days = set(windows["day"])
    assert set(q["day"]) <= days and len(q) == (w["quotes"]["day"].dt.strftime("%Y-%m-%d").isin(days)).sum()
    # what the loader refuses
    fc_bad = dict(fc, start_utc=np.roll(fc["start_utc"], 1))
    with pytest.raises(ValueError, match="window stamps differ"):
        dt.build_windows(fc_bad)
    with pytest.raises(ValueError, match="eleven sectors"):
        dt.build_windows(dict(fc, roots=fc["roots"][::-1]))
    p = d / "sopt_quotes" / "s4" / "XLB_bounds.parquet"
    keep = p.read_bytes()
    t = pd.read_parquet(p)
    try:
        t.drop(columns=["expiry"]).to_parquet(p, index=False)
        with pytest.raises(SystemExit, match="columns .'expiry'. are missing"):
            dt.load_options("s4", windows, log=lambda s: None)
        t.assign(expiry=pd.to_datetime(t["expiry"]).dt.normalize()).to_parquet(p, index=False)       # a date at midnight is not the expiry instant
        with pytest.raises(SystemExit, match="not the expiry instant"):
            dt.load_options("s4", windows, log=lambda s: None)
        t.assign(ts_utc=t["ts_utc"] + pd.Timedelta(minutes=1)).to_parquet(p, index=False)             # stamps that are not the boundaries
        with pytest.raises(SystemExit, match="no row on a test day at a window boundary"):
            dt.load_options("s4", windows, log=lambda s: None)
        t.assign(cp=np.where(t["cp"] == "C", "call", "put")).to_parquet(p, index=False)
        with pytest.raises(SystemExit, match="must be C or P"):
            dt.load_options("s4", windows, log=lambda s: None)
        pd.concat([t, t[t["day"] == windows["day"].iloc[40]].iloc[:3]]).to_parquet(p, index=False)
        with pytest.raises(SystemExit, match="more than one row"):
            dt.load_options("s4", windows, log=lambda s: None)
        t[t["day"] != windows["day"].iloc[40]].to_parquet(p, index=False)                              # a test day of the series is not in the table
        said: list = []
        dt.load_options("s4", windows, log=said.append)                                                # said, not refused: the fund is out of the leg that day
        assert any("XLB: " in s and "test days of the series have no row" in s for s in said)
        p.unlink()
        assert dt.load_options("s4", windows, log=lambda s: None)[1] == ["XLB"]
    finally:
        p.write_bytes(keep)
    dt.main(["--series", "s4_tick_w70", "--check"])
    out = capsys.readouterr().out
    assert "12 files (not opened)" in out and "funds without one: none" in out and not (d / "results").exists()


def test_quotes_only_returns_before_any_payoff(files, world, monkeypatch):
    d, test = files
    _point(monkeypatch, d)
    for name in OV_PRICING:
        monkeypatch.setattr(ov, name, _never("optvar." + name))
    for name in OD_PRICING:
        monkeypatch.setattr(od, name, _never("optdisp." + name))
    for name in ("run", "pool", "guard", "check_freeze", "build_panel", "load_realised", "load_realised_matrices", "identity", "diagnostics", "verdicts", "report",
                 "pairs_of", "write_freeze"):
        assert callable(getattr(dt, name)), name
        monkeypatch.setattr(dt, name, _never("d_trade." + name))
    seen: dict = {}
    load = np.load

    class Watched:                                                     # an npz file, with a record of the arrays that are read
        def __init__(self, z, name):
            self.z, self.files, self.name = z, z.files, name
            seen.setdefault(name, set())
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.z.close()
        def __getitem__(self, k):
            seen[self.name].add(k)
            return self.z[k]
    monkeypatch.setattr(dt.np, "load", lambda path, *a, **k: Watched(load(path, *a, **k), Path(path).name))
    assert not (d / "FREEZE.md").exists()
    dt.main(["--series", "s2_tick_w70", "--quotes-only"])              # not the development period, no hash, nothing frozen
    monkeypatch.setattr(dt.np, "load", load)
    assert set(seen) == {"s2_tick_w70.npz", "s2_minute_quotes.npz"}                 # no realised matrix file
    assert seen["s2_tick_w70.npz"] == set(dt.STAMP_KEYS) and not seen["s2_tick_w70.npz"] & {"F", "C", "all_C", "fvar", "rvar", "all_rvar"}
    out = d / "results" / "quotes" / "s2"
    assert sorted(p.name for p in out.iterdir()) == ["QUOTES.md", "expiry_rule.csv", "funds_by_class.csv", "leg_by_class.csv", "leg_size_by_class.csv",
                                                     "legs_by_fund_status.csv", "liquidity_by_fund_primary.csv", "not_closed_by_fund.csv",
                                                     "primary_windows_by_slot_status.csv", "quotes_by_fund_primary.csv", "run.json", "windows_by_class.csv",
                                                     "windows_by_slot_status.csv"]
    assert not (d / "results" / "s2").exists() and not (d / "keep").exists()
    for p in out.glob("*.csv"):
        cols = set(pd.read_csv(p, nrows=0).columns)
        assert not cols & OUTCOME and not [c for c in cols if c.startswith(("f_", "z_", "x_", "why_", "pnl", "gross", "net", "long", "payoff", "sharpe", "rank"))], p.name
    meta = json.loads((out / "run.json").read_text())
    assert meta["mode"] == "quotes-only" and meta["period"] == "s2" and "frozen" not in meta and meta["funds_without_table"] == [] and meta["signal_leg"] == "start"
    assert "No payoff, no" in (out / "QUOTES.md").read_text()
    st = pd.read_csv(out / "windows_by_slot_status.csv", index_col=0)
    assert st.to_numpy().sum() == len(test) and (st.sum(axis=1) == DAYS - TRAIN).all() and st["ok"].sum() > 0.85 * len(test)
    lc = pd.read_csv(out / "legs_by_fund_status.csv", index_col=0)
    assert list(lc.index) == FUNDS and (lc.sum(axis=1) == len(test)).all()
    er = pd.read_csv(out / "expiry_rule.csv")
    assert er["days"].iloc[0] == DAYS - TRAIN and er["earliest_sector_expiry_not_taken"].iloc[0] > 0.5 * (DAYS - TRAIN)
    assert er["date_is_sector_rank_1"].iloc[0] == er["with_common_expiry"].iloc[0] == er["index_has_the_date"].iloc[0]
    # the tables of the leg: the same windows as the mechanics give on the market's own tables with the rules of the note
    w = world["w"]
    win, legs, arr, _ = od.quote_stage(w["windows"].iloc[test], w["quotes"], w["fut"], w["panel"]["w"][test], signal_leg="start")
    lb = pd.read_csv(out / "leg_by_class.csv", index_col=0)
    ok = (win["status"] == "ok").to_numpy()
    usable = np.isfinite(win["B0"].to_numpy()) & (win["leg0_share"].to_numpy() >= 2 / 3 - 1e-9)
    assert list(lb.index) == ["class 0", "class 1", "class 2", "class 3", "class 4", "primary", "rest", "all"]
    assert lb.loc["all", "index_closed_too"] == ok.sum() and lb.loc["all", "with_history"] == (ok & usable & od.history_ready(win, usable)).sum()
    assert lb.loc["primary", "windows"] == lb.loc["class 0", "windows"] + lb.loc["class 1", "windows"]
    assert (lb["with_history"] <= lb["index_closed_too"]).all() and (lb["index_closed_too"] <= lb["index_and_two_thirds_at_start"]).all()
    assert 0 < lb.loc["primary", "with_history"] < lb.loc["primary", "index_closed_too"] - 4 * 2 * 15       # the first twenty weeks of each class give no position
    assert np.isclose(lb.loc["all", "B_over_bI_mean"], (win["B0"] / win["bI"])[arr["index0"] & usable & win["cls"].notna().to_numpy()].mean())
    assert np.isclose(lb.loc["all", "option_cost_over_bI_median"], (win["cost_opt"] / win["bI"])[ok].median()) and lb.loc["all", "B_not_positive"] == 0
    assert 9 <= lb.loc["all", "leg_n_median"] <= 11 and lb.loc["all", "sectors_not_closed"] == win.loc[ok, "not_closed"].sum() > 0
    sz = pd.read_csv(out / "leg_size_by_class.csv", index_col=0)
    assert (sz.sum(axis=1) == lb["index_and_two_thirds_at_start"]).all()
    fb = pd.read_csv(out / "funds_by_class.csv", index_col=[0, 1])
    assert abs(fb.loc[("all", "XLK"), "spread_over_mid_start_median"] - 0.08) < 0.005 and abs(fb.loc[("all", "SPY"), "spread_over_mid_start_median"] - 0.02) < 0.002
    assert fb.loc[("all", "XLRE"), "expiry_in_table"] < 0.5 < fb.loc[("all", "XLK"), "expiry_in_table"]
    ncf = pd.read_csv(out / "not_closed_by_fund.csv")
    assert ncf.loc[ncf["sample"] == "all", "windows"].sum() == lb.loc["all", "sectors_not_closed"]


def test_run_freeze_frozen_runs_and_pool(files, world, monkeypatch, capsys):
    d, test = files
    _point(monkeypatch, d)
    w = world["w"]
    dt.main(["--series", "s4_tick_w70", "--n-boot", "100"])
    out = d / "results" / "s4"
    meta = json.loads((out / "run.json").read_text())
    assert (dt.UNIT, dt.SIGNAL, dt.SIGNAL_LEG) == ("bI", "diff", "start")                  # the A22 note
    assert meta["frozen"] is False and meta["unit"] == "bI" and meta["signal"] == "diff" and meta["signal_leg"] == "start" and meta["code_sha256"] == dt.code_hash()
    # the same trades as the mechanics give on the market's own tables
    panel = {"w": w["panel"]["w"][test], "F": {m: w["panel"]["F"][MAP[m]][test] for m in dt.MODELS}, "C": w["panel"]["C"][test],
             "Cbar": w["panel"]["Cbar"][test], "var_only": dt.VAR_ONLY}
    trades, counts = od.trade_table(w["windows"].iloc[test], w["quotes"], w["fut"], panel, unit="bI", signal="diff", signal_leg="start")
    meas = ov.measures(trades)
    got = pd.read_csv(out / "a22_measures_primary.csv", index_col=0)
    names = dt.MODELS + [m + od.VARONLY for m in dt.VAR_ONLY] + [ov.REF, ov.ORACLE]
    assert list(got.index) == names and np.allclose(got["mean_gross"], meas.loc[names, "mean_gross"]) and np.allclose(got["trades"], meas.loc[names, "trades"])
    assert got.loc[ov.ORACLE, "trades"] > 50 and got.loc[ov.ORACLE, "mean_gross"] > 0
    assert np.isclose(got.loc["fin_riem_ar_xs", "mean_gross"], got.loc["r3_rob_slot", "mean_gross"])            # the same forecast in this market
    kept = pd.read_parquet(d / "keep" / "s4" / "trades.parquet")
    assert len(kept) == len(trades) and eq(kept["net_b"], trades["net_b"])
    ps = pd.read_csv(out / "period_stats.csv", index_col=0)
    assert 0.5 < ps.loc["primary", "B_over_bI_mean"] < 1.0 and 0.005 < ps.loc["all", "unexplained"] < 0.03
    text = (out / "REPORT.md").read_text()
    assert "development run, not frozen" in text and "## Primary sample" in text and "## B, b_I and the residual" in text and "in units of b_I" in text
    pv = pd.read_csv(out / "a22_paired_primary.csv")
    assert {("r3_rob_slot", "r3_rob_slot" + od.VARONLY), ("har_matrix", "har_matrix" + od.VARONLY), ("r3_rob_slot", "har_matrix")} <= set(zip(pv["model"], pv["ref"].fillna("")))
    assert {"sharpe_gross", "rank_corr"} <= set(pv["stat"]) and len(pd.read_csv(out / "a22_paired_rest.csv")) == len(pv)
    dg = pd.read_csv(out / "diagnostics.csv", index_col=0)
    lb = pd.read_csv(out / "leg_by_class.csv", index_col=0)
    assert dg.loc["primary", "windows"] == lb.loc["primary", "index_closed_too"] and dg.loc["all", "option_cost_median"] < dg.loc["all", "cost_median"]
    assert dg.loc["all", "corr_payoff_rvx"] > 0.3 and got.loc[ov.ORACLE, "trades"] == lb.loc["primary", "with_history"]
    cp = pd.read_csv(out / "counts_by_signal_reason_primary.csv", index_col=0)
    assert cp.loc[ov.ORACLE, "traded"] == got.loc[ov.ORACLE, "trades"] and "B_not_positive" not in cp.columns and "f_not_positive" not in cp.columns
    # the identity check and the debugging run of A22 note 2: the development period only, never frozen, written apart
    h = dt.code_hash()
    for bad in (["--series", "s2_tick_w70", "--identity"], ["--series", "s4_tick_w70", "--identity", "--frozen", h],
                ["--series", "s2_tick_w70", "--debug-history", "5"], ["--series", "s4_tick_w70", "--debug-history", "5", "--frozen", h],
                ["--pool", "--frozen", h, "--debug-leg-share", "0.3"]):
        with pytest.raises(SystemExit, match="refused"):
            dt.main(bad)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    dt.main(["--series", "s4_tick_w70", "--identity"])
    idt = pd.read_csv(d / "results" / "identity" / "s4" / "identity_by_class.csv", index_col=[0, 1])
    assert sorted(set(idt.index.get_level_values("what"))) == sorted(od.IDENTITY_ROWS) and idt.loc[("all", "index leg, hedge grid"), "corr"] > 0.5
    assert "condition of the freeze" in (d / "results" / "identity" / "s4" / "IDENTITY.md").read_text()
    dt.main(["--series", "s4_tick_w70", "--debug-history", "5", "--debug-leg-share", "0.5", "--n-boot", "50"])
    dbg = d / "results" / "debug" / "s4_history5_leg0.50"
    assert (dbg / "REPORT.md").read_text().startswith("# NOT A RESULT") and json.loads((dbg / "run.json").read_text())["debug"]["min_days"] == 5
    assert pd.read_csv(dbg / "a22_measures_primary.csv", index_col=0).loc[ov.ORACLE, "trades"] > got.loc[ov.ORACLE, "trades"]
    assert (d / "keep" / "debug" / "s4_history5_leg0.50" / "trades.parquet").exists()
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before and meta["debug"] is None       # the run of the period is untouched
    # the freeze
    with pytest.raises(SystemExit, match="no FREEZE.md"):
        dt.main(["--series", "s1_tick_w70", "--frozen", h])
    with pytest.raises(SystemExit, match="no FREEZE.md"):
        dt.main(["--series", "s4_tick_w70", "--frozen", h])                           # the development period too, when it is run as frozen
    dt.main(["--freeze"])
    fz = (d / "FREEZE.md").read_text()
    assert f"{h}  FROZEN" in fz and "s3_tick_w70.npz" in fz and "s1_weights.npz" in fz and "s2_cov12_w70.npz" in fz and "sopt_quotes/s3/SPY_bounds.parquet" in fz
    with pytest.raises(SystemExit, match="exists"):
        dt.main(["--freeze"])
    for p in ("s1", "s2", "s3"):
        with pytest.raises(SystemExit, match="has not been run|refused"):
            dt.main(["--pool", "--frozen", h, "--n-boot", "100"])
        dt.main(["--series", f"{p}_tick_w70", "--frozen", h, "--n-boot", "100"])
        assert json.loads((d / "results" / p / "run.json").read_text())["frozen"] is True
    with pytest.raises(SystemExit, match="is run once"):
        dt.main(["--series", "s1_tick_w70", "--frozen", h, "--n-boot", "100"])
    dt.main(["--series", "s4_tick_w70", "--frozen", h, "--n-boot", "100"])            # the development period may be run again
    dt.main(["--pool", "--frozen", h, "--n-boot", "100"])
    v = pd.read_csv(d / "results" / "pooled" / "a22_verdicts.csv", index_col=0)
    assert list(v.index) == [4, 5, 6, 7] and set(v["verdict"]) <= {"met", "not met"} and v.loc[4, "verdict"] == "met" and v.loc[6, "verdict"] == "met"
    pooled = pd.read_csv(d / "results" / "pooled" / "a22_measures_pooled.csv", index_col=0)
    assert pooled.loc[ov.ORACLE, "trades"] == 3 * got.loc[ov.ORACLE, "trades"] and "**MET.**" in (d / "results" / "pooled" / "REPORT.md").read_text()
    pd_ = d / "results" / "pooled"
    bc = pd.read_csv(pd_ / "a22_measures_by_class_pooled.csv", index_col=[0, 1])
    assert bc.loc[(0.0, ov.ORACLE), "trades"] + bc.loc[(1.0, ov.ORACLE), "trades"] == pooled.loc[ov.ORACLE, "trades"]
    sk = pd.read_csv(pd_ / "counts_by_signal_reason_primary.csv", index_col=[0, 1])
    assert sk.loc[("pooled", ov.ORACLE), "traded"] == pooled.loc[ov.ORACLE, "trades"] == 3 * sk.loc[("s1", ov.ORACLE), "traded"]
    assert pd.read_csv(pd_ / "counts_by_signal_reason.csv", index_col=[0, 1]).loc[("pooled", ov.ORACLE), "windows"] == 3 * len(test)
    assert len(pd.read_csv(pd_ / "leg_by_class.csv")) == 3 * 8 and len(pd.read_csv(pd_ / "leg_size_by_class.csv")) == 3 * 8
    assert len(pd.read_csv(pd_ / "a22_paired_rest_pooled.csv")) == len(pv) and len(pd.read_csv(pd_ / "a22_measures_rest_by_period.csv")) == 3 * len(names)
    # an input that is not the frozen one is refused: a side file, an option table
    for f in (d / "side" / "s2_minute_quotes.npz", d / "sopt_quotes" / "s2" / "XLE_bounds.parquet"):
        keep = f.read_bytes()
        try:
            f.write_bytes(keep + b"x")
            with pytest.raises(SystemExit, match="is not the file of FREEZE.md"):
                dt.check_freeze(h, "s2_tick_w70")
        finally:
            f.write_bytes(keep)
    dt.check_freeze(h, "s2_tick_w70")
    # a forecast file that is not the frozen one is refused
    f = d / "forecasts_opt" / "s2_tick_w70.npz"
    keep = f.read_bytes()
    try:
        shutil.rmtree(d / "results" / "s2")
        _write_forecast(f, dict(w, panel=dict(w["panel"], C=w["panel"]["C"] * 1.01)), "s2_tick_w70")
        with pytest.raises(SystemExit, match="is not the file of FREEZE.md"):
            dt.main(["--series", "s2_tick_w70", "--frozen", h, "--n-boot", "100"])
    finally:
        f.write_bytes(keep)


def test_verdicts_as_written():
    names = dt.MODELS + [m + od.VARONLY for m in dt.VAR_ONLY] + [ov.REF, ov.ORACLE]
    meas = pd.DataFrame({"rank_corr": 0.05, "sharpe_gross": 1.0, "mean_net": -0.2, "sharpe_net": -3.0}, index=names)
    meas.loc[ov.ORACLE, "sharpe_gross"] = 3.4
    pairs = [("r3_rob_slot", "har_matrix"), ("r3_rob_slot", "r3_rob_slot" + od.VARONLY), ("har_matrix", "har_matrix" + od.VARONLY)]
    paired = pd.DataFrame([{"model": a, "ref": b, "stat": "sharpe_gross", "diff": 0.2, "lo": -0.5, "hi": 0.9} for a, b in pairs])
    v = dt.verdicts(meas, paired)
    assert list(v["verdict"]) == ["met", "met", "met", "met"] and "rank correlation (not part" not in v.loc[7, "figure"]
    # the A22 note: the rank-correlation difference is reported next to it and does not enter the verdict
    rc = pd.DataFrame([{"model": a, "ref": b, "stat": "rank_corr", "diff": 0.2, "lo": 0.1, "hi": 0.3} for a, b in pairs])
    v7 = dt.verdicts(meas, pd.concat([paired, rc], ignore_index=True)).loc[7]
    assert v7["verdict"] == "met" and "rank correlation (not part of the verdict)" in v7["figure"] and "+0.200 [+0.100, +0.300]" in v7["figure"]
    m2 = meas.copy()
    m2.loc[ov.ORACLE, "sharpe_gross"] = 3.0                                        # "above 3": 3.0 is not
    m2.loc["r3_avg", "rank_corr"] = 0.11
    m2.loc["har_geocorr", "mean_net"] = 0.01
    p2 = paired.copy()
    p2.loc[2, ["lo", "hi"]] = [0.1, 0.9]                                           # one interval excludes zero
    v2 = dt.verdicts(m2, p2)
    assert list(v2["verdict"]) == ["not met"] * 4 and "4 of 5" in v2.loc[5, "figure"] and "zero outside" in v2.loc[7, "figure"]
    m3 = meas.copy()
    m3.loc["r3_avg", "rank_corr"] = -0.01                                          # below the band is outside it as well
    assert dt.verdicts(m3, paired).loc[5, "verdict"] == "not met"
