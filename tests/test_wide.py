import json

import numpy as np
import pandas as pd
import pytest

from spdcov import wide
from spdcov.rcov import realized_cov, shrink_to_diagonal

TZ = "America/Chicago"


# ------------------------------------------------------------------ bars and day rules

def bars(day: str, minutes, iid: int = 1, px0: float = 100.0, step: float = 0.01, volume: int = 1) -> pd.DataFrame:
    """One-minute bars stamped 08:30 + m for m in `minutes` (m = 5 is the first session minute, 08:35)."""
    idx = pd.DatetimeIndex([pd.Timestamp(f"{day} 08:30", tz=TZ) + pd.Timedelta(minutes=int(m)) for m in minutes]).tz_convert("UTC")
    return pd.DataFrame({"instrument_id": iid, "close": px0 + step * np.arange(len(idx)), "volume": volume}, index=idx.tz_convert(TZ))


def make_tables(frames0, frames1=None):
    t0 = wide.session_table(pd.concat(frames0), *wide.SESSION, wide.LOOKBACK)
    t1 = wide.session_table(pd.concat(frames1 if frames1 is not None else [f.assign(volume=0) for f in frames0]), *wide.SESSION, wide.LOOKBACK)
    return {0: t0, 1: t1}


def test_day_rules_on_synthetic_days():
    full = np.arange(0, 285)                                             # 08:30 .. 13:14, every minute
    gap = np.r_[np.arange(0, 100), np.arange(125, 285)]                  # 25 minutes without a trade
    thin = np.arange(0, 285, 3)                                          # a trade in a third of the minutes
    days = ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"]
    flat = bars(days[3], full)
    flat.iloc[5 + 70:5 + 140, flat.columns.get_loc("close")] = flat["close"].iloc[5 + 69]   # no price change in the second 70-minute window
    frames = [bars(days[0], full), bars(days[1], gap), bars(days[2], thin), flat]
    tables = {"A": make_tables(frames)}
    weekdays = wide.weekdays_of(tables)
    assert [str(d.date()) for d in weekdays] == days
    chosen = wide.choose(tables, ["A"], weekdays)
    r = wide.day_rules(chosen, ["A"])
    assert list(r["ok"]["A"]) == [True, False, False, False]
    assert r["gap"]["A"].iloc[1] == 25 and r["activity"]["A"].iloc[2] < 0.5
    # without the flat-window rule the last day passes; that rule is what removes it
    assert list(wide.day_rules(chosen, ["A"], flat_window=0)["ok"]["A"]) == [True, False, False, True]
    arr = wide.panel_arrays(chosen, ["A"], weekdays[[0]])
    assert arr["ret"].shape == (1, 280, 1) and arr["minutes"][0] == 8 * 60 + 36
    assert np.allclose(arr["ret"][0, :, 0], np.diff(np.log(100.0 + 0.01 * np.arange(4, 285))))


def test_best_contract_takes_the_larger_session_volume():
    full = np.arange(0, 285)
    d = ["2025-03-03", "2025-03-04"]
    v0 = [bars(d[0], full, iid=1, volume=5), bars(d[1], full, iid=1, volume=1)]
    v1 = [bars(d[0], full, iid=2, volume=1, px0=200.0), bars(d[1], full, iid=2, volume=5, px0=200.0)]
    tables = {"A": make_tables(v0, v1)}
    chosen = wide.choose(tables, ["A"], wide.weekdays_of(tables))
    arr = wide.panel_arrays(chosen, ["A"], wide.weekdays_of(tables))
    assert list(arr["rank"][:, 0]) == [0, 1] and list(arr["contract"][:, 0]) == [1, 2]


def test_bar_files_follow_the_period(tmp_path):
    a, b = tmp_path / "raw" / "ohlcv-1m", tmp_path / "raw_wide" / "ohlcv-1m"
    (a / "JOB1").mkdir(parents=True)
    (b / "JOB2").mkdir(parents=True)
    for folder, months in ((a / "JOB1", ["20221001-20221031", "20221101-20221130", "20241001-20241031", "20241101-20241130"]),
                           (b / "JOB2", ["20241101-20241130", "20210208-20210228"])):
        for m in months:
            (folder / f"glbx-mdp3-{m}.ohlcv-1m.ZN.v.0.dbn.zst").write_bytes(b"x")
    dirs = (tmp_path / "raw", tmp_path / "raw_wide")
    name = lambda fs: [f.name.split(".")[0][10:] for f in fs]  # noqa: E731
    assert name(wide.bar_files("ZN", 0, "hold", dirs)) == ["20221101-20221130", "20241001-20241031"]
    assert name(wide.bar_files("ZN", 0, "dev", dirs)) == ["20241101-20241130"]       # the same month of two jobs: once
    assert name(wide.bar_files("ZN", 0, "pre", dirs)) == ["20210208-20210228", "20221001-20221031"]
    assert wide.bar_files("ZN", 1, "dev", dirs) == []
    (a / "ZN.dbn.zst").write_bytes(b"x")
    assert [f.name for f in wide.bar_files("ZN", 0, "dev", dirs)] == ["ZN.dbn.zst"]  # the streamed file, as pipeline.panel
    assert name(wide.bar_files("ZN", 0, "hold", dirs)) == ["20221101-20221130", "20241001-20241031"]


# ------------------------------------------------------------------ the universe rule

def test_nested_order_deals_the_groups_in_turn():
    groups = {"rates": ["ZT", "ZN", "ZB"], "fx": ["6S"], "energy": [], "equity": ["YM", "EMD"]}
    act = {"ZT": 0.7, "ZN": 0.99, "ZB": 0.9, "6S": 0.8, "YM": 0.95, "EMD": 0.6}
    assert wide.nested_order(groups, act) == ["ZN", "6S", "YM", "ZB", "EMD", "ZT"]
    # equal activity: the order of the candidate list decides
    assert wide.nested_order({"g": ["B", "A"]}, {"A": 0.5, "B": 0.5}) == ["B", "A"]


def rule_inputs(n_days=500, fails=None, edge=None):
    groups = {"g1": ["A", "B", "C"], "g2": ["D", "E"]}
    cands = [r for g in groups.values() for r in g]
    ok = pd.DataFrame(True, index=pd.RangeIndex(n_days), columns=cands)
    for i, (r, k) in enumerate((fails or {}).items()):
        ok.iloc[i * 60:i * 60 + k, ok.columns.get_loc(r)] = False       # disjoint blocks of failing days
    e = pd.Series({r: 1.0 for r in cands})
    for r, v in (edge or {}).items():
        e[r] = v
    act = pd.Series({"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.95, "E": 0.6})
    return groups, ok, e, act


def test_rule_r1_r2():
    groups, ok, e, act = rule_inputs(fails={"B": 24, "C": 25}, edge={"E": 0.5})
    res = wide.select_universe(ok, e, act, groups)
    assert res["order"] == ["A", "D", "B"]            # C fails on 5% of the days (not fewer), E is closed at the edges
    t = res["table"]
    assert t.loc["C", "status"] == "fails R2" and t.loc["E", "status"] == "fails R1" and t.loc["B", "status"] == "added"
    assert list(t.loc[["A", "D", "B"], "position"]) == [19, 20, 21] and res["reference_days_kept"] == 500 - 24


def test_rule_r3_removes_the_worst_until_enough_days():
    groups, ok, e, act = rule_inputs(fails={"A": 24, "B": 24, "C": 20, "D": 24, "E": 10})
    # all pass R1 and R2; together they keep 500 - 102 = 398 days, below 420: the candidate with the most failing
    # days goes first, and among equals the one later in the list (D, then B)
    res = wide.select_universe(ok, e, act, groups)
    assert res["removed_r3"] == ["D"] and res["reference_days_kept"] == 422
    res = wide.select_universe(ok, e, act, groups, min_days=440)
    assert res["removed_r3"] == ["D", "B"] and res["order"] == ["A", "E", "C"]
    assert wide.select_universe(ok, e, act, groups, min_days=300, max_added=2)["order"] == ["A", "D"]


def test_nested_sizes_and_names():
    assert wide.nested_sizes(43) == [18, 27, 36, 43] and wide.nested_sizes(36) == [18, 27, 36] and wide.nested_sizes(30) == [18, 27, 30]
    assert wide.parse("hold_wide_n36_tick_w15") == ("hold", 36, "tick_w15")
    assert wide.parse("wide_n43_daily") == ("dev", 43, "daily") and wide.parse("pre_wide_n18_tick_daily") == ("pre", 18, "tick_daily")
    assert wide.config_name("hold", 27, "tick_w70") == "hold_wide_n27_tick_w70"
    for bad in ("wide_tick_w15", "tick_w15", "wide_n36_tick_six35", "v2_wide_n36_daily"):
        with pytest.raises(KeyError):
            wide.parse(bad)


def test_names_are_routed_by_the_shared_loader():
    from spdcov import data
    assert all(n.startswith(data.WIDE_PREFIXES) for n in ("wide_n18_tick_w15", "hold_wide_n36_daily", "pre_wide_n27_tick_w70"))


# ------------------------------------------------------------------ quotes

QUOTE_DT = np.dtype([("ts_recv", "<u8"), ("ts_event", "<u8"), ("instrument_id", "<u4"), ("bid_px_00", "<i8"), ("ask_px_00", "<i8")])


def ns(day: str, hms: str) -> int:
    return pd.Timestamp(f"{day} {hms}", tz=TZ).tz_convert("UTC").tz_localize(None).value


def test_quotes_table_filters_and_the_added_paused_roots():
    # the case of tests/test_ticks.py, for a root that this module adds to the paused list (soybean oil)
    info = wide.make_info(np.array(["2025-01-15", "2025-07-15"], "datetime64[D]"), ["ES", "ZL"], np.array([[0, 0], [0, 1]]), np.array([[1, 7], [1, 9]]))
    assert info["start_ns"][0] == pd.Timestamp("2025-01-15 14:35:00").value and info["start_ns"][1] == pd.Timestamp("2025-07-15 13:35:00").value
    d = "2025-01-15"
    q = lambda hms, ev, bid, ask, iid=7: (ns(d, hms), ns(d, ev), iid, int(round(bid * 1e9)), int(round(ask * 1e9)))  # noqa: E731
    rows = [
        q("08:30:00", "07:45:00", 450.75, 437.00),        # crossed pre-open book
        q("08:30:01", "07:45:00", 449.00, 449.25),        # looks fine but nothing has traded since the reopening
        q("08:30:02", "08:30:01.5", 450.00, 450.25),
        q("08:35:00", "08:34:59", 450.25, 450.50),
        q("08:35:01", "08:35:00.5", 450.25, 450.50, 9),   # other contract
        q("08:35:02", "08:35:01.5", 450.25, 455.50),      # spread 21 ticks against a median of one
        q("08:35:03", "08:35:02.5", 450.50, 450.75),
        q("08:35:04", "08:35:03.5", 450.50, 450.75),
        q("13:15:00", "13:14:59", 451.00, 451.25),        # the last grid point is kept
        q("13:15:01", "13:15:00", 452.00, 452.25),
    ]
    a = np.array(rows, QUOTE_DT)
    a["bid_px_00"][3] = wide.UNDEF_PX                      # no bid at 08:35:00
    out = wide.quotes_table(a, "ZL", 0, info)
    assert list(out["g"]) == [2, 303, 304, 17100]
    assert np.allclose(out["mid"], [450.125, 450.625, 450.625, 451.125])
    assert out["stat_crossed"][0] == 1 and out["stat_stale"][0] == 1 and out["stat_wide"][0] == 1 and out["stat_no_quote"][0] == 1
    # the same stale row is kept for a product without a pause, and the day on the other rank is not read
    info_es = wide.make_info(info["dates"], ["ES", "ZL"], np.zeros((2, 2), int), np.full((2, 2), 7))
    assert 1 in wide.quotes_table(a, "ES", 0, info_es)["g"]
    assert len(wide.quotes_table(a, "ZL", 1, info)["g"]) == 0
    assert set(("ZC", "ZS", "ZW")) < set(wide.PAUSED) and "ZN" not in wide.PAUSED


def test_quote_files_month_rank_and_completeness(tmp_path):
    job = tmp_path / "raw_wide" / "bbo-1s" / "JOB"
    job.mkdir(parents=True)
    (tmp_path / "raw" / "bbo-1s").mkdir(parents=True)
    names = ["glbx-mdp3-20241101-20241130.bbo-1s.ZN.v.0.dbn.zst", "glbx-mdp3-20241101-20241130.bbo-1s.ZN.v.1.dbn.zst",
             "glbx-mdp3-20241001-20241031.bbo-1s.ZN.v.0.dbn.zst", "glbx-mdp3-20241101-20241130.bbo-1s.TN.v.0.dbn.zst"]
    for n in names:
        (job / n).write_bytes(b"abc")
    (job / "manifest.json").write_text(json.dumps({"files": [{"filename": names[0], "size": 3}, {"filename": names[1], "size": 99}]}))
    dirs = (tmp_path / "raw", tmp_path / "raw_wide")
    f = wide.quote_files("ZN", "dev", dirs)
    assert [(x["month"], x["rank"], x["complete"]) for x in f] == [("202411", 0, True), ("202411", 1, False)]
    assert [x["month"] for x in wide.quote_files("ZN", "hold", dirs)] == ["202410"]
    assert len(wide.quote_files("N", "dev", dirs)) == 0     # a root is not matched by the end of another root's name


def test_ffill_rows():
    x = np.array([[np.nan, 1.0, np.nan, 3.0, np.nan], [2.0, np.nan, np.nan, np.nan, 5.0]])
    assert np.allclose(wide.ffill_rows(x), [[1, 1, 1, 3, 3], [2, 2, 2, 2, 5]])


# ------------------------------------------------------------------ estimators and regularisation

def random_grid(days=3, n=5, seconds=16800, seed=0):
    rng = np.random.default_rng(seed)
    mix = rng.standard_normal((n, n)) * 0.3 + np.eye(n)
    r = rng.standard_normal((days, seconds, n)) @ mix.T * 1e-4
    return np.concatenate([np.zeros((days, 1, n)), np.cumsum(r, axis=1)], axis=1)


def test_calendar_cov_by_hand_and_in_blocks():
    g = random_grid()
    r = np.diff(g, axis=1)
    c1 = wide.calendar_cov(g, 70, 1)
    assert c1.shape == (3, 4, 5, 5)
    assert np.allclose(c1[1, 2], r[1, 2 * 4200:3 * 4200].T @ r[1, 2 * 4200:3 * 4200])
    # 30-second returns averaged over the 30 offsets, each rescaled to the window: by hand for one window
    w = r[0, :4200]
    want = np.zeros((5, 5))
    for o in range(30):
        m = (4200 - o) // 30
        agg = w[o:o + m * 30].reshape(m, 30, 5).sum(1)
        want += agg.T @ agg * (4200 / (m * 30))
    assert np.allclose(wide.calendar_cov(g, 70, 30)[0, 0], want / 30)
    assert np.allclose(wide.calendar_cov(g, 15, 15, chunk=1), wide.calendar_cov(g, 15, 15, chunk=40))
    assert wide.calendar_cov(g, 15, 15).shape == (3, 18, 5, 5)
    assert wide.main_interval(280) == 30 and wide.main_interval(70) == 30 and wide.main_interval(35) == 15 and wide.main_interval(15) == 15


def test_halves_average_to_the_plain_estimator():
    g = random_grid(seed=1)
    a, b = wide.calendar_halves(g, 35, 15)
    plain = realized_cov(np.diff(g, axis=1), 35 * 60, 15, subsample=False)
    assert a.shape == (3, 8, 5, 5) and np.allclose(0.5 * (a + b), plain)
    ret = np.diff(g[:, ::60], axis=1)
    a, b = wide.bar_halves(ret, 70)
    assert np.allclose(0.5 * (a + b), realized_cov(ret, 70))


def test_a_smaller_universe_is_the_leading_block():
    # the series of n contracts is built from the leading block of the largest universe's matrices: the same as
    # computing it from the n contracts alone, zero-variance floor and shrinkage included
    g = random_grid(days=4, n=6, seed=2)
    g[1, 900:1801, 2] = g[1, 900, 2]            # contract 2 does not move in the second 15-minute window of day 1
    full = wide.calendar_cov(g, 15, 15)
    for n in (3, 5):
        alone = wide.calendar_cov(g[:, :, :n], 15, 15)
        assert np.allclose(full[:, :, :n, :n], alone)
        s_block, i_block = wide.regularise(full[:, :, :n, :n], 0.05)
        s_alone, i_alone = wide.regularise(alone, 0.05)
        assert np.allclose(s_block, s_alone) and i_block["zero_variance_matrices"] == 1 == i_alone["zero_variance_matrices"]
        assert i_block["positive_definite"]


def test_fix_zero_variance_uses_the_assets_own_floor():
    c = np.zeros((2, 2, 2, 2))
    c[..., 0, 0] = [[4.0, 0.0], [2.0, 3.0]]
    c[..., 1, 1] = [[5.0, 6.0], [7.0, 8.0]]
    out, changed = wide.fix_zero_variance(c)
    assert out[0, 1, 0, 0] == 2.0 and out[0, 1, 1, 1] == 6.0 and changed.tolist() == [[False, True], [False, False]]
    assert c[0, 1, 0, 0] == 0.0                 # the input is not modified
    same, changed = wide.fix_zero_variance(out)
    assert same is out and not changed.any()


def test_needed_shrink_is_the_smallest_weight_of_the_grid():
    def corr2(rho):
        return np.array([[1.0, rho], [rho, 1.0]])
    # condition number of a 2 x 2 correlation matrix: (1 + rho) / (1 - rho); shrinking multiplies rho by 1 - a
    c = np.stack([corr2(0.5), corr2(0.9985)])[None]                 # (1 + .9985) / (1 - .9985) = 1332
    assert wide.corr_condition(c)[0, 1] == pytest.approx(1.9985 / 0.0015)
    assert wide.needed_shrink(c[:, :1]) == 0.0
    assert wide.needed_shrink(c) == 0.01                            # rho .9885: 173
    assert wide.needed_shrink(np.stack([corr2(1.0)])[None]) == 0.01  # singular: (2 - a) / a = 199
    assert wide.needed_shrink(c, max_cond=3.0) == 0.2               # nothing in the grid is enough: the largest
    out, info = wide.regularise(c, None)
    assert info["shrink"] == 0.01 and np.allclose(out, shrink_to_diagonal(c, 0.01)) and info["above_1000_before"] == 1
    out, info = wide.regularise(c, 0.0)                             # a constant is applied as given
    assert info["shrink"] == 0.0 and info["needed_shrink"] == 0.01 and info["above_1000_after"] == 1
    assert np.isinf(wide.corr_condition(np.diag([1.0, 0.0])[None])[0])


# ------------------------------------------------------------------ the series files

def test_series_and_panel_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(wide, "WIDE", tmp_path)
    roots = ["R0", "R1", "R2", "R3", "R4", "R5"]
    (tmp_path / "universe.json").write_text(json.dumps({"order": roots, "sizes": [3, 6]}))
    g = random_grid(days=3, n=6, seed=3)
    dates = np.array(["2023-01-03", "2023-01-04", "2023-01-05"], "datetime64[D]")
    ret = np.diff(g[:, ::60], axis=1)
    np.savez(tmp_path / "panel_hold.npz", ret=ret, dates=dates, roots=np.array(roots), minutes=8 * 60 + 36 + np.arange(280),
             rank=np.zeros((3, 6), int), contract=np.ones((3, 6), np.int64))
    np.save(tmp_path / "grid_hold.npy", g)
    wide.build_estimates("hold", 35)
    wide.build_estimates("hold", 280)
    row = wide.build_series("hold", 3, "tick_w35", 0.02)
    assert row["name"] == "hold_wide_n3_tick_w35" and row["shrink"] == 0.02 and row["positive_definite"]
    s = wide.series("hold_wide_n3_tick_w35")
    assert s.cov.shape == (24, 3, 3) and s.roots == roots[:3] and s.window == 35 and s.step == 0.25 and s.shrink == 0.02
    assert s.label == "hold_wide_n3_tick_w35" == s.name and s.per_day == 8 and np.array_equal(s.dates, dates)
    assert list(s.day[:9]) == [0] * 8 + [1] and list(s.slot[:9]) == list(range(8)) + [0]
    want = shrink_to_diagonal(wide.calendar_cov(g[:, :, :3], 35, 15), 0.02).reshape(24, 3, 3)
    assert np.allclose(s.cov, want)
    wide.build_series("hold", 6, "daily", 0.0)
    b = wide.series("hold_wide_n6_daily")
    assert b.cov.shape == (3, 6, 6) and b.step == 1 and np.allclose(b.cov, np.einsum("dti,dtj->dij", ret, ret))
    p = wide.panel("hold_wide_n3_tick_w35")
    assert p.roots == roots[:3] and p.ret.shape == (3, 280, 3) and np.array_equal(p.dates, dates) and np.array_equal(p.ret, ret[:, :, :3])
    with pytest.raises(KeyError):
        wide.panel("hold_wide_n7_tick_w35")
    assert wide.names(periods=("hold",), sizes=[3, 6], bases=("tick_w35", "daily")) == ["hold_wide_n3_tick_w35", "hold_wide_n6_daily"]
    # the shared loader gives the same objects
    from spdcov import data
    assert np.array_equal(data.standard_series("hold_wide_n3_tick_w35").cov, s.cov)
    assert data.panel_for("hold_wide_n3_tick_w35").roots == roots[:3]
