import numpy as np
import pandas as pd
import pytest

from pipeline import ticks as pt
from spdcov import rk
from spdcov.rcov import realized_cov, to_corr


# ------------------------------------------------------------------ pipeline tables

TRADE_DT = np.dtype([("ts_event", "<u8"), ("instrument_id", "<u4"), ("price", "<i8"), ("size", "<u4"), ("side", "S1")])
QUOTE_DT = np.dtype([("ts_recv", "<u8"), ("ts_event", "<u8"), ("instrument_id", "<u4"), ("bid_px_00", "<i8"), ("ask_px_00", "<i8")])


def info_two_days():
    # a winter and a summer day (different UTC offsets); ZC uses instrument 7 on day 0 (rank 0) and 9 on day 1 (rank 1)
    return pt.make_info(np.array(["2025-01-15", "2025-07-15"], "datetime64[D]"), ["ES", "ZC"],
                        np.array([[0, 0], [0, 1]]), np.array([[1, 7], [1, 9]]))


def ns(day: str, hms: str) -> int:
    return pd.Timestamp(f"{day} {hms}", tz="America/Chicago").tz_convert("UTC").tz_localize(None).value


def test_session_start_follows_daylight_saving():
    info = info_two_days()
    assert info["start_ns"][0] == pd.Timestamp("2025-01-15 14:35:00").value
    assert info["start_ns"][1] == pd.Timestamp("2025-07-15 13:35:00").value


def test_trades_table_filters_and_merges():
    info = info_two_days()
    rows = [
        (ns("2025-01-15", "08:29:59.9"), 7, 450_000_000_000, 5, b"B"),   # before 08:30: dropped
        (ns("2025-01-15", "08:30:00.5"), 7, 450_250_000_000, 5, b"N"),   # no aggressor: dropped
        (ns("2025-01-15", "08:31:00"), 7, 450_500_000_000, 2, b"B"),     # seed
        (ns("2025-01-15", "08:36:00"), 7, 451_000_000_000, 1, b"A"),
        (ns("2025-01-15", "08:36:00"), 7, 451_250_000_000, 3, b"A"),     # same timestamp: merged, last price
        (ns("2025-01-15", "09:00:00"), 9, 999_000_000_000, 1, b"B"),     # other contract: dropped
        (ns("2025-01-15", "13:15:00"), 7, 452_000_000_000, 1, b"B"),     # session end is exclusive
        (ns("2025-07-15", "09:00:00"), 7, 460_000_000_000, 1, b"B"),     # day 1 uses rank 1: dropped from rank 0
    ]
    a = np.array(rows, TRADE_DT)
    out = pt.trades_table(a, "ZC", 0, info)
    assert list(out["day"]) == [0, 0]
    assert np.allclose(out["t"], [-240.0, 60.0])
    assert np.allclose(out["px"], [450.5, 451.25])
    assert list(out["size"]) == [2, 4] and list(out["side"]) == [1, -1]
    assert out["stat_rows"][0] == 4 and out["stat_no_aggressor"][0] == 1 and out["stat_kept"][0] == 2
    b = np.array([(ns("2025-07-15", "09:00:00"), 9, 460_000_000_000, 1, b"B"),
                  (ns("2025-07-15", "09:00:01"), 7, 461_000_000_000, 1, b"B")], TRADE_DT)
    out = pt.trades_table(b, "ZC", 1, info)
    assert list(out["day"]) == [1] and np.allclose(out["px"], [460.0]) and np.allclose(out["t"], [25 * 60.0])


def test_quotes_table_filters():
    info = info_two_days()
    d = "2025-01-15"
    q = lambda hms, ev, bid, ask, iid=7: (ns(d, hms), ns(d, ev), iid, int(round(bid * 1e9)), int(round(ask * 1e9)))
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
    a["bid_px_00"][3] = pt.UNDEF_PX                        # no bid at 08:35:00
    out = pt.quotes_table(a, "ZC", 0, info)
    assert list(out["g"]) == [2, 303, 304, 17100]
    assert np.allclose(out["mid"], [450.125, 450.625, 450.625, 451.125])
    assert out["stat_crossed"][0] == 1 and out["stat_stale"][0] == 1 and out["stat_wide"][0] == 1 and out["stat_no_quote"][0] == 1
    # the same stale row is not removed for a product without a pause
    info_es = pt.make_info(info["dates"], ["ES", "ZC"], np.zeros((2, 2), int), np.full((2, 2), 7))
    assert 1 in pt.quotes_table(a, "ES", 0, info_es)["g"]


def test_ffill_rows():
    x = np.array([[np.nan, 1.0, np.nan, 3.0, np.nan], [2.0, np.nan, np.nan, np.nan, 5.0]])
    assert np.allclose(rk.ffill_rows(x), [[1, 1, 1, 3, 3], [2, 2, 2, 2, 5]])


# ------------------------------------------------------------------ refresh time


def test_refresh_sample_by_hand():
    # asset 0 trades at 1, 2, 3, 7, 9; asset 1 at 2.5, 8 (and a seed trade each before 0)
    t = np.array([-1.0, 1, 2, 3, 7, 9, -2.0, 2.5, 8])
    x = np.array([10.0, 11, 12, 13, 17, 19, 20.0, 22.5, 28])
    off = np.array([0, 6, 9])
    times, px, slow = rk.refresh_sample(t, x, off, 0.0, 10.0)
    assert np.allclose(times, [0, 2.5, 8, 10])
    assert np.allclose(px, [[10, 20], [12, 22.5], [17, 28], [19, 28]])
    assert list(slow) == [1, 1]
    # a window boundary inside the day: the price at the start is the last trade at or before it
    times, px, slow = rk.refresh_sample(t, x, off, 2.5, 7.5)
    assert np.allclose(times, [2.5, 7.5]) and np.allclose(px, [[12, 22.5], [17, 22.5]]) and len(slow) == 0


def test_refresh_windows_tile_the_day():
    sim = make_sim(days=2, n=4, noise=0.0, tick=1e-7)
    t, x, off = sim.ticks.day(0)
    whole = rk.refresh_sample(t, x, off, 0.0, 16800.0)[1]
    parts = [rk.refresh_sample(t, x, off, a, a + 4200.0)[1] for a in (0.0, 4200.0, 8400.0, 12600.0)]
    assert np.allclose(parts[0][0], whole[0]) and np.allclose(parts[-1][-1], whole[-1])
    for a, b in zip(parts[:-1], parts[1:]):
        assert np.allclose(a[-1], b[0])  # the end of one window is the start of the next


# ------------------------------------------------------------------ estimators on simulated data


def make_sigma(n, rho=0.6, vol=0.008):
    c = np.full((n, n), rho) + (1 - rho) * np.eye(n)
    v = vol * np.linspace(0.7, 1.5, n)
    return c * v[:, None] * v[None]


def make_sim(days=40, n=4, noise=2e-5, tick=2e-5, rates=None, seed=0, diurnal=0.5):
    rates = np.geomspace(2.0, 0.15, n) if rates is None else rates
    return rk.simulate_ticks(make_sigma(n), days, rates, np.full(n, noise), np.full(n, tick), seed=seed, diurnal=diurnal)


def rel_err(est, truth):
    return np.abs(est - truth).max() / np.abs(truth).max()


def test_simulation_truth():
    sim = make_sim(days=1, n=3)
    assert np.allclose(sim.true_cov(280)[0], sim.sigma)
    assert np.allclose(sim.true_cov(70).sum(0), sim.sigma)
    assert sim.true_cov(70)[0, 0, 0] > sim.true_cov(70)[2, 0, 0]  # the intraday pattern is in the truth


def test_parzen_and_kernel_algebra():
    assert np.isclose(rk.parzen(0.0), 1) and np.isclose(rk.parzen(0.5), 0.25) and rk.parzen(1.0) == 0 and rk.parzen(1.7) == 0
    assert np.isclose(rk.C0_PARZEN, 3.5134, atol=1e-4)
    rng = np.random.default_rng(0)
    r = rng.standard_normal((60, 5))
    assert np.allclose(rk.kernel_from_returns(r, 0.0), r.T @ r)
    for h in (0.5, 1.0, 3.3, 12.0, 200.0):
        k = rk.kernel_from_returns(r, h)
        assert np.allclose(k, k.T) and np.linalg.eigvalsh(k)[0] > -1e-9
    # explicit quadratic form
    h = 3.3
    w = rk.parzen((np.arange(60)[:, None] - np.arange(60)[None]) / (h + 1))
    assert np.allclose(rk.kernel_from_returns(r, h), r.T @ w @ r)
    # averaging the end points changes only the first and last return
    x = np.cumsum(rng.standard_normal((30, 3)), axis=0)
    assert np.allclose(rk.realized_kernel(x, 2.0, jitter=1), rk.kernel_from_returns(np.diff(x, axis=0), 2.0))
    assert not np.allclose(rk.realized_kernel(x, 2.0, jitter=2), rk.realized_kernel(x, 2.0, jitter=1))


def test_calendar_cov_matches_realized_cov_and_grid_is_previous_tick():
    sim = make_sim(days=3, n=3)
    g = rk.trade_grid(sim.ticks)
    assert g.shape == (3, 16801, 3)
    t, x, off = sim.ticks.day(1)
    ti, xi = t[off[1]:off[2]], x[off[1]:off[2]]
    for s in (0, 1, 777, 16800):
        assert g[1, s, 1] == xi[np.searchsorted(ti, s, "right") - 1]
    c = rk.calendar_cov(g, 70, 30)
    assert np.allclose(c, realized_cov(np.diff(g, axis=1), 4200, 30))
    a, b = rk.calendar_halves(g, 70, 30)
    full = rk.calendar_cov(g, 70, 30, subsample=False)
    assert np.allclose((a + b) / 2, full)


def test_no_noise_synchronous_limit():
    """Without noise and with fast trading the kernel, pre-averaging and calendar sampling recover the integrated
    covariance. The plain estimator on refresh times gets the variances right but its covariances stay biased
    toward zero: at a refresh time every asset but one carries a stale price."""
    sim = make_sim(days=30, n=3, noise=0.0, tick=1e-9, rates=np.array([4.0, 4.0, 4.0]))
    truth = sim.true_cov(140)
    est = rk.refresh_estimates(sim.ticks, 140, which=("rc", "rk", "pa", "pac"), h_fixed=3.0)
    for name in ("rk", "pa", "pac"):
        assert rel_err(est[name].mean(0), truth) < 0.05, name
    rc = est["rc"].mean((0, 1))
    assert np.abs(np.diagonal(rc) / np.diagonal(truth.mean(0)) - 1).max() < 0.03
    assert (to_corr(rc)[np.triu_indices(3, 1)] < 0.5).all()  # the true correlation is 0.6
    cal = rk.calendar_cov(rk.trade_grid(sim.ticks), 140, 10)
    assert rel_err(cal.mean(0), truth) < 0.05


def test_noise_bias_of_plain_rc_and_robustness_of_kernel():
    sim = make_sim(days=40, n=3, noise=1.5e-4, tick=1e-9, rates=np.array([2.0, 2.0, 2.0]))
    truth = sim.true_cov(280)[0]
    g = rk.trade_grid(sim.ticks)
    st = rk.noise_stats(sim.ticks, g)
    assert np.allclose(st["omega2"].mean(0), 1.5e-4 ** 2, rtol=0.1)   # the noise variance is recovered
    est = rk.refresh_estimates(sim.ticks, 280, which=("rc", "rk", "pa", "pac"), omega2=st["omega2"], iv=st["iv"])
    d = lambda c: np.diagonal(c.mean((0, 1))) / np.diagonal(truth)
    assert d(est["rc"]).min() > 3.0                 # 2 m omega^2 dominates the plain estimator
    assert np.abs(d(est["rk"]) - 1).max() < 0.1     # the kernel removes it
    assert np.abs(d(est["pac"]) - 1).max() < 0.1    # and so does bias-corrected pre-averaging
    assert (d(est["pa"]) - d(est["pac"])).min() > 0 # uncorrected pre-averaging keeps an upward bias
    assert est["h"].mean() > 5
    assert np.linalg.eigvalsh(est["rk"]).min() > 0


def test_epps_effect_and_hayashi_yoshida():
    """Asynchronous trading without noise: previous-tick sampling at one second biases the correlation toward
    zero, longer intervals recover it, Hayashi-Yoshida is unbiased."""
    sim = make_sim(days=60, n=2, noise=0.0, tick=1e-9, rates=np.array([0.2, 0.1]), diurnal=0.0)
    rho = 0.6
    g = rk.trade_grid(sim.ticks)
    corr = lambda c: float(to_corr(c.mean((0, 1)))[0, 1])
    c1, c300 = corr(rk.calendar_cov(g, 280, 1)), corr(rk.calendar_cov(g, 280, 300))
    assert c1 < 0.25 * rho and abs(c300 - rho) < 0.05
    hy = rk.hy_cov(sim.ticks, thin=0.0).mean((0, 1))
    assert abs(hy[0, 1] / sim.sigma[0, 1] - 1) < 0.05
    assert abs(hy[0, 0] / sim.sigma[0, 0] - 1) < 0.05   # no noise: the diagonal is the realized variance
    rt = corr(rk.refresh_cov(sim.ticks, 280))
    assert c1 < rt < 0.8 * rho                           # refresh time alone does not remove the bias
    k1 = corr(rk.refresh_estimates(sim.ticks, 280, which=("rk",), h_fixed=1.0)["rk"])
    k8 = corr(rk.refresh_estimates(sim.ticks, 280, which=("rk",), h_fixed=8.0)["rk"])
    assert rt < k1 < k8 and abs(k8 - rho) < 0.03         # the kernel removes it as the bandwidth grows
    assert abs(corr(rk.preavg_cov(sim.ticks, 280)) - rho) < 0.03


def test_hayashi_yoshida_synchronous_equals_rc():
    rng = np.random.default_rng(1)
    t = np.arange(50.0)
    xa, xb = np.cumsum(rng.standard_normal(50)), np.cumsum(rng.standard_normal(50))
    assert np.isclose(rk.hayashi_yoshida(t, xa, t, xb), (np.diff(xa) * np.diff(xb)).sum())
    # b observed only at the ends: one b return overlaps every a return
    assert np.isclose(rk.hayashi_yoshida(t, xa, t[[0, -1]], xb[[0, -1]]), (xa[-1] - xa[0]) * (xb[-1] - xb[0]))


def test_halves_are_complementary():
    sim = make_sim(days=3, n=3)
    est = rk.refresh_estimates(sim.ticks, 70, which=("rc", "rk"), h_fixed=2.0, halves=True)
    # for the plain estimator the halves are the even and the odd returns, rescaled by the number of returns
    t, x, off = sim.ticks.day(0)
    r = np.diff(rk.refresh_sample(t, x, off, 0.0, 4200.0)[1], axis=0)
    ra, rb = r[0::2], r[1::2]
    assert np.allclose(est["rc_a"][0, 0], len(r) / len(ra) * ra.T @ ra)
    assert np.allclose(est["rc_b"][0, 0], len(r) / len(rb) * rb.T @ rb)
    assert np.allclose(est["rc"][0, 0], r.T @ r)
    for name in ("rc_a", "rc_b", "rk_a", "rk_b"):
        assert np.linalg.eigvalsh(est[name]).min() > -1e-12
    assert np.allclose(est["n_refresh"].shape, (3, 4))


def test_parallel_equals_serial():
    sim = make_sim(days=6, n=3)
    a = rk.refresh_estimates(sim.ticks, 70, which=("rc", "rk"), h_fixed=2.0)
    b = rk.refresh_estimates(sim.ticks, 70, which=("rc", "rk"), h_fixed=2.0, n_jobs=2)
    assert np.allclose(a["rk"], b["rk"]) and np.array_equal(a["n_refresh"], b["n_refresh"])


def test_conditioning_and_shrink_rule():
    rng = np.random.default_rng(0)
    r = rng.standard_normal((20, 5, 6))                    # 5 returns for 6 assets: singular
    c = np.einsum("bti,btj->bij", r, r)
    assert rk.conditioning(c)["share_singular"] == 1.0
    a = rk.needed_shrink(c, max_cond=1e3)
    assert a > 0 and rk.corr_condition(rk.shrink_to_diagonal(c, a)).max() <= 1e3
    assert rk.needed_shrink(np.eye(6)[None].repeat(3, 0)) == 0.0


def test_cov_series_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    r = rng.standard_normal((4, 2, 50, 3))
    cov = np.einsum("dkti,dktj->dkij", r, r)
    dates = np.arange(4).astype("datetime64[D]")
    rk.save_cov_series("x", cov, dates, ["A", "B", "C"], 140, 0, 0.02, "rk", {"h": 2.5}, base=tmp_path)
    s = rk.load_cov_series("x", base=tmp_path)
    assert len(s) == 8 and s.per_day == 2 and s.window == 140 and s.shrink == 0.02 and s.estimator == "rk"
    assert list(s.day[:3]) == [0, 0, 1] and list(s.slot[:3]) == [0, 1, 0] and s.roots == ["A", "B", "C"]
    assert np.allclose(s.cov[3], cov[1, 1]) and s.name == "x" and s.extra["h"] == 2.5
    from spdcov.evaluate import walk_forward
    assert len(walk_forward(s, first_train_days=2, test_days=1)) == 2


def test_second_period_uses_its_own_folders():
    """SPDCOV_TICK_PERIOD=hold moves every tick table and cache to data/ticks/hold and reads the holdout panel;
    without it the paths of the first period are unchanged."""
    import os
    import subprocess
    import sys
    code = ("from pipeline import ticks; from spdcov import rk; from experiments import t_common as tc;"
            "print(ticks.TICKS.relative_to(ticks.ROOT_DIR), ticks.PANEL.name, rk.TICKS.relative_to(rk.ROOT), rk.PANEL.name,"
            " tc.TICKS.relative_to(tc.ROOT), tc.PANEL.name, tc.OUT.relative_to(tc.ROOT), tc.OUT_FIRST.relative_to(tc.ROOT),"
            " ticks.part_path('quotes', 'ES', '202301', 0).relative_to(ticks.ROOT_DIR))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k != "SPDCOV_TICK_PERIOD"}
    first = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root, env=env).stdout.split()
    assert first == ["data/ticks", "bars_1m_v2.npz", "data/ticks", "bars_1m_v2.npz", "data/ticks", "bars_1m_v2.npz",
                     "results/t_ticks", "results/t_ticks", "data/ticks/parts/quotes/ES/202301.v0.npz"]
    hold = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root,
                          env={**env, "SPDCOV_TICK_PERIOD": "hold"}).stdout.split()
    assert hold == ["data/ticks/hold", "bars_1m_hold.npz", "data/ticks/hold", "bars_1m_hold.npz", "data/ticks/hold", "bars_1m_hold.npz",
                    "results/t_ticks/hold", "results/t_ticks", "data/ticks/hold/parts/quotes/ES/202301.v0.npz"]
    bad = subprocess.run([sys.executable, "-c", "from pipeline import ticks"], capture_output=True, text=True, cwd=root,
                         env={**env, "SPDCOV_TICK_PERIOD": "other"})
    assert bad.returncode != 0
    # the third period: the same switch, one folder and one panel per name
    for period, panel in (("pre", "bars_1m_pre.npz"), ("pre17", "bars_1m_pre17.npz")):
        got = subprocess.run([sys.executable, "-c", code + "; print(rk.PREFIX, tc.PREFIX)"], capture_output=True, text=True, cwd=root,
                             env={**env, "SPDCOV_TICK_PERIOD": period}).stdout.split()
        assert got == [f"data/ticks/{period}", panel, f"data/ticks/{period}", panel, f"data/ticks/{period}", panel,
                       f"results/t_ticks/{period}", "results/t_ticks", f"data/ticks/{period}/parts/quotes/ES/202301.v0.npz",
                       f"{period}_", f"{period}_"]


def test_tick_periods_name_the_panels_of_the_series():
    """The prefix of a period's tick series leads `panel_for` to the panel the tick tables were built on."""
    from spdcov import data as sd
    assert set(sd.TICK_PERIODS) == {"", "hold", "pre", "pre17"}
    for period, (prefix, panel) in sd.TICK_PERIODS.items():
        assert sd.tick_period(period) == (period, prefix, panel, sd.ROOT / "data" / "ticks" / period)
        split = sd.split_name(prefix + "tick_w70")
        assert split == (prefix, "tick_w70")
        assert sd.PANELS["v2_" if prefix == "" else prefix] == panel
    assert sd.split_name("pre17_six35") == ("pre17_", "six35") and sd.split_name("pre_six35") == ("pre_", "six35")
    with pytest.raises(SystemExit):
        sd.tick_period("other")


def test_third_period_series_use_the_rules_of_the_first():
    """The aliases of a period are those of t04_series with the full panel renamed; 17 roots read the factors of 18."""
    import os
    import subprocess
    import sys
    code = ("from experiments import t07_holdout as t7, t04_series as t4;"
            "a = t7.alias_configs('n17');"
            "assert {k: v[1:] for k, v in a.items()} == {k: v[1:] for k, v in t4.ALIASES.items()};"
            "assert [v[0] for v in a.values()] == ['n17' if v[0] == 'n18' else v[0] for v in t4.ALIASES.values()];"
            "assert t7.alias_configs('n18') == t4.ALIASES;"
            "assert t7.full_panel(['A'] * 17) == 'n17' and t7.full_panel(['A'] * 18) == 'n18';"
            "print(t7.PREFIX)")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k != "SPDCOV_TICK_PERIOD"}
    for period in ("hold", "pre", "pre17"):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root, env={**env, "SPDCOV_TICK_PERIOD": period})
        assert out.returncode == 0, out.stderr[-500:]
        assert out.stdout.split() == [period + "_"]
