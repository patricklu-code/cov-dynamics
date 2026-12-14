"""Second period (2022-11 to 2024-11, the holdout panel): the standard tick series with the prefix hold_, built
with the rules fixed on the first period, the four-year concatenations all_tick_daily and all_tick_w70, and
descriptive checks. Nothing is chosen here: every rule is read from the code of the first period.

    export SPDCOV_TICK_PERIOD=hold
    python -m pipeline.ticks extract --kinds trades quotes --jobs 8
    python -m pipeline.ticks consolidate --kinds trades quotes
    python -m experiments.t_common --rebuild trades quotes noise
    python -m experiments.t07_holdout

Third period (the test of round three). The same script with SPDCOV_TICK_PERIOD=pre (bars_1m_pre.npz, 18 roots,
2021-02 to 2022-10; series pre_tick_*) or pre17 (bars_1m_pre17.npz, 17 roots without ETH, 2020-11 to 2022-10; series
pre17_tick_*). What differs from the run on the second period is only what cannot apply: the four-year
concatenations and the days named in the holdout request are skipped, the coverage tables compare with both
earlier periods, and on 17 roots the full panel is called n17 (its split-sample factor is the one simulated for 18
assets). Outputs go to data/ticks/<period>/ and results/t_ticks/<period>/.

Rules taken from the first period (experiments.t04_series, results/t_ticks/SUMMARY.md)
    estimator     calendar-time mid-quotes with subsampling; 30-second returns for windows of 70 minutes and more,
                  15-second returns for shorter windows (t04_series.main_for)
    days, session, contract   those of the bar panel (bars_1m_hold.npz); 08:35 to 13:15 Chicago
    cleaning      pipeline.ticks as it is (quote filters, grain rule, previous tick, a day's first quote used
                  backwards for the seconds before it)
    zero variance an asset whose mid-quote does not move inside a window gets the smallest positive variance of
                  that asset in the same series (t04_series.fix_zero_variance)
    shrinkage     hold_tick_daily 0, hold_tick_half 0, hold_tick_w70 0.05, hold_tick_six35 0.05 (the constants of
                  the bar configurations); hold_tick_w35, hold_tick_w15, hold_tick_six15: the smallest weight in
                  {0, .01, .02, .05, .1, .2} that brings every correlation condition number to 1,000 or less
                  (rk.needed_shrink), applied mechanically to this period

Outputs
    data/cov/hold_tick_{daily,half,w70,six35,w35,w15,six15}.npz, data/cov/all_tick_{daily,w70}.npz
    data/ticks/hold/est/<panel>_w<window>.npz    the matrices before regularisation, with half-sample versions
    results/t_ticks/hold/                        cov_series.csv, cov_series_regularised.json, mechanical_cases.csv,
                                                 variance_ratio.csv, noise_share.csv, coverage.csv,
                                                 coverage_by_half_year.csv, bar_check.csv, bar_flat_windows.csv,
                                                 checks.json, quote_coverage.png
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import t_common as tc
from experiments import t03_estimators as t03
from experiments import t04_series as t04
from spdcov import data as sd
from spdcov import rk
from spdcov.data import SIX

PREFIX = tc.PREFIX                 # hold_, pre_ or pre17_
FIRST_DAYS = 494
PERIOD_LABEL = {"hold": "second", "pre": "pre", "pre17": "pre17"}   # the `period` column of the tables


def full_panel(roots: list[str]) -> str:
    """Name of the panel with every root of the period: n18, or n17 for the period without ETH."""
    return f"n{len(roots)}"


def alias_configs(full: str) -> dict:
    """t04_series.ALIASES with its 18-asset panel replaced by the full panel of this period."""
    return {alias: (full if panel == "n18" else panel, w, shrink) for alias, (panel, w, shrink) in t04.ALIASES.items()}


def sim_for(full: str) -> pd.DataFrame:
    """The split-sample factors of the first-period simulation. They exist for 18 and for six assets; a full panel
    of 17 assets uses those of 18."""
    sim = pd.read_csv(tc.OUT_FIRST / "sim_estimators.csv")
    if full != "n18":
        sim = sim.assign(panel=sim.panel.replace({"n18": full}))
    return sim


def compute(panel: str, roots: list[str], window: int) -> dict:
    """The recommended estimator of the window and the one-minute bars, each with its two half-sample versions,
    and the five-minute proxy: the same calls as t03_estimators.compute."""
    idx = tc.cols(roots)
    est = t04.main_for(window)
    s = int(est.split("_")[2][:-1])
    out = {}
    ret = np.load(tc.PANEL)["ret"][:, :, idx]
    out["bar_1m"] = t03.realized_cov(ret, window)
    out["bar_1m_a"], out["bar_1m_b"] = t03.bar_halves(ret, window)
    qgrid = np.asarray(tc.quote_grid_cached()[:, :, idx])
    out[est] = rk.calendar_cov(qgrid, window, s)
    out[est + "_a"], out[est + "_b"] = rk.calendar_halves(qgrid, window, s)
    out["proxy_mid_300s"] = rk.calendar_cov(qgrid, window, 300)
    return out


def zero_variance_cases(name: str, panel: str, window: int, dates: np.ndarray, roots: list[str]) -> list[dict]:
    z = np.load(t03.EST_DIR / f"{panel}_w{window}.npz")
    v = np.diagonal(z[t04.main_for(window)], axis1=-2, axis2=-1)
    return [{"series": name, "rule": "zero variance floored at the asset's smallest positive variance of the series",
             "date": str(dates[d]), "slot": int(s), "asset": roots[a]} for d, s, a in zip(*np.nonzero(v <= 0))]


def concat_series(name: str, first: str, second: str) -> dict:
    """data/cov/<name>.npz = `first` followed by `second`, day re-indexed, dates concatenated."""
    a, b = np.load(rk.COV / f"{first}.npz"), np.load(rk.COV / f"{second}.npz")
    for key in ("window", "step", "shrink", "estimator"):
        assert str(a[key]) == str(b[key]), (name, key, a[key], b[key])
    assert list(a["roots"]) == list(b["roots"])
    dates = np.concatenate([a["dates"], b["dates"]])
    assert (np.diff(dates.astype("datetime64[D]").astype(int)) > 0).all(), "dates must increase"
    extra = {"parts": [first, second], "days": [len(a["dates"]), len(b["dates"])],
             "extra": [json.loads(str(a["extra"])), json.loads(str(b["extra"]))]}
    path = rk.COV / f"{name}.npz"
    np.savez_compressed(path, cov=np.concatenate([a["cov"], b["cov"]]), day=np.concatenate([a["day"], b["day"] + len(a["dates"])]),
                        slot=np.concatenate([a["slot"], b["slot"]]), dates=dates, roots=a["roots"], window=a["window"],
                        step=a["step"], shrink=a["shrink"], estimator=a["estimator"], extra=json.dumps(extra, default=float))
    s = sd.standard_series(name)
    w = np.linalg.eigvalsh(s.cov)
    return {"name": name, "days": len(s.dates), "matrices": len(s), "per_day": s.per_day, "shrink": s.shrink,
            "first_date": str(s.dates[0]), "last_date": str(s.dates[-1]), "positive_definite": bool((w[:, 0] > 0).all()),
            "size_mb": path.stat().st_size / 1e6}


def variance_ratio(period: str, tick_name: str, panel_path, roots: list[str]) -> pd.DataFrame:
    """Per asset: variance of the daily tick matrix over the variance of one-minute bars (sum of squared returns)."""
    z = np.load(panel_path)
    bar = (z["ret"] ** 2).sum(1)
    s = np.load(rk.COV / f"{tick_name}.npz")
    tick = np.diagonal(s["cov"], axis1=-2, axis2=-1)
    assert tick.shape == bar.shape and [str(d) for d in s["dates"]] == [str(d) for d in z["dates"]]
    return pd.DataFrame({"period": period, "root": roots, "ratio_of_means": tick.mean(0) / bar.mean(0),
                         "median_of_daily_ratios": np.median(tick / bar, axis=0),
                         "tick_vol_annual": np.sqrt(252 * tick.mean(0)), "bar_vol_annual": np.sqrt(252 * bar.mean(0))})


def coverage(period: str, ticks_dir, panel_path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per asset: how much quote and trade data there is, and how often the mid-quote does not move in a window.
    Also the same by half-year, and per asset and day (for the figure)."""
    z = np.load(panel_path)
    roots = [str(r) for r in z["roots"]]
    dates = z["dates"].astype("datetime64[D]")
    fresh = np.load(ticks_dir / "grid_quotes_fresh.npy")
    grid = np.load(ticks_dir / "grid_quotes.npy", mmap_mode="r")
    qu, tr = pd.read_csv(ticks_dir / "stats_quotes.csv"), pd.read_csv(ticks_dir / "stats_trades.csv")
    piv = lambda df, col: df.pivot(index="date", columns="root", values=col)[roots].to_numpy(float)
    q_rows, t_rows, spread = piv(qu, "kept"), piv(tr, "kept"), piv(qu, "median_spread")
    dropped = piv(qu, "crossed") + piv(qu, "wide") + piv(qu, "stale") + piv(qu, "no_quote")
    spread_bp = 1e4 * spread / np.exp(np.asarray(grid[:, 0, :]))
    still = {}
    for w in (15, 35, 70):
        k, s = 280 // w, w * 60
        g = np.stack([np.asarray(grid[:, j * s:(j + 1) * s + 1, :]) for j in range(k)], axis=1)   # (days, k, s + 1, n)
        still[w] = (g.max(2) - g.min(2)) == 0
    moves = (np.diff(np.asarray(grid[:, :18 * 900 + 1]), axis=1) != 0).reshape(len(dates), 18, 900, len(roots)).sum(2)   # mid-quote changes per 15-minute window
    half = np.array([f"{str(d)[:4]}H{1 + (int(str(d)[5:7]) > 6)}" for d in dates])
    rows, by_half = [], []
    for i, r in enumerate(roots):
        rows.append({"period": period, "root": r, "days": len(dates),
                     "fresh_share_median": float(np.median(fresh[:, i])), "fresh_share_p05": float(np.quantile(fresh[:, i], 0.05)),
                     "fresh_share_min": float(fresh[:, i].min()),
                     "quote_rows_per_day_median": float(np.median(q_rows[:, i])), "trades_per_day_median": float(np.median(t_rows[:, i])),
                     "trades_per_day_p05": float(np.quantile(t_rows[:, i], 0.05)), "spread_bp_median": float(np.nanmedian(spread_bp[:, i])),
                     "share_quotes_dropped": float(dropped[:, i].sum() / piv(qu, "rows")[:, i].sum()),
                     "mid_changes_per_15min_median": float(np.median(moves[:, :, i])), "mid_changes_per_15min_p01": float(np.quantile(moves[:, :, i], 0.01)),
                     "mid_changes_per_15min_min": int(moves[:, :, i].min()), "windows_15min_under_10_changes": int((moves[:, :, i] < 10).sum()),
                     **{f"windows_no_move_{w}min": int(still[w][:, :, i].sum()) for w in still},
                     **{f"share_no_move_{w}min": float(still[w][:, :, i].mean()) for w in still}})
        for h in sorted(set(half)):
            m = half == h
            by_half.append({"period": period, "half_year": h, "root": r, "days": int(m.sum()),
                            "fresh_share_median": float(np.median(fresh[m, i])), "trades_per_day_median": float(np.median(t_rows[m, i])),
                            "quote_rows_per_day_median": float(np.median(q_rows[m, i])), "spread_bp_median": float(np.nanmedian(spread_bp[m, i])),
                            "mid_changes_per_15min_median": float(np.median(moves[m, :, i])), "mid_changes_per_15min_min": int(moves[m, :, i].min()),
                            "windows_no_move_15min": int(still[15][m, :, i].sum()), "share_no_move_15min": float(still[15][m, :, i].mean())})
    daily = pd.DataFrame(fresh, columns=roots)
    daily.insert(0, "date", dates)
    return pd.DataFrame(rows), pd.DataFrame(by_half), daily


def grid_cases(dates: np.ndarray, roots: list[str]) -> tuple[list[dict], dict]:
    """Days on which the existing rules for missing quotes were used: no valid quote in the whole day (the
    estimator cannot be computed) and a first valid quote after the session start (used backwards)."""
    cases, late = [], {}
    for i, r in enumerate(roots):
        m = np.load(tc.TICKS / "quotes" / f"{r}.npz")["mid"]
        ok = np.isfinite(m)
        none = ~ok.any(1)
        first = np.where(none, -1, ok.argmax(1)) - rk.SEED_S          # seconds after 08:35:00 of the first valid quote
        for d in np.flatnonzero(none):
            cases.append({"series": "all", "rule": "no valid quote on the day", "date": str(dates[d]), "slot": -1, "asset": r})
        for d in np.flatnonzero(first > 0):
            cases.append({"series": "all", "rule": f"first valid quote {int(first[d])} s after the session start, used backwards",
                          "date": str(dates[d]), "slot": 0, "asset": r})
        late[r] = {"days_first_quote_after_start": int((first > 0).sum()), "max_seconds": int(first.max())}
    return cases, late


def bar_flat_windows(dates: np.ndarray, roots: list[str]) -> pd.DataFrame:
    """Every 15-minute window in which the one-minute bars of an asset do not move, with what the tick data shows
    in the same window: trades, changes of the mid-quote, and the tick-based variance."""
    z = np.load(t03.EST_DIR / f"{full_panel(roots)}_w15.npz")
    vb = np.diagonal(z["bar_1m"], axis1=-2, axis2=-1)
    vt = np.diagonal(z[t04.main_for(15)], axis1=-2, axis2=-1)
    grid = tc.quote_grid_cached()
    ticks = rk.load_ticks(roots)
    typical = np.median(vt, axis=(0, 1))
    rows = []
    for d, k, a in zip(*np.nonzero(vb <= 0)):
        g = np.asarray(grid[d, k * 900:(k + 1) * 900 + 1, a])
        t = np.asarray(ticks.t[a][ticks.start[a][d]:ticks.start[a][d + 1]])
        rows.append({"date": str(dates[d]), "slot": int(k), "asset": roots[a], "trades": int(((t > k * 900) & (t <= (k + 1) * 900)).sum()),
                     "mid_changes": int((np.diff(g) != 0).sum()), "tick_variance": float(vt[d, k, a]),
                     "tick_variance_over_asset_median": float(vt[d, k, a] / typical[a])})
    return pd.DataFrame(rows, columns=["date", "slot", "asset", "trades", "mid_changes", "tick_variance", "tick_variance_over_asset_median"])


def named_days(dates: np.ndarray, roots: list[str]) -> dict:
    """The days named in the request, as the pipeline saw them."""
    ds = [str(d) for d in dates]
    out = {"2023-07-24_in_panel": "2023-07-24" in ds}
    d, a = ds.index("2022-11-09"), roots.index("BTC")
    ret = np.load(tc.PANEL)["ret"][d, :, a]
    mid = np.diff(np.asarray(tc.quote_grid_cached()[d, ::60, a]))
    tick = np.load(rk.COV / f"{PREFIX}tick_daily.npz")["cov"][d, a, a]
    out["BTC_2022-11-09"] = {"bar_variance": float((ret ** 2).sum()), "tick_variance": float(tick), "tick_over_bar": float(tick / (ret ** 2).sum()),
                             "largest_bar_minute_returns": [float(x) for x in ret[np.argsort(-np.abs(ret))[:2]]],
                             "minute_of_largest": int(np.argmax(np.abs(ret))),
                             "mid_quote_returns_same_minutes": [float(x) for x in mid[np.argsort(-np.abs(ret))[:2]]],
                             "largest_mid_quote_minute_return": float(mid[np.argmax(np.abs(mid))])}
    return out


def bar_check(roots: list[str]) -> pd.DataFrame:
    """One-minute returns of the trade grid against the bar panel: same contract, same days?"""
    ret = np.load(tc.PANEL)["ret"]
    g = np.asarray(tc.trade_grid_cached()[:, ::60, :])
    r = np.diff(g, axis=1)
    rows = []
    for i, root in enumerate(roots):
        a, b = r[:, :, i].ravel(), ret[:, :, i].ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        rows.append({"root": root, "share_identical": float((np.abs(a[ok] - b[ok]) < 1e-9).mean()),
                     "correlation": float(np.corrcoef(a[ok], b[ok])[0, 1]), "days_without_trades": int((~np.isfinite(g[:, 0, i])).sum())})
    return pd.DataFrame(rows)


def coverage_figure(daily: list[pd.DataFrame], marks: list[tuple[str, str]]) -> None:
    """Monthly median of the daily share of session seconds with a new valid quote, all periods on one axis.
    `marks`: (date, label) of the first day of each period."""
    d = pd.concat(daily, ignore_index=True)
    m = d.set_index("date").groupby(pd.Grouper(freq="MS")).median()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    colors = {"BTC": "#e6550d", "ETH": "#08519c", "ZW": "#31a354", "ZC": "#756bb1"}
    for r in m.columns:
        if r in colors:
            ax.plot(m.index, m[r], color=colors[r], lw=1.8, label=r, zorder=3)
        else:
            ax.plot(m.index, m[r], color="0.75", lw=0.8, label="other contracts" if r == "6E" else None)
    if len(marks) == 2:   # the figure of the second period, as it was
        ax.axvline(pd.Timestamp("2024-11-01"), color="k", lw=0.8, ls="--")
        ax.text(pd.Timestamp("2024-10-20"), 0.16, "second period", ha="right", fontsize=8)
        ax.text(pd.Timestamp("2024-11-12"), 0.16, "first period", ha="left", fontsize=8)
    else:
        for day, label in marks:
            ax.axvline(pd.Timestamp(day), color="k", lw=0.8, ls="--")
            ax.text(pd.Timestamp(day) + pd.Timedelta(days=12), 0.16, label, ha="left", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("share of session seconds with a new valid quote")
    ax.set_title("Quote updates per contract, monthly median of the daily share", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=5, loc="lower right")
    fig.tight_layout()
    fig.savefig(tc.OUT / "quote_coverage.png", dpi=150)
    plt.close(fig)


def main() -> None:
    if tc.PERIOD not in PERIOD_LABEL:
        raise SystemExit(f"run with SPDCOV_TICK_PERIOD set to one of {sorted(PERIOD_LABEL)}")
    hold = tc.PERIOD == "hold"
    label = PERIOD_LABEL[tc.PERIOD]
    t0 = time.time()
    timing = {}
    tc.OUT.mkdir(parents=True, exist_ok=True)
    t03.EST_DIR.mkdir(parents=True, exist_ok=True)
    dates = np.load(tc.PANEL)["dates"]
    n_days = len(dates)
    if hold:
        assert [str(d) for d in dates] == [str(d) for d in np.load(sd.PANEL_HOLD)["dates"]] and n_days == 490
    roots = tc.roots_all()
    full = full_panel(roots)
    panels = {full: roots, "six": SIX}
    aliases = alias_configs(full)
    q = tc.quote_grid_cached()
    assert q.shape == (n_days, rk.SESSION_S + 1, len(roots))
    print(f"period '{tc.PERIOD}': {n_days} days, {len(roots)} roots, series {PREFIX}tick_*", flush=True)
    print(f"quote grid {q.shape}, NaN share {np.isnan(q).mean():.6f}", flush=True)

    # 1. the matrices
    configs = sorted({(panel, w) for panel, w, _ in aliases.values()})
    for panel, w in configs:
        np.savez(t03.EST_DIR / f"{panel}_w{w}.npz", **compute(panel, panels[panel], w))
        print(f"computed {panel} window {w} ({t04.main_for(w)}): {time.time() - t0:.0f} s", flush=True)
    timing["matrices_s"] = time.time() - t0

    # 2. the seven series, with the rules of t04_series
    rows, cases = [], []
    grid_rows, late = grid_cases(dates, roots)
    cases += grid_rows
    for alias, (panel, w, shrink) in aliases.items():
        name = PREFIX + alias
        row = t04.build(t04.main_for(w), panel, w, shrink, name, dates, panels[panel])
        row["shrink_rule"] = "needed (data-dependent rule)" if shrink is None else "constant of the bar configuration"
        rows.append(row)
        cases += zero_variance_cases(name, panel, w, dates, panels[panel])
    flagged = {r["name"]: r.pop("_flagged") for r in rows}
    df = pd.DataFrame(rows)
    for name in df.name:                                        # the shared loader, positive definiteness, the days
        s = sd.standard_series(name)
        ev = np.linalg.eigvalsh(s.cov)
        assert (ev[:, 0] > 0).all(), f"{name}: not positive definite"
        assert len(s) == s.per_day * n_days and [str(d) for d in s.dates] == [str(d) for d in dates], name
        df.loc[df.name == name, "min_eigenvalue_over_max"] = float((ev[:, 0] / ev[:, -1]).min())
    df.to_csv(tc.OUT / "cov_series.csv", index=False)
    tc.save_json("cov_series_regularised.json", {k: v for k, v in flagged.items() if v})
    cs = pd.DataFrame(cases, columns=["series", "rule", "date", "slot", "asset"])
    cs.to_csv(tc.OUT / "mechanical_cases.csv", index=False)
    timing["series_s"] = time.time() - t0 - timing["matrices_s"]
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3g}".format):
        print(df.drop(columns=["description", "panel", "needed_shrink", "per_day"]).to_string(index=False))

    # 3. four years: second period followed by the first (second period only)
    allrows = []
    if hold:
        allrows = [concat_series("all_tick_daily", "hold_tick_daily", "tick_daily"), concat_series("all_tick_w70", "hold_tick_w70", "tick_w70")]
        if sd.PANEL_ALL.exists():
            da = [str(d) for d in np.load(sd.PANEL_ALL)["dates"]]
            for r in allrows:
                r["dates_equal_bars_1m_all"] = da == [str(d) for d in np.load(rk.COV / f"{r['name']}.npz")["dates"]]
        print(pd.DataFrame(allrows).to_string(index=False), flush=True)

    # 4. checks (descriptive). The earlier periods are read for comparison: the first, and for the third period also the second.
    earlier = [("first", tc.TICKS_FIRST, sd.PANEL_V2, "tick_daily")]
    if not hold:
        earlier.insert(0, ("second", tc.TICKS_FIRST / "hold", sd.PANEL_HOLD, "hold_tick_daily"))
    roots_of = lambda path: [str(r) for r in np.load(path)["roots"]]
    vr = pd.concat([variance_ratio(label, f"{PREFIX}tick_daily", tc.PANEL, roots)]
                   + [variance_ratio(lab, tick, panel, roots_of(panel)) for lab, _, panel, tick in earlier], ignore_index=True)
    vr.to_csv(tc.OUT / "variance_ratio.csv", index=False)

    sim = sim_for(full)
    first = pd.read_csv(tc.OUT_FIRST / "estimators.csv")
    met = pd.DataFrame([r for panel, w in configs for r in t03.metrics(panel, w, sim)[0]])
    met.insert(0, "period", label)
    keep = first[first.estimator.isin(["bar_1m", "cal_mid_15s", "cal_mid_30s"])].copy()
    keep = keep[[t04.main_for(w) == e or e == "bar_1m" for w, e in zip(keep.window, keep.estimator)]]
    configs_first = sorted({(panel, w) for panel, w, _ in t04.ALIASES.values()})
    keep = keep[[(p, w) in configs_first for p, w in zip(keep.panel, keep.window)]]
    keep.insert(0, "period", "first")
    parts = [met, keep]
    hold_ns = tc.OUT_FIRST / "hold" / "noise_share.csv"
    if not hold and hold_ns.exists():
        h = pd.read_csv(hold_ns)
        parts.insert(1, h[h.period == "second"])
    ns = pd.concat(parts, ignore_index=True)
    ns.to_csv(tc.OUT / "noise_share.csv", index=False)

    cov_h, half_h, daily_h = coverage(label, tc.TICKS, tc.PANEL)
    cov_e = [coverage(lab, ticks_dir, panel) for lab, ticks_dir, panel, _ in earlier]
    cov = pd.concat([cov_h] + [c[0] for c in cov_e], ignore_index=True)
    cov.to_csv(tc.OUT / "coverage.csv", index=False)
    hh = pd.concat([half_h] + [c[1] for c in cov_e], ignore_index=True)
    hh.to_csv(tc.OUT / "coverage_by_half_year.csv", index=False)
    marks = [(str(np.load(panel)["dates"][0]), lab + " period") for lab, _, panel, _ in earlier]
    coverage_figure([daily_h] + [c[2] for c in cov_e], [(str(dates[0]), "second period" if hold else f"third period ({tc.PERIOD})")] + marks)
    bc = bar_check(roots)
    bc.to_csv(tc.OUT / "bar_check.csv", index=False)
    flat = bar_flat_windows(dates, roots)
    flat.to_csv(tc.OUT / "bar_flat_windows.csv", index=False)
    named = named_days(dates, roots) if hold else {}
    timing["checks_s"] = time.time() - t0 - timing["matrices_s"] - timing["series_s"]
    timing["total_s"] = time.time() - t0

    tc.save_json("checks.json", {
        "period": tc.PERIOD, "roots": roots, "full_panel": full,
        "days": n_days, "first_date": str(dates[0]), "last_date": str(dates[-1]),
        "quote_grid_nan_share": float(np.isnan(q).mean()), "first_quote_after_session_start": late,
        "mechanical_cases_by_rule_and_series": cs.groupby(["series", "rule"]).size().reset_index(name="n").to_dict("records") if len(cs) else [],
        "zero_variance_by_series_and_asset": (cs[cs.rule.str.startswith("zero")].groupby(["series", "asset"]).size().reset_index(name="n").to_dict("records")
                                              if len(cs) else []),
        "bar_flat_15min_windows_by_asset": flat.groupby("asset").size().to_dict(), "named_days": named,
        "all_series": allrows, "timing": timing})

    order = roots + [r for lab, _, panel, _ in earlier for r in roots_of(panel) if r not in roots]
    order = list(dict.fromkeys(order))
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.float_format", "{:.4g}".format):
        print("variance of the daily tick matrix over one-minute bars, per asset")
        print(vr.pivot(index="root", columns="period", values=["ratio_of_means", "median_of_daily_ratios"]).reindex(order).to_string())
        show = ["period", "panel", "window", "estimator", "consec_d2_s0.05", "split_d2_s0.05", "noise_share_sim_s0.05", "noise_share_additive_s0.05",
                "noise_share_half_s0.05", "noise_share_sim_s0", "noise_share_additive_s0", "noise_share_half_s0"]
        print(ns[[c for c in show if c in ns]].sort_values(["panel", "window", "estimator", "period"], ascending=[True, False, True, True]).to_string(index=False))
        print(cov.pivot(index="root", columns="period", values=["fresh_share_median", "trades_per_day_median", "quote_rows_per_day_median",
                                                                "spread_bp_median", "share_no_move_15min", "windows_no_move_70min"]).reindex(order).to_string())
        print(hh[hh.root.isin(["BTC", "ETH"])].to_string(index=False))
        print(bc.to_string(index=False))
        print("15-minute windows in which the bars of an asset do not move:", flat.groupby("asset").size().to_dict())
        print(flat.sort_values("mid_changes").head(25).to_string(index=False))
        if hold:
            print(flat[flat.asset == "ETH"][flat.date.isin(["2023-05-22", "2023-09-06", "2023-09-22"])].to_string(index=False))
            print(json.dumps(named, indent=1))
        print(cov.pivot(index="root", columns="period", values=["mid_changes_per_15min_median", "mid_changes_per_15min_p01", "mid_changes_per_15min_min",
                                                                "windows_15min_under_10_changes", "fresh_share_p05", "fresh_share_min"]).reindex(order).to_string())
        if len(cs):
            print(cs.groupby(["series", "rule", "asset"]).size().to_string())
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
