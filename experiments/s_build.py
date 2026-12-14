"""s_build: the series s1..s4 of amendment A22 (eleven sector funds) and their side files, from the one-second grids
of experiments/s_download.py, with the frozen estimator of `tick_w70`.

    py -m experiments.s_build series --period s1      # tables, day rules, matrices, the series, side files (a) (b) (d)
    py -m experiments.s_build weights                 # side file (c), after the four periods
    py -m experiments.s_build check                   # the four names load through the frozen loaders
    py -m experiments.s_build inventory               # results/s_sectors/inventory.json and inventory_tables.md
    py -m experiments.s_build place                   # staged results -> data/cov, data/eq_grid/side (FLOOR_GIB must stay free;
                                                      # else data/cov/<name>.npz is a link to the staged file)

No existing file is edited and the estimator is not written again. Called unchanged, in the order of the futures
pipeline:
    pipeline.ticks.quotes_table       the quote filter (bid > 0, ask > bid, spread <= 10 x the day's median session
                                      spread; one row per second, the last), per fund and month
    pipeline.ticks.consolidate_root   (days, 17101) tables of mid and spread from 09:30:00 New York (= 08:30 Chicago)
    spdcov.rk.quote_grid              log mid at every second 09:35:00..14:15:00, previous tick, first quote backwards
    spdcov.rk.calendar_cov(g, 70, 30) `cal_mid_30s`: 30-second returns, mean over the 30 one-second offsets
    experiments.t04_series.build      floor of zero variances, shrinkage 0.05 toward the diagonal, the file layout
                                      (spdcov.rk.save_cov_series)
New here: the equity records are put into the record layout that quotes_table reads (fields ts_recv, ts_event,
instrument_id, bid_px_00, ask_px_00). Each fund is its own "contract" (instrument id = its position + 1, rank 0) on
every day, so the contract choice of the futures does not enter; no fund is in pipeline.ticks.PAUSED, so the grain
rule does not apply; `ts_event` is set to `ts_recv` (the filter reads it only for the grain rule). Three module
attributes are set at run time, in this process only, so that the frozen functions read and write under the staging
folder: pipeline.ticks.TICKS, experiments.t04_series.EST_DIR, spdcov.rk.save_cov_series(base=...) (the last two as
experiments/r4_data_build.py does with --check-dir).

Day rules: results/s_sectors/PLAN.md section 3. Outputs: results/s_sectors/DATA.md.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import s_download as sdl
from experiments import s_periods as sp

ROOT = sp.ROOT
STAGE = sdl.STAGE
BUILD = STAGE / "build"
COV_STAGE, COV_DISK = STAGE / "cov", ROOT / "data" / "cov"
SIDE_STAGE, SIDE_DISK = STAGE / "side", ROOT / "data" / "eq_grid" / "side"
RES = ROOT / "results" / "s_sectors"
FUNDS, SECTORS = list(sp.FUNDS), list(sp.SECTORS)
NF, NS_ = len(FUNDS), len(SECTORS)
WINDOW, INTERVAL, SHRINK, EST = 70, 30, 0.05, "cal_mid_30s"
MIN_ACTIVE, MAX_GAP = 0.5, 20          # pipeline.panel: --min-active 0.5 --max-gap 20
LATE_RATIO = 2.0                       # PLAN.md: early close detected from the spreads
W_DAYS, W_MIN_DAYS = 60, 20            # A22 weights: the 60 earlier days; given from 20 on
REC = np.dtype([("ts_recv", "<u8"), ("ts_event", "<u8"), ("instrument_id", "<u4"), ("bid_px_00", "<i8"), ("ask_px_00", "<i8")])
SIDE_KINDS = ("cov12_w70", "ret5m", "minute_quotes", "diag", "weights")


def side_file(period: str, kind: str) -> Path:
    for base in (SIDE_DISK, SIDE_STAGE):
        p = base / f"{period}_{kind}.npz"
        if p.exists():
            return p
    return SIDE_STAGE / f"{period}_{kind}.npz"


def cov_file(name: str) -> Path:
    p = COV_DISK / f"{name}.npz"
    return p if p.exists() else COV_STAGE / f"{name}.npz"


def longest_gap(has: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longest run of minutes without a record per day (pipeline.panel.longest_gap) and the minute it starts at."""
    cur = np.zeros(len(has), int)
    best = np.zeros(len(has), int)
    start = np.zeros(len(has), int)
    for m in range(has.shape[1]):
        cur = (cur + 1) * ~has[:, m]
        better = cur > best
        best = np.where(better, cur, best)
        start = np.where(better, m + 1 - cur, start)
    return best, start


def clock(minute: int) -> str:
    """Minute of the session -> New York clock time."""
    t = 9 * 60 + 35 + int(minute)
    return f"{t // 60:02d}:{t % 60:02d}"


# ------------------------------------------------------------------ one period


def cmd_series(period: str, test_end: str | None = None) -> None:
    """`test_end` (a dry run of the code on the first days of a period while the download runs): only the days up to
    it, everything written under <stage>/test/ and nothing under data/ or results/."""
    global BUILD, COV_STAGE, SIDE_STAGE, RES
    if test_end:
        BUILD, COV_STAGE, SIDE_STAGE, RES = (STAGE / "test" / k for k in ("build", "cov", "side", "res"))
    t0 = time.time()
    from experiments import t04_series as t04
    from pipeline import ticks
    from spdcov import rk
    assert ticks.SESSION_S == rk.SESSION_S == 16800 and ticks.SEED_S == rk.SEED_S == 300 and ticks.GRID == 17101
    assert ticks.SESSION_START == "08:35" and not set(FUNDS) & set(ticks.PAUSED) and ticks.MAX_SPREAD_MULT == 10.0
    base = BUILD / period
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    ticks.TICKS = base / "ticks"                               # the frozen functions write their tables here
    reg = sdl.registry()
    want = sp.trading_days(*sp.PERIODS[period])
    if test_end:
        want = [d for d in want if d <= test_end]
    missing = [d for d in want if not (reg.get(d) or {}).get("verified")]
    if missing:
        raise SystemExit(f"{period}: {len(missing)} trading days are not in the registry yet ({missing[:5]} ...)")
    no_data = [d for d in want if reg[d]["records"] == 0]
    days = [d for d in want if reg[d]["records"] > 0]
    dates = np.array(days, dtype="datetime64[D]")
    n = len(days)
    rank, contract = np.zeros((n, NF), int), np.tile(np.arange(1, NF + 1), (n, 1))
    info = ticks.make_info(dates, FUNDS, rank, contract)
    assert all(int(info["start_ns"][i]) == sp.utc_ns(d, sp.SESSION[0]) for i, d in enumerate(days)), "session start"
    panel_info = base / "panel_info.npz"
    np.savez(panel_info, dates=dates, roots=np.array(FUNDS), rank=rank, contract=contract)

    # 1. the filter, per fund and month (pipeline.ticks.quotes_table), then the tables (consolidate_root)
    n_rec = 0
    for month in sorted(set(info["month"])):
        chunks = [[] for _ in FUNDS]
        for d in (x for x, m in zip(days, info["month"]) if m == month):
            g = sdl.load_grid(sdl.grid_file(d))
            assert g["symbols"] == FUNDS and str(g["date"]) == d and int(g["t0_ns"]) == sp.utc_ns(d, sp.REQUEST[0])
            c, o, b, k = sdl.grid_records(g)
            cut = np.searchsorted(c, np.arange(NF + 1))
            for i in range(NF):
                s = slice(cut[i], cut[i + 1])
                chunks[i].append((int(g["t0_ns"]) + o[s], b[s], k[s]))
        for i, root in enumerate(FUNDS):
            ts = np.concatenate([x[0] for x in chunks[i]])
            a = np.zeros(len(ts), REC)
            a["ts_recv"], a["ts_event"], a["instrument_id"] = ts, ts, i + 1
            a["bid_px_00"], a["ask_px_00"] = np.concatenate([x[1] for x in chunks[i]]), np.concatenate([x[2] for x in chunks[i]])
            n_rec += len(a)
            res = ticks.quotes_table(a, root, 0, info)
            out = ticks.part_path("quotes", root, month, 0)
            assert STAGE in out.parents
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **res)
    stats = []
    for root in FUNDS:
        r = ticks.consolidate_root("quotes", root, str(panel_info))
        if r["missing"]:
            raise SystemExit(f"{root}: parts missing {r['missing']}")
        stats.append(r["stats"])
    stats = pd.concat(stats, ignore_index=True)
    grid, fresh = rk.quote_grid(FUNDS, base=ticks.TICKS / "quotes")
    assert grid.shape == (n, rk.SESSION_S + 1, NF)
    print(f"{period}: {n} days with data, {n_rec:,} records, tables and grid in {time.time() - t0:.0f} s", flush=True)

    # 2. what the day rules read, and the quotes at each minute
    idx = rk.SEED_S + 60 * np.arange(281)
    z0 = lambda dt=float: np.zeros((n, NF), dt)
    any_q, first_s, active, gap, gap_at, late = z0(bool), z0(int), z0(), z0(int), z0(int), z0()
    spread_usd, kept_rows = z0(), z0(int)
    q_mid, q_bid, q_ask = (np.full((n, 281, NF), np.nan) for _ in range(3))
    q_age = np.zeros((n, 281, NF), np.int16)
    for i, root in enumerate(FUNDS):
        with np.load(ticks.TICKS / "quotes" / f"{root}.npz") as z:
            mid, spread = z["mid"], z["spread"]
        ok = np.isfinite(mid)
        any_q[:, i] = ok.any(1)
        first = np.where(ok.any(1), ok.argmax(1), -1)
        first_s[:, i] = np.where(first >= 0, first - rk.SEED_S, 10 ** 6)       # seconds after 09:35:00 of the first kept quote
        has = ok[:, rk.SEED_S + 1:].reshape(n, 280, 60).any(2)                 # minute m ends at 09:35 + m
        active[:, i] = has.mean(1)
        gap[:, i], gap_at[:, i] = longest_gap(has)
        kept_rows[:, i] = ok[:, rk.SEED_S:].sum(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            late[:, i] = np.nanmedian(spread[:, 12900:17101], axis=1) / np.nanmedian(spread[:, 1800:12301], axis=1)
            spread_usd[:, i] = np.nanmedian(spread[:, rk.SEED_S:], axis=1)
        m = rk.ffill_rows(mid)[:, idx]
        s = rk.ffill_rows(spread.astype(float))[:, idx]
        q_mid[:, :, i], q_bid[:, :, i], q_ask[:, :, i] = np.round(m, 4), np.round(m - s / 2, 4), np.round(m + s / 2, 4)
        pos = np.where(ok, np.arange(mid.shape[1])[None], -1)
        np.maximum.accumulate(pos, axis=1, out=pos)
        last = pos[:, idx]
        q_age[:, :, i] = np.where(last >= 0, idx[None] - last, np.where(first[:, None] >= 0, idx[None] - first[:, None], -32768))
    w = WINDOW * 60
    flat = np.stack([(grid[:, j * w:(j + 1) * w + 1].max(1) - grid[:, j * w:(j + 1) * w + 1].min(1)) == 0 for j in range(4)], axis=1)
    unchanged = (np.diff(grid, axis=1) == 0).mean(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        late_day = np.nanmedian(late, axis=1)

    # 3. the day rules (PLAN.md section 3)
    rules = {"no_quote": ~any_q, "low_activity": any_q & (active < MIN_ACTIVE), "long_gap": any_q & (gap >= MAX_GAP),
             "flat_window": any_q & flat.any(1)}
    fail = np.any(list(rules.values()), axis=0)
    detected = late_day > LATE_RATIO
    halt = np.isin(days, sp.HALT_DAYS)
    keep = ~(fail.any(1) | detected)
    kept_as_halt = halt & ~keep & any_q.all(1) & ~detected
    keep |= kept_as_halt

    def detail(j: int) -> str:
        out = []
        for i in np.flatnonzero(fail[j]):
            bits = [name for name, r in rules.items() if r[j, i]]
            out.append(f"{FUNDS[i]} {'+'.join(bits)} (minutes with a quote {active[j, i]:.2f}, longest gap {gap[j, i]} min from "
                       f"{clock(gap_at[j, i])}, flat windows {np.flatnonzero(flat[j, :, i]).tolist()})")
        if detected[j]:
            out.append(f"spread after 13:05 over before 12:55, median of funds {late_day[j]:.2f}")
        return "; ".join(out)

    left = [{"date": d, "reason": "early_close", "detail": "13:00 close, calendar list; not requested"}
            for d in sp.weekdays(*sp.PERIODS[period]) if d in sp.EARLY_CLOSES]
    left += [{"date": d, "reason": "no_data", "detail": "the request returned no record"} for d in no_data]
    for j in np.flatnonzero(~keep):
        names = [name for name, r in rules.items() if r[j].any()] + (["early_close_detected"] if detected[j] else [])
        left.append({"date": days[j], "reason": "+".join(names), "detail": detail(j)})
    left = sorted(left, key=lambda r: r["date"])
    halts = [{"date": days[j], "kept": bool(keep[j]), "kept_by_exception": bool(kept_as_halt[j]), "rules_failed": detail(j),
              "longest_gap_min": {f: int(gap[j, i]) for i, f in enumerate(FUNDS)}, "gap_from": {f: clock(gap_at[j, i]) for i, f in enumerate(FUNDS)},
              "first_quote_s_after_0935": {f: int(first_s[j, i]) for i, f in enumerate(FUNDS)},
              "minutes_with_a_quote": {f: float(active[j, i]) for i, f in enumerate(FUNDS)}} for j in np.flatnonzero(halt)]
    backwards = [{"date": days[j], "fund": FUNDS[i], "seconds": int(first_s[j, i])} for j, i in zip(*np.nonzero((first_s > 0) & any_q & keep[:, None]))]

    # 4. the series: matrices, floor, shrinkage, file (the calls of t07_holdout / r4_data_build `series`)
    kd, g = dates[keep], np.ascontiguousarray(grid[keep])
    nd = len(kd)
    assert np.isfinite(g).all()
    est_dir = base / "est"
    est_dir.mkdir()
    raw11 = rk.calendar_cov(np.ascontiguousarray(g[:, :, :NS_]), WINDOW, INTERVAL)
    np.savez(est_dir / f"n{NS_}_w{WINDOW}.npz", **{EST: raw11})
    t04.EST_DIR = est_dir
    COV_STAGE.mkdir(parents=True, exist_ok=True)
    rk.save_cov_series = functools.partial(rk.save_cov_series, base=COV_STAGE)
    name = f"{period}_tick_w70"
    row = t04.build(EST, f"n{NS_}", WINDOW, SHRINK, name, kd, SECTORS)
    flagged = row.pop("_flagged")
    s = rk.load_cov_series(name, COV_STAGE)
    ev = np.linalg.eigvalsh(s.cov)
    v0 = np.diagonal(raw11, axis1=-2, axis2=-1)
    assert (ev[:, 0] > 0).all() and len(s) == 4 * nd and s.per_day == 4 and s.roots == SECTORS and s.shrink == SHRINK
    assert [str(d) for d in s.dates] == [str(d) for d in kd] and np.array_equal(s.cov, np.swapaxes(s.cov, -1, -2))
    floored = [{"date": str(kd[d]), "slot": int(k), "fund": SECTORS[i]} for d, k, i in zip(*np.nonzero(v0 <= 0))]
    print(f"{period}: {name} {s.cov.shape}, {nd} days, floored {len(floored)}, needing regularisation {row['needing_regularisation']}, "
          f"{time.time() - t0:.0f} s", flush=True)

    # 5. side files
    SIDE_STAGE.mkdir(parents=True, exist_ok=True)
    cov12 = rk.calendar_cov(g, WINDOW, INTERVAL)
    block = float(np.abs(cov12[:, :, :NS_, :NS_] - raw11).max() / np.abs(raw11).max())
    np.savez_compressed(SIDE_STAGE / f"{period}_cov12_w70.npz", cov=cov12.reshape(nd * 4, NF, NF), day=np.repeat(np.arange(nd), 4),
                        slot=np.tile(np.arange(4), nd), dates=kd, funds=np.array(FUNDS), window=WINDOW, step=INTERVAL / 60, shrink=0.0, estimator=EST)
    ret5 = np.diff(g[:, ::300, :], axis=1)
    assert ret5.shape == (nd, 56, NF)
    np.savez_compressed(SIDE_STAGE / f"{period}_ret5m.npz", ret=ret5, dates=kd, funds=np.array(FUNDS),
                        minutes=5 * np.arange(1, 57), note="log return of the mid-quote over the five minutes ending 09:35 + minutes (New York)")
    np.savez_compressed(SIDE_STAGE / f"{period}_minute_quotes.npz", mid=q_mid[keep], bid=q_bid[keep], ask=q_ask[keep], age_s=q_age[keep],
                        dates=kd, funds=np.array(FUNDS), minutes=np.arange(281),
                        note="dollars; stamp m is 09:35:00 + m minutes New York; window k of the series is stamps 70k..70k+70; the last kept "
                             "quote at or before the stamp; age_s = seconds since that quote's stamp, negative when the day's first quote "
                             "is used backwards")
    piv = lambda col: stats.pivot(index="date", columns="root", values=col).reindex(index=dates, columns=FUNDS).to_numpy(float)
    np.savez_compressed(SIDE_STAGE / f"{period}_diag.npz", dates=dates, funds=np.array(FUNDS), keep=keep, fresh=fresh, active=active, gap=gap,
                        gap_at=gap_at, flat=flat, first_s=first_s, late=late, late_day=late_day, spread_usd=spread_usd, kept_rows=kept_rows,
                        unchanged=unchanged, open_mid=np.exp(grid[:, 0]), close_mid=np.exp(grid[:, -1]),
                        rows=piv("rows"), dropped_crossed=piv("crossed"), dropped_wide=piv("wide"), dropped_no_quote=piv("no_quote"),
                        median_spread_stats=piv("median_spread"))

    out = RES / period
    out.mkdir(parents=True, exist_ok=True)
    build = {"period": period, "series": name, "span": sp.PERIODS[period], "weekdays": len(sp.weekdays(*sp.PERIODS[period])),
             "holidays": len([d for d in sp.weekdays(*sp.PERIODS[period]) if d in sp.HOLIDAYS]), "requested": len(want), "no_data": no_data,
             "days_with_data": n, "days_kept": nd, "windows": int(len(s)), "first_kept": str(kd[0]), "last_kept": str(kd[-1]),
             "left_out": left, "left_out_by_reason": pd.Series([r["reason"] for r in left]).value_counts().to_dict() if left else {},
             "failing_days_by_fund_and_rule": {f: {name_: int(r[:, i].sum()) for name_, r in rules.items()} for i, f in enumerate(FUNDS)},
             "halt_days": halts, "first_quote_after_0935_used_backwards": backwards, "early_close_detected": [days[j] for j in np.flatnonzero(detected)],
             "floored": floored, "flagged_cond_above_1000_or_zero": flagged, "t04_row": row,
             "min_eigenvalue_over_max": float((ev[:, 0] / ev[:, -1]).min()), "records_read": int(n_rec),
             "records_kept_by_filter_in_session": int(kept_rows.sum()), "block_of_cov12_vs_series_before_shrinkage_max_rel": block,
             "grid_nan_share_all_days": float(np.isnan(grid).mean()), "seconds": round(time.time() - t0, 1),
             "frozen_functions": ["pipeline.ticks.quotes_table", "pipeline.ticks.consolidate_root", "spdcov.rk.quote_grid",
                                  "spdcov.rk.calendar_cov", "experiments.t04_series.build"]}
    (out / "build.json").write_text(json.dumps(build, indent=1, default=str))
    pd.DataFrame(left).to_csv(out / "left_out.csv", index=False)
    shutil.rmtree(ticks.TICKS)
    print(f"{period}: kept {nd} of {n} days with data ({len(left)} left out: {build['left_out_by_reason']}); done in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ weights


def cmd_weights() -> None:
    parts = {p: np.load(side_file(p, "ret5m")) for p in sp.PERIODS}
    ret = np.concatenate([parts[p]["ret"] for p in sp.PERIODS])
    dates = np.concatenate([parts[p]["dates"] for p in sp.PERIODS])
    assert (np.diff(dates.astype("datetime64[D]").astype(int)) > 0).all()
    t_all = len(dates)
    wts, r2, used = np.full((t_all, NS_), np.nan), np.full(t_all, np.nan), np.zeros(t_all, int)
    for t in range(t_all):
        k = min(W_DAYS, t)
        used[t] = k
        if k < W_MIN_DAYS:
            continue
        x = ret[t - k:t, :, :NS_].reshape(-1, NS_)
        y = ret[t - k:t, :, NS_].reshape(-1)
        b = np.linalg.lstsq(x, y, rcond=None)[0]
        wts[t], r2[t] = b, 1.0 - ((y - x @ b) ** 2).sum() / (y ** 2).sum()
    lo = 0
    for p in sp.PERIODS:
        m = len(parts[p]["dates"])
        sl = slice(lo, lo + m)
        np.savez_compressed(SIDE_STAGE / f"{p}_weights.npz", w=wts[sl], r2=r2[sl], sum_w=wts[sl].sum(1), days_used=used[sl], dates=dates[sl],
                            sectors=np.array(SECTORS),
                            note="w[t]: least squares without intercept of SPY's five-minute session returns on the eleven sectors' over the "
                                 "days_used[t] (60) kept days before day t, earlier periods included; r2 = 1 - SSR / sum of squared SPY returns")
        print(f"{p}: weights on {int(np.isfinite(r2[sl]).sum())} of {m} days, mean sum {np.nanmean(wts[sl].sum(1)):.4f}, mean R2 {np.nanmean(r2[sl]):.4f}, "
              f"days with fewer than {W_DAYS} earlier days {int((used[sl] < W_DAYS).sum())}", flush=True)
        lo += m


# ------------------------------------------------------------------ check


def _shape(name: str, call_register: bool) -> list[int]:
    if call_register:
        from experiments import s_periods as q
        q.register()
    from spdcov import data as sd
    return list(sd.standard_series(name).cov.shape)


def cmd_check() -> None:
    """After register() the four names load through spdcov.data.standard_series and through the loader of the frozen
    scorer; older names still load; forked workers and fresh workers that call register() load them."""
    sp.register()
    sp.register()
    from spdcov import data as sd
    rows = {}
    for name in sp.NAMES:
        s = sd.standard_series(name)
        ev = np.linalg.eigvalsh(s.cov)
        folds = sd.standard_folds(s)
        days = len(s.dates)
        rows[name] = {"shape": list(s.cov.shape), "roots": s.roots, "days": days, "first": str(s.dates[0]), "last": str(s.dates[-1]), "per_day": int(s.per_day),
                      "window": int(s.window), "step": float(s.step), "shrink": float(s.shrink), "label": s.label, "finite": bool(np.isfinite(s.cov).all()),
                      "symmetric": bool(np.array_equal(s.cov, np.swapaxes(s.cov, -1, -2))), "positive_definite": bool((ev[:, 0] > 0).all()),
                      "min_eigenvalue_over_max": float((ev[:, 0] / ev[:, -1]).min()),
                      "layout_ok": bool(len(s) == s.per_day * days and np.array_equal(s.slot, np.tile(np.arange(s.per_day), days))
                                        and np.array_equal(s.day, np.repeat(np.arange(days), s.per_day))),
                      "folds": len(folds), "days_in_last_fold": int(len(folds[-1].test) // s.per_day) if folds else 0,
                      "file": str(cov_file(name)), "file_is_link": cov_file(name).is_symlink()}
    older = {n: list(sd.standard_series(n).cov.shape) for n in ("f1_tick_w70", "f2_tick_w70", "tick_w70")}
    from experiments import r4_final as R
    R.PREFIX.update(sp.scorer_prefixes())                    # in this process only, as experiments/r5_final.py does
    scorer = {}
    for name in sp.NAMES:
        for period in (name[:2], "s"):
            a, b = R.load(period, name), sd.standard_series(name)
            scorer[f"{period}:{name}"] = bool(np.array_equal(a.cov, b.cov) and a.roots == b.roots and a.label == name)
    refused = []
    for period, name in (("s1", "s2_tick_w70"), ("f1", "s1_tick_w70"), ("dev", "s1_tick_w70")):
        try:
            R.check(period, name)
        except ValueError:
            refused.append(f"{period}:{name}")
    import joblib
    from joblib import Parallel, delayed
    parallel_config = getattr(joblib, "parallel_config", None) or joblib.parallel_backend
    shapes = [rows[n]["shape"] for n in sp.NAMES]
    with parallel_config(backend="multiprocessing"):
        forked = Parallel(n_jobs=2)(delayed(_shape)(n, False) for n in sp.NAMES)
    fresh = Parallel(n_jobs=2)(delayed(_shape)(n, True) for n in sp.NAMES)
    res = {"names": rows, "all_pass": bool(all(r["finite"] and r["symmetric"] and r["positive_definite"] and r["layout_ok"] for r in rows.values())),
           "older_names_still_load": older, "frozen_scorer_loader_returns_the_same_series": scorer, "names_refused_under_another_period": refused,
           "frozen_hashes_ok": bool(R.frozen_ok()), "forked_workers_load": forked == shapes, "fresh_workers_load_after_register_in_the_task": fresh == shapes,
           "split_name": {n: list(sd.split_name(n)) for n in ("s1_tick_w70", "s4_tick_w70", "f1_half", "g1_half", "pre17_daily", "v2_w70", "tick_w70", "w70")}}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "names"}, indent=1))
    for n, r in rows.items():
        print(n, {k: r[k] for k in ("shape", "days", "first", "last", "folds", "days_in_last_fold", "positive_definite", "min_eigenvalue_over_max", "file_is_link")})


# ------------------------------------------------------------------ inventory


def md(df: pd.DataFrame, index: bool = True) -> str:
    if index:
        df = df.reset_index()
        df[df.columns[0]] = df[df.columns[0]].astype(str)
        df = df.rename(columns={"index": ""})
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(x if isinstance(x, str) else (f"{x:,}" if isinstance(x, (int, np.integer)) else f"{x:.4g}") for x in row) + " |")
    return "\n".join(lines)


def cmd_inventory() -> None:
    from spdcov import rk
    from spdcov.rcov import to_corr
    sp.register()
    reg = sdl.registry()
    day_rows = [r for r in reg.values() if r.get("kind") == "day"]
    inv = {"written": sdl.now(), "registry": {
        "lines": len(reg), "day_requests": len(day_rows), "probe_requests": len(reg) - len(day_rows),
        "lines_recovered_from_logs_and_grids": sum(1 for r in day_rows if r.get("recovered")),
        "lines_with_the_sha256_of_the_raw_file": sum(1 for r in day_rows if r.get("raw_sha256")),
        "days_requested_a_second_time_after_the_loss": sorted(r["date"] for r in day_rows if not r.get("recovered")),
        "sum_of_quotes_usd": float(sum(r["quote_usd"] for r in reg.values())), "largest_quote_usd": float(max(r["quote_usd"] for r in reg.values())),
        "records": int(sum(r["records"] for r in day_rows)), "records_quoted": int(sum(r["records_quoted"] for r in day_rows)),
        "raw_bytes": int(sum(r["raw_bytes"] for r in day_rows)), "grid_bytes": int(sum(r.get("grid_bytes", 0) for r in day_rows)),
        "not_verified": [r["date"] for r in day_rows if not r.get("verified")], "days_with_odd_records": [r["date"] for r in day_rows if r.get("odd_records")],
        "days_with_a_symbol_not_found": {r["date"]: r["not_found"] for r in day_rows if r["not_found"]},
        "units_seen": sorted({r.get("unit") for r in day_rows if r.get("unit")}),
        "days_with_a_fund_without_records": {r["date"]: [f for f, k in r["records_by_fund"].items() if k == 0] for r in day_rows
                                             if r.get("records_by_fund") and min(r["records_by_fund"].values()) == 0 and r["records"] > 0}}}
    per_fund = np.array([[r["records_by_fund"][f] for f in FUNDS] for r in day_rows if r.get("records_by_fund")])
    inv["registry"]["share_of_requested_seconds_with_a_record_by_fund"] = {
        f: {"mean": float(per_fund[:, i].mean() / sdl.N_SEC), "min": float(per_fund[:, i].min() / sdl.N_SEC), "max": float(per_fund[:, i].max() / sdl.N_SEC)}
        for i, f in enumerate(FUNDS)}
    ids = {f: {} for f in FUNDS}
    for r in sorted(day_rows, key=lambda r: r["date"]):
        if not r.get("verified"):
            continue
        with np.load(sdl.grid_file(r["date"])) as z:
            assert [str(s) for s in z["symbols"]] == FUNDS
            for f, k in zip(FUNDS, z["iid"].tolist()):
                span = ids[f].setdefault(int(k), [r["date"], r["date"], 0])
                span[1] = r["date"]
                span[2] += 1
    inv["registry"]["instrument_ids"] = {f: {str(k): {"first": v[0], "last": v[1], "days": v[2]} for k, v in d.items()} for f, d in ids.items()}
    lines = ["<!-- written by experiments/s_build.py inventory -->", ""]
    builds = {p: json.loads((RES / p / "build.json").read_text()) for p in sp.PERIODS}
    diag = {p: dict(np.load(side_file(p, "diag"))) for p in sp.PERIODS}
    c12 = {p: np.load(side_file(p, "cov12_w70")) for p in sp.PERIODS}
    wt = {p: np.load(side_file(p, "weights")) for p in sp.PERIODS if side_file(p, "weights").exists()}

    # 1. days
    reasons = sorted({k for b in builds.values() for k in b["left_out_by_reason"]})
    t = pd.DataFrame({p: {"span": f"{b['span'][0]}..{b['span'][1]}", "weekdays": b["weekdays"], "exchange holidays": b["holidays"],
                          "early closes (not requested)": b["left_out_by_reason"].get("early_close", 0), "days requested": b["requested"],
                          "requests without data": len(b["no_data"]), "days kept": b["days_kept"], "windows": b["windows"],
                          "first kept day": b["first_kept"], "last kept day": b["last_kept"],
                          **{f"left out: {r}": b["left_out_by_reason"].get(r, 0) for r in reasons},
                          "test days after 200 training days": max(0, b["days_kept"] - 200), "full test blocks of 20": max(0, (b["days_kept"] - 200) // 20)}
                      for p, b in builds.items()})
    inv["days"] = t.to_dict()
    lines += ["### 1. Days", "", md(t.astype(str)), ""]
    rows = [{"period": p, **r} for p, b in builds.items() for r in b["left_out"] if r["reason"] != "early_close"]
    lines += ["Early closes left out (calendar list, not requested): " + "; ".join(f"`{p}` " + " ".join(r["date"] for r in b["left_out"] if r["reason"] == "early_close")
                                                                                     for p, b in builds.items()), "",
              "Every other day left out:", "", md(pd.DataFrame(rows, columns=["period", "date", "reason", "detail"]), index=False) if rows else "none", ""]
    inv["left_out"] = rows

    # per kept day and fund, the four periods joined
    keep = np.concatenate([diag[p]["keep"] for p in sp.PERIODS])
    dates_all = np.concatenate([diag[p]["dates"] for p in sp.PERIODS]).astype("datetime64[D]")
    cat = lambda k: np.concatenate([diag[p][k] for p in sp.PERIODS])
    year_all = dates_all.astype("datetime64[Y]").astype(int) + 1970
    yk = year_all[keep]
    years = sorted(set(yk.tolist()))
    by_year = lambda x, fn=np.mean: pd.DataFrame({y: fn(x[yk == y], axis=0) for y in years}, index=FUNDS).T

    spread_bp = 1e4 * cat("spread_usd")[keep] / cat("open_mid")[keep]
    t = by_year(spread_bp, np.median)
    t.loc["all"] = np.median(spread_bp, axis=0)
    inv["spread_bp_median_by_year"] = t.to_dict()
    lines += ["### 2. Quoted spread, basis points of the price: median over the kept days of the day's median session spread (kept quotes, one venue)", "", md(t), ""]
    stale = 1.0 - cat("fresh")[keep]
    t = by_year(stale)
    t.loc["all"] = stale.mean(0)
    inv["stale_share_by_year"] = t.to_dict()
    lines += ["### 3. Share of session seconds without a new kept quote record (the grid carries the previous quote), mean over days", "", md(t), ""]
    unch = cat("unchanged")[keep]
    t = by_year(unch)
    t.loc["all"] = unch.mean(0)
    inv["unchanged_mid_share_by_year"] = t.to_dict()
    lines += ["Share of session seconds in which the mid-quote of the grid equals that of the second before:", "", md(t), ""]

    # 4. volatility, correlation
    cov12 = np.concatenate([c12[p]["cov"] for p in sp.PERIODS])
    d12 = np.concatenate([c12[p]["dates"] for p in sp.PERIODS]).astype("datetime64[D]")
    assert np.array_equal(d12, dates_all[keep])
    nd = len(d12)
    daily = cov12.reshape(nd, 4, NF, NF).sum(1)
    var = np.diagonal(daily, axis1=-2, axis2=-1)
    t = pd.DataFrame({y: np.sqrt(252 * var[yk == y].mean(0)) for y in years}, index=FUNDS).T
    t.loc["all"] = np.sqrt(252 * var.mean(0))
    inv["realised_vol_annualised_by_year"] = t.to_dict()
    lines += ["### 4. Realised volatility of the session, annualised: sqrt(252 x mean over days of the sum of the four window variances); the "
              "280-minute session only, no overnight", "", md(t), ""]
    yw = np.repeat(yk, 4)
    corr = to_corr(cov12)
    off = ~np.eye(NS_, dtype=bool)
    mc_s = corr[:, :NS_, :NS_][:, off].mean(1)
    mc_i = corr[:, :NS_, NS_].mean(1)
    cd = to_corr(daily)
    t = pd.DataFrame({"mean off-diagonal correlation of the eleven sectors, 70-minute windows": {y: mc_s[yw == y].mean() for y in years},
                      "the same, whole session (sum of the four windows)": {y: cd[yk == y][:, :NS_, :NS_][:, off].mean() for y in years},
                      "mean correlation of a sector with SPY, 70-minute windows": {y: mc_i[yw == y].mean() for y in years},
                      "windows": {y: int((yw == y).sum()) for y in years}})
    t.loc["all"] = [mc_s.mean(), cd[:, :NS_, :NS_][:, off].mean(), mc_i.mean(), len(yw)]
    t["windows"] = t["windows"].astype(int)
    inv["correlation_by_year"] = t.to_dict()
    lines += ["### 5. Correlations by year (matrices before shrinkage; the series' own correlations are 0.95 times these)", "", md(t), ""]

    # 6. eigenvalues and conditioning
    rows = []
    for p in sp.PERIODS:
        name = f"{p}_tick_w70"
        z = np.load(cov_file(name))
        c = z["cov"]
        raw = c12[p]["cov"][:, :NS_, :NS_]
        for label, m in (("series (shrunk 0.05)", c), ("before shrinkage", raw)):
            ev = np.linalg.eigvalsh(m)
            cc = rk.corr_condition(m)
            rows.append({"series": name, "matrices": label, "n": len(m), "smallest eigenvalue: median": float(np.median(ev[:, 0])), "smallest": float(ev[:, 0].min()),
                         "largest / smallest eigenvalue: median": float(np.median(ev[:, -1] / ev[:, 0])), "worst": float((ev[:, -1] / ev[:, 0]).max()),
                         "condition number of the correlation matrix: median": float(np.median(cc)), "99%": float(np.quantile(cc, 0.99)), "worst ": float(cc.max()),
                         "above 1,000": int((cc > 1e3).sum()), "positive definite": bool((ev[:, 0] > 0).all())})
    t = pd.DataFrame(rows)
    inv["conditioning"] = rows
    t["positive definite"] = t["positive definite"].map({True: "yes", False: "no"})
    lines += ["### 6. Eigenvalues and condition numbers (eigenvalues in squared log return per 70 minutes)", "", md(t, index=False), ""]
    fl = [{"period": p, **r} for p, b in builds.items() for r in b["floored"]]
    inv["floored"] = fl
    inv["flagged"] = {p: b["flagged_cond_above_1000_or_zero"] for p, b in builds.items()}
    lines += ["### 7. Floored entries", "", (md(pd.DataFrame(fl), index=False) if fl else "None: no variance of any fund in any window was zero, in any of the four series.")
              + " Matrices with a correlation condition number above 1,000 before shrinkage: " + ", ".join(f"`{p}` {len(v)}" for p, v in inv["flagged"].items()) + ".", ""]

    # 8. weights
    if len(wt) == len(sp.PERIODS):
        w = np.concatenate([wt[p]["w"] for p in sp.PERIODS])
        r2 = np.concatenate([wt[p]["r2"] for p in sp.PERIODS])
        used = np.concatenate([wt[p]["days_used"] for p in sp.PERIODS])
        okw = np.isfinite(r2)
        t = pd.DataFrame({y: np.r_[w[okw & (yk == y)].mean(0), w[okw & (yk == y)].sum(1).mean(), w[okw & (yk == y)].sum(1).min(), w[okw & (yk == y)].sum(1).max(),
                                   r2[okw & (yk == y)].mean(), r2[okw & (yk == y)].min(), w[okw & (yk == y)].min(), (okw & (yk == y)).sum()] for y in years},
                         index=SECTORS + ["sum of weights: mean", "sum: min", "sum: max", "R-squared: mean", "R-squared: min", "smallest single weight", "days"]).T
        t["days"] = t["days"].astype(int)
        inv["weights_by_year"] = t.to_dict()
        inv["weights_missing_days"] = int((~okw).sum())
        inv["weights_days_with_fewer_than_60"] = int(((used < W_DAYS) & okw).sum())
        lines += ["### 8. Weights of A22 by year (mean over the days of the year)", "", md(t), "",
                  f"Days without weights (fewer than {W_MIN_DAYS} earlier days): {inv['weights_missing_days']}; days with weights from fewer than "
                  f"{W_DAYS} earlier days: {inv['weights_days_with_fewer_than_60']} (all at the start of `s1`).", ""]

    # 9. price breaks between days
    has = np.isfinite(cat("open_mid")).all(1) & np.isfinite(cat("close_mid")).all(1)
    o, c, dd = cat("open_mid")[has], cat("close_mid")[has], dates_all[has]
    ratio = o[1:] / c[:-1]
    rows = [{"fund": FUNDS[i], "day": str(dd[j + 1]), "day before": str(dd[j]), "mid 14:15 the day before": float(c[j, i]), "mid 09:35": float(o[j + 1, i]),
             "ratio": float(ratio[j, i]), "in a series": bool(keep[has][j + 1])} for j, i in zip(*np.nonzero((ratio > 1.3) | (ratio < 1 / 1.3)))]
    inv["price_breaks"] = rows
    big = np.sort(np.abs(np.log(ratio)).ravel())[::-1][:5]
    inv["largest_overnight_log_moves"] = [float(x) for x in big]
    lines += ["### 9. Price breaks between days: mid at 09:35 over the mid at 14:15 of the day before, beyond 30% either way", "",
              md(pd.DataFrame(rows).assign(**{"in a series": lambda d: d["in a series"].map({True: "yes", False: "no"})}), index=False) if rows else "none", ""]

    # 10. halts, late first quotes, long gaps among kept days
    lines += ["### 10. Market-wide halts of March 2020", ""]
    hrows = []
    for b in builds.values():
        for h in b["halt_days"]:
            g = h["longest_gap_min"]
            worst = max(g, key=g.get)
            hrows.append({"date": h["date"], "kept": "yes" if h["kept"] else "no", "kept only by the exception": "yes" if h["kept_by_exception"] else "no",
                          "longest gap without a kept quote, minutes (fund, from)": f"{g[worst]} ({worst}, {h['gap_from'][worst]})",
                          "funds with a gap of 10 minutes or more": " ".join(f"{f} {k}" for f, k in g.items() if k >= 10) or "none",
                          "latest first quote, seconds after 09:35": max(h["first_quote_s_after_0935"].values()),
                          "lowest share of minutes with a quote": min(h["minutes_with_a_quote"].values()), "rules failed": h["rules_failed"] or "none"})
    inv["halt_days"] = hrows
    lines += [md(pd.DataFrame(hrows), index=False) if hrows else "none in the data", ""]
    gk, ga = cat("gap")[keep], cat("gap_at")[keep]
    rows = [{"date": str(dates_all[keep][j]), "fund": FUNDS[i], "minutes": int(gk[j, i]), "from": clock(ga[j, i])} for j, i in zip(*np.nonzero(gk >= 10))
            if str(dates_all[keep][j]) not in sp.HALT_DAYS]
    inv["kept_days_with_a_gap_of_10_minutes_or_more"] = rows
    lines += ["Other kept days with 10 to 19 consecutive minutes without a kept quote of a fund (a halt of that fund, or a quiet stretch):", "",
              md(pd.DataFrame(rows), index=False) if rows else "none", ""]
    g5 = (gk >= 5).sum(0)
    inv["kept_days_with_a_gap_of_5_minutes_or_more_by_fund"] = {f: int(k) for f, k in zip(FUNDS, g5)}
    lines += ["Kept days with 5 or more consecutive minutes without a kept quote, by fund: " + ", ".join(f"{f} {k}" for f, k in zip(FUNDS, g5)) + ".", ""]
    bw = [{"period": p, **r} for p, b in builds.items() for r in b["first_quote_after_0935_used_backwards"]]
    inv["first_quote_used_backwards"] = bw
    late = pd.DataFrame(bw)
    lines += ["First kept quote after 09:35:00, used backwards (kept days): "
              + (f"{len(bw)} fund-days, at most {late.seconds.max()} s; by fund " + ", ".join(f"{f} {k}" for f, k in late.fund.value_counts().items())
                 + "; more than 60 s: " + (", ".join(f"{r.date} {r.fund} {r.seconds} s" for r in late[late.seconds > 60].itertuples()) or "none") if len(bw) else "none") + ".", ""]
    ld = cat("late_day")
    inv["late_spread_ratio"] = {"median": float(np.nanmedian(ld)), "max": float(np.nanmax(ld)), "max_day": str(dates_all[int(np.nanargmax(ld))]),
                                "days_above_1.5": [str(d) for d in dates_all[ld > 1.5]]}
    lines += [f"Early-close check: (median spread 13:05-14:15) / (median spread 10:00-12:55), median over the twelve funds: median over days "
              f"{inv['late_spread_ratio']['median']:.2f}, largest {inv['late_spread_ratio']['max']:.2f} on {inv['late_spread_ratio']['max_day']}; "
              f"days above 1.5: {' '.join(inv['late_spread_ratio']['days_above_1.5']) or 'none'}; days above {LATE_RATIO:g} (left out): "
              + (" ".join(d for b in builds.values() for d in b["early_close_detected"]) or "none") + ".", ""]

    # 11. the filter
    rows_, kept_ = cat("rows"), cat("kept_rows")
    t = pd.DataFrame({"records read (09:30:00-14:15:00)": rows_.sum(0), "dropped: crossed or locked": cat("dropped_crossed").sum(0),
                      "dropped: wider than 10 x the day's median": cat("dropped_wide").sum(0), "dropped: no bid or no ask": cat("dropped_no_quote").sum(0),
                      "kept in the session (09:35:00-14:15:00)": kept_.sum(0)}, index=FUNDS).astype(int)
    inv["filter"] = t.to_dict()
    lines += ["### 11. The quote filter, all days with data", "", md(t), ""]
    inv["blocks"] = {p: b["block_of_cov12_vs_series_before_shrinkage_max_rel"] for p, b in builds.items()}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "inventory.json").write_text(json.dumps(inv, indent=1, default=str))
    (RES / "inventory_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------ a property of the frozen filter


def cmd_tenx() -> None:
    """Records whose spread is exactly ten times the day's median session spread. The frozen filter drops a record
    when `spread > 10 * median` in floating point (ask / 1e9 - bid / 1e9), so a record exactly at the bound is kept
    or dropped by rounding. Counted here from the day grids, with the same floating-point expressions; nothing is
    changed. -> results/s_sectors/tenx.json"""
    reg = sdl.registry()
    days = sorted(k for k, r in reg.items() if r.get("kind") == "day" and r.get("verified") and r["records"] > 0)
    at_bound, dropped, rows, by_year = np.zeros(NF, int), np.zeros(NF, int), np.zeros(NF, int), {}
    fund_days = 0
    for day in days:
        g = sdl.load_grid(sdl.grid_file(day))
        unit = int(g["unit"])
        sec = np.arange(int(g["n_sec"]))
        for i in range(NF):
            bi, ai = g["bid"][i], g["ask"][i]
            rec = (bi != sdl.NOREC) & (sec >= 60) & (sec <= 60 + 17100)
            bid, ask = bi * unit / 1e9, ai * unit / 1e9
            ok = rec & (bi > 0) & (ai > 0) & (bid < ask)
            spread = ask - bid
            sess = ok & (sec >= 360)
            if not sess.any():
                continue
            med = float(pd.Series(spread[sess]).median())
            med2 = int(round(2 * np.median((ai - bi)[sess])))              # twice the median, in price units: an integer
            exact = ok & (2 * (ai - bi) == 10 * med2)
            drop = exact & (spread > 10.0 * med)
            at_bound[i] += exact.sum()
            dropped[i] += drop.sum()
            rows[i] += ok.sum()
            fund_days += bool(drop.any())
            y = by_year.setdefault(day[:4], [0, 0])
            y[0] += int(exact.sum())
            y[1] += int(drop.sum())
    res = {"days": len(days), "records_passing_the_other_rules": {f: int(k) for f, k in zip(FUNDS, rows)},
           "records_exactly_at_ten_times_the_median": {f: int(k) for f, k in zip(FUNDS, at_bound)},
           "of_which_dropped_by_the_floating_point_comparison": {f: int(k) for f, k in zip(FUNDS, dropped)},
           "fund_days_with_such_a_drop": int(fund_days), "by_year_at_bound_and_dropped": by_year,
           "share_of_records_at_the_bound": float(at_bound.sum() / rows.sum()), "share_dropped": float(dropped.sum() / rows.sum())}
    (RES / "tenx.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ place


def cmd_place(floor: float) -> None:
    """Staged series and side files -> the disk, each copy only if it leaves `floor` GiB free. A series that cannot be
    copied is linked: data/cov/<name>.npz -> the staged file (no space used; lost with the memory at a reboot)."""
    jobs = [(COV_STAGE / f"{n}.npz", COV_DISK / f"{n}.npz", True) for n in sp.NAMES]
    jobs += [(SIDE_STAGE / f"{p}_{k}.npz", SIDE_DISK / f"{p}_{k}.npz", False) for p in sp.PERIODS for k in SIDE_KINDS]
    for src, dst, link in jobs:
        if not src.exists():
            print(f"{src.name}: not staged" + (" (already on the disk)" if dst.exists() and not dst.is_symlink() else ""))
            continue
        if dst.exists() and not dst.is_symlink():
            if sdl.sha256(dst) != sdl.sha256(src):
                raise SystemExit(f"{dst} exists and differs from the staged file: nothing is overwritten")
            src.unlink()
            print(f"{dst.name}: already on the disk, identical; staged copy removed")
            continue
        size = src.stat().st_size / 2 ** 30
        if sdl.free_gib(ROOT) - size >= floor:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            shutil.copyfile(src, tmp)
            if sdl.sha256(tmp) != sdl.sha256(src):
                tmp.unlink()
                raise SystemExit(f"{src}: the copy differs")
            os.replace(tmp, dst)                              # replaces a link, if there was one
            src.unlink()
            print(f"{dst.name}: copied to the disk ({size * 1024:.1f} MiB)")
        elif link:
            if dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)
            print(f"{dst.name}: LINK to {src} (disk {sdl.free_gib(ROOT):.2f} GiB free, floor {floor} GiB)")
        else:
            print(f"{src.name}: stays staged ({size * 1024:.1f} MiB; disk {sdl.free_gib(ROOT):.2f} GiB free, floor {floor} GiB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["series", "weights", "check", "inventory", "tenx", "place"])
    ap.add_argument("--period", choices=sorted(sp.PERIODS))
    ap.add_argument("--floor", type=float, default=sdl.FLOOR_GIB)
    ap.add_argument("--test-end", default=None, help="series: dry run on the days up to this date, written under <stage>/test/")
    args = ap.parse_args()
    if args.command == "series":
        if not args.period:
            raise SystemExit("--period")
        cmd_series(args.period, args.test_end)
    elif args.command == "weights":
        cmd_weights()
    elif args.command == "check":
        cmd_check()
    elif args.command == "inventory":
        cmd_inventory()
    elif args.command == "tenx":
        cmd_tenx()
    else:
        cmd_place(args.floor)


if __name__ == "__main__":
    main()
