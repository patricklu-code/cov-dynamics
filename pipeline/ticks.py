"""Tick data (Databento trades and bbo-1s) -> compact session tables.

    python -m pipeline.ticks extract [--kinds trades quotes] [--roots ES NQ] [--jobs 8]
    python -m pipeline.ticks consolidate [--kinds trades quotes]
    python -m pipeline.ticks status

Days, session and contracts come from the bar panel (data/panel/bars_1m_v2.npz): only the days it kept, and on
each day only the instrument it used (`contract`, taken from the `ROOT.v.<rank>` file with `rank` of that day),
so tick-based and bar-based matrices describe the same contract on the same days.

Other periods. With the environment variable SPDCOV_TICK_PERIOD=hold the same code reads the holdout panel
(data/panel/bars_1m_hold.npz, 2022-11 to 2024-11) and writes under data/ticks/hold/ instead of data/ticks/, so
the tables of the first period are never touched. `pre` (bars_1m_pre.npz, 18 roots, 2021-02 to 2022-10) and
`pre17` (bars_1m_pre17.npz, 17 roots without ETH, 2020-11 to 2022-10) work the same way, under data/ticks/pre/
and data/ticks/pre17/; the table of periods is spdcov.data.TICK_PERIODS. Nothing else differs between the
periods. The raw monthly files of all periods sit side by side under data/raw; a file is read only if the panel
takes a day of that month from it.

Time is `t`, seconds after the session start (08:35:00 America/Chicago). Rows with -300 <= t < 16800 are kept:
the session plus five minutes before it to seed the first price. Nothing before 08:30:00 is ever kept, which is
also the reopening time of the grains.

extract      one raw monthly file -> data/ticks/parts/<kind>/<ROOT>/<YYYYMM>.v<rank>.npz (skipped when present
             or when the panel takes no day of that month from that rank; a raw file whose size differs from
             the job manifest is treated as still downloading). Roots run in parallel processes.
    trades   exchange time `ts_event`; trades without an aggressor (side N: opening prints, block and spread
             leg prices, up to hundreds of ticks from the market for ES) are dropped; prints with the same
             timestamp are merged (last price, summed size).
             columns: day (index into the panel dates), t, px, size, side (+1 buyer aggressor, -1 seller)
    quotes   bbo-1s: one record per second in which the book or the last trade changed, stamped with the whole
             second `ts_recv`; `ts_event` is the time of the last trade. A quote is kept when bid > 0, ask > bid,
             the spread is at most `MAX_SPREAD_MULT` times the day's median session spread and, for the grains,
             the last trade is at or after 08:30:00, i.e. the market has reopened (this removes the stale
             pre-open book, which is often crossed).
             columns: day, g (second after 08:30:00, 0..17100), mid, spread, age (seconds since the last trade)
consolidate  parts -> per root
    data/ticks/trades/<ROOT>/{t,px,size,side,start}.npy   rows in (day, t) order; day d is start[d]:start[d+1]
    data/ticks/quotes/<ROOT>.npz                          mid, spread (days, 17101), NaN where no valid sample
    data/ticks/stats_<kind>.csv                           per root and day: rows read, dropped (by reason), kept
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov.data import tick_period

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW = ROOT_DIR / "data" / "raw" / "GLBX.MDP3"
# "" first period (v2 panel), "hold" second period, "pre" / "pre17" third period (SPDCOV_TICK_PERIOD)
PERIOD, _, PANEL, TICKS = tick_period()
TZ = "America/Chicago"
SESSION_START = "08:35"
SESSION_S = 16800          # 08:35:00 -> 13:15:00
SEED_S = 300               # seconds kept before the session start (from 08:30:00)
GRID = SESSION_S + SEED_S + 1
PAUSED = ("ZC", "ZS", "ZW")  # reopen at 08:30 after a pause: the book before the first trade is stale
MAX_SPREAD_MULT = 10.0
SCHEMA = {"trades": "trades", "quotes": "bbo-1s"}
UNDEF_PX = np.iinfo(np.int64).max
NS = 1_000_000_000


def load_panel_info(path: Path | str = PANEL) -> dict:
    z = np.load(path)
    return make_info(z["dates"], [str(r) for r in z["roots"]], z["rank"], z["contract"])


def make_info(dates: np.ndarray, roots: list[str], rank: np.ndarray, contract: np.ndarray) -> dict:
    """Days, contracts and the UTC nanosecond of each session start (08:35:00 Chicago, daylight saving included)."""
    dates = np.asarray(dates).astype("datetime64[D]")
    start = (pd.DatetimeIndex(dates) + pd.Timedelta(SESSION_START + ":00")).tz_localize(TZ).tz_convert("UTC")
    start_ns = start.tz_localize(None).as_unit("ns").asi8
    return {"dates": dates, "roots": list(roots), "rank": np.asarray(rank), "contract": np.asarray(contract),
            "start_ns": start_ns, "month": np.array([str(d)[:7].replace("-", "") for d in dates])}


def raw_files(kind: str, root: str) -> list[dict]:
    """Raw monthly files of a root: path, month (YYYYMM), rank, and whether the download is complete."""
    schema = SCHEMA[kind]
    pat = re.compile(rf"glbx-mdp3-(\d{{6}})\d\d-\d{{8}}\.{re.escape(schema)}\.{re.escape(root)}\.v\.(\d)\.dbn\.zst$")
    out = []
    for job in sorted((RAW / schema).glob("*")):
        if not job.is_dir():
            continue
        manifest = job / "manifest.json"
        sizes = {}
        if manifest.exists():
            try:
                sizes = {f["filename"]: f["size"] for f in json.loads(manifest.read_text())["files"]}
            except (json.JSONDecodeError, KeyError):
                sizes = {}
        for f in sorted(job.iterdir()):
            m = pat.match(f.name)
            if m:
                complete = bool(sizes) and sizes.get(f.name) == f.stat().st_size
                out.append({"path": f, "month": m.group(1), "rank": int(m.group(2)), "complete": complete})
    return out


def part_path(kind: str, root: str, month: str, rank: int) -> Path:
    return TICKS / "parts" / kind / root / f"{month}.v{rank}.npz"


def _session_rows(ts: np.ndarray, iid: np.ndarray, info: dict, col: int, rank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows inside [start - SEED_S, start + SESSION_S) of a panel day, on the instrument and rank the panel
    used that day. Returns (row indices, day index, nanoseconds after the session start)."""
    lo = info["start_ns"] - SEED_S * NS
    d = np.searchsorted(lo, ts, "right") - 1
    ok = d >= 0
    d = np.where(ok, d, 0)
    t = ts - info["start_ns"][d]
    ok &= t < SESSION_S * NS
    ok &= iid == info["contract"][d, col]
    ok &= info["rank"][d, col] == rank
    idx = np.flatnonzero(ok)
    return idx, d[idx], t[idx]


def read_records(path: Path) -> np.ndarray:
    import databento as db
    return db.DBNStore.from_file(path).to_ndarray()


def trades_table(a: np.ndarray, root: str, rank: int, info: dict) -> dict:
    """Session trades of the panel's contract from the records of one raw file."""
    n_days = len(info["dates"])
    col = info["roots"].index(root)
    ts = a["ts_event"].astype(np.int64)
    idx, d, t = _session_rows(ts, a["instrument_id"], info, col, rank)
    px = a["price"][idx] / 1e9
    size = a["size"][idx].astype(np.int64)
    side = a["side"][idx]
    n_raw = np.bincount(d, minlength=n_days)
    keep = (side != b"N") & (a["price"][idx] != UNDEF_PX) & (px > 0)
    d, t, px, size, side = d[keep], t[keep], px[keep], size[keep], side[keep]
    n_aggr = np.bincount(d, minlength=n_days)
    if len(t) and (np.diff(d * (SESSION_S + SEED_S + 1) * NS + t) < 0).any():
        order = np.lexsort((t, d))
        d, t, px, size, side = d[order], t[order], px[order], size[order], side[order]
    # merge prints with one timestamp: last price, summed size
    if len(t):
        new = np.r_[True, (t[1:] != t[:-1]) | (d[1:] != d[:-1])]
        first = np.flatnonzero(new)
        last = np.r_[first[1:] - 1, len(t) - 1]
        size = np.add.reduceat(size, first)
        d, t, px, side = d[last], t[last], px[last], side[last]
    n_kept = np.bincount(d, minlength=n_days)
    # large jumps between consecutive kept trades of a day, in ticks (reported, not removed)
    n_jump = np.zeros(n_days, int)
    tick = np.nan
    if len(px) > 1:
        u = np.unique(px)
        tick = float(np.diff(u).min()) if len(u) > 1 else np.nan
        if np.isfinite(tick):
            same = d[1:] == d[:-1]
            big = same & (np.abs(np.diff(px)) > 20 * tick)
            n_jump = np.bincount(d[1:][big], minlength=n_days)
    return {"day": d.astype(np.int16), "t": t / 1e9, "px": px, "size": size.astype(np.int32),
            "side": np.where(side == b"B", 1, -1).astype(np.int8),
            "stat_rows": n_raw, "stat_no_aggressor": n_raw - n_aggr, "stat_kept": n_kept, "stat_jump20": n_jump,
            "tick": tick, "raw_records": len(a)}


def quotes_table(a: np.ndarray, root: str, rank: int, info: dict) -> dict:
    """Valid session quotes of the panel's contract from the records of one raw file."""
    n_days = len(info["dates"])
    col = info["roots"].index(root)
    ts = a["ts_recv"].astype(np.int64)
    idx, d, t = _session_rows(ts, a["instrument_id"], info, col, rank)
    # the sample at 13:15:00 closes the session grid
    lo = info["start_ns"] - SEED_S * NS
    dd = np.clip(np.searchsorted(lo, ts, "right") - 1, 0, None)
    end = np.flatnonzero((ts == info["start_ns"][dd] + SESSION_S * NS) & (a["instrument_id"] == info["contract"][dd, col])
                         & (info["rank"][dd, col] == rank))
    if len(end):
        idx = np.r_[idx, end]
        d = np.r_[d, dd[end]]
        t = np.r_[t, np.full(len(end), SESSION_S * NS)]
        order = np.lexsort((t, d))
        idx, d, t = idx[order], d[order], t[order]
    bid_i, ask_i = a["bid_px_00"][idx], a["ask_px_00"][idx]
    bid, ask = bid_i / 1e9, ask_i / 1e9
    age = (ts[idx] - a["ts_event"][idx].astype(np.int64)) / 1e9
    n_raw = np.bincount(d, minlength=n_days)
    has = (bid_i != UNDEF_PX) & (ask_i != UNDEF_PX) & (bid > 0) & (ask > 0)
    crossed = has & (bid >= ask)
    ok = has & ~crossed
    stale = np.zeros(len(idx), bool)
    if root in PAUSED:
        stale = ok & (age > (t / 1e9 + SEED_S))  # no trade since 08:30:00: the market has not reopened yet
        ok &= ~stale
    spread = ask - bid
    med = np.full(n_days, np.nan)
    in_session = ok & (t >= 0)
    if in_session.any():
        s = pd.Series(spread[in_session]).groupby(d[in_session]).median()
        med[s.index.to_numpy()] = s.to_numpy()
    wide = ok & (spread > MAX_SPREAD_MULT * np.where(np.isfinite(med[d]), med[d], np.inf))
    ok &= ~wide
    g = np.rint(t / 1e9).astype(np.int64) + SEED_S
    off_second = int((np.abs(t / 1e9 - np.rint(t / 1e9)) > 1e-6).sum())
    out_d, out_g = d[ok], g[ok]
    mid, spread, age = 0.5 * (bid[ok] + ask[ok]), spread[ok], age[ok]
    if len(out_g):  # one row per second: keep the last
        last = np.r_[(out_g[1:] != out_g[:-1]) | (out_d[1:] != out_d[:-1]), True]
        out_d, out_g, mid, spread, age = out_d[last], out_g[last], mid[last], spread[last], age[last]
    return {"day": out_d.astype(np.int16), "g": out_g.astype(np.int32), "mid": mid, "spread": spread.astype(np.float32),
            "age": age.astype(np.float32),
            "stat_rows": n_raw, "stat_no_quote": np.bincount(d[~has], minlength=n_days),
            "stat_crossed": np.bincount(d[crossed], minlength=n_days), "stat_stale": np.bincount(d[stale], minlength=n_days),
            "stat_wide": np.bincount(d[wide], minlength=n_days), "stat_kept": np.bincount(out_d, minlength=n_days),
            "median_spread": med, "off_second": off_second, "raw_records": len(a)}


TABLE = {"trades": trades_table, "quotes": quotes_table}


def extract_root(kind: str, root: str, panel_path: str) -> list[str]:
    """All raw files of one root that are complete, needed and not yet done. Returns log lines."""
    info = load_panel_info(panel_path)
    col = info["roots"].index(root)
    lines = []
    for f in raw_files(kind, root):
        out = part_path(kind, root, f["month"], f["rank"])
        if out.exists():
            continue
        needed = bool(((info["month"] == f["month"]) & (info["rank"][:, col] == f["rank"])).any())
        if not needed:
            continue
        if not f["complete"]:
            lines.append(f"{kind} {root} {f['month']} v.{f['rank']}: raw file incomplete, skipped")
            continue
        t0 = time.time()
        try:
            res = TABLE[kind](read_records(f["path"]), root, f["rank"], info)
        except Exception as exc:  # a damaged file must not stop the other months
            lines.append(f"{kind} {root} {f['month']} v.{f['rank']}: FAILED {type(exc).__name__}: {exc}")
            print(lines[-1], flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp.npz")
        np.savez_compressed(tmp, **res)
        os.replace(tmp, out)
        line = (f"{kind} {root} {f['month']} v.{f['rank']}: {res['raw_records']:,} records -> {len(res['day']):,} rows "
                f"on {int((res['stat_kept'] > 0).sum())} days in {time.time() - t0:.1f} s")
        lines.append(line)
        print(line, flush=True)
    return lines


def needed_parts(kind: str, root: str, info: dict) -> list[tuple[str, int]]:
    col = info["roots"].index(root)
    return sorted({(m, int(r)) for m, r in zip(info["month"], info["rank"][:, col])})


def consolidate_root(kind: str, root: str, panel_path: str) -> dict:
    info = load_panel_info(panel_path)
    n_days = len(info["dates"])
    parts = [part_path(kind, root, m, r) for m, r in needed_parts(kind, root, info)]
    missing = [p.name for p in parts if not p.exists()]
    loaded = [np.load(p) for p in parts if p.exists()]
    stats = pd.DataFrame({"root": root, "date": info["dates"]})
    stat_keys = sorted({k for z in loaded for k in z.files if k.startswith("stat_")})
    for k in stat_keys:
        stats[k[5:]] = sum(z[k] for z in loaded) if loaded else 0
    day = np.concatenate([z["day"] for z in loaded]) if loaded else np.zeros(0, np.int16)
    order = np.argsort(day, kind="stable")
    day = day[order]
    if kind == "trades":
        out_dir = TICKS / "trades" / root
        out_dir.mkdir(parents=True, exist_ok=True)
        for k in ("t", "px", "size", "side"):
            np.save(out_dir / f"{k}.npy", np.concatenate([z[k] for z in loaded])[order] if loaded else np.zeros(0))
        np.save(out_dir / "start.npy", np.searchsorted(day, np.arange(n_days + 1)).astype(np.int64))
        ticks = [float(z["tick"]) for z in loaded if np.isfinite(z["tick"])]
        (out_dir / "meta.json").write_text(json.dumps({"root": root, "tick": min(ticks) if ticks else None,
                                                       "rows": int(len(day)), "missing_parts": missing}))
    else:
        g = np.concatenate([z["g"] for z in loaded])[order] if loaded else np.zeros(0, np.int32)
        mid = np.full((n_days, GRID), np.nan)
        spread = np.full((n_days, GRID), np.nan, np.float32)
        if loaded:
            mid[day, g] = np.concatenate([z["mid"] for z in loaded])[order]
            spread[day, g] = np.concatenate([z["spread"] for z in loaded])[order]
            med = np.full(n_days, np.nan)
            for z in loaded:
                m = z["median_spread"]
                med = np.where(np.isfinite(m), m, med)
            stats["median_spread"] = med
        (TICKS / "quotes").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TICKS / "quotes" / f"{root}.npz", mid=mid, spread=spread, dates=info["dates"])
    stats["have"] = stats["kept"] > 0 if "kept" in stats else False
    return {"root": root, "stats": stats, "missing": missing, "rows": int(len(day))}


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["extract", "consolidate", "status"])
    ap.add_argument("--kinds", nargs="+", default=["trades", "quotes"], choices=list(SCHEMA))
    ap.add_argument("--roots", nargs="+", default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--panel", default=str(PANEL))
    args = ap.parse_args()
    if args.jobs > 8:
        raise SystemExit("at most 8 processes")
    info = load_panel_info(args.panel)
    roots = args.roots or info["roots"]

    if args.command == "status":
        for kind in args.kinds:
            for root in roots:
                need = needed_parts(kind, root, info)
                done = [part_path(kind, root, m, r).exists() for m, r in need]
                raw = raw_files(kind, root)
                print(f"{kind:7s} {root:4s} parts {sum(done):3d}/{len(need):3d}   raw files {len(raw):3d} "
                      f"({sum(f['complete'] for f in raw)} complete)   waiting: "
                      + " ".join(f"{m}.v{r}" for (m, r), ok in zip(need, done) if not ok)[:80])
        return

    if args.command == "extract":
        t0 = time.time()
        # largest roots first so that the long ones do not all end up in one worker at the end
        size = {(k, r): sum(f["path"].stat().st_size for f in raw_files(k, r)) for k in args.kinds for r in roots}
        tasks = sorted(size, key=size.get, reverse=True)
        print(f"extract: {len(tasks)} (kind, root) tasks, {sum(size.values()) / 1e9:.1f} GB raw, {args.jobs} processes", flush=True)
        out = Parallel(n_jobs=args.jobs)(delayed(extract_root)(k, r, args.panel) for k, r in tasks)
        n = sum(len(x) for x in out)
        bad = [line for x in out for line in x if "FAILED" in line or "incomplete" in line]
        print(f"extract: {n} files handled in {time.time() - t0:.0f} s; {len(bad)} failed or incomplete", flush=True)
        for line in bad:
            print("  " + line)
        sys.stdout.flush()
        return

    for kind in args.kinds:
        t0 = time.time()
        res = Parallel(n_jobs=args.jobs)(delayed(consolidate_root)(kind, r, args.panel) for r in roots)
        stats = pd.concat([r["stats"] for r in res], ignore_index=True)
        stats.to_csv(TICKS / f"stats_{kind}.csv", index=False)
        for r in res:
            s = r["stats"]
            print(f"{kind} {r['root']:4s} {r['rows']:>12,} rows   days with data {int(s['have'].sum())}/{len(s)}"
                  + (f"   missing parts: {' '.join(r['missing'])[:100]}" if r["missing"] else ""), flush=True)
        print(f"consolidate {kind}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
