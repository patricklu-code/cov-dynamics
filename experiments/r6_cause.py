"""r6_cause: what the raw one-minute records hold on the faulty currency days of g1, g2, g3 (amendment A19, step 1).

    py -m experiments.r6_cause look --root 6B --day 2014-09-08 [--period g2] [--bp 30] [--show 12]
    py -m experiments.r6_cause scan --period g2 --root 6B       # per day: instrument ids per rank, duplicated minutes

Reads the raw monthly files of the bar jobs (read only) and the built panel; prints counts, instrument ids, the
symbol mapping stored in the files, and a few minutes around the offending returns. No model, no loss.
Nothing is written except by the caller's redirection.
"""
from __future__ import annotations

import argparse
import json

import databento as db
import numpy as np
import pandas as pd

from experiments.r5_periods import PERIODS, ROOT

TZ = "America/Chicago"
ROOTS17 = ["BTC", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
BASE = ROOT / "data" / "raw" / "GLBX.MDP3" / "ohlcv-1m"


def period_of(day: str) -> str:
    for p, v in PERIODS.items():
        if v["days"][0] <= day <= v["days"][1]:
            return p
    raise SystemExit(f"{day}: not a day of g1, g2, g3")


def jobs(period: str) -> list[str]:
    start, end = PERIODS[period]["request"]
    key = f"ohlcv-1m|{start}|{end}|{','.join(ROOTS17)}"
    return [json.loads((ROOT / "data" / "raw" / n).read_text())[key]["id"] for n in ("r5_batch_jobs.json", "r5_batch_jobs_v1.json")]


def month_file(job: str, root: str, rank: int, day: str):
    ym = day[:4] + day[5:7]
    files = sorted((BASE / job).glob(f"glbx-mdp3-{ym}01-*.ohlcv-1m.{root}.v.{rank}.dbn.zst"))
    return files[0] if files else None


def load(job: str, root: str, rank: int, day: str):
    """(all records of the month's file as the vendor's table, mapping intervals of the continuous symbol)."""
    f = month_file(job, root, rank, day)
    if f is None:
        return None, None, None
    store = db.DBNStore.from_file(f)
    df = store.to_df()
    df.index = df.index.tz_convert(TZ)
    maps = store.metadata.mappings
    return df, maps, f


def cmd_look(root: str, day: str, period: str | None, bp: float, show: int) -> None:
    period = period or period_of(day)
    z = np.load(ROOT / "data" / "panel" / f"bars_1m_{period}.npz")
    dates = [str(d) for d in z["dates"]]
    roots = [str(r) for r in z["roots"]]
    i, j = dates.index(day), roots.index(root)
    r = z["ret"][i, :, j]
    minutes = z["minutes"]
    big = np.flatnonzero(np.abs(r) > bp * 1e-4)
    med = float(np.median(np.abs(r)))
    print(f"== {root} {day} ({period}): panel rank {int(z['rank'][i, j])}, contract id {int(z['contract'][i, j])}, session volume {int(z['volume'][i, j])}; "
          f"{len(big)} one-minute returns above {bp:g} bp; median |r| {med * 1e4:.2f} bp; traded minutes {int(z['traded'][i, :, j].sum())} of {len(r)}")
    print("   offending returns (minute of day at the end of the step: bp): "
          + ", ".join(f"{int(minutes[k]) // 60:02d}:{int(minutes[k]) % 60:02d} {r[k] * 1e4:+.0f}" for k in big[:40]))
    tabs = {}
    for rank, job in enumerate(jobs(period)):
        df, maps, f = load(job, root, rank, day)
        if df is None:
            print(f"-- rank {rank}: no file")
            continue
        sym = f"{root}.v.{rank}"
        iv = [m for m in maps.get(sym, []) if str(m["start_date"]) <= day < str(m["end_date"]) or abs((pd.Timestamp(str(m["start_date"])) - pd.Timestamp(day)).days) <= 6]
        d = df[(df.index >= pd.Timestamp(day + " 00:00", tz=TZ)) & (df.index < pd.Timestamp(day + " 23:59", tz=TZ))]
        s = d[(d.index >= pd.Timestamp(day + " 08:30", tz=TZ)) & (d.index < pd.Timestamp(day + " 13:15", tz=TZ))]
        print(f"-- rank {rank}: file {f.name}; columns {list(df.columns)}")
        print(f"   mapping of {sym} around the day: " + "; ".join(f"{m['start_date']}..{m['end_date']} -> {m['symbol']}" for m in iv))
        print(f"   records of the day {len(d)}, in 08:30-13:15 {len(s)}; instrument ids in the day {sorted(set(d.instrument_id))}, in the session "
              f"{dict(s.instrument_id.value_counts())}; duplicated minutes in the session {int(s.index.duplicated().sum())}; "
              f"symbols {sorted(set(s.symbol)) if 'symbol' in s else 'n/a'}; rtype {sorted(set(s.rtype)) if 'rtype' in s else 'n/a'}; "
              f"publisher {sorted(set(s.publisher_id)) if 'publisher_id' in s else 'n/a'}; session volume {int(s.volume.sum())}")
        tabs[rank] = s
    # minutes around the first offending returns, both ranks side by side
    pick = int(z["rank"][i, j])
    s = tabs.get(pick)
    if s is None or not len(big):
        return
    c = s["close"].to_numpy()
    lr = np.diff(np.log(c))
    jump = np.flatnonzero(np.abs(lr) > bp * 1e-4) + 1
    print(f"   rank {pick} raw closes: {len(jump)} bar-to-bar moves above {bp:g} bp; volume of the bars after a jump: median {np.median(s['volume'].to_numpy()[jump]) if len(jump) else 0:.0f}, "
          f"of all bars: median {np.median(s['volume'].to_numpy()):.0f}")
    other = tabs.get(1 - pick)
    shown = 0
    for k in jump:
        if shown >= show:
            break
        lo, hi = max(0, k - 2), min(len(s), k + 3)
        print(f"   around {s.index[k].strftime('%H:%M')}:")
        for t in range(lo, hi):
            row = s.iloc[t]
            line = (f"     {s.index[t].strftime('%H:%M')} id {int(row.instrument_id)} o {row.open:.5f} h {row.high:.5f} l {row.low:.5f} c {row.close:.5f} vol {int(row.volume)}")
            if other is not None and s.index[t] in other.index:
                o = other.loc[[s.index[t]]].iloc[0]
                line += f"   | other rank id {int(o.instrument_id)} o {o.open:.5f} h {o.high:.5f} l {o.low:.5f} c {o.close:.5f} vol {int(o.volume)}"
            print(line)
        shown += 1
        # skip the return leg of the same bounce
    # how far the offending closes are from the neighbours, and whether they sit on a few fixed levels
    if len(jump):
        lv = pd.Series(np.round(c[jump], 5)).value_counts().head(8)
        print("   closes right after a jump, most frequent levels: " + ", ".join(f"{p:.5f} x{n}" for p, n in lv.items()))
        print(f"   session close range: {c.min():.5f} .. {c.max():.5f}; high-low inside the bar after a jump: median {np.median((s['high'] - s['low']).to_numpy()[jump]):.5f}, "
              f"all bars {np.median((s['high'] - s['low']).to_numpy()):.5f}")


def cmd_scan(period: str, root: str) -> None:
    for rank, job in enumerate(jobs(period)):
        rows = []
        for f in sorted((BASE / job).glob(f"*.ohlcv-1m.{root}.v.{rank}.dbn.zst")):
            df = db.DBNStore.from_file(f).to_df()
            df.index = df.index.tz_convert(TZ)
            day = df.index.normalize()
            g = df.groupby(day)
            rows.append(pd.DataFrame({"ids": g["instrument_id"].nunique(), "dup": g.apply(lambda x: int(x.index.duplicated().sum())), "n": g.size()}))
        t = pd.concat(rows)
        print(f"{period} {root}.v.{rank}: days {len(t)}, days with more than one instrument id {int((t.ids > 1).sum())}, "
              f"days with a duplicated minute {int((t.dup > 0).sum())}, records {int(t.n.sum())}")


def cmd_levels(period: str, root: str) -> None:
    """For every day of the panel on which the root has an A19 bounce: the level of the offending closes against
    (i) the last close of the same contract before 14:00 Chicago on the previous day it traded (the currency futures
    settle at 14:00) and (ii) what the other rank holds in the same minutes."""
    from experiments.r6_bounce import bounce_mask
    z = np.load(ROOT / "data" / "panel" / f"bars_1m_{period}.npz")
    dates, roots = [str(d) for d in z["dates"]], [str(r) for r in z["roots"]]
    j = roots.index(root)
    days = [d for d, hit in zip(dates, bounce_mask(z["ret"])[:, :, j].any(1)) if hit]
    raw = {}
    for rank, job in enumerate(jobs(period)):
        parts = []
        for f in sorted((BASE / job).glob(f"*.ohlcv-1m.{root}.v.{rank}.dbn.zst")):
            df = db.DBNStore.from_file(f).to_df()[["instrument_id", "open", "high", "low", "close", "volume"]]
            df.index = df.index.tz_convert(TZ)
            parts.append(df)
        raw[rank] = pd.concat(parts).sort_index()
    both = pd.concat(raw.values()).sort_index(kind="stable")
    rows = []
    for day in days:
        i = dates.index(day)
        rank, iid = int(z["rank"][i, j]), int(z["contract"][i, j])
        lo, hi = pd.Timestamp(day + " 08:30", tz=TZ), pd.Timestamp(day + " 13:15", tz=TZ)
        s = raw[rank][(raw[rank].index >= lo) & (raw[rank].index < hi)]
        s = s[s.instrument_id == iid]
        c = np.log(s["close"].to_numpy())
        med = pd.Series(c).rolling(7, center=True, min_periods=3).median().to_numpy()
        off = np.abs(c - med) > 25e-4
        if not off.any():
            continue
        level = float(pd.Series(np.round(s["close"].to_numpy()[off], 6)).mode().iloc[0])
        share_mode = float((np.round(s["close"].to_numpy()[off], 6) == level).mean())
        # the same contract on the previous day: last close before 14:00 Chicago
        prev = both[(both.instrument_id == iid) & (both.index < pd.Timestamp(day + " 00:00", tz=TZ))]
        prev = prev[prev.index.hour < 14]
        settle = np.nan
        if len(prev):
            last_day = prev.index[-1].normalize()
            p = prev[prev.index.normalize() == last_day]
            settle = float(p["close"].iloc[-1]) if p.index[-1].hour == 13 and p.index[-1].minute >= 50 else np.nan
        # the other rank in the offending minutes
        o = raw[1 - rank][(raw[1 - rank].index >= lo) & (raw[1 - rank].index < hi)]
        t_off = s.index[off]
        o_at = o.reindex(t_off)
        oc = np.log(o["close"])
        omed = oc.rolling(7, center=True, min_periods=3).median()
        o_off = ((oc - omed).abs() > 25e-4) | ((np.log(o["high"]) - omed) > 25e-4) | ((omed - np.log(o["low"])) > 25e-4)
        rows.append({"day": day, "offending_closes": int(off.sum()), "level": level, "share_on_level": share_mode,
                     "level_vs_prev_1359_bp": 1e4 * np.log(level / settle) if np.isfinite(settle) else np.nan,
                     "level_vs_session_median_bp": 1e4 * (np.log(level) - np.median(c)),
                     "other_rank_trades_same_minute": float(o_at["volume"].notna().mean()),
                     "other_rank_also_off_same_minute": float(o_off.reindex(t_off).fillna(False).mean()),
                     "other_rank_volume_in_those_minutes": float(o_at["volume"].fillna(0).sum()),
                     "other_rank_volume_share_in_those_minutes": float(o_at["volume"].fillna(0).sum() / max(1.0, o["volume"].sum())),
                     "share_of_session_minutes_offending": float(off.mean())})
    t = pd.DataFrame(rows)
    d = t["level_vs_prev_1359_bp"].abs()
    print(f"{period} {root}: {len(days)} bounce days, {len(t)} with offending closes; offending closes per day median {t.offending_closes.median():.0f}; "
          f"share of a day's offending closes on one single price: median {t.share_on_level.median():.2f}")
    print(f"   that price against the same contract's last close before 14:00 Chicago of the previous day: available on {int(d.notna().sum())} days; "
          f"within 2 bp on {int((d <= 2).sum())}, within 5 bp on {int((d <= 5).sum())}, within 10 bp on {int((d <= 10).sum())}; median |difference| {d.median():.2f} bp; "
          f"against the session's median price: median |difference| {t.level_vs_session_median_bp.abs().median():.0f} bp")
    print(f"   the other rank in the offending minutes: has a bar in {t.other_rank_trades_same_minute.mean():.2f} of them, itself off its own level in "
          f"{t.other_rank_also_off_same_minute.mean():.2f}; those minutes are {t.share_of_session_minutes_offending.mean():.3f} of the session and hold "
          f"{t.other_rank_volume_share_in_those_minutes.mean():.2f} of the other rank's session volume (mean over days)")
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(t.head(8).to_string(index=False))


def _read_r6(schema: str, key: str, registry: str) -> pd.DataFrame:
    """All records of one test job of experiments.r6_download (data/raw_r6), Chicago time index."""
    reg = json.loads((ROOT / "data" / "raw_r6" / registry).read_text())
    job = next(v["id"] for k, v in reg.items() if k.startswith(schema + "|") and k.endswith("|" + key))
    parts = []
    for f in sorted((ROOT / "data" / "raw_r6" / "GLBX.MDP3" / schema / job).glob("*.dbn.zst")):
        store = db.DBNStore.from_file(f)
        df = store.to_df()
        if len(df):
            parts.append(df)
    df = pd.concat(parts)
    if "ts_event" in df.columns:
        df = df.set_index("ts_event")
    df.index = df.index.tz_convert(TZ)
    return df.sort_index(kind="stable")


def cmd_ticks(root: str, day: str) -> None:
    """The trade records of both ranks and of every instrument of the parent symbol on one day: is a print at the
    off-market level marked in its record, and does a spread instrument trade at the same time?"""
    lo, hi = pd.Timestamp(day + " 08:35", tz=TZ), pd.Timestamp(day + " 13:15", tz=TZ)
    pd.set_option("display.width", 250)
    tr = {}
    for rank, reg in ((0, "batch_jobs.json"), (1, "batch_jobs_v1.json")):
        t = _read_r6("trades", root, reg)
        t = t[(t.index >= lo) & (t.index < hi)]
        tr[rank] = t
        px = np.log(t["price"].to_numpy())
        med = pd.Series(px).rolling(51, center=True, min_periods=5).median().to_numpy()
        off = np.abs(px - med) > 25e-4
        t = t.assign(off=off)
        tr[rank] = t
        print(f"\n== {root}.v.{rank} trades {day} session: {len(t)} records, columns {list(t.columns)}")
        print(f"   instrument ids {sorted(t.instrument_id.unique())}, symbols {sorted(t.symbol.unique()) if 'symbol' in t else ''}; "
              f"off-market prints (more than 25 bp from the median of the 51 prints around): {int(off.sum())}, size {int(t['size'][off].sum())} of {int(t['size'].sum())}")
        if off.any():
            print("   prices of the off-market prints:", t.loc[off, "price"].round(6).value_counts().head(4).to_dict())
            for c in ("rtype", "publisher_id", "action", "side", "depth", "flags"):
                if c in t:
                    print(f"   {c}: off-market {t.loc[off, c].astype(str).value_counts().to_dict()} | other {t.loc[~off, c].astype(str).value_counts().head(6).to_dict()}")
            print(f"   size: off-market median {t.loc[off, 'size'].median():.0f}, other median {t.loc[~off, 'size'].median():.0f}")
            if "sequence" in t:
                print(f"   sequence increasing through the day: {bool(t.sequence.is_monotonic_increasing)}")
            if "ts_recv" in t:
                lag = (t["ts_recv"].dt.tz_convert(TZ) - t.index).dt.total_seconds()
                print(f"   receive minus event time, seconds: off-market median {lag[off].median():.6f}, other median {lag[~off].median():.6f}")
            print(t.loc[off].head(6).drop(columns=[c for c in ("ts_recv", "ts_in_delta") if c in t]).to_string())
    a, b = tr[0], tr[1]
    if a.off.any() and len(b):
        ta, tb = set(a.index[a.off]), set(b.index[b.off])
        print(f"\n== off-market prints of rank 0 with an off-market print of rank 1 at the same event time: {len(ta & tb)} of {len(ta)} distinct times "
              f"(rank 1 has {len(tb)}); sizes at those times equal: "
              f"{int(sum(a['size'][a.off & (a.index == t)].sum() == b['size'][b.off & (b.index == t)].sum() for t in ta & tb))}")
    # every instrument of the parent symbol
    for schema in ("trades", "ohlcv-1m"):
        try:
            p = _read_r6(schema, root + ".FUT", "batch_jobs_parent.json")
        except (StopIteration, ValueError, FileNotFoundError) as exc:
            print(f"\n== parent {schema}: not there ({type(exc).__name__})")
            continue
        p = p[(p.index >= lo) & (p.index < hi)]
        vol = "size" if schema == "trades" else "volume"
        by = p.groupby("symbol").agg(records=(vol, "size"), volume=(vol, "sum"), ids=("instrument_id", "nunique")).sort_values("volume", ascending=False)
        print(f"\n== parent {root}.FUT {schema} {day} session: {len(p)} records, {p.symbol.nunique()} symbols")
        print(by.head(12).to_string())
        spread = p[p.symbol.str.contains("-")]
        if schema == "trades":
            ts = set(spread.index)
            for rank in (0, 1):
                t = tr[rank]
                o = set(t.index[t.off])
                print(f"   rank {rank}: off-market prints at an event time at which a spread instrument trades: {len(o & ts)} of {len(o)} distinct times; "
                      f"other prints at such a time: {len(set(t.index[~t.off]) & ts)} of {len(set(t.index[~t.off]))}; "
                      f"spread trade times with an off-market print in this rank: {len(o & ts)} of {len(ts)}")
            iid = int(tr[0].instrument_id.iloc[0])
            same = p[p.instrument_id == iid]
            print(f"   the rank 0 contract (id {iid}) in the parent file: {len(same)} records (continuous file {len(tr[0])}), "
                  f"symbols {sorted(same.symbol.unique())}")
        else:
            mins = set(spread.index)
            for rank in (0, 1):
                t = tr[rank]
                o = set(t.index[t.off].floor("min"))
                allm = set(t.index.floor("min"))
                print(f"   rank {rank}: minutes with an off-market print that hold a bar of a spread instrument: {len(o & mins)} of {len(o)}; "
                      f"minutes of the session with a spread bar: {len(mins)} of 280; minutes with a trade of this rank: {len(allm)}, of which with a spread bar {len(allm & mins)}")


def cmd_residual(period: str) -> None:
    """The A19 bounces that are left in the currency roots of a repaired panel: the prints of the minute that are off
    the market, and the spread trades of the same product around them (trade records of the full job)."""
    import re
    from experiments import r6_repair as rr
    from experiments.r6_bounce import bounce_mask
    z = np.load(ROOT / "data" / "panel" / f"bars_1m_{period}.npz")
    roots, dates = [str(r) for r in z["roots"]], [str(d) for d in z["dates"]]
    m = bounce_mask(z["ret"])
    base = rr.trade_dir("6E", False)
    rows = []
    for root in rr.FX:
        j = roots.index(root)
        for d, t in zip(*np.nonzero(m[:, :, j])):
            day, iid = dates[d], int(z["contract"][d, j])
            t0 = pd.Timestamp(day + " 08:35", tz=TZ) + pd.Timedelta(minutes=int(t))      # the bar whose close is off
            lo, hi = int(t0.tz_convert("UTC").value), int((t0 + pd.Timedelta(minutes=1)).tz_convert("UTC").value)
            month = day[:4] + day[5:7]
            out, spreads = None, []
            for f in sorted(base.glob(f"glbx-mdp3-{month}*.trades.{root}*.dbn.zst")):
                sym = f.name.split(".trades.")[1][:-len(".dbn.zst")]
                a = db.DBNStore.from_file(f).to_ndarray()
                if not len(a):
                    continue
                if rr.OUTRIGHT.match(sym):
                    if (a["instrument_id"] == iid).any():
                        out = (sym, a[(a["ts_event"] >= lo - 5 * 60 * 10**9) & (a["ts_event"] < hi)])
                else:
                    w = a[(a["ts_event"] >= lo - 10**10) & (a["ts_event"] < hi + 10**10)]
                    if len(w):
                        spreads.append((sym, w))
            sym, a = out
            px = a["price"] / 1e9
            ref = np.median(px[a["ts_event"] < lo]) if (a["ts_event"] < lo).any() else np.median(px)
            inbar = a["ts_event"] >= lo
            off = inbar & (np.abs(np.log(px / ref)) > 20e-4)
            ts_off = a["ts_event"][off]
            near = [(s, w) for s, w in spreads if sym in re.findall(rr.LEG, s)]
            gaps = [float(np.min(np.abs(w["ts_event"].astype(np.int64) - int(x)))) / 1e6 for x in ts_off for s, w in near] if len(ts_off) else []
            rows.append({"root": root, "day": day, "bar": t0.strftime("%H:%M"), "contract": sym, "prints_in_bar": int(inbar.sum()),
                         "off_prints": int(off.sum()), "off_size": int(a["size"][off].sum()), "off_prices": sorted(set(np.round(px[off], 6)))[:3],
                         "market": round(float(ref), 6), "off_last_in_bar": bool(off[-1]) if len(off) else None,
                         "spreads_of_this_contract_within_10s": {s: int(len(w)) for s, w in near},
                         "other_spreads_within_10s": {s: int(len(w)) for s, w in spreads if (s, w) not in near and s not in dict(near)},
                         "nearest_spread_trade_ms": round(min(gaps), 3) if gaps else None,
                         "flags_off": sorted(set(int(x) for x in a["flags"][off])), "side_off": sorted(set(chr(x) if isinstance(x, (int, np.integer)) else x.decode() if isinstance(x, bytes) else str(x) for x in a["side"][off]))})
    with pd.option_context("display.width", 320, "display.max_colwidth", 60, "display.max_columns", 30):
        print(pd.DataFrame(rows).to_string(index=False))


def cmd_lags() -> None:
    """For every outright print of the builder's minutes: the distance in milliseconds to the nearest trade of a
    spread it is a leg of (after it, or before it), in bands; the number of prints in each band (no price), and, as a
    diagnosis only (the rule reads no price), how many of them are more than 15 bp away from the last print that
    is more than 2 seconds from any spread trade of the contract. By root, for the years to 2015 and for 2016."""
    from collections import defaultdict
    from experiments import r6_repair as rr
    base = rr.trade_dir("6E", False)
    files = defaultdict(dict)
    for f in sorted(base.glob("*.trades.*.dbn.zst")):
        span, sym = f.name.split(".trades.")[0], f.name.split(".trades.")[1][:-len(".dbn.zst")]
        files[(sym[:2], span)][sym] = f
    edges = [0, 1, 2, 6, 21, 51, 101, 251, 501, 1001, 2001]          # bands [0], [1], 2-5, 6-20, 21-50, ... 1001-2000, above 2000
    names = ["0", "1", "2-5", "6-20", "21-50", "51-100", "101-250", "251-500", "501-1000", "1001-2000", "above 2000"]
    n_all = defaultdict(lambda: np.zeros((2, len(names)), np.int64))
    n_off = defaultdict(lambda: np.zeros((2, len(names)), np.int64))
    for (root, span), fs in sorted(files.items()):
        era = "2016" if span.split("-")[2][:4] == "2016" else "to 2015"
        keys = defaultdict(list)
        for sym, f in fs.items():
            if rr.OUTRIGHT.match(sym):
                continue
            a = db.DBNStore.from_file(f).to_ndarray()
            if len(a):
                for leg in set(rr.LEG.findall(sym)):
                    keys[leg].append(a["ts_event"].astype(np.int64))
        for sym, f in fs.items():
            if not rr.OUTRIGHT.match(sym):
                continue
            a = db.DBNStore.from_file(f).to_ndarray()
            if not len(a):
                continue
            ok, _ = rr.session(a["ts_event"])
            a = a[ok]
            a = a[np.argsort(a["ts_event"], kind="stable")]
            x, px = a["ts_event"].astype(np.int64), a["price"].astype(np.float64)
            if not len(x):
                continue
            if sym in keys:
                k = np.unique(np.concatenate(keys[sym]))
                i = np.searchsorted(k, x, side="right")
                after = np.where(i > 0, x - k[np.maximum(i - 1, 0)], 10**18) // 10**6
                before = np.where(i < len(k), k[np.minimum(i, len(k) - 1)] - x, 10**18) // 10**6
            else:
                after = before = np.full(len(x), 10**12)
            dist, side = np.minimum(after, before), (before < after).astype(int)       # side 0: the spread trade is at or before the print
            clean = dist > 2000
            last = np.maximum.accumulate(np.where(clean, np.arange(len(px)), -1))
            last = np.concatenate([[-1], last[:-1]])
            ref = np.where(last >= 0, px[np.maximum(last, 0)], np.nan)
            off = np.abs(np.log(px / ref)) > 15e-4
            band = np.searchsorted(edges, dist, side="right") - 1
            for sd in (0, 1):
                n_all[(root, era)][sd] += np.bincount(band[side == sd], minlength=len(names))
                n_off[(root, era)][sd] += np.bincount(band[(side == sd) & off], minlength=len(names))
    print("bands, ms to the nearest spread trade of the contract:", names)
    for key in sorted(n_all):
        print(key, "prints", int(n_all[key].sum()))
        print("   spread trade at or before the print: prints", n_all[key][0].tolist(), "| more than 15 bp off", n_off[key][0].tolist())
        print("   spread trade after the print:        prints", n_all[key][1].tolist(), "| more than 15 bp off", n_off[key][1].tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["look", "scan", "levels", "ticks", "residual", "lags"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--day", default=None)
    ap.add_argument("--period", default=None)
    ap.add_argument("--bp", type=float, default=30.0)
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()
    if args.command == "look":
        cmd_look(args.root, args.day, args.period, args.bp, args.show)
    elif args.command == "levels":
        cmd_levels(args.period, args.root)
    elif args.command == "ticks":
        cmd_ticks(args.root, args.day)
    elif args.command == "residual":
        cmd_residual(args.period)
    elif args.command == "lags":
        cmd_lags()
    else:
        cmd_scan(args.period, args.root)


if __name__ == "__main__":
    main()
