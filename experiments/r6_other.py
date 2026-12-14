"""r6_other: do products other than the five currencies carry spread-leg prints at off-market prices? Counts only:
nothing is rebuilt, no panel or raw file is written, no model output is read. Written 2026-11-30, 03:20 UTC.

Check 1, bars only (`levels`, `settle`).

  levels   Every panel (g1-g3, h1-h3, f1, f2, pre17, pre, hold, v2, all, development). For every root-day with an A19
           bounce (experiments/r6_bounce.py): the closes at the bounces (the vendor's bar of the panel's contract in
           the minute of the bounce), whether they all sit on one price, and whether that price is within 2 bp of
           the same contract's last close before 14:00 Chicago of the previous day it traded (the test of
           r6_cause.py `levels`, 14:00 being the settlement time of the currency futures) or before the product's
           own settlement time (SETTLE below). Per panel and root: bounce root-days, how many pass.
  settle   No 30 bp threshold. g1, g2, g3 (and h1, h2, h3 for the currencies, read from the filtered tables of the
           repair). For every kept day and root, S = the panel contract's last close before the reference time of
           the previous day it traded. A session minute counts if its close is within 1 bp of S while the closes of
           the minute before and of the minute after (the builder's grid, last price carried forward) are both more
           than 5 bp away from S. Per root and year, for the reference time 14:00 and for the product's own
           settlement time. Placebo, to judge the statistic: the same count for the level on the other side of the
           day's first price, at the same distance (S' = first^2 / S).

Check 2, trades, a sample (`days`, `ticks`).

  days     The sample, fixed before any quote: roots CL GC ES ZC NG SI; panel days of g3, g2, g1 from 2011-01-01 to
           2014-12-31. Per root: the three days with the most A19 bounces (ties: the earlier day), plus the two
           panel days around the first change of the panel's contract in 2013 (last day on the old contract, first
           day on the new); a root with fewer than three bounce days also gets the two days around the first change
           in 2012. One request per day (two days around a roll in one request when at most 4 calendar days apart):
           trades, parent symbol <ROOT>.FUT, through experiments.r6_download (own folder data/raw_r6, own registry,
           --max-cost 0, only after a $0.00 quote).
  ticks    Per root and day, the builder's minutes (08:30 to 13:15 Chicago): outright prints that carry the time
           stamp of a trade of a spread of the same product that has the contract as a leg (same stamp or up to one
           millisecond after: the rule of the currency repair), their share of prints and size, their size against
           the size of the spread trades, and how far their price is from the market (the median of the 21 nearest
           prints of the same contract that are not matched), median, 95th percentile and maximum in bp. The same
           for 6B on its test days (2014-09-05 .. 09), for comparison.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

from experiments import r5_data_build as b5
from experiments import r5_periods, r6_bounce
from experiments import r6_repair as rr

ROOT = b5.ROOT
RES = b5.RES
TZ = "America/Chicago"
FX = rr.FX
SAMPLE = ("CL", "GC", "ES", "ZC", "NG", "SI")
# daily settlement time of the product, Chicago (the last close before it is the reference price)
SETTLE = {"6E": "14:00", "6J": "14:00", "6B": "14:00", "6A": "14:00", "6C": "14:00", "CL": "13:30", "NG": "13:30", "GC": "12:30",
          "SI": "12:25", "HG": "12:00", "ZC": "13:15", "ZS": "13:15", "ZW": "13:15", "ES": "15:15", "NQ": "15:15", "RTY": "15:15",
          "BTC": "15:00", "ETH": "15:00"}
MONTHS = "FGHJKMNQUVXZ"


# ------------------------------------------------------------------ the sample of check 2


def pick_days() -> dict:
    out = {}
    for root in SAMPLE:
        counts, contract = {}, {}
        for g in ("g3", "g2", "g1"):
            z = np.load(r5_periods.panel_path(g))
            roots = [str(r) for r in z["roots"]]
            if root not in roots:
                continue
            j = roots.index(root)
            n = r6_bounce.bounce_mask(z["ret"])[:, :, j].sum(axis=1)
            for d, k, c in zip([str(x) for x in z["dates"]], n, z["contract"][:, j]):
                if "2011-01-01" <= d <= "2014-12-31":
                    counts[d], contract[d] = int(k), int(c)
        days = sorted(counts)
        top = sorted([d for d in days if counts[d] > 0], key=lambda d: (-counts[d], d))[:3]
        rolls = [(days[i - 1], days[i]) for i in range(1, len(days)) if contract[days[i]] != contract[days[i - 1]]]
        pairs = [next(((a, b) for a, b in rolls if b[:4] == "2013"), None)]
        if len(top) < 3:
            pairs.append(next(((a, b) for a, b in rolls if b[:4] == "2012"), None))
        pairs = [p for p in pairs if p]
        requests = [(d, str((pd.Timestamp(d) + pd.Timedelta(days=1)).date())) for d in top]
        for a, b in pairs:
            if (pd.Timestamp(b) - pd.Timestamp(a)).days <= 4:
                requests.append((a, str((pd.Timestamp(b) + pd.Timedelta(days=1)).date())))
            else:
                requests += [(d, str((pd.Timestamp(d) + pd.Timedelta(days=1)).date())) for d in (a, b)]
        out[root] = {"bounce_days_2011_2014": int(sum(1 for d in days if counts[d] > 0)), "top_bounce_days": {d: counts[d] for d in top},
                     "roll_days": [list(p) for p in pairs], "days": sorted(set(top) | {d for p in pairs for d in p}),
                     "requests": sorted(set(requests))}
    return out


def cmd_days() -> None:
    picks = pick_days()
    (RES / "leg_other_days.json").write_text(json.dumps(picks, indent=1))
    lines = [f"{root} {s} {e}" for root, v in picks.items() for s, e in v["requests"]]
    Path("/tmp/r6_other_requests.txt").write_text("\n".join(lines) + "\n")
    for root, v in picks.items():
        print(root, "bounce days 2011-14:", v["bounce_days_2011_2014"], "| top", v["top_bounce_days"], "| roll", v["roll_days"], "| requests", len(v["requests"]))
    print(len(lines), "requests -> /tmp/r6_other_requests.txt")


# ------------------------------------------------------------------ check 1: bars


BASE = ROOT / "data" / "raw" / "GLBX.MDP3" / "ohlcv-1m"
T0 = 8 * 60 + 35                       # the session starts 08:35; a bar stamped 08:35 + t closes the t-th return (t = 0 ..)
LOOK = 5


def job_ranges() -> list[tuple[str, str, str]]:
    """(first day, end, job id) of every downloaded one-minute-bar job, from the four registries (read only)."""
    out = []
    for n in ("batch_jobs.json", "batch_jobs_v1.json", "r5_batch_jobs.json", "r5_batch_jobs_v1.json"):
        for k, v in json.loads((ROOT / "data" / "raw" / n).read_text()).items():
            if k.startswith("ohlcv-1m|") and v.get("downloaded"):
                out.append((k.split("|")[1], k.split("|")[2], v["id"]))
    return out


class Bars:
    """The vendor's one-minute bars of a root, both ranks, sorted by instrument and time."""

    def __init__(self, root: str, jobs: list[str] | None = None, parquet: Path | None = None):
        ts, iid, close, vol = [], [], [], []
        for rank in (0, 1):
            if parquet is not None:
                df = pd.read_parquet(parquet / f"{root}.v.{rank}.parquet")
                ts.append(df.index.as_unit("ns").asi8)
                iid.append(df["instrument_id"].to_numpy().astype(np.int64))
                close.append(df["close"].to_numpy().astype(float))
                vol.append(df["volume"].to_numpy().astype(np.int64))
                continue
            for f in sorted(f for j in jobs for f in (BASE / j).glob(f"*.ohlcv-1m.{root}.v.{rank}.dbn.zst")):
                a = db.DBNStore.from_file(f).to_ndarray()
                if len(a):
                    ts.append(a["ts_event"].astype(np.int64))
                    iid.append(a["instrument_id"].astype(np.int64))
                    close.append(a["close"].astype(np.float64) / 1e9)
                    vol.append(a["volume"].astype(np.int64))
        if not ts:
            raise FileNotFoundError(root)
        ts, iid, close, vol = (np.concatenate(x) for x in (ts, iid, close, vol))
        o = np.lexsort((ts, iid))
        ts, iid, close, vol = ts[o], iid[o], close[o], vol[o]
        keep = np.r_[True, (iid[1:] != iid[:-1]) | (ts[1:] != ts[:-1])]
        ts, iid, close, vol = ts[keep], iid[keep], close[keep], vol[keep]
        loc = pd.DatetimeIndex(ts, tz="UTC").tz_convert(TZ).tz_localize(None).as_unit("ns").asi8
        self.iid, self.close, self.vol = iid, close, vol
        self.day = loc // (86400 * 10**9)
        self.mod = (loc % (86400 * 10**9)) // (60 * 10**9)
        self.key = iid * 1_000_000 + self.day
        self._ref = {}

    def day_slice(self, iid: int, day: int) -> slice:
        k = iid * 1_000_000 + day
        return slice(int(np.searchsorted(self.key, k, "left")), int(np.searchsorted(self.key, k, "right")))

    def reference(self, iid: int, day: int, ref: int) -> float:
        """The contract's last close in the ten minutes before `ref` (minutes of the day) on the last earlier day
        that has one (at most 5 calendar days back)."""
        if ref not in self._ref:
            idx = np.flatnonzero((self.mod >= ref - 10) & (self.mod < ref))
            self._ref[ref] = (idx, self.key[idx])
        idx, keys = self._ref[ref]
        p = int(np.searchsorted(keys, iid * 1_000_000 + day, "left")) - 1
        if p < 0:
            return np.nan
        i = idx[p]
        if self.iid[i] != iid or day - self.day[i] > 5:
            return np.nan
        return float(self.close[i])

    def grid(self, iid: int, day: int):
        """(price at the 281 grid times as the builder makes it, traded flags, volume by minute) of one day."""
        sl = self.day_slice(iid, day)
        mod, close, vol = self.mod[sl], self.close[sl], self.vol[sl]
        m = (mod >= T0 - LOOK) & (mod < T0 + 280)
        g = np.full(285, np.nan)
        v = np.zeros(285)
        g[mod[m] - (T0 - LOOK)] = close[m]
        v[mod[m] - (T0 - LOOK)] = vol[m]
        traded = np.isfinite(g)
        g = pd.Series(g).ffill().to_numpy()[4:]
        g = pd.Series(g).bfill().to_numpy()
        return g, traded[4:], v[4:]


def minutes(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def all_panels() -> dict[str, Path]:
    out = {g: r5_periods.panel_path(g) for g in ("g1", "g2", "g3")}
    out.update({h: ROOT / "data" / "panel" / f"bars_1m_{h}.npz" for h in ("h1", "h2", "h3")})
    out.update(r6_bounce.existing_panels())
    return out


def bars_for(name: str, root: str, first: str, last: str, ranges) -> Bars:
    if name in ("h1", "h2", "h3") and root in FX:
        return Bars(root, parquet=rr.FILTERED / "ohlcv-1m" / name)
    return Bars(root, jobs=[j for s, e, j in ranges if s <= last and e > first])


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def cmd_levels(only: list[str] | None = None) -> None:
    ranges = job_ranges()
    (RES / "leg_other").mkdir(exist_ok=True)
    for name, path in all_panels().items():
        if only and safe(name) not in only:
            continue
        rows = []
        z = np.load(path)
        if "contract" not in z.files:                      # `all` is hold followed by v2, kept without the contract ids
            print(f"{name}: no contract ids in the panel file, skipped (its days are those of hold and v2)", flush=True)
            continue
        roots, dates = [str(r) for r in z["roots"]], z["dates"].astype("datetime64[D]")
        dint = dates.astype(np.int64)
        bm = r6_bounce.bounce_mask(z["ret"])
        cand = r6_bounce.candidate_mask(z["ret"])
        anyjump = cand.any(axis=2)
        for j, root in enumerate(roots):
            dd = np.flatnonzero(bm[:, :, j].any(axis=1))
            if not len(dd):
                continue
            try:
                bars = bars_for(name, root, str(dates[0]), str(dates[-1]), ranges)
            except FileNotFoundError:
                print(f"{name} {root}: no bar files", flush=True)
                continue
            for d in dd:
                iid, day = int(z["contract"][d, j]), int(dint[d])
                g, traded, vol = bars.grid(iid, day)
                same = bool(np.allclose(np.diff(np.log(g)), z["ret"][d, :, j], atol=1e-9))
                s14 = bars.reference(iid, day, 14 * 60)
                own = bars.reference(iid, day, minutes(SETTLE[root]))
                mirror = g[0] ** 2 / s14 if np.isfinite(s14) else np.nan
                tt = np.flatnonzero(bm[d, :, j])
                medv = float(np.median(vol[1:][traded[1:]])) if traded[1:].any() else np.nan
                for t in tt:
                    ends = np.array([g[t], g[t + 1]])
                    far = ends[np.argmax(np.abs(np.log(ends / np.median(g))))]         # the end further from the day's median price
                    others = [roots[q] for q in range(len(roots)) if q != j and cand[d, max(0, t - 1):t + 2, q].any()]
                    rows.append({"panel": name, "root": root, "day": str(dates[d]), "weekday": pd.Timestamp(str(dates[d])).day_name()[:3],
                                 "time": f"{(T0 + t) // 60:02d}:{(T0 + t) % 60:02d}", "bp": round(1e4 * float(z["ret"][d, t, j]), 1),
                                 "far_price": float(far), "grid_equals_panel": same,
                                 "ref14": s14, "ref_own": own,
                                 "touch14": bool(np.isfinite(s14) and (np.abs(np.log(ends / s14)) <= 2e-4).any()),
                                 "touch_own": bool(np.isfinite(own) and (np.abs(np.log(ends / own)) <= 2e-4).any()),
                                 "touch_mirror": bool(np.isfinite(mirror) and (np.abs(np.log(ends / mirror)) <= 2e-4).any()),
                                 "volume": float(vol[t + 1]), "volume_over_day_median": float(vol[t + 1] / medv) if medv else np.nan,
                                 "day_median_minute_volume": medv, "traded_minutes": int(traded[1:].sum()),
                                 "other_roots_jump_same_minute": " ".join(others)})
            del bars
        pd.DataFrame(rows).to_csv(RES / "leg_other" / f"bounces_{safe(name)}.csv", index=False)
        print(f"{name}: done", flush=True)


def cmd_levels_summary() -> None:
    t = pd.concat([pd.read_csv(f, dtype={"root": str}) for f in sorted((RES / "leg_other").glob("bounces_*.csv"))], ignore_index=True)
    t.to_csv(RES / "leg_other_bounces.csv", index=False)
    day = t.groupby(["panel", "root", "day"]).agg(bounces=("bp", "size"), has14=("ref14", lambda x: bool(np.isfinite(x).all())),
                                                   has_own=("ref_own", lambda x: bool(np.isfinite(x).all())),
                                                   t14=("touch14", "sum"), town=("touch_own", "sum"), tmir=("touch_mirror", "sum"),
                                                   one_price=("far_price", lambda x: bool(x.round(9).nunique() == 1)),
                                                   same=("grid_equals_panel", "all")).reset_index()
    summ = day.groupby(["panel", "root"]).agg(root_days=("day", "size"), bounces=("bounces", "sum"), with_ref14=("has14", "sum"),
                                              pass14=("t14", lambda x: int((x > 0).sum())),
                                              pass14_all_bounces=("t14", lambda x: 0), with_ref_own=("has_own", "sum"),
                                              pass_own=("town", lambda x: int((x > 0).sum())), pass_mirror=("tmir", lambda x: int((x > 0).sum())),
                                              one_price=("one_price", "sum"), grid_equals_panel=("same", "sum")).reset_index()
    full = day.assign(full=(day.t14 == day.bounces)).groupby(["panel", "root"])["full"].sum().reset_index()
    summ["pass14_all_bounces"] = full["full"].to_numpy()
    summ.to_csv(RES / "leg_other_levels.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(summ.to_string(index=False))


def cmd_nature() -> None:
    """What the bounces of the other roots look like, from the bars: time of day, volume of the bounce minute against
    the day's median minute, other roots jumping in the same minute. Periods that do not overlap."""
    t = pd.read_csv(RES / "leg_other_bounces.csv", dtype={"root": str})
    t = t[t.panel.isin(["g3", "g2", "g1", "f2", "f1", "pre17", "hold", "v2"]) & ~t.root.isin(FX)].copy()
    t["co"] = t["other_roots_jump_same_minute"].fillna("").astype(str).str.len() > 0
    rows = []
    for root, g in t.groupby("root"):
        top = g["time"].value_counts().head(3)
        wd = (g["weekday"] + " " + g["time"]).value_counts().head(2)
        rows.append({"root": root, "bounces": len(g), "root_days": g[["panel", "day"]].drop_duplicates().shape[0], "median_bp": float(g.bp.abs().median()),
                     "volume_over_day_median_median": float(g.volume_over_day_median.median()),
                     "share_volume_3x": float((g.volume_over_day_median >= 3).mean()), "share_volume_below_1x": float((g.volume_over_day_median < 1).mean()),
                     "median_minute_volume_of_day": float(g.day_median_minute_volume.median()), "median_volume_in_bounce_minute": float(g.volume.median()),
                     "share_other_root_jumps": float(g.co.mean()), "share_touch14": float(g.touch14.mean()), "share_touch_own": float(g.touch_own.mean()),
                     "top_times": " ".join(f"{k}x{v}" for k, v in top.items()), "top_weekday_times": "; ".join(f"{k} x{v}" for k, v in wd.items())})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "leg_other_nature.csv", index=False)
    with pd.option_context("display.width", 300, "display.float_format", "{:.2f}".format):
        print(out.to_string(index=False))


def cmd_settle() -> None:
    ranges = job_ranges()
    rows = []
    for g, h in (("g1", "h1"), ("g2", "h2"), ("g3", "h3")):
        zg = np.load(r5_periods.panel_path(g))
        for name, z in ((g, zg), (h, np.load(ROOT / "data" / "panel" / f"bars_1m_{h}.npz"))):
            roots, dates = [str(r) for r in z["roots"]], z["dates"].astype("datetime64[D]")
            dint = dates.astype(np.int64)
            for j, root in enumerate(roots):
                if name == h and root not in FX:
                    continue                                   # the same bars as g
                bars = bars_for(name, root, str(dates[0]), str(dates[-1]), ranges)
                for d in range(len(dates)):
                    iid, day = int(z["contract"][d, j]), int(dint[d])
                    gr, traded, _ = bars.grid(iid, day)
                    lg = np.log(gr)
                    row = {"panel": name, "root": root, "year": str(dates[d])[:4], "traded_minutes": int(traded[1:].sum()),
                           "grid_equals_panel": bool(np.allclose(np.diff(lg), z["ret"][d, :, j], atol=1e-9))}
                    for tag, ref in (("14", 14 * 60), ("own", minutes(SETTLE[root]))):
                        s = bars.reference(iid, day, ref)
                        row["has_" + tag] = bool(np.isfinite(s))
                        for kind, level in ((tag, s), ("mirror_" + tag, gr[0] ** 2 / s if np.isfinite(s) else np.nan)):
                            n = 0
                            if np.isfinite(level):
                                a = np.abs(lg - np.log(level))
                                n = int((traded[1:280] & (a[1:280] <= 1e-4) & (a[0:279] > 5e-4) & (a[2:281] > 5e-4)).sum())
                            row["n_" + kind] = n
                    rows.append(row)
                del bars
            print(f"{name}: done", flush=True)
    t = pd.DataFrame(rows)
    out = t.groupby(["panel", "root", "year"]).agg(days=("year", "size"), days_with_ref14=("has_14", "sum"), minutes_14=("n_14", "sum"),
                                                   days_14=("n_14", lambda x: int((x > 0).sum())), placebo_14=("n_mirror_14", "sum"),
                                                   days_with_ref_own=("has_own", "sum"), minutes_own=("n_own", "sum"),
                                                   days_own=("n_own", lambda x: int((x > 0).sum())), placebo_own=("n_mirror_own", "sum"),
                                                   traded_minutes=("traded_minutes", "sum"), grid_equals_panel=("grid_equals_panel", "sum")).reset_index()
    out.to_csv(RES / "leg_other_settle.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(out.to_string(index=False))
        tot = out.groupby(["panel", "root"])[["days", "minutes_14", "days_14", "placebo_14", "minutes_own", "days_own", "placebo_own", "grid_equals_panel"]].sum().reset_index()
        print(tot.to_string(index=False))


# ------------------------------------------------------------------ check 2: trades


def legs_of(symbol: str, root: str) -> list[str]:
    """Outright symbols named in a spread symbol: `CLZ3-CLF4`, or `CL:BF F4-G4-H4` (month codes after the kind)."""
    found = re.findall(rf"{re.escape(root)}[{MONTHS}]\d{{1,2}}", symbol)
    if ":" in symbol and " " in symbol:
        found += [root + tok for tok in symbol.split(" ", 1)[1].split("-") if re.fullmatch(rf"[{MONTHS}]\d{{1,2}}", tok)]
    return sorted(set(found))


def day_trades(job_dir: Path, root: str, day: str) -> dict:
    """symbol -> records of the builder's minutes of `day` (08:30 to 13:15 Chicago), in exchange-time order."""
    lo = pd.Timestamp(day + " 08:30", tz=TZ).tz_convert("UTC").value
    hi = pd.Timestamp(day + " 13:15", tz=TZ).tz_convert("UTC").value
    out = {}
    for f in sorted(job_dir.glob("*.trades.*.dbn.zst")):
        sym = f.name.split(".trades.")[1][:-len(".dbn.zst")]
        a = db.DBNStore.from_file(f).to_ndarray()
        a = a[(a["ts_event"] >= lo) & (a["ts_event"] < hi)]
        if len(a):
            out[sym] = a[np.argsort(a["ts_event"], kind="stable")]
    return out


def leg_stats(a: np.ndarray, k: np.ndarray) -> dict:
    """Prints of one outright against the time stamps `k` of the spread trades it is a leg of."""
    x, px, q = a["ts_event"].astype(np.int64), a["price"].astype(np.float64), a["size"].astype(np.int64)
    i = np.searchsorted(k, x, side="right")
    lag = np.where(i > 0, x - k[np.maximum(i - 1, 0)], 10**18) if len(k) else np.full(len(x), 10**18)
    matched = lag <= rr.AFTER_NS
    placebo = (lag >= 50 * 10**6) & (lag <= 51 * 10**6)              # a window of the same width 50 ms later: chance
    pos = np.flatnonzero(~matched)
    dist = np.full(len(x), np.nan)
    if len(pos):
        for n in np.flatnonzero(matched):
            c = int(np.searchsorted(pos, n))
            w = px[pos[max(0, c - 10):c + 11]]
            dist[n] = 1e4 * np.log(px[n] / np.median(w))
    # strict: the matched print lies outside the range spanned by the last unmatched print before it and the first
    # after it, by more than 15 bp (a print inside a fast move lies between them; a print at a reference price does not)
    outside = np.zeros(len(x))
    if len(pos):
        c = np.searchsorted(pos, np.arange(len(x)))
        before = np.log(px[pos[np.clip(c - 1, 0, len(pos) - 1)]])
        after = np.log(px[pos[np.clip(c, 0, len(pos) - 1)]])
        lo_, hi_ = np.minimum(before, after), np.maximum(before, after)
        outside = 1e4 * np.maximum(0, np.maximum(np.log(px) - hi_, lo_ - np.log(px)))
        outside[~matched] = 0
    # the day's one-minute closes from all prints and from the unmatched prints only, and the A19 bounces of each
    mod = (pd.DatetimeIndex(x, tz="UTC").tz_convert(TZ).tz_localize(None).as_unit("ns").asi8 % (86400 * 10**9)) // (60 * 10**9)
    nb = []
    for keep in (np.ones(len(x), bool), ~matched):
        g = np.full(285, np.nan)
        g[mod[keep] - (T0 - LOOK)] = px[keep]                         # the last print of each minute (time order)
        g = pd.Series(pd.Series(g).ffill().to_numpy()[4:]).bfill().to_numpy()
        r = np.diff(np.log(g))[None, :, None]
        nb.append(int(r6_bounce.bounce_mask(r).sum()) if np.isfinite(r).all() else -1)
    roll = pd.Series(px).rolling(51, center=True, min_periods=5).median().to_numpy()
    off = np.abs(np.log(px / roll)) > 15e-4
    d = np.abs(dist[matched])
    d = d[np.isfinite(d)]
    return {"prints": int(len(x)), "size": int(q.sum()), "matched": int(matched.sum()), "matched_size": int(q[matched].sum()),
            "placebo_matched": int(placebo.sum()),
            "dist_median_bp": float(np.median(d)) if len(d) else np.nan, "dist_p95_bp": float(np.quantile(d, 0.95)) if len(d) else np.nan,
            "dist_max_bp": float(d.max()) if len(d) else np.nan, "matched_over_10bp": int((d > 10).sum()), "matched_over_30bp": int((d > 30).sum()),
            "prints_over_15bp_from_rolling_median": int(off.sum()), "of_which_matched": int((off & matched).sum()),
            "matched_outside_neighbours_15bp": int((outside > 15).sum()), "outside_max_bp": float(outside.max()) if len(outside) else 0.0,
            "bounces_all_prints": nb[0], "bounces_without_matched": nb[1]}


def cmd_ticks() -> None:
    reg = json.loads((rr.RAW6 / "batch_jobs_parent.json").read_text())
    picks = json.loads((RES / "leg_other_days.json").read_text())
    todo = [(root, d, ("bounce" if d in v["top_bounce_days"] else "roll"), tuple(next(r for r in v["requests"] if r[0] <= d < r[1])))
            for root, v in picks.items() for d in v["days"]]
    todo += [("6B", d, "comparison", ("2014-09-05", "2014-09-10")) for d in ("2014-09-05", "2014-09-08", "2014-09-09")]
    panel = {}
    for g in ("g1", "g2", "g3"):
        z = np.load(r5_periods.panel_path(g))
        roots = [str(r) for r in z["roots"]]
        for d, day in enumerate(str(x) for x in z["dates"]):
            for j, r in enumerate(roots):
                panel[(r, day)] = int(z["contract"][d, j])
    rows = []
    for root, day, kind, (s, e) in todo:
        job = reg.get(f"trades|{s}|{e}|{root}.FUT")
        if not job or not job.get("downloaded"):
            rows.append({"root": root, "day": day, "kind": kind, "note": "not downloaded"})
            continue
        tr = day_trades(rr.RAW6 / "GLBX.MDP3" / "trades" / job["id"], root, day)
        out_re = re.compile(rf"^{re.escape(root)}[{MONTHS}]\d{{1,2}}$")
        keys, sp_size, sp_n, n_cal, n_other = defaultdict(list), defaultdict(int), defaultdict(int), 0, 0
        for sym, a in tr.items():
            if out_re.match(sym):
                continue
            legs = legs_of(sym, root)
            cal = bool(re.fullmatch(rf"{re.escape(root)}[{MONTHS}]\d{{1,2}}-{re.escape(root)}[{MONTHS}]\d{{1,2}}", sym))
            n_cal += len(a) if cal else 0
            n_other += 0 if cal else len(a)
            for leg in legs:
                keys[leg].append(a["ts_event"].astype(np.int64))
                sp_size[leg] += int(a["size"].sum())
                sp_n[leg] += len(a)
        iid = panel.get((root, day))
        tot = defaultdict(float)
        mine = None
        for sym, a in tr.items():
            if not out_re.match(sym):
                continue
            k = np.unique(np.concatenate(keys[sym])) if sym in keys else np.zeros(0, np.int64)
            st = leg_stats(a, k)
            st.update({"spread_trades": sp_n.get(sym, 0), "spread_size": sp_size.get(sym, 0)})
            for c in ("prints", "size", "matched", "matched_size", "placebo_matched", "matched_over_10bp", "matched_over_30bp",
                      "prints_over_15bp_from_rolling_median", "of_which_matched"):
                tot[c] += st[c]
            if iid is not None and (a["instrument_id"] == iid).any():
                mine = {"contract": sym, **st}
        row = {"root": root, "day": day, "kind": kind, "symbols": len(tr), "calendar_spread_trades": n_cal, "other_spread_trades": n_other,
               **{"all_" + c: int(v) for c, v in tot.items()}}
        if mine:
            row.update(mine)
            row["matched_size_over_spread_size"] = mine["matched_size"] / mine["spread_size"] if mine["spread_size"] else np.nan
        rows.append(row)
        print({c: (round(v, 2) if isinstance(v, float) else v) for c, v in row.items()}, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(RES / "leg_other_ticks.csv", index=False)
    cols = [c for c in ("root", "day", "kind", "contract", "prints", "matched", "placebo_matched", "spread_trades", "matched_size_over_spread_size",
                        "dist_median_bp", "dist_p95_bp", "dist_max_bp", "matched_over_10bp", "matched_over_30bp",
                        "matched_outside_neighbours_15bp", "outside_max_bp", "bounces_all_prints", "bounces_without_matched",
                        "all_prints", "all_matched", "calendar_spread_trades", "other_spread_trades", "symbols", "note") if c in t]
    with pd.option_context("display.width", 300, "display.max_rows", 100, "display.float_format", "{:.2f}".format):
        print(t[cols].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["days", "levels", "levels-summary", "nature", "settle", "ticks"])
    ap.add_argument("--panels", nargs="*", default=None)
    args = ap.parse_args()
    {"days": cmd_days, "levels": lambda: cmd_levels(args.panels), "levels-summary": cmd_levels_summary, "nature": cmd_nature, "settle": cmd_settle,
     "ticks": cmd_ticks}[args.command]()


if __name__ == "__main__":
    main()
