"""The wider universe of idea 3 (results/CONFIRMATION_PLAN_2.md): more contracts, the same construction.

    spdcov.wide.series(name) -> CovSeries        spdcov.wide.panel(name) -> Panel

Names: `<prefix>n<N>_<base>` with prefix `wide_` (2024-11-01 to 2026-11-01), `hold_wide_` (2022-11-01 to 2024-11-01)
or `pre_wide_` (2021-02-08 to 2022-11-01), N the number of contracts (the first N of the universe order) and base
one of `tick_daily`, `tick_half`, `tick_w70`, `tick_w35`, `tick_w15` (mid-quote estimator) or `daily`, `half`, `w70`
(one-minute bars). spdcov.data routes these names here.

Nothing in the construction is new. The functions below are copies of the project's own, taken on 2026-11-29 so
that this module does not change while pipeline/panel.py, pipeline/ticks.py, spdcov/rk.py and experiments/t0*.py
are being edited for another period, with the paths changed to read the raw files of both data/raw (read-only;
the 18 original roots) and data/raw_wide (the added roots) and to write under data/wide/:

    session_table, longest_gap, best_contract, day_rules    pipeline/panel.py (day_rules is the body of its main)
    make_info, _session_rows, quotes_table, quote_files      pipeline/ticks.py (quotes only; no trades are used)
    ffill_rows, calendar_halves, corr_condition, needed_shrink   spdcov/rk.py
    fix_zero_variance, main_interval                         experiments/t04_series.py
    bar_halves                                               experiments/t03_estimators.py

Two things differ from the copies' sources, both stated in results/w_wide/SUMMARY.md: PAUSED (the roots whose
book before the first trade after 08:30:00 is stale) also lists the added grain, oilseed and livestock roots,
which have the same morning pause as ZC, ZS and ZW; and the bars of a period are cut to its dates.

The universe rule (written before any bar of a candidate was downloaded; results/w_wide/SUMMARY.md section 1) is
`select_universe` and `nested_order`. Its result is data/wide/universe.json.

Files (all under data/wide/ on the instance):
    universe.json                       the order of the roots and the nested sizes
    panel_<period>.npz                  one-minute panel of the largest universe (layout of data/panel/bars_1m_*.npz)
    quotes/<period>/parts/<ROOT>/<YYYYMM>.v<rank>.npz, quotes/<period>/<ROOT>.npz, quotes/<period>/stats.csv
    grid_<period>.npy                   (days, 16801, n) log mid-quote at each second of the session
    est/<period>_w<window>.npz          matrices of the largest universe before regularisation, with half-sample versions
    shrink.json                         the shrinkage of every series, fixed on 2024-26
    cov/<name>.npz                      the series
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov.data import CovSeries, Panel
from spdcov.rcov import realized_cov, shrink_to_diagonal, to_corr

ROOT = Path(__file__).resolve().parents[1]
# SPDCOV_WIDE_DIR: a scratch directory for a dry run (series and result files of the build go there, nothing else changes).
SCRATCH = os.environ.get("SPDCOV_WIDE_DIR")
WIDE = Path(SCRATCH) if SCRATCH else ROOT / "data" / "wide"
RESULTS = Path(SCRATCH) / "results" if SCRATCH else ROOT / "results" / "w_wide"
RAW_DIRS = (ROOT / "data" / "raw" / "GLBX.MDP3", ROOT / "data" / "raw_wide" / "GLBX.MDP3")
REFERENCE_PANEL = ROOT / "data" / "panel" / "bars_1m_v2.npz"   # the 494 reference days of the universe rule
PERIODS = {"dev": ("2024-11-01", "2026-11-01"), "hold": ("2022-11-01", "2024-11-01"), "pre": ("2021-02-08", "2022-11-01")}
PREFIX = {"wide_": "dev", "hold_wide_": "hold", "pre_wide_": "pre"}
PREFIX_OF = {v: k for k, v in PREFIX.items()}

ORIGINAL = ["BTC", "ETH", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
CANDIDATES = {
    "rates": ["ZT", "ZF", "ZN", "TN", "ZB", "UB", "SR3", "ZQ"],
    "fx": ["6S", "6N", "6M", "6L"],
    "energy": ["HO", "RB", "BZ"],
    "metals": ["PL", "PA"],
    "agriculture": ["ZL", "ZM", "KE", "LE", "HE", "GF", "ZO"],
    "equity": ["YM", "EMD", "NKD"],
}
ALL_CANDIDATES = [r for g in CANDIDATES.values() for r in g]

# the rule (results/w_wide/SUMMARY.md, section 1)
R1_MIN_SHARE = 0.90     # share of reference days with a trade in the first ten and in the last ten session minutes
R2_MAX_FAIL = 0.05      # a candidate must fail the day rules on fewer than this share of the reference days
R3_MIN_DAYS = 420       # the joint panel must keep at least this many reference days
MAX_ADDED = 27
NESTED = (18, 27, 36)   # and the maximum

# the panel rules of the holdout panel
TZ = "America/Chicago"
SESSION = ("08:35", "13:15")
LOOKBACK = 5
MIN_ACTIVE = 0.5
MAX_GAP = 20
FLAT_WINDOW = 70
RANKS = (0, 1)

# the tick rules of pipeline/ticks.py
SESSION_S = 16800
SEED_S = 300
GRID = SESSION_S + SEED_S + 1
PAUSED = ("ZC", "ZS", "ZW", "ZL", "ZM", "KE", "ZO", "LE", "HE", "GF")
MAX_SPREAD_MULT = 10.0
UNDEF_PX = np.iinfo(np.int64).max
NS = 1_000_000_000

WINDOWS = (280, 140, 70, 35, 15)
MAX_COND = 1e3
SHRINK_GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
# shrinkage procedure of the existing series: a constant (that of the bar configuration) or the data rule (None)
TICK_BASES = {"tick_daily": (280, 0.0), "tick_half": (140, 0.0), "tick_w70": (70, 0.05), "tick_w35": (35, None), "tick_w15": (15, None)}
BAR_BASES = {"daily": (280, 0.0), "half": (140, 0.0), "w70": (70, 0.05)}
NAME = re.compile(r"^(wide_|hold_wide_|pre_wide_)n(\d+)_(tick_daily|tick_half|tick_w70|tick_w35|tick_w15|daily|half|w70)$")


# ------------------------------------------------------------------ bars -> panel (copies of pipeline/panel.py)

BAR_FILE = re.compile(r"glbx-mdp3-(\d{8})-(\d{8})\.ohlcv-1m\.(.+)\.v\.(\d)\.dbn\.zst$")


def bar_files(root: str, rank: int, period: str, raw_dirs=RAW_DIRS) -> list[Path]:
    """The ohlcv-1m files of a root and rank that cover a period: for 2024-26 the single streamed file when it
    exists (as pipeline.panel.load_root does), else the monthly files of the batch jobs."""
    start, end = (pd.Timestamp(d) for d in PERIODS[period])
    if period == "dev":
        for base in raw_dirs:
            single = Path(base) / "ohlcv-1m" / (f"{root}.dbn.zst" if rank == 0 else f"{root}.v{rank}.dbn.zst")
            if single.exists():
                return [single]
    found = {}
    for base in raw_dirs:
        for f in sorted((Path(base) / "ohlcv-1m").glob(f"*/glbx-mdp3-*.ohlcv-1m.{root}.v.{rank}.dbn.zst")):
            m = BAR_FILE.match(f.name)
            if m and pd.Timestamp(m.group(1)) < end and pd.Timestamp(m.group(2)) >= start:
                found.setdefault(f.name, f)
    return [found[k] for k in sorted(found)]


def load_bars(root: str, rank: int, period: str) -> pd.DataFrame:
    """One-minute bars of a root inside the period: instrument, close, volume, indexed by Chicago time."""
    import databento as db
    files = bar_files(root, rank, period)
    if not files:
        raise FileNotFoundError(f"no ohlcv-1m files for {root}.v.{rank} in period {period}")
    df = pd.concat([db.DBNStore.from_file(f).to_df() for f in files])
    df = df[["instrument_id", "close", "volume"]]
    df.index = df.index.tz_convert(TZ)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    start, end = (pd.Timestamp(d, tz=TZ) for d in PERIODS[period])
    return df[(df.index >= start) & (df.index < end)]


def session_table(df: pd.DataFrame, start: str, end: str, lookback: int) -> dict[str, pd.DataFrame]:
    """Per-day tables on the minute grid of the session for one contract series (copy of pipeline.panel).

    px      price at grid times start + k minutes, k = 0..n (last trade at or before that time)
    traded  whether there was a trade in the minute ending at grid time k, k = 1..n
    info    session volume, instrument id, number of instruments seen
    """
    day = df.index.normalize()
    t0, t1 = pd.Timedelta(start + ":00"), pd.Timedelta(end + ":00")
    n_steps = int((t1 - t0) / pd.Timedelta("1min"))
    # a bar stamped m covers [m, m+1) and its close is the price at grid time m+1
    k = np.asarray(((df.index - day) - t0) // pd.Timedelta("1min") + 1)
    keep = (k >= 1 - lookback) & (k <= n_steps)
    d = pd.DataFrame({"day": day[keep].tz_localize(None), "k": k[keep], "px": df["close"].to_numpy()[keep],
                      "vol": df["volume"].to_numpy()[keep], "iid": df["instrument_id"].to_numpy()[keep]})
    px = d.pivot(index="day", columns="k", values="px").reindex(columns=range(1 - lookback, n_steps + 1))
    traded = px.notna().loc[:, 1:]
    px = px.ffill(axis=1).loc[:, 0:].bfill(axis=1)
    sess = d[d["k"] >= 1].groupby("day")
    info = pd.DataFrame({"volume": sess["vol"].sum(), "iid": sess["iid"].first(), "n_iid": d.groupby("day")["iid"].nunique()})
    info = info.reindex(px.index)
    info["volume"] = info["volume"].fillna(0)
    return {"px": px, "traded": traded, "info": info}


def longest_gap(traded: pd.DataFrame) -> pd.Series:
    """Longest run of consecutive minutes without a trade, per day."""
    x = ~traded.fillna(False).to_numpy().astype(bool)
    cur = np.zeros(len(x), int)
    best = np.zeros(len(x), int)
    for m in range(x.shape[1]):
        cur = (cur + 1) * x[:, m]
        best = np.maximum(best, cur)
    return pd.Series(best, index=traded.index)


def best_contract(tables: dict[int, dict[str, pd.DataFrame]], days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """For each day take the rank with the larger session volume."""
    vol = pd.DataFrame({r: tables[r]["info"]["volume"].reindex(days).fillna(-1) for r in RANKS})
    pick = vol.idxmax(axis=1)  # ties go to rank 0
    out = {}
    for name in ("px", "traded", "info"):
        parts = [tables[r][name].reindex(days)[pick == r] for r in RANKS]
        out[name] = pd.concat(parts).sort_index()
    out["info"]["rank"] = pick
    return out


def day_rules(chosen: dict[str, dict[str, pd.DataFrame]], roots: list[str], min_active: float = MIN_ACTIVE, max_gap: int = MAX_GAP,
              flat_window: int = FLAT_WINDOW) -> dict[str, pd.DataFrame]:
    """The day rules of pipeline.panel per root: ok (days x roots), activity, gap."""
    activity = pd.DataFrame({r: chosen[r]["traded"].fillna(False).mean(axis=1) for r in roots})
    has_px = pd.DataFrame({r: chosen[r]["px"].notna().all(axis=1) for r in roots})
    one_contract = pd.DataFrame({r: chosen[r]["info"]["n_iid"].fillna(0) <= 1 for r in roots})
    gap = pd.DataFrame({r: longest_gap(chosen[r]["traded"]) for r in roots})
    ok = (activity >= min_active) & has_px & one_contract & (gap < max_gap)
    if flat_window:
        w = flat_window
        for r in roots:
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.diff(np.log(chosen[r]["px"].to_numpy(float)), axis=1)
            k = d.shape[1] // w
            moved = np.nansum(d[:, :k * w].reshape(len(d), k, w) ** 2, axis=2) > 0
            ok[r] &= moved.all(axis=1)
    return {"ok": ok, "activity": activity, "gap": gap}


def _root_tables(root: str, period: str) -> dict:
    return {r: session_table(load_bars(root, r, period), *SESSION, LOOKBACK) for r in RANKS}


def load_tables(roots: list[str], period: str, n_jobs: int = 8) -> dict:
    """root -> rank -> session tables, read in parallel."""
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=min(n_jobs, 8, len(roots)))(delayed(_root_tables)(r, period) for r in roots)
    return dict(zip(roots, out))


def weekdays_of(tables: dict) -> pd.DatetimeIndex:
    days = pd.DatetimeIndex(sorted(set().union(*[set(t[r]["px"].index) for t in tables.values() for r in RANKS])))
    return days[days.dayofweek < 5]


def choose(tables: dict, roots: list[str], weekdays: pd.DatetimeIndex) -> dict:
    return {root: best_contract(tables[root], weekdays) for root in roots}


def panel_arrays(chosen: dict, roots: list[str], days: pd.DatetimeIndex) -> dict:
    """The arrays of data/panel/bars_1m_*.npz for the given days."""
    ret = np.stack([np.diff(np.log(chosen[r]["px"].loc[days].to_numpy()), axis=1) for r in roots], axis=-1)
    traded = np.stack([chosen[r]["traded"].loc[days].to_numpy().astype(bool) for r in roots], axis=-1)
    volume = np.stack([chosen[r]["info"]["volume"].loc[days].to_numpy() for r in roots], axis=-1)
    rank = np.stack([chosen[r]["info"]["rank"].loc[days].to_numpy().astype(int) for r in roots], axis=-1)
    contract = np.stack([chosen[r]["info"]["iid"].loc[days].to_numpy().astype(np.int64) for r in roots], axis=-1)
    assert np.isfinite(ret).all()
    start_min = int(pd.Timedelta(SESSION[0] + ":00") / pd.Timedelta("1min"))
    return {"ret": ret, "traded": traded, "volume": volume, "rank": rank, "contract": contract,
            "dates": days.to_numpy().astype("datetime64[D]"), "roots": np.array(roots), "minutes": start_min + 1 + np.arange(ret.shape[1])}


def panel_path(period: str) -> Path:
    return WIDE / f"panel_{period}.npz"


def build_panel(period: str, roots: list[str], n_jobs: int = 8) -> dict:
    """The one-minute panel of `roots` for a period: the days on which every root passes the day rules."""
    tables = load_tables(roots, period, n_jobs)
    weekdays = weekdays_of(tables)
    chosen = choose(tables, roots, weekdays)
    rules = day_rules(chosen, roots)
    good = rules["ok"].all(axis=1)
    days = weekdays[good.to_numpy()]
    arrays = panel_arrays(chosen, roots, days)
    WIDE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(panel_path(period), **arrays)
    dropped = pd.DataFrame({"weekday": weekdays[~good.to_numpy()].day_name(),
                            "roots_failing": [" ".join(f"{r}({rules['activity'].loc[d, r]:.2f},{rules['gap'].loc[d, r]})" for r in roots if not rules["ok"].loc[d, r])
                                              for d in weekdays[~good.to_numpy()]]}, index=weekdays[~good.to_numpy()])
    return {"arrays": arrays, "weekdays": weekdays, "ok": rules["ok"], "dropped": dropped}


# ------------------------------------------------------------------ the universe rule

def nested_order(groups: dict[str, list[str]], activity: dict[str, float]) -> list[str]:
    """The order of the additions: inside a group by activity, highest first (ties: the order of the list); the
    groups are dealt one at a time (the first of each group, then the second of each, ...)."""
    queues = [sorted(members, key=lambda r: -activity[r]) for members in groups.values()]
    out = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def select_universe(ok: pd.DataFrame, edge: pd.Series, activity: pd.Series, groups: dict[str, list[str]] = CANDIDATES,
                    min_share: float = R1_MIN_SHARE, max_fail: float = R2_MAX_FAIL, min_days: int = R3_MIN_DAYS,
                    max_added: int = MAX_ADDED) -> dict:
    """The rule on the reference days.

    ok        (reference days x candidates) whether the candidate passes the day rules on the day
    edge      per candidate: share of reference days with a trade in the first ten and in the last ten minutes
    activity  per candidate: share of session minutes with a trade on the reference days
    Returns the table of the rule per candidate, the additions in order and the reference days kept."""
    cands = [r for g in groups.values() for r in g]
    fails = (~ok[cands]).sum()
    n_ref = len(ok)
    r1 = {r: bool(edge[r] >= min_share) for r in cands}
    r2 = {r: bool(fails[r] / n_ref < max_fail) for r in cands}
    keep = [r for r in cands if r1[r] and r2[r]]
    removed = []
    while keep and int(ok[keep].all(axis=1).sum()) < min_days:
        worst = max(keep, key=lambda r: (fails[r], cands.index(r)))
        keep.remove(worst)
        removed.append(worst)
    order = nested_order({g: [r for r in m if r in keep] for g, m in groups.items()}, {r: float(activity[r]) for r in cands})
    cut = order[max_added:]
    order = order[:max_added]
    table = pd.DataFrame({"group": {r: g for g, m in groups.items() for r in m}, "activity": activity[cands], "edge_share": edge[cands],
                          "failing_days": fails, "failing_share": fails / n_ref, "R1": pd.Series(r1), "R2": pd.Series(r2)}).loc[cands]
    table["status"] = ["added" if r in order else "removed by R3" if r in removed else "over the cap" if r in cut else
                       "fails R1" if not r1[r] else "fails R2" for r in cands]
    table["position"] = [18 + order.index(r) + 1 if r in order else 0 for r in cands]
    return {"table": table, "order": order, "removed_r3": removed, "over_cap": cut,
            "reference_days_kept": int(ok[order].all(axis=1).sum()) if order else n_ref}


def universe_path() -> Path:
    return WIDE / "universe.json"


def load_universe() -> dict:
    return json.loads(universe_path().read_text())


def nested_sizes(n_max: int) -> list[int]:
    return [n for n in NESTED if n < n_max] + [n_max]


# ------------------------------------------------------------------ quotes (copies of pipeline/ticks.py)

QUOTE_FILE = re.compile(r"glbx-mdp3-(\d{8})-(\d{8})\.bbo-1s\.(.+)\.v\.(\d)\.dbn\.zst$")


def make_info(dates: np.ndarray, roots: list[str], rank: np.ndarray, contract: np.ndarray) -> dict:
    """Days, contracts and the UTC nanosecond of each session start (08:35:00 Chicago, daylight saving included)."""
    dates = np.asarray(dates).astype("datetime64[D]")
    start = (pd.DatetimeIndex(dates) + pd.Timedelta(SESSION[0] + ":00")).tz_localize(TZ).tz_convert("UTC")
    start_ns = start.tz_localize(None).as_unit("ns").asi8
    return {"dates": dates, "roots": list(roots), "rank": np.asarray(rank), "contract": np.asarray(contract),
            "start_ns": start_ns, "month": np.array([str(d)[:7].replace("-", "") for d in dates])}


def panel_info(period: str) -> dict:
    z = np.load(panel_path(period))
    return make_info(z["dates"], [str(r) for r in z["roots"]], z["rank"], z["contract"])


def quote_files(root: str, period: str, raw_dirs=RAW_DIRS) -> list[dict]:
    """Raw monthly bbo-1s files of a root that overlap the period: path, month (YYYYMM), rank, and whether the
    download is complete (size equal to the job manifest). One file per month and rank (the first complete one)."""
    start, end = (pd.Timestamp(d) for d in PERIODS[period])
    out = {}
    for base in raw_dirs:
        for job in sorted((Path(base) / "bbo-1s").glob("*")):
            if not job.is_dir():
                continue
            sizes = {}
            manifest = job / "manifest.json"
            if manifest.exists():
                try:
                    sizes = {f["filename"]: f["size"] for f in json.loads(manifest.read_text())["files"]}
                except (json.JSONDecodeError, KeyError):
                    sizes = {}
            for f in sorted(job.glob(f"glbx-mdp3-*.bbo-1s.{root}.v.*.dbn.zst")):
                m = QUOTE_FILE.match(f.name)
                if not m or m.group(3) != root:
                    continue
                if not (pd.Timestamp(m.group(1)) < end and pd.Timestamp(m.group(2)) >= start):
                    continue
                complete = bool(sizes) and sizes.get(f.name) == f.stat().st_size
                key = (m.group(1)[:6], int(m.group(4)))
                if key not in out or (complete and not out[key]["complete"]):
                    out[key] = {"path": f, "month": key[0], "rank": key[1], "complete": complete}
    return [out[k] for k in sorted(out)]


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


def quotes_table(a: np.ndarray, root: str, rank: int, info: dict, paused=PAUSED) -> dict:
    """Valid session quotes of the panel's contract from the records of one raw file (copy of pipeline.ticks)."""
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
    if root in paused:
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
    out_d, out_g = d[ok], g[ok]
    mid, spread = 0.5 * (bid[ok] + ask[ok]), spread[ok]
    if len(out_g):  # one row per second: keep the last
        last = np.r_[(out_g[1:] != out_g[:-1]) | (out_d[1:] != out_d[:-1]), True]
        out_d, out_g, mid, spread = out_d[last], out_g[last], mid[last], spread[last]
    return {"day": out_d.astype(np.int16), "g": out_g.astype(np.int32), "mid": mid, "spread": spread.astype(np.float32),
            "stat_rows": n_raw, "stat_no_quote": np.bincount(d[~has], minlength=n_days),
            "stat_crossed": np.bincount(d[crossed], minlength=n_days), "stat_stale": np.bincount(d[stale], minlength=n_days),
            "stat_wide": np.bincount(d[wide], minlength=n_days), "stat_kept": np.bincount(out_d, minlength=n_days),
            "median_spread": med, "raw_records": len(a)}


def quotes_dir(period: str) -> Path:
    return WIDE / "quotes" / period


def part_path(period: str, root: str, month: str, rank: int) -> Path:
    return quotes_dir(period) / "parts" / root / f"{month}.v{rank}.npz"


def needed_parts(root: str, info: dict) -> list[tuple[str, int]]:
    col = info["roots"].index(root)
    return sorted({(m, int(r)) for m, r in zip(info["month"], info["rank"][:, col])})


def extract_root(root: str, period: str) -> list[str]:
    """Every raw bbo-1s file of the root that the panel needs and that is not done yet -> a part file."""
    import databento as db
    info = panel_info(period)
    need = set(needed_parts(root, info))
    lines = []
    have = set()
    for f in quote_files(root, period):
        key = (f["month"], f["rank"])
        if key not in need:
            continue
        have.add(key)
        out = part_path(period, root, *key)
        if out.exists():
            continue
        if not f["complete"]:
            lines.append(f"{root} {f['month']} v.{f['rank']}: raw file incomplete, skipped")
            continue
        t0 = time.time()
        try:
            res = quotes_table(db.DBNStore.from_file(f["path"]).to_ndarray(), root, f["rank"], info)
        except Exception as exc:  # noqa: BLE001  a damaged file must not stop the other months
            lines.append(f"{root} {f['month']} v.{f['rank']}: FAILED {type(exc).__name__}: {exc}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp.npz")
        np.savez_compressed(tmp, **res)
        os.replace(tmp, out)
        lines.append(f"{root} {f['month']} v.{f['rank']}: {res['raw_records']:,} records -> {len(res['day']):,} rows on "
                     f"{int((res['stat_kept'] > 0).sum())} days in {time.time() - t0:.1f} s")
    for key in sorted(need - have):
        lines.append(f"{root} {key[0]} v.{key[1]}: no raw file, MISSING")
    return lines


def consolidate_root(root: str, period: str) -> dict:
    """Parts -> quotes/<period>/<ROOT>.npz with mid, spread (days, 17101), NaN where there is no valid sample."""
    info = panel_info(period)
    n_days = len(info["dates"])
    parts = [part_path(period, root, m, r) for m, r in needed_parts(root, info)]
    missing = [p.name for p in parts if not p.exists()]
    loaded = [np.load(p) for p in parts if p.exists()]
    stats = pd.DataFrame({"root": root, "date": info["dates"]})
    for k in sorted({k for z in loaded for k in z.files if k.startswith("stat_")}):
        stats[k[5:]] = sum(z[k] for z in loaded)
    mid = np.full((n_days, GRID), np.nan)
    spread = np.full((n_days, GRID), np.nan, np.float32)
    med = np.full(n_days, np.nan)
    for z in loaded:
        mid[z["day"], z["g"]] = z["mid"]
        spread[z["day"], z["g"]] = z["spread"]
        med = np.where(np.isfinite(z["median_spread"]), z["median_spread"], med)
    stats["median_spread"] = med
    quotes_dir(period).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(quotes_dir(period) / f"{root}.npz", mid=mid, spread=spread, dates=info["dates"])
    return {"root": root, "stats": stats, "missing": missing}


def ffill_rows(x: np.ndarray) -> np.ndarray:
    """Forward fill NaN along axis 1, then fill leading NaN with the first valid value."""
    ok = np.isfinite(x)
    idx = np.where(ok, np.arange(x.shape[1])[None], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = np.take_along_axis(x, idx, axis=1)
    first = ok.argmax(axis=1)
    lead = np.arange(x.shape[1])[None] < first[:, None]
    return np.where(lead, x[np.arange(len(x)), first][:, None], out)


def grid_path(period: str) -> Path:
    return WIDE / f"grid_{period}.npy"


def _one_grid(root: str, period: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.load(quotes_dir(period) / f"{root}.npz")["mid"]
    ok = np.isfinite(m)
    first = np.where(ok.any(1), ok.argmax(1), GRID) - SEED_S    # seconds after 08:35:00 of the first valid quote
    return np.log(ffill_rows(m)[:, SEED_S:]), ok[:, SEED_S:].mean(1), first


def build_grid(period: str, n_jobs: int = 8) -> dict:
    """grid_<period>.npy: (days, 16801, n) log mid-quote at each whole second of the session (last valid sample at
    or before it, from 08:30:00 on; the day's first valid quote is used backwards before it)."""
    from joblib import Parallel, delayed
    roots = panel_info(period)["roots"]
    res = Parallel(n_jobs=min(n_jobs, 8))(delayed(_one_grid)(r, period) for r in roots)
    grid = np.stack([r[0] for r in res], axis=-1)
    np.save(grid_path(period), grid)
    fresh = np.stack([r[1] for r in res], axis=-1)
    first = np.stack([r[2] for r in res], axis=-1)
    np.save(WIDE / f"grid_{period}_fresh.npy", fresh)
    return {"grid": grid, "fresh": fresh, "first_valid_s": first, "roots": roots}


# ------------------------------------------------------------------ estimators and regularisation (copies)

def main_interval(window: int) -> int:
    """Seconds between mid-quote returns: 30 for windows of 70 minutes and more, 15 below (t04_series.main_for)."""
    return 30 if window >= 70 else 15


def calendar_cov(grid: np.ndarray, window_min: int, interval_s: int, chunk: int = 40) -> np.ndarray:
    """Realized covariance of `interval_s`-second returns of a one-second price grid (days, S + 1, n), averaged
    over the grid offsets (rk.calendar_cov), computed in blocks of days to bound memory."""
    return np.concatenate([realized_cov(np.diff(np.asarray(grid[a:a + chunk]), axis=1), window_min * 60, interval_s, True)
                           for a in range(0, len(grid), chunk)])


def calendar_halves(grid: np.ndarray, window_min: int, interval_s: int) -> tuple[np.ndarray, np.ndarray]:
    """The estimator on the odd and on the even `interval_s`-second returns of each window (grid offset 0, no
    subsampling), each rescaled to the full window (rk.calendar_halves)."""
    days, s1, n = grid.shape
    w = window_min * 60
    k = (s1 - 1) // w
    m = w // interval_s
    if w % interval_s:
        raise ValueError("interval must divide the window")
    pts = np.asarray(grid[:, : k * w + 1: interval_s])
    r = np.diff(pts, axis=1).reshape(days, k, m, n)
    h = m // 2
    ra, rb = r[:, :, 0:2 * h:2], r[:, :, 1:2 * h:2]
    scale = m / h
    return scale * np.einsum("dkti,dktj->dkij", ra, ra), scale * np.einsum("dkti,dktj->dkij", rb, rb)


def bar_halves(ret: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    days, minutes, n = ret.shape
    k = minutes // window
    r = ret[:, : k * window].reshape(days, k, window, n)
    h = window // 2
    ra, rb = r[:, :, 0:2 * h:2], r[:, :, 1:2 * h:2]
    return (window / h) * np.einsum("dkti,dktj->dkij", ra, ra), (window / h) * np.einsum("dkti,dktj->dkij", rb, rb)


def fix_zero_variance(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Set non-positive variances to the smallest positive variance of that asset in the series (days, k, n, n).
    Returns the matrices and (days, k) which of them were changed."""
    v = np.diagonal(c, axis1=-2, axis2=-1)
    bad = v <= 0
    if not bad.any():
        return c, bad.any(-1)
    floor = np.where(v > 0, v, np.inf).min(axis=(0, 1))
    c = c.copy()
    i = np.arange(c.shape[-1])
    c[..., i, i] = np.where(bad, floor, v)
    return c, bad.any(-1)


def corr_condition(c: np.ndarray) -> np.ndarray:
    """Condition number of the correlation matrix of each covariance matrix (inf when an asset has zero variance
    or the smallest eigenvalue is not positive)."""
    v = np.diagonal(c, axis1=-2, axis2=-1)
    ok = (v > 0).all(-1) & np.isfinite(c).all((-1, -2))
    out = np.full(c.shape[:-2], np.inf)
    if ok.any():
        w = np.linalg.eigvalsh(to_corr(c[ok]))
        out[ok] = np.where(w[:, 0] > 0, w[:, -1] / np.where(w[:, 0] > 0, w[:, 0], 1.0), np.inf)
    return out


def needed_shrink(c: np.ndarray, max_cond: float = MAX_COND, grid=SHRINK_GRID) -> float:
    """Smallest weight on the diagonal in `grid` for which every matrix has a correlation condition number of at
    most max_cond (the largest of the grid if none does)."""
    for a in grid:
        if corr_condition(shrink_to_diagonal(c, a) if a else c).max() <= max_cond:
            return float(a)
    return float(grid[-1])


def est_path(period: str, window: int) -> Path:
    return WIDE / "est" / f"{period}_w{window}.npz"


def build_estimates(period: str, window: int, grid: np.ndarray | None = None) -> Path:
    """Matrices of the largest universe before regularisation: `tick` (the mid-quote estimator of the window),
    `tick_a`, `tick_b` (its half-sample versions), `bar` (one-minute bars) and `bar_a`, `bar_b`; (days, k, n, n)."""
    grid = np.load(grid_path(period), mmap_mode="r") if grid is None else grid
    s = main_interval(window)
    out = {"tick": calendar_cov(grid, window, s)}
    out["tick_a"], out["tick_b"] = calendar_halves(grid, window, s)
    ret = np.load(panel_path(period))["ret"]
    out["bar"] = realized_cov(ret, window)
    out["bar_a"], out["bar_b"] = bar_halves(ret, window)
    path = est_path(period, window)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return path


# ------------------------------------------------------------------ the series

def parse(name: str) -> tuple[str, int, str]:
    """`hold_wide_n36_tick_w15` -> ("hold", 36, "tick_w15")."""
    m = NAME.match(name)
    if not m:
        raise KeyError(f"not a wide configuration name: {name}")
    return PREFIX[m.group(1)], int(m.group(2)), m.group(3)


def config_name(period: str, n: int, base: str) -> str:
    return f"{PREFIX_OF[period]}n{n}_{base}"


def shrink_path() -> Path:
    return WIDE / "shrink.json"


def regularise(raw: np.ndarray, shrink: float | None) -> tuple[np.ndarray, dict]:
    """The steps of t04_series.build: zero variances floored, then one shrinkage weight for the whole series
    (the given constant, or with None the smallest weight of the grid that brings every matrix to 1,000)."""
    if not np.isfinite(raw).all():
        raise ValueError(f"{int((~np.isfinite(raw).all((1, 2, 3))).sum())} days without data")
    c, zero = fix_zero_variance(raw)
    cond0 = corr_condition(c)
    needed = needed_shrink(c)
    a = needed if shrink is None else float(shrink)
    out = shrink_to_diagonal(c, a) if a else c
    cond1 = corr_condition(out)
    flagged = (cond0 > MAX_COND) | zero
    w = np.linalg.eigvalsh(out.reshape(-1, *out.shape[-2:]))
    info = {"shrink": a, "needed_shrink": needed, "matrices": int(cond0.size), "above_1000_before": int((cond0 > MAX_COND).sum()),
            "zero_variance_matrices": int(zero.sum()), "needing_regularisation": int(flagged.sum()),
            "cond_median_raw": float(np.median(cond0[np.isfinite(cond0)])), "cond_max_raw": float(cond0.max()),
            "cond_median": float(np.median(cond1)), "cond_p99": float(np.quantile(cond1, 0.99)), "cond_max": float(cond1.max()),
            "above_1000_after": int((cond1 > MAX_COND).sum()),
            "min_eig_over_max": float((w[:, 0] / w[:, -1]).min()), "positive_definite": bool((w[:, 0] > 0).all())}
    return out, info


def build_series(period: str, n: int, base: str, shrink: float | None, universe: dict | None = None) -> dict:
    """One series from the stored matrices of the largest universe: the leading n x n block (the first n roots of
    the universe order), regularised with the given shrinkage (None: the data rule). Writes cov/<name>.npz."""
    universe = load_universe() if universe is None else universe
    tick = base.startswith("tick_")
    window = (TICK_BASES if tick else BAR_BASES)[base][0]
    z = np.load(est_path(period, window))
    raw = z["tick" if tick else "bar"][:, :, :n, :n]
    pz = np.load(panel_path(period))
    roots = [str(r) for r in pz["roots"]][:n]
    assert roots == universe["order"][:n], "the panel and the universe order disagree"
    out, info = regularise(raw, shrink)
    days, k = out.shape[:2]
    name = config_name(period, n, base)
    step = main_interval(window) / 60.0 if tick else 1
    path = WIDE / "cov" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, cov=out.reshape(days * k, n, n), day=np.repeat(np.arange(days), k), slot=np.tile(np.arange(k), days),
             dates=pz["dates"], roots=np.array(roots), window=window, step=step, shrink=info["shrink"],
             estimator=f"cal_mid_{main_interval(window)}s" if tick else "bar_1m")
    return {"name": name, "period": period, "n": n, "base": base, "window": window, "days": int(days), "per_day": int(k),
            "estimator": f"mid-quotes {main_interval(window)} s" if tick else "one-minute bars", **info,
            "size_mb": path.stat().st_size / 1e6}


def series(name: str) -> CovSeries:
    """The series of a wide configuration name (spdcov.data.standard_series routes here)."""
    parse(name)
    z = np.load(WIDE / "cov" / f"{name}.npz")
    step = float(z["step"])
    return CovSeries(z["cov"], z["day"], z["slot"], z["dates"], [str(r) for r in z["roots"]], int(z["window"]),
                     int(step) if step == int(step) else step, float(z["shrink"]), label=name)


def panel(name: str) -> Panel:
    """The one-minute return panel behind a wide configuration name: the same days, the first n roots."""
    period, n, _ = parse(name)
    z = np.load(panel_path(period))
    roots = [str(r) for r in z["roots"]]
    if n > len(roots):
        raise KeyError(f"{name}: the universe has {len(roots)} roots")
    return Panel(z["ret"][:, :, :n], z["dates"], roots[:n], z["minutes"])


def names(periods=("dev", "hold"), sizes=None, bases=("tick_daily", "tick_w70", "tick_w35", "tick_w15"), existing: bool = True) -> list[str]:
    """Configuration names of the wide universe, optionally only those whose series file exists."""
    sizes = nested_sizes(len(load_universe()["order"])) if sizes is None else list(sizes)
    out = [config_name(p, n, b) for p in periods for b in bases for n in sizes]
    return [c for c in out if (WIDE / "cov" / f"{c}.npz").exists()] if existing else out
