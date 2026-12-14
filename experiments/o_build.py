"""o_build: the option quotes of the test days of amendment A20, per period: choice of the options from the
definitions, download of their one-minute quotes (only when quoted at no charge), tidy tables, quality inventory.
Quotes only: no profit, no forecast, no model output is read except the list of test days and roots.

    py -m experiments.o_build select    --period dev             # which options, which futures, per test day
    py -m experiments.o_build download  --period dev --group A   # guarded streaming, one request per day and group (A, B, C)
    py -m experiments.o_build preselect --period dev             # quiet instruments with no session record by 08:35
    py -m experiments.o_build download  --period dev --group pre # their last quote before the session (17:00 the day before to 08:29)
    py -m experiments.o_build tidy      --period dev             # data/opt_quotes/<period>/<root>[_fut][_bounds].parquet
    py -m experiments.o_build inventory --period dev             # results/o_options/inventory/<period>.csv
    py -m experiments.o_build report                             # results/o_options/INVENTORY_tables.md from the csv files
One root alone, from its own request (natural gas was redone this way): `download --group R --roots NG`, `preselect
--roots NG --folders R --tag R`, `download --group preR`, `tidy --roots NG --folders R --pre-folders preR --tag R`.

Periods (the prefixes of data/forecasts_opt/): dev 2024-26, hold 2022-24, pre17 2020-22, f1 2018-20, f2 2016-18. The
test days and the roots of a period are read from data/forecasts_opt/<series>.npz (`date`, `roots`); nothing else of
that file is opened.

Choice for root R and test day D (written before any of these quotes was seen; results/o_options/DATA.md):
  * candidates: calls and puts (class C / P) whose underlying is an outright future of R, with a definition record
    received by 08:30 Chicago of D in D's definition file, expiring strictly after 13:15 Chicago of D. Left out: the
    daily-option families (codes of a letter and the day of the month, and ICD, KDB: listed but without quotes on
    the 2019 sample day) and, for the currencies, the families quoted in volatility (codes that begin with V);
  * the price range of an option's underlying over 08:30-13:20 comes from the one-minute bars on the instance
    (`R.v.0`, `R.v.1`, matched by the underlying's instrument id); if the underlying is neither, the range of the
    panel's contract is used with the band tripled (`own_price` False);
  * strikes: (1 - band) * low <= strike <= (1 + band) * high, band 3% (6% for NG, BTC, ETH); the vendor's strike is
    first brought to the future's price units by a fixed factor per exchange product group (STRIKE_SCALE);
  * expiries: the earliest expiry time among those options (rank 1) and the next one (rank 2); every family that
    expires at one of the two times is kept.
The panel's contract of D is whichever of `R.v.0` and `R.v.1` traded more between 08:35 and 13:15 (pipeline/panel.py).
The request of a day also carries the futures the chosen options are written on and the panel's contract.

Download guard: each request is priced with `metadata.get_cost` immediately before it and is made only if the
answer is exactly 0.0; the process stops when less than 45.5 GB would stay available on the disk. Files:
data/raw_opt/narrow/<period>/<group>/<day>[.partN].bbo-1m.dbn.zst, registry downloads.csv next to them. The key is
read as pipeline/download.py reads it and never printed.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
import time
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

from pipeline import download as dl

DATASET = dl.DATASET
ROOT = Path(__file__).resolve().parents[1]
OWN = ROOT / "data" / "raw_opt"
DEFS = OWN / DATASET / "definition"
BARS = ROOT / "data" / "raw" / DATASET / "ohlcv-1m"            # read only
FORE = ROOT / "data" / "forecasts_opt"                          # read only (test days and roots)
TIDY = ROOT / "data" / "opt_quotes"
OUT = ROOT / "results" / "o_options"
TZ = "America/Chicago"
SESSION_END = "13:15"                # an expiry must be strictly after this time of the day
RANGE = (8 * 60 + 30, 13 * 60 + 20)  # minutes of the day whose bars give the futures range (start inclusive, end exclusive)
PANEL = (8 * 60 + 35, 13 * 60 + 15)  # minutes whose volume decides the panel's contract
REQUEST = ("08:29", "13:21")         # span of a request, Chicago (end exclusive)
STAMPS70 = ["08:35", "09:45", "10:55", "12:05", "13:15"]
BAND = {"NG": 0.06, "BTC": 0.06, "ETH": 0.06}
PRE_BAND = {"NG": 0.01, "BTC": 0.01, "ETH": 0.01}   # strikes of the pre-session request, around the 08:30-08:40 range (default 0.5%)
OPEN = (8 * 60 + 30, 8 * 60 + 40)
BOUNDS = ["08:35", "09:10", "09:45", "10:20", "10:55", "11:30", "12:05", "12:40", "13:15"]   # the stamps of the 35-, 70- and 140-minute windows
FLOOR_GB = 45.5
STRIKE_SCALE = {"T9": 100.0, "LG": 10.0}   # exchange product group -> factor from the vendor's strike to the future's price units
MONTHS = "FGHJKMNQUVXZ"
ROOTS = ["BTC", "ETH", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
FX = {"6E", "6J", "6B", "6A", "6C"}
GROUPS = {"A": ["ES", "NQ", "RTY"], "B": ["CL", "NG", "GC", "SI", "HG"], "C": ["6E", "6J", "6B", "6A", "6C", "ZC", "ZS", "ZW", "BTC", "ETH"]}
FUT_ALL = re.compile(r"^(" + "|".join(ROOTS) + rf")[{MONTHS}]\d{{1,2}}$")
DAILY = re.compile(r"^([A-Z]\d\d|ICD|KDB)$")
UNDEF = np.iinfo(np.int64).max
PERIODS = {
    "dev": dict(years="2024-26", series="tick_w70", defs=["GLBX-20261130-4M9HCADSVW", "GLBX-20261130-D5LFS36X5E"]),
    "hold": dict(years="2022-24", series="hold_tick_w70", defs=["GLBX-20261130-4BTYEFM9LU"]),
    "pre17": dict(years="2020-22", series="pre17_tick_w70", defs=["GLBX-20261130-EQCTQUPL79"]),
    "f1": dict(years="2018-20", series="f1_tick_w70", defs=["GLBX-20261130-UFBDY9PV3D"]),
    "f2": dict(years="2016-18", series="f2_tick_w70", defs=["GLBX-20261130-7A9MU57SFA"]),
}


def client() -> db.Historical:
    return db.Historical(dl.KEY_FILE.read_text().strip())


def available_gb() -> float:
    """Space available on the disk, in GiB (the unit of `df -h`; the stricter reading of the 45 GB floor)."""
    st = os.statvfs(OWN)
    return st.f_bavail * st.f_frsize / 2**30


def utc(day: str, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hhmm}", tz=TZ).tz_convert("UTC")


def test_days(period: str) -> tuple[list[str], list[str]]:
    z = np.load(FORE / f"{PERIODS[period]['series']}.npz", allow_pickle=False)
    return sorted(set(str(d)[:10] for d in z["date"])), [str(r) for r in z["roots"]]


def fam_pattern(asset: str, root: str) -> str:
    if DAILY.match(asset) and asset not in ("ICD", "KDB"):
        return asset[0] + "dd"
    return asset if asset == root else re.sub(r"[1-5]", "#", asset)


# ---------------------------------------------------------------- futures bars

def day_bars(root: str, first: str, last: str) -> pd.DataFrame:
    """Per day and contract of `root.v.0` / `root.v.1`: session low and high (08:30-13:20) and the volume of
    08:35-13:15; `panel` marks the contract with the larger volume (the panel's contract of the day)."""
    t0, t1 = pd.Timestamp(first, tz="UTC"), pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=2)
    parts = []
    for rank in (0, 1):
        single = BARS / (f"{root}.dbn.zst" if rank == 0 else f"{root}.v{rank}.dbn.zst")
        files = [single] if single.exists() else []
        files += sorted(BARS.glob(f"GLBX-*/glbx-mdp3-*.ohlcv-1m.{root}.v.{rank}.dbn.zst"))
        for f in files:
            m = re.match(r"glbx-mdp3-(\d{8})-(\d{8})\.", f.name)
            if m and (pd.Timestamp(m.group(2), tz="UTC") < t0 - pd.Timedelta(days=2) or pd.Timestamp(m.group(1), tz="UTC") > t1):
                continue
            a = db.DBNStore.from_file(f).to_ndarray()
            if not len(a):
                continue
            ts = pd.to_datetime(a["ts_event"].astype("int64"), utc=True)
            keep = np.asarray((ts >= t0) & (ts < t1))
            if not keep.any():
                continue
            a, loc = a[keep], ts[keep].tz_convert(TZ)
            parts.append(pd.DataFrame({"day": loc.strftime("%Y-%m-%d"), "minute": loc.hour * 60 + loc.minute, "ts": a["ts_event"],
                                       "instrument_id": a["instrument_id"], "low": a["low"] / 1e9, "high": a["high"] / 1e9,
                                       "volume": a["volume"].astype("int64"), "rank": rank}))
    if not parts:
        return pd.DataFrame(columns=["day", "instrument_id", "low", "high", "volume", "rank", "panel"])
    b = pd.concat(parts).drop_duplicates(["ts", "instrument_id", "rank"])
    b = b[(b["day"] >= first) & (b["day"] <= last)]
    r = b[(b["minute"] >= RANGE[0]) & (b["minute"] < RANGE[1])].groupby(["day", "instrument_id"]).agg(low=("low", "min"), high=("high", "max"),
                                                                                                    rank=("rank", "min"))
    v = b[(b["minute"] >= PANEL[0]) & (b["minute"] < PANEL[1])].groupby(["day", "instrument_id"])["volume"].sum()
    o = b[(b["minute"] >= OPEN[0]) & (b["minute"] < OPEN[1])].groupby(["day", "instrument_id"]).agg(olow=("low", "min"), ohigh=("high", "max"))
    r = r.join(v).join(o).fillna({"volume": 0}).reset_index()
    r["olow"], r["ohigh"] = r["olow"].fillna(r["low"]), r["ohigh"].fillna(r["high"])     # no bar in the first ten minutes: the session range
    r["panel"] = r["volume"] == r.groupby("day")["volume"].transform("max")
    r = r.sort_values(["day", "panel", "rank"], ascending=[True, False, True])
    r.loc[r.duplicated(["day", "panel"]) & r["panel"], "panel"] = False      # a tie: the lower rank
    return r


# ---------------------------------------------------------------- selection

def read_day_definitions(period: str, day: str) -> pd.DataFrame:
    """Calls and puts on outright futures of the 18 roots in the day's definition file(s), received by 08:30 Chicago."""
    s0 = utc(day, "08:30").value
    parts = []
    for job in PERIODS[period]["defs"]:
        f = DEFS / job / f"glbx-mdp3-{day.replace('-', '')}.definition.dbn.zst"
        if not f.exists():
            continue
        a = db.DBNStore.from_file(f).to_ndarray()
        a = a[np.isin(a["instrument_class"], [b"C", b"P"]) & (a["ts_recv"] <= s0)]
        if not len(a):
            continue
        uu, inv = np.unique(a["underlying"], return_inverse=True)
        root_of = np.array([m.group(1) if (m := FUT_ALL.match(u.decode())) else "" for u in uu])
        root = root_of[inv]
        a, root = a[root != ""], root[root != ""]
        parts.append(pd.DataFrame({
            "root": root, "raw_symbol": a["raw_symbol"].astype(str), "instrument_id": a["instrument_id"],
            "cp": a["instrument_class"].astype(str), "family": a["asset"].astype(str), "cfi": a["cfi"].astype(str),
            "exch_group": a["group"].astype(str),
            "underlying": a["underlying"].astype(str), "underlying_id": a["underlying_id"],
            "expiry": a["expiration"].astype("int64"), "strike": a["strike_price"] / 1e9,
            "unit_of_measure_qty": a["unit_of_measure_qty"] / 1e9, "min_price_increment": a["min_price_increment"] / 1e9,
            "seen": a["ts_recv"].astype("int64")}))
    if not parts:
        return pd.DataFrame()
    o = pd.concat(parts).sort_values("seen").drop_duplicates(["raw_symbol", "instrument_id"], keep="last")
    return o


def select_day(period: str, day: str, roots: list[str], bars: pd.DataFrame):
    """The chosen options and futures of one day (all roots) and one report row per root."""
    o = read_day_definitions(period, day)
    end = utc(day, SESSION_END).value
    sel, futs, rep = [], [], []
    for root in roots:
        g = bars[(bars["root"] == root) & (bars["day"] == day)]
        row = dict(period=period, day=day, root=root, symbols=0)
        if not len(g) or not g["panel"].any():
            rep.append({**row, "note": "no futures bars"})
            continue
        panel = g[g["panel"]].iloc[0]
        r = o[o["root"] == root] if len(o) else o
        id2sym = dict(zip(r["underlying_id"], r["underlying"])) if len(r) else {}
        panel_symbol = id2sym.get(int(panel["instrument_id"]), "")
        row.update(panel_id=int(panel["instrument_id"]), panel_symbol=panel_symbol, listed=len(r))
        futs.append(dict(day=day, root=root, symbol=panel_symbol, instrument_id=int(panel["instrument_id"]), is_panel=True, is_underlying=False))
        if not len(r):
            rep.append({**row, "note": "no option definitions"})
            continue
        drop = r["family"].str.match(DAILY) | (r["family"].str.startswith("V") if root in FX else False)
        live = r[~drop & (r["expiry"] > end)]
        if not len(live):
            rep.append({**row, "note": "no live option"})
            continue
        band = BAND.get(root, 0.03)
        px = g.set_index("instrument_id")
        own = live["underlying_id"].isin(px.index).to_numpy()
        wide = band * np.where(own, 1.0, 3.0)
        lo = np.where(own, live["underlying_id"].map(px["low"]).to_numpy(), panel["low"]) * (1 - wide)
        hi = np.where(own, live["underlying_id"].map(px["high"]).to_numpy(), panel["high"]) * (1 + wide)
        # the vendor's strike is the exchange's strike number times the option's display factor, which is not always
        # the future's price unit. Fixed factor per exchange product group (STRIKE_SCALE, found by reading whole
        # ladders, results/o_options/DATA.md): ether (group T9) 100, the European natural gas options (group LG)
        # 10, everything else 1. No factor is inferred from the day's prices: an inferred one mistook far strikes for
        # near ones (bitcoin 200,000 read as 20,000; natural gas 15.75 read as 1.575).
        k0 = live["strike"].to_numpy()
        scale = live["exch_group"].map(STRIKE_SCALE).fillna(1.0).to_numpy(dtype=float)
        inband = (k0 * scale >= lo) & (k0 * scale <= hi)
        near = live[inband].assign(own_price=own[inband], strike_scale=scale[inband])
        near = near.assign(strike_raw=near["strike"], strike=near["strike"] * near["strike_scale"]).drop(columns=["exch_group"])
        row["strike_scale"] = " ".join(f"{f}:{s:g}" for f, s in sorted(set(zip(near["family"], near["strike_scale"]))) if s != 1.0)
        if not len(near):
            rep.append({**row, "note": "no strike in the band"})
            continue
        exp = np.sort(near["expiry"].unique())[:2]
        s = near[near["expiry"].isin(exp)].copy()
        s["expiry_rank"] = np.where(s["expiry"] == exp[0], 1, 2).astype("int8")
        s["day"], s["panel_id"], s["panel_symbol"] = day, int(panel["instrument_id"]), panel_symbol
        sel.append(s)
        for uid, usym in s[["underlying_id", "underlying"]].drop_duplicates().itertuples(index=False):
            if int(uid) == int(panel["instrument_id"]):
                futs[-1]["is_underlying"] = True
            else:
                futs.append(dict(day=day, root=root, symbol=usym, instrument_id=int(uid), is_panel=False, is_underlying=True))
        loc = [pd.Timestamp(int(e), tz="UTC").tz_convert(TZ).strftime("%Y-%m-%d %H:%M") for e in exp]
        r1 = s[s["expiry_rank"] == 1]
        rep.append({**row, "symbols": len(s), "expiry1": loc[0], "expiry2": loc[1] if len(loc) > 1 else "",
                    "families1": " ".join(sorted(r1["family"].unique())), "families2": " ".join(sorted(s[s["expiry_rank"] == 2]["family"].unique())),
                    "underlyings1": " ".join(sorted(r1["underlying"].unique())), "own_price": bool(s["own_price"].all()),
                    "strikes1": int(r1["strike"].nunique()), "panel_low": float(panel["low"]), "panel_high": float(panel["high"]), "note": ""})
    return (pd.concat(sel) if sel else pd.DataFrame()), pd.DataFrame(futs), pd.DataFrame(rep)


def select(args) -> None:
    from joblib import Parallel, delayed
    period = args.period
    days, roots = test_days(period)
    bars = pd.concat([day_bars(r, days[0], days[-1]).assign(root=r) for r in roots])
    print(f"{period}: {len(days)} test days {days[0]}..{days[-1]}, {len(roots)} roots; bars for {bars.groupby('root')['day'].nunique().to_dict()}", flush=True)
    by_day = {d: g for d, g in bars.groupby("day")}
    empty = bars.iloc[:0]
    res = Parallel(n_jobs=3)(delayed(select_day)(period, d, roots, by_day.get(d, empty)) for d in days)
    sel = pd.concat([x[0] for x in res if len(x[0])])
    futs = pd.concat([x[1] for x in res if len(x[1])])
    rep = pd.concat([x[2] for x in res])
    sel["expiry"] = pd.to_datetime(sel["expiry"], utc=True)
    sel = sel.drop(columns=["seen"])
    # the panel's contract has no option on some days (its options expired before it stopped leading): its symbol
    # then comes from the vendor's symbology (a metadata call, no data)
    miss = futs["symbol"] == ""
    if miss.any():
        ids = sorted(set(int(i) for i in futs.loc[miss, "instrument_id"]))
        try:
            end = (pd.Timestamp(days[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            res_ = client().symbology.resolve(dataset=DATASET, symbols=ids, stype_in="instrument_id", stype_out="raw_symbol", start_date=days[0], end_date=end)
            spans = [(int(k), x["d0"], x["d1"], x["s"]) for k, v in res_["result"].items() for x in v]
            def name(i, d):
                return next((s for k, d0, d1, s in spans if k == i and d0 <= d < d1 and FUT_ALL.match(s or "")), "")
            futs.loc[miss, "symbol"] = [name(int(i), d) for i, d in zip(futs.loc[miss, "instrument_id"], futs.loc[miss, "day"])]
            print(f"{period}: {int(miss.sum())} panel contracts without an option that day; {int((futs['symbol'] == '').sum())} still unnamed after symbology", flush=True)
        except Exception as exc:   # noqa: BLE001
            print(f"{period}: symbology for {len(ids)} panel ids failed: {type(exc).__name__} {str(exc)[:120]}", flush=True)
        named = futs[futs["is_panel"]].set_index(["day", "root"])["symbol"]
        key = pd.MultiIndex.from_frame(sel[["day", "root"]])
        sel["panel_symbol"] = np.where(sel["panel_symbol"] == "", named.reindex(key).fillna("").to_numpy(), sel["panel_symbol"])
    d = OWN / "narrow" / period
    d.mkdir(parents=True, exist_ok=True)
    sel.to_parquet(d / "select.parquet", index=False)
    futs.to_parquet(d / "futures.parquet", index=False)
    (OUT / "narrow").mkdir(parents=True, exist_ok=True)
    rep.to_csv(OUT / "narrow" / f"select_{period}.csv", index=False)
    t = rep.groupby("root").agg(days=("day", "size"), with_options=("symbols", lambda x: int((x > 0).sum())), symbols_median=("symbols", "median"),
                                symbols_max=("symbols", "max"))
    t["own_price"] = rep[rep["symbols"] > 0].groupby("root")["own_price"].mean()
    t["strike_scale"] = rep.groupby("root")["strike_scale"].agg(
        lambda x: " ".join(sorted({re.sub(r"\d", "#", w.split(":")[0]) + ":" + w.split(":")[1] for v in x.dropna() for w in str(v).split()}))[:60])
    t["panel_symbol_known"] = rep.groupby("root")["panel_symbol"].apply(lambda x: float((x.fillna("") != "").mean()))
    pd.set_option("display.width", 200)
    print(t.to_string())
    per_day = sel.groupby("day").size()
    print(f"{period}: {len(sel):,} option-days, per day median {per_day.median():.0f}, max {per_day.max()}; futures rows {len(futs):,}; "
          f"notes: {rep['note'].value_counts().to_dict()}", flush=True)


# ---------------------------------------------------------------- download

def folders_of(args) -> list[str]:
    """Folders of raw session files under narrow/<period>/: the three groups, or --folders (a later re-request)."""
    return args.folders.split(",") if args.folders else list(GROUPS)


def roots_of(args, roots: list[str]) -> list[str]:
    return [r for r in roots if not args.roots or r in args.roots.split(",")]


def seen_by_open(period: str, day: str, folders: list[str]):
    """Instrument ids with a session record stamped at or before the first boundary (08:35)."""
    cut = utc(day, BOUNDS[0]).value
    ids = [np.array([], dtype="int64")]
    for g in folders:
        for f in sorted((OWN / "narrow" / period / g).glob(f"{day}*.bbo-1m.dbn.zst")):
            a = db.DBNStore.from_file(f).to_ndarray()
            ids.append(np.unique(a["instrument_id"][a["ts_recv"] <= cut]).astype("int64"))
    return day, np.unique(np.concatenate(ids))


def preselect(args) -> None:
    """The state before the session, for the first boundary. A `bbo-1m` record exists only for a minute in which the
    top of the book had an event, so the quote standing at 08:35 of a quiet option was last written before the
    session request begins (08:29). One more request per day, from 17:00 Chicago of the previous calendar day (the
    start of the trading day) to 08:29, for the instruments that need it: the chosen options with a strike within
    0.5% (1% for NG, BTC, ETH) of the 08:30-08:40 range of their underlying future, and the futures, that have no
    session record by 08:35. Written to narrow/<period>/pre_select.parquet; needs the session files of the period."""
    from joblib import Parallel, delayed
    period = args.period
    days, roots = test_days(period)
    d = OWN / "narrow" / period
    roots = roots_of(args, roots)
    sel = pd.read_parquet(d / "select.parquet", columns=["day", "root", "raw_symbol", "instrument_id", "strike", "underlying_id", "panel_id"])
    fut = pd.read_parquet(d / "futures.parquet")
    sel, fut = sel[sel["root"].isin(roots)], fut[(fut["symbol"] != "") & fut["root"].isin(roots)]
    bars = pd.concat([day_bars(r, days[0], days[-1]) for r in roots])
    rng = bars.assign(instrument_id=bars["instrument_id"].astype("int64")).set_index(["day", "instrument_id"])[["olow", "ohigh"]]
    rng = rng[~rng.index.duplicated()]
    own_key = pd.MultiIndex.from_arrays([sel["day"], sel["underlying_id"].astype("int64")])
    pan_key = pd.MultiIndex.from_arrays([sel["day"], sel["panel_id"].astype("int64")])
    lo, hi = rng["olow"].reindex(own_key).to_numpy(), rng["ohigh"].reindex(own_key).to_numpy()
    own = np.isfinite(lo)
    lo = np.where(own, lo, rng["olow"].reindex(pan_key).to_numpy())
    hi = np.where(own, hi, rng["ohigh"].reindex(pan_key).to_numpy())
    band = sel["root"].map(lambda r: PRE_BAND.get(r, 0.005)).to_numpy() * np.where(own, 1.0, 3.0)
    sel = sel[(sel["strike"].to_numpy() >= lo * (1 - band)) & (sel["strike"].to_numpy() <= hi * (1 + band))]
    seen = dict(Parallel(n_jobs=3)(delayed(seen_by_open)(period, day, folders_of(args)) for day in days))
    have = {day for day, ids in seen.items() if len(ids)}
    seen_rows = pd.DataFrame({"day": np.repeat(list(seen), [len(v) for v in seen.values()]), "instrument_id": np.concatenate(list(seen.values())),
                              "seen": True})

    def quiet(g):
        g = g[g["day"].isin(have)].assign(instrument_id=lambda x: x["instrument_id"].astype("int64"))
        m = g.merge(seen_rows, on=["day", "instrument_id"], how="left")
        return m[m["seen"].isna()].drop(columns="seen")

    near = len(sel)
    sel = quiet(sel)
    fq = quiet(fut.drop_duplicates(["day", "instrument_id"]))
    out = pd.concat([sel[["day", "root", "raw_symbol", "instrument_id"]].assign(kind="option"),
                     fq.rename(columns={"symbol": "raw_symbol"})[["day", "root", "raw_symbol", "instrument_id"]].assign(kind="future")])
    out.to_parquet(d / f"pre_select{'_' + args.tag if args.tag else ''}.parquet", index=False)
    per = out.groupby("day").size()
    print(f"{period}: {near:,} option-days near the opening price, {len(sel):,} of them without a session record by 08:35, and {len(fq):,} future-days; "
          f"{len(have)} of {len(days)} days have session files; per day median {per.median():.0f}, max {per.max()}", flush=True)
    print(out.groupby(["root", "kind"]).size().unstack(fill_value=0).T.to_string(), flush=True)


def pre_requests(period: str, tag: str = ""):
    out = pd.read_parquet(OWN / "narrow" / period / f"pre_select{'_' + tag if tag else ''}.parquet")
    for day, g in out.groupby("day"):
        sym = sorted(g["raw_symbol"].unique())
        before = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        for k in range(0, len(sym), 2000):
            yield day, k // 2000, dict(dataset=DATASET, symbols=sym[k:k + 2000], stype_in="raw_symbol", schema="bbo-1m",
                                       start=utc(before, "17:00").strftime("%Y-%m-%dT%H:%M:%S"), end=utc(day, REQUEST[0]).strftime("%Y-%m-%dT%H:%M:%S"))


def requests(period: str, group: str, roots: list[str] | None = None):
    """Group A, B, C: its roots. Group pre, pre<tag>: the pre-session request. Any other name (a re-request of some
    roots into a folder of that name): the roots given with --roots."""
    if group.startswith("pre"):
        yield from pre_requests(period, group[3:])
        return
    roots = roots or GROUPS[group]
    d = OWN / "narrow" / period
    sel = pd.read_parquet(d / "select.parquet", columns=["day", "root", "raw_symbol"])
    fut = pd.read_parquet(d / "futures.parquet")
    sel, fut = sel[sel["root"].isin(roots)], fut[fut["root"].isin(roots) & (fut["symbol"] != "")]
    fsym = fut.groupby("day")["symbol"].unique().to_dict()
    for day, g in sel.groupby("day"):
        sym = sorted(set(fsym.get(day, []))) + sorted(g["raw_symbol"].unique())
        for k in range(0, len(sym), 2000):
            yield day, k // 2000, dict(dataset=DATASET, symbols=sym[k:k + 2000], stype_in="raw_symbol", schema="bbo-1m",
                                       start=utc(day, REQUEST[0]).strftime("%Y-%m-%dT%H:%M:%S"), end=utc(day, REQUEST[1]).strftime("%Y-%m-%dT%H:%M:%S"))


def download(args) -> None:
    c = client()
    d = OWN / "narrow" / args.period / args.group
    d.mkdir(parents=True, exist_ok=True)
    reg = d / "downloads.csv"
    new = not reg.exists()
    n_done = n_skip = n_fail = 0
    total = 0
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    with reg.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["period", "group", "day", "part", "schema", "symbols", "start", "end", "quote_usd", "file", "bytes", "seconds", "at"])
        for day, part, q in requests(args.period, args.group, args.roots.split(",") if args.roots else None):
            out = d / (f"{day}.bbo-1m.dbn.zst" if part == 0 else f"{day}.part{part}.bbo-1m.dbn.zst")
            if out.exists():
                n_skip += 1
                continue
            if args.limit and n_done >= args.limit:
                break
            if int(pd.Timestamp(day).toordinal()) % shard_n != shard_i:      # another process of the same group has this day
                continue
            ok = False
            for k in range(4):
                try:
                    cost = float(c.metadata.get_cost(**q))
                    if cost != 0.0:
                        raise SystemExit(f"o_build download: {args.period} {args.group} {day}: quote ${cost:.2f} is not $0.00: stopped, nothing requested")
                    if available_gb() < FLOOR_GB:
                        raise SystemExit(f"o_build download: DISK FLOOR: {available_gb():.1f} GB available, stopped before {day}")
                    t0 = time.time()
                    tmp = out.with_suffix(".tmp")
                    tmp.unlink(missing_ok=True)
                    c.timeseries.get_range(**q, path=tmp)
                    tmp.rename(out)
                    ok = True
                    break
                except db.BentoClientError as exc:
                    if getattr(exc, "http_status", None) == 429:
                        time.sleep(10 * (k + 1))
                        continue
                    print(f"{args.period} {args.group} {day} part {part}: refused: {str(exc)[:150]}", flush=True)
                    break
                except Exception as exc:   # noqa: BLE001  (gateway errors, broken streams; SystemExit is not caught here)
                    print(f"{args.period} {args.group} {day} part {part}: {type(exc).__name__} {str(exc)[:80]}; retry {k + 1}", flush=True)
                    time.sleep(10 * (k + 1))
            if not ok:
                n_fail += 1
                continue
            size = out.stat().st_size
            total += size
            n_done += 1
            w.writerow([args.period, args.group, day, part, "bbo-1m", len(q["symbols"]), q["start"], q["end"], cost, out.name, size,
                        round(time.time() - t0, 1), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
            f.flush()
            if n_done % 25 == 1:
                print(f"{time.strftime('%H:%M:%S', time.gmtime())} {args.period} {args.group} {day}: {len(q['symbols'])} symbols, quote ${cost:.2f}, "
                      f"{size / 1e6:.1f} MB in {time.time() - t0:.0f} s ({n_done} done, {total / 1e9:.2f} GB, {available_gb():.1f} GB available)", flush=True)
    print(f"download {args.period} {args.group}: {n_done} files, {total / 1e9:.3f} GB; {n_skip} already there; {n_fail} failed", flush=True)


def probe(args) -> None:
    """One guarded request for a check (symbols one per line in --symbols-file): priced first, made only when quoted at no charge."""
    c = client()
    sym = [s for s in Path(args.symbols_file).read_text().split("\n") if s.strip()]
    q = dict(dataset=DATASET, symbols=sym, stype_in="raw_symbol", schema=args.schema, start=args.start, end=args.end)
    cost = float(c.metadata.get_cost(**q))
    size = int(c.metadata.get_billable_size(**q))
    print(f"probe {args.schema} {args.start}..{args.end}, {len(sym)} symbols: quote ${cost:.2f}, {size / 1e9:.3f} GB uncompressed", flush=True)
    if cost != 0.0:
        raise SystemExit("probe: the quote is not $0.00: nothing requested")
    if available_gb() - size / 2**30 < FLOOR_GB:
        raise SystemExit(f"probe: DISK FLOOR: {available_gb():.1f} GiB available")
    out = Path(args.out)
    assert OWN in out.resolve().parents, "probe files go under data/raw_opt/"
    out.parent.mkdir(parents=True, exist_ok=True)
    c.timeseries.get_range(**q, path=out)
    with (OWN / "probe" / "downloads.csv").open("a", newline="") as f:
        csv.writer(f).writerow([args.schema, len(sym), args.start, args.end, cost, size, str(out), out.stat().st_size, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
    print(f"probe: {out} {out.stat().st_size / 1e6:.2f} MB", flush=True)


# ---------------------------------------------------------------- tidy tables

def tidy_day(period: str, day: str, sel: pd.DataFrame, fut: pd.DataFrame, folders: list[str], pre_folders: list[str], parts: str = "_parts") -> dict:
    """The day's records of every group file, joined with the choice: per root one part each for the option rows,
    the future rows, and the quotes standing at the nine boundaries (options, futures)."""
    def records(folders):
        parts = []
        for folder in folders:
            for f in sorted((OWN / "narrow" / period / folder).glob(f"{day}*.bbo-1m.dbn.zst")):
                a = db.DBNStore.from_file(f).to_ndarray()
                if len(a):
                    parts.append(a[["ts_recv", "instrument_id", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]])
        if not parts:
            return None
        a = np.concatenate(parts)
        return pd.DataFrame({"ts_utc": pd.to_datetime(a["ts_recv"], utc=True), "instrument_id": a["instrument_id"],
                             "bid": np.where(a["bid_px_00"] == UNDEF, np.nan, a["bid_px_00"] / 1e9),
                             "ask": np.where(a["ask_px_00"] == UNDEF, np.nan, a["ask_px_00"] / 1e9),
                             "bid_size": a["bid_sz_00"].astype("int32"), "ask_size": a["ask_sz_00"].astype("int32")})

    stat = dict(day=day, records=0, option_rows=0, future_rows=0, unmatched=0, pre_records=0, pre_rows=0)
    q = records(folders)
    if q is None:
        return stat
    known = set(sel["instrument_id"]) | set(fut["instrument_id"])
    stat.update(records=len(q), unmatched=int((~q["instrument_id"].isin(known)).sum()))
    q["pre_session"] = False
    pre = records(pre_folders)
    if pre is not None:      # of the records before the session request, the last one of each instrument: the state at 08:29
        stat["pre_records"] = len(pre)
        pre = pre[pre["ts_utc"] < utc(day, REQUEST[0])].sort_values("ts_utc").drop_duplicates("instrument_id", keep="last")
        pre = pre[pre["instrument_id"].isin(known)].assign(pre_session=True)
        stat["pre_rows"] = len(pre)
        q = pd.concat([pre, q], ignore_index=True)
    q["ts_chicago"] = q["ts_utc"].dt.tz_convert(TZ)
    q["minute"] = ((q["ts_utc"] - pd.Timestamp(day, tz=TZ).tz_convert("UTC")).dt.total_seconds() // 60).astype("int16")   # of the test day; negative the evening before
    q["day"] = day
    q = q.sort_values("ts_utc", kind="stable")

    def standing(df, extra):
        """The last row at or before each boundary, per instrument."""
        out = []
        for hhmm in BOUNDS:
            m = int(hhmm[:2]) * 60 + int(hhmm[3:])
            w = df[df["minute"] <= m].drop_duplicates("instrument_id", keep="last")
            out.append(w.assign(stamp=hhmm, stamp_minute=np.int16(m), age_min=(m - w["minute"]).astype("int16"), quote_ts_utc=w["ts_utc"],
                                ts_utc=utc(day, hhmm).as_unit("ns")))
        w = pd.concat(out)
        w["ts_chicago"] = w["ts_utc"].dt.tz_convert(TZ)
        return w[["day", "stamp", "stamp_minute", "ts_utc", "ts_chicago"] + extra + ["age_min", "pre_session", "quote_ts_utc"]]

    o = q.merge(sel, on="instrument_id", how="inner")
    o["days_to_expiry"] = (o["expiry"] - o["ts_utc"]).dt.total_seconds() / 86400.0
    o["parent"] = o["family"] + ".OPT"
    o["exercise"] = o["cfi"].str[2]
    o["underlying_is_panel"] = o["underlying_id"] == o["panel_id"]
    # primary family of a root, day and expiry rank: written on a future of the two front ranks if any is, then the
    # most two-sided records of the session, then the most strikes, then the name
    o["two"] = (o["bid"] > 0) & (o["ask"] >= o["bid"]) & ~o["pre_session"]
    g = o.groupby(["root", "expiry_rank", "family"]).agg(own=("own_price", "max"), two=("two", "sum"), strikes=("strike", "nunique")).reset_index()
    g = g.sort_values(["root", "expiry_rank", "own", "two", "strikes", "family"], ascending=[True, True, False, False, False, True])
    best = g.drop_duplicates(["root", "expiry_rank"])[["root", "expiry_rank", "family"]].assign(primary=True)
    o = o.merge(best, on=["root", "expiry_rank", "family"], how="left")
    o["primary"] = o["primary"].fillna(False).astype(bool)
    def write(frame, name, columns, order):
        for root, g in frame.groupby("root"):
            p = TIDY / period / parts / (root + name)
            p.mkdir(parents=True, exist_ok=True)
            g[columns].sort_values(order, kind="stable").to_parquet(p / f"{day}.parquet", index=False, compression="zstd")

    ocols = ["expiry", "days_to_expiry", "expiry_rank", "primary", "family", "parent", "strike", "cp", "bid", "ask", "bid_size", "ask_size", "raw_symbol",
             "underlying", "instrument_id", "underlying_id", "exercise", "panel_symbol", "underlying_is_panel"]
    write(o, "", ["day", "ts_utc", "ts_chicago", "minute"] + ocols + ["pre_session"], ["expiry_rank", "family", "strike", "cp", "ts_utc"])
    b = standing(o, ocols + ["root"])
    b["days_to_expiry"] = (b["expiry"] - b["ts_utc"]).dt.total_seconds() / 86400.0
    write(b, "_bounds", [c for c in b.columns if c != "root"], ["stamp_minute", "expiry_rank", "family", "strike", "cp"])
    u = q.merge(fut, on="instrument_id", how="inner")
    u["mid"] = np.where((u["bid"] > 0) & (u["ask"] >= u["bid"]), 0.5 * (u["bid"] + u["ask"]), np.nan)
    fcols = ["symbol", "instrument_id", "bid", "ask", "mid", "bid_size", "ask_size", "is_underlying", "is_panel"]
    write(u, "_fut", ["day", "ts_utc", "ts_chicago", "minute"] + fcols + ["pre_session"], ["symbol", "ts_utc"])
    fb = standing(u, fcols + ["root"])
    write(fb, "_fut_bounds", [c for c in fb.columns if c != "root"], ["stamp_minute", "symbol"])
    stat.update(option_rows=len(o), future_rows=len(u), bound_rows=len(b), future_bound_rows=len(fb))
    return stat


def tidy_root(period: str, root: str, parts: str = "_parts") -> dict:
    """Append the day parts of a root, in day order, into its four tables (one row group per day)."""
    import pyarrow.parquet as pq
    base = TIDY / period
    out = dict(period=period, root=root, option_rows=0, future_rows=0, bound_rows=0, future_bound_rows=0, option_mb=0.0, future_mb=0.0, bound_mb=0.0,
               future_bound_mb=0.0)
    for name, key in ((root, "option"), (f"{root}_fut", "future"), (f"{root}_bounds", "bound"), (f"{root}_fut_bounds", "future_bound")):
        p = base / parts / name
        files = sorted(p.glob("*.parquet")) if p.exists() else []
        if not files:
            continue
        target = base / f"{name}.parquet"
        schema = pq.read_schema(files[0]).remove_metadata()
        n = 0
        with pq.ParquetWriter(target, schema, compression="zstd") as w:
            for f in files:
                t = pq.read_table(f).replace_schema_metadata(None).cast(schema)
                w.write_table(t)
                n += t.num_rows
                f.unlink()            # the temporary day part, now in the table (keeps the disk peak low)
        out[f"{key}_rows"], out[f"{key}_mb"] = n, target.stat().st_size / 1e6
    return out


def tidy(args) -> None:
    from joblib import Parallel, delayed
    period = args.period
    days, roots = test_days(period)
    roots, folders, tag = roots_of(args, roots), folders_of(args), ("_" + args.tag if args.tag else "")
    d = OWN / "narrow" / period
    keep = ["day", "root", "instrument_id", "raw_symbol", "cp", "family", "cfi", "underlying", "underlying_id", "expiry", "strike", "expiry_rank",
            "panel_id", "panel_symbol", "own_price"]
    sel = pd.read_parquet(d / "select.parquet", columns=keep)
    fut = pd.read_parquet(d / "futures.parquet")
    sel, fut = sel[sel["root"].isin(roots)], fut[fut["root"].isin(roots)]     # the tables of the other roots are not touched
    fut = fut.groupby(["day", "root", "symbol", "instrument_id"], as_index=False).agg(is_panel=("is_panel", "max"), is_underlying=("is_underlying", "max"))
    parts = TIDY / period / f"_parts{tag}"
    if not all(any((d / g).glob("*.bbo-1m.dbn.zst")) for g in folders):
        raise SystemExit(f"tidy {period}: no raw session files in one of {folders} under {d}; the tables are not rebuilt from nothing")
    if parts.exists():
        shutil.rmtree(parts)          # this step's own temporary files of an earlier attempt
    sel_by = {k: g.drop(columns=["day"]) for k, g in sel.groupby("day")}
    fut_by = {k: g.drop(columns=["day"]) for k, g in fut.groupby("day")}
    stats = Parallel(n_jobs=3)(delayed(tidy_day)(period, day, sel_by[day], fut_by.get(day, fut.iloc[:0].drop(columns=["day"])), folders,
                                                 args.pre_folders.split(","), parts.name) for day in days if day in sel_by)
    s = pd.DataFrame(stats)
    s = s.reindex(columns=["day", "records", "unmatched", "pre_records", "pre_rows", "option_rows", "future_rows", "bound_rows", "future_bound_rows"]).fillna(0)
    whole = int(s["records"].sum() - s["unmatched"].sum() + s["pre_rows"].sum()) == int(s["option_rows"].sum() + s["future_rows"].sum())
    print(f"{period}: {len(s)} days read, {int(s['records'].sum()):,} session records ({int(s['unmatched'].sum()):,} unmatched), {int(s['pre_rows'].sum()):,} "
          f"pre-session rows (last record of an instrument, out of {int(s['pre_records'].sum()):,} records); {int(s['option_rows'].sum()):,} option rows, "
          f"{int(s['future_rows'].sum()):,} future rows; every record in a table: {whole}; days without a record: {int((s['records'] == 0).sum())}", flush=True)
    res = Parallel(n_jobs=2)(delayed(tidy_root)(period, r, parts.name) for r in roots)
    r = pd.DataFrame(res)
    (OUT / "inventory").mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "inventory" / f"tables_{period}{tag}.csv", index=False)
    s.to_csv(OUT / "inventory" / f"tidy_days_{period}{tag}.csv", index=False)
    print(r.to_string(index=False), flush=True)
    if whole and all(int(r[c].sum()) == int(s[c].sum()) for c in ["option_rows", "future_rows", "bound_rows", "future_bound_rows"]):
        shutil.rmtree(parts)          # the emptied folders of the temporary day parts
        mb = r[["option_mb", "future_mb", "bound_mb", "future_bound_mb"]].sum().sum()
        print(f"{period}: TABLES COMPLETE: they hold every row of the day parts; parts removed. {mb:,.0f} MB in {TIDY / period}", flush=True)
    else:
        print(f"{period}: ROW COUNT MISMATCH between the day parts and the tables; parts kept", flush=True)


# ---------------------------------------------------------------- inventory (quotes only)

def two_sided(bid, ask):
    """As spdcov.optvar.two_sided: bid and ask present, bid > 0, ask >= bid."""
    return np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)


def inventory_root(period: str, root: str, days: list[str], rank: int = 1) -> dict:
    """Quote quality of the primary family of the expiry of rank `rank` (1: the nearest after the session)."""
    base = TIDY / period
    row = dict(period=period, years=PERIODS[period]["years"], root=root, expiry_rank=rank, test_days=len(days))
    sel = pd.read_parquet(OWN / "narrow" / period / "select.parquet", filters=[("root", "==", root), ("expiry_rank", "==", rank)])
    row["days_with_expiry"] = sel["day"].nunique()
    row["share_days_with_expiry"] = row["days_with_expiry"] / len(days)
    if not (base / f"{root}.parquet").exists() or not len(sel):
        return {**row, "note": "no option quotes"}
    stamps = [h * 60 + m for h, m in (map(int, s.split(":")) for s in STAMPS70)]
    a = pd.read_parquet(base / f"{root}.parquet", columns=["day", "bid", "ask"], filters=[("expiry_rank", "==", rank), ("pre_session", "==", False)])
    row["days_with_quotes"] = a["day"].nunique()
    row["option_rows"] = len(a)
    row["two_sided_share_all_rows"] = float(two_sided(a["bid"].to_numpy(), a["ask"].to_numpy()).mean())
    del a
    # the quote standing at each boundary: the last record at or before it (a minute without an event has no record)
    t = pd.read_parquet(base / f"{root}_bounds.parquet", columns=["day", "stamp_minute", "expiry", "family", "strike", "cp", "bid", "ask", "underlying",
                                                                  "exercise", "underlying_is_panel", "age_min", "pre_session"],
                        filters=[("expiry_rank", "==", rank), ("primary", "==", True), ("stamp_minute", "in", stamps)]).rename(columns={"stamp_minute": "minute"})
    if not len(t):
        return {**row, "note": "no quote record by a boundary"}
    chosen = t.groupby("day", observed=True).agg(family=("family", "first"), expiry=("expiry", "first"), underlying=("underlying", "first"),
                                                 exercise=("exercise", "first"), on_panel=("underlying_is_panel", "first")).reset_index()
    chosen["family"] = chosen["family"].astype(str)
    pat = chosen["family"].map(lambda a: fam_pattern(a, root)).value_counts(normalize=True)
    row["families"] = " ".join(f"{k} {v:.0%}" for k, v in pat.items())
    open_utc = pd.DatetimeIndex([utc(d, "08:35") for d in chosen["day"]])
    dte = (pd.DatetimeIndex(chosen["expiry"]) - open_utc).total_seconds() / 86400.0
    row["median_days_to_expiry"] = float(np.median(dte))
    row["min_days_to_expiry"] = float(np.min(dte))
    row["share_expiring_same_day"] = float((pd.DatetimeIndex(chosen["expiry"]).tz_convert(TZ).strftime("%Y-%m-%d") == chosen["day"]).mean())
    row["share_american"] = float((chosen["exercise"] == "A").mean())
    row["share_underlying_not_panel"] = float((~chosen["on_panel"].astype(bool)).mean())
    exp_loc = pd.DatetimeIndex(chosen["expiry"]).tz_convert(TZ).strftime("%H:%M")
    row["expiry_times"] = " ".join(f"{k} {v:.0%}" for k, v in pd.Series(exp_loc).value_counts(normalize=True).items())
    # futures mid of the option's underlying at the five stamps
    f = pd.read_parquet(base / f"{root}_fut_bounds.parquet", columns=["day", "stamp_minute", "symbol", "bid", "ask"]).rename(columns={"stamp_minute": "minute"})
    f = f[f["minute"].isin(stamps)].merge(chosen[["day", "underlying"]].rename(columns={"underlying": "symbol"}), on=["day", "symbol"])
    f["F"] = np.where(two_sided(f["bid"].to_numpy(), f["ask"].to_numpy()), 0.5 * (f["bid"] + f["ask"]), np.nan)
    F = f.set_index(["day", "minute"])["F"]
    F = F[~F.index.duplicated()]
    listed = sel.merge(chosen[["day", "family"]], on=["day", "family"])
    strikes = {d: np.sort(g["strike"].unique()) for d, g in listed.groupby("day")}
    q = t.set_index(["day", "minute", "strike", "cp"])[["bid", "ask", "age_min", "pre_session"]]
    q = q[~q.index.duplicated()].sort_index()
    rec = []
    for d in days:
        ks = strikes.get(d)
        for i, m in enumerate(stamps):
            r = dict(day=d, i=i, F=np.nan, K=np.nan, ok=False, mid=np.nan, spr=np.nan, gap=np.nan, space=np.nan, ok_end=False, spr_end=np.nan,
                     age=np.nan, pre=False)
            Fv = F.get((d, m), np.nan) if ks is not None else np.nan
            if ks is not None and np.isfinite(Fv):
                pos = np.searchsorted(ks, Fv)
                lo_i, hi_i = np.clip(pos - 1, 0, len(ks) - 1), np.clip(pos, 0, len(ks) - 1)
                K = ks[lo_i] if Fv - ks[lo_i] <= ks[hi_i] - Fv else ks[hi_i]
                r.update(F=Fv, K=K, space=(ks[hi_i] - ks[lo_i]) / Fv if hi_i != lo_i else np.nan)

                def leg(minute, cp):
                    try:
                        v = q.loc[(d, minute, K, cp)]
                        return float(v["bid"]), float(v["ask"]), float(v["age_min"]), bool(v["pre_session"])
                    except KeyError:
                        return np.nan, np.nan, np.nan, False
                cb, ca, c_age, c_pre = leg(m, "C")
                pb, pa_, p_age, p_pre = leg(m, "P")
                if two_sided(cb, ca) and two_sided(pb, pa_):
                    mid = 0.5 * (cb + ca + pb + pa_)
                    r.update(ok=True, mid=mid, spr=(ca - cb) + (pa_ - pb), gap=abs(0.5 * (cb + ca) - 0.5 * (pb + pa_) - (Fv - K)) / Fv * 1e4,
                             age=max(c_age, p_age), pre=c_pre or p_pre)
                if i < len(stamps) - 1:          # the same strike at the end of the 70-minute window that starts here
                    cb, ca, _, _ = leg(stamps[i + 1], "C")
                    pb, pa_, _, _ = leg(stamps[i + 1], "P")
                    if two_sided(cb, ca) and two_sided(pb, pa_):
                        r.update(ok_end=True, spr_end=((ca - cb) + (pa_ - pb)) / (0.5 * (cb + ca + pb + pa_)))
            rec.append(r)
    w = pd.DataFrame(rec)
    row["stamps"] = len(w)
    row["share_stamps_future_quoted"] = float(np.isfinite(w["F"]).mean())
    row["share_stamps_two_sided"] = float(w["ok"].mean())
    row["share_stamps_two_sided_record_in_that_minute"] = float((w["ok"] & (w["age"] == 0)).mean())
    row["share_two_sided_by_stamp"] = " ".join(f"{v:.0%}" for v in w.groupby("i")["ok"].mean())
    row["median_quote_age_min"], row["p90_quote_age_min"] = float(w["age"].median()), float(w["age"].quantile(0.9)) if w["age"].notna().any() else np.nan
    row["share_first_stamp_from_pre_session"] = float(w.loc[(w["i"] == 0) & w["ok"], "pre"].mean()) if (w["i"].eq(0) & w["ok"]).any() else np.nan
    row["median_spread_over_mid"] = float((w["spr"] / w["mid"]).median())
    sp = w.loc[w["i"] == 0, "space"]
    row["median_strike_spacing_over_price"] = float(sp.median())
    row["p10_strike_spacing_over_price"], row["p90_strike_spacing_over_price"] = float(sp.quantile(0.1)), float(sp.quantile(0.9))
    step = (w.loc[w["i"] == 0, "space"] * w.loc[w["i"] == 0, "F"]).round(6)
    row["strike_steps"] = " ".join(f"{k:g} {v:.0%}" for k, v in step.value_counts(normalize=True).head(4).items())
    row["median_parity_gap_bp"] = float(w["gap"].median())
    row["p90_parity_gap_bp"] = float(w["gap"].quantile(0.9)) if w["gap"].notna().any() else np.nan
    win = w[w["i"] < len(stamps) - 1]
    both = win["ok"] & win["ok_end"]
    r_all = np.concatenate([(win["spr"] / win["mid"]).to_numpy(), win["spr_end"].to_numpy()])
    r_all = r_all[np.isfinite(r_all)]
    row["windows"] = len(win)
    row["rule_share_windows"] = float(both.mean())
    row["rule_median_spread"] = float(np.median(r_all)) if len(r_all) else np.nan
    row["rule_pass"] = bool(row["rule_share_windows"] >= 0.90 and row["rule_median_spread"] < 0.10)
    row["days_no_two_sided_stamp"] = int((w.groupby("day")["ok"].sum() == 0).sum())
    row["note"] = ""
    w = w.merge(chosen[["day", "family", "expiry", "underlying"]], on="day", how="left")
    (OUT / "inventory").mkdir(parents=True, exist_ok=True)
    w.assign(period=period, root=root, expiry_rank=rank).to_csv(OUT / "inventory" / f"stamps_{period}_{root}_rank{rank}.csv", index=False)
    return row


def inventory(args) -> None:
    from joblib import Parallel, delayed
    days, roots = test_days(args.period)
    (OUT / "inventory").mkdir(parents=True, exist_ok=True)
    rows = Parallel(n_jobs=3)(delayed(inventory_root)(args.period, r, days, k) for k in (1, 2) for r in roots)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "inventory" / f"{args.period}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    show = [c for c in ["root", "expiry_rank", "share_days_with_expiry", "median_days_to_expiry", "share_stamps_two_sided", "median_spread_over_mid",
                        "median_strike_spacing_over_price", "rule_share_windows", "rule_median_spread", "rule_pass", "median_parity_gap_bp",
                        "share_underlying_not_panel", "families"] if c in t.columns]
    print(t[show].to_string(index=False), flush=True)


def report(args) -> None:
    """INVENTORY.md from the per-period csv files."""
    lines = []
    pc = lambda x: "" if pd.isna(x) else f"{100 * x:.0f}%"      # noqa: E731
    p1 = lambda x: "" if pd.isna(x) else f"{100 * x:.1f}%"      # noqa: E731
    for period, cfg in PERIODS.items():
        f = OUT / "inventory" / f"{period}.csv"
        if not f.exists():
            lines += [f"## {period} ({cfg['years']}): not built yet", ""]
            continue
        both = pd.read_csv(f)
        days, _ = test_days(period)
        lines += [f"## {period} ({cfg['years']}): test days {days[0]} to {days[-1]} ({len(days)} days, {4 * len(days)} windows of 70 minutes)", ""]
        for rank, title in ((1, "Nearest expiry after the session (the A20 choice)"), (2, "The next expiry after it")):
            t = both[both["expiry_rank"] == rank]
            lines += [f"### {title}", ""]
            lines += table(t, pc, p1)
    (OUT / "INVENTORY_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def table(t, pc, p1) -> list[str]:
        lines = [ "| root | families of the chosen expiry | days with an expiry | median days to expiry (min) | expires the same day | boundaries two-sided | "
                  "median spread / mid | strike step / price | rule: windows quoted at both ends | rule: median spread | A20 rule | parity gap, bp (median; 90th) | "
                  "American | option's future is not the panel's |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in t.itertuples():
            if isinstance(getattr(r, "note", ""), str) and getattr(r, "note", ""):
                lines.append(f"| {r.root} | {r.note} | {pc(r.share_days_with_expiry)} | | | | | | | | no data | | | |")
                continue
            lines.append(f"| {r.root} | {r.families} | {pc(r.share_days_with_expiry)} | {r.median_days_to_expiry:.2f} ({r.min_days_to_expiry:.2f}) | "
                         f"{pc(r.share_expiring_same_day)} | {p1(r.share_stamps_two_sided)} ({p1(r.share_stamps_two_sided_record_in_that_minute)}) | "
                         f"{p1(r.median_spread_over_mid)} | "
                         f"{100 * r.median_strike_spacing_over_price:.2f}% | {p1(r.rule_share_windows)} | {p1(r.rule_median_spread)} | "
                         f"**{'pass' if r.rule_pass else 'fail'}** | {r.median_parity_gap_bp:.1f}; {r.p90_parity_gap_bp:.1f} | {pc(r.share_american)} | "
                         f"{pc(r.share_underlying_not_panel)} |")
        lines.append("")
        return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["select", "download", "preselect", "probe", "tidy", "inventory", "report"])
    ap.add_argument("--symbols-file")
    ap.add_argument("--schema", default="bbo-1m")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--out")
    ap.add_argument("--period", choices=list(PERIODS))
    ap.add_argument("--group", help="A, B, C; pre or pre<tag>; or a folder name for a re-request of --roots")
    ap.add_argument("--roots", default="", help="comma list: restrict preselect / tidy to these roots; the roots of a re-request")
    ap.add_argument("--folders", default="", help="comma list of raw session folders read by preselect / tidy (default A,B,C)")
    ap.add_argument("--pre-folders", default="pre", help="comma list of pre-session folders read by tidy")
    ap.add_argument("--tag", default="", help="suffix of pre_select and of the tidy logs for a re-request")
    ap.add_argument("--limit", type=int, default=0, help="download: stop after this many new files (a trial)")
    ap.add_argument("--shard", default="0/1", help="download: i/n, this process takes the days whose ordinal is i modulo n")
    args = ap.parse_args()
    {"select": select, "download": download, "preselect": preselect, "probe": probe, "tidy": tidy, "inventory": inventory, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
