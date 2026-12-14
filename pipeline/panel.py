"""Build the one-minute return panel from the ohlcv-1m files.

Output data/panel/bars_1m.npz:
    ret      (days, minutes, assets)  log returns over one-minute steps inside the session
    traded   (days, minutes, assets)  True when the asset traded in that minute
    volume   (days, assets)           contracts traded in the session
    rank     (days, assets)           volume rank (0 or 1) of the contract used that day
    contract (days, assets)           instrument id of the contract used that day
    dates    (days,)                  session dates
    roots    (assets,)
    minutes  (minutes,)               minute of day (Chicago) at the end of each step

Contract choice. Databento's `ROOT.v.0` is the contract with the most volume on the previous day,
so on the day liquidity moves to the next contract (and on expiry days) it still points to the old
one. For each root and day the builder takes whichever of `v.0` and `v.1` traded more during the
session. Returns are only taken inside a session and inside one contract, so no roll enters a return.

First price. The price at the session start is the last trade in the `lookback` minutes before it
(the grains reopen at 08:30 after a 45-minute pause, so with a 08:35 start their first return does
not contain the reopening gap). If there was none, the first trade of the session is used, which
gives zero returns until that trade.

A day is kept when every asset traded in at least `min_active` of the session minutes and had no
stretch of `max_gap` minutes or more without a trade (early closes and halts).

    python -m pipeline.panel --session 08:35 13:15

Other periods. `--batch-jobs` reads the monthly files of the named batch jobs instead of the first period's files;
`--start` / `--end` keep only the session days in that range (the same as raw files that begin and end there: every
rule looks at one day at a time); `--roots` builds the panel on a subset. `--report` also writes
<out>_dropped_reasons.csv (one row per dropped day and failing root, with the rule that failed) and
<out>_report.json (counts by rule and by root). None of these changes which days an existing call keeps.

    python -m pipeline.panel --session 08:35 13:15 --batch-jobs <v.0 job> <v.1 job> --flat-window 70 \
        --start 2021-02-08 --end 2022-10-31 --out data/panel/bars_1m_pre.npz --report
"""
from __future__ import annotations

import argparse
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

from pipeline.download import ALL_ROOTS, DATASET

ROOT_DIR = Path(__file__).resolve().parents[1]
TZ = "America/Chicago"
RANKS = (0, 1)


def load_root(root: str, rank: int = 0, jobs: list[str] | None = None) -> pd.DataFrame:
    """One-minute bars of a root: the single streamed file, else the monthly files of the batch jobs.
    With `jobs` (batch job ids) only the monthly files of those jobs are read (another period)."""
    base = ROOT_DIR / "data" / "raw" / DATASET / "ohlcv-1m"
    if jobs:
        files = sorted(f for j in jobs for f in (base / j).glob(f"*.ohlcv-1m.{root}.v.{rank}.dbn.zst"))
    else:
        monthly = sorted(base.glob(f"GLBX-*/*.ohlcv-1m.{root}.v.{rank}.dbn.zst"))
        single = base / (f"{root}.dbn.zst" if rank == 0 else f"{root}.v{rank}.dbn.zst")
        files = [single] if single.exists() else monthly
    if not files:
        raise FileNotFoundError(f"no ohlcv-1m files for {root}.v.{rank}")
    df = pd.concat([db.DBNStore.from_file(f).to_df() for f in files])
    df = df[["instrument_id", "close", "volume"]]
    df.index = df.index.tz_convert(TZ)
    return df[~df.index.duplicated(keep="last")].sort_index()


def session_table(df: pd.DataFrame, start: str, end: str, lookback: int) -> dict[str, pd.DataFrame]:
    """Per-day tables on the minute grid of the session for one contract series.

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


def clip_days(table: dict[str, pd.DataFrame], start: str | None, end: str | None) -> dict[str, pd.DataFrame]:
    """The rows of the per-day tables whose session date is in [start, end] (both inclusive, either may be None)."""
    out = {}
    for name, df in table.items():
        keep = np.ones(len(df), bool)
        if start:
            keep &= df.index >= pd.Timestamp(start)
        if end:
            keep &= df.index <= pd.Timestamp(end)
        out[name] = df[keep]
    return out


def drop_reasons(checks: dict[str, pd.DataFrame], activity: pd.DataFrame, gap: pd.DataFrame, good: pd.Series) -> pd.DataFrame:
    """One row per dropped day and failing root. `checks` maps the name of a rule to a (days, roots) table that
    is True where the rule is passed."""
    rows = []
    for d in good.index[~good.to_numpy()]:
        failing = [r for r in activity.columns if not all(c.loc[d, r] for c in checks.values())]
        for r in failing:
            rows.append({"date": d.date(), "weekday": d.day_name(), "root": r, "activity": round(float(activity.loc[d, r]), 4),
                         "longest_gap": int(gap.loc[d, r]), "roots_failing": len(failing),
                         **{name: not bool(c.loc[d, r]) for name, c in checks.items()}})
    return pd.DataFrame(rows, columns=["date", "weekday", "root", "activity", "longest_gap", "roots_failing", *checks])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", nargs=2, default=["08:35", "13:15"], metavar=("START", "END"), help="Chicago time")
    ap.add_argument("--roots", nargs="+", default=ALL_ROOTS)
    ap.add_argument("--lookback", type=int, default=5, help="minutes before the start used for the first price")
    ap.add_argument("--min-active", type=float, default=0.5)
    ap.add_argument("--max-gap", type=int, default=20, help="drop a day if an asset goes this many minutes without a trade")
    ap.add_argument("--single-rank", action="store_true", help="use v.0 only (the first version of the panel)")
    ap.add_argument("--out", default="data/panel/bars_1m.npz")
    ap.add_argument("--batch-jobs", nargs="+", default=None, help="read only the monthly files of these batch job ids")
    ap.add_argument("--flat-window", type=int, default=0, help="drop a day if an asset's price does not move during one of the "
                    "consecutive windows of this many minutes (a market locked at its price limit); 0 = off")
    ap.add_argument("--start", default=None, help="first session date kept (YYYY-MM-DD); default: all days in the files")
    ap.add_argument("--end", default=None, help="last session date kept (YYYY-MM-DD, inclusive)")
    ap.add_argument("--report", action="store_true", help="also write <out>_dropped_reasons.csv and <out>_report.json")
    args = ap.parse_args()
    ranks = (0,) if args.single_rank else RANKS

    tables = {root: {r: session_table(load_root(root, r, args.batch_jobs), *args.session, args.lookback) for r in ranks} for root in args.roots}
    if args.start or args.end:
        tables = {root: {r: clip_days(t, args.start, args.end) for r, t in by_rank.items()} for root, by_rank in tables.items()}
    all_days = pd.DatetimeIndex(sorted(set().union(*[set(t[r]["px"].index) for t in tables.values() for r in ranks])))
    weekdays = all_days[all_days.dayofweek < 5]
    if args.single_rank:
        chosen = {root: {k: v.reindex(weekdays) for k, v in tables[root][0].items()} for root in args.roots}
        for root in args.roots:
            chosen[root]["info"]["rank"] = 0
    else:
        chosen = {root: best_contract(tables[root], weekdays) for root in args.roots}

    activity = pd.DataFrame({r: chosen[r]["traded"].fillna(False).mean(axis=1) for r in args.roots})
    has_px = pd.DataFrame({r: chosen[r]["px"].notna().all(axis=1) for r in args.roots})
    one_contract = pd.DataFrame({r: chosen[r]["info"]["n_iid"].fillna(0) <= 1 for r in args.roots})
    gap = pd.DataFrame({r: longest_gap(chosen[r]["traded"]) for r in args.roots})
    ok = (activity >= args.min_active) & has_px & one_contract & (gap < args.max_gap)
    not_flat = pd.DataFrame(True, index=ok.index, columns=ok.columns)
    if args.flat_window:
        w = args.flat_window
        for r in args.roots:
            d = np.diff(np.log(chosen[r]["px"].to_numpy()), axis=1)
            k = d.shape[1] // w
            moved = np.nansum(d[:, :k * w].reshape(len(d), k, w) ** 2, axis=2) > 0
            ok[r] &= moved.all(axis=1)
            not_flat[r] = moved.all(axis=1)
    good = ok.all(axis=1)
    days = weekdays[good]

    ret = np.stack([np.diff(np.log(chosen[r]["px"].loc[days].to_numpy()), axis=1) for r in args.roots], axis=-1)
    traded = np.stack([chosen[r]["traded"].loc[days].to_numpy().astype(bool) for r in args.roots], axis=-1)
    volume = np.stack([chosen[r]["info"]["volume"].loc[days].to_numpy() for r in args.roots], axis=-1)
    rank = np.stack([chosen[r]["info"]["rank"].loc[days].to_numpy().astype(int) for r in args.roots], axis=-1)
    contract = np.stack([chosen[r]["info"]["iid"].loc[days].to_numpy().astype(np.int64) for r in args.roots], axis=-1)
    assert np.isfinite(ret).all()
    start_min = int(pd.Timedelta(args.session[0] + ":00") / pd.Timedelta("1min"))
    out = ROOT_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ret=ret, traded=traded, volume=volume, rank=rank, contract=contract,
                        dates=days.to_numpy().astype("datetime64[D]"), roots=np.array(args.roots),
                        minutes=start_min + 1 + np.arange(ret.shape[1]))

    dropped = pd.DataFrame({"weekday": weekdays[~good].day_name(),
                            "assets_failing": [" ".join(f"{r}({activity.loc[d, r]:.2f},{gap.loc[d, r]})" for r in args.roots if not ok.loc[d, r])
                                               for d in weekdays[~good]]}, index=weekdays[~good])
    dropped.to_csv(out.with_name(out.stem + "_dropped_days.csv"), index_label="date")
    if args.report:
        checks = {"low_activity": activity >= args.min_active, "long_gap": gap < args.max_gap, "no_price": has_px,
                  "two_contracts": one_contract, "flat_window": not_flat}
        reasons = drop_reasons(checks, activity, gap, good)
        reasons.to_csv(out.with_name(out.stem + "_dropped_reasons.csv"), index=False)
        by_day = reasons.groupby("date")
        only = by_day.filter(lambda g: len(g) == 1)
        report = {
            "command": {k: v for k, v in vars(args).items()}, "first_day": str(weekdays[0].date()), "last_day": str(weekdays[-1].date()),
            "weekdays_with_data": int(len(weekdays)), "kept": int(len(days)), "dropped": int(len(dropped)),
            "first_kept": str(days[0].date()), "last_kept": str(days[-1].date()),
            "kept_by_year": {str(y): int(n) for y, n in pd.Series(days.year).value_counts().sort_index().items()},
            "dropped_by_year": {str(y): int(n) for y, n in pd.Series(weekdays[~good].year).value_counts().sort_index().items()},
            "dropped_days_by_rule": {name: int(by_day[name].any().sum()) for name in checks},
            "dropped_days_by_root": {r: int((reasons.root == r).sum()) for r in args.roots},
            "dropped_days_one_root_only": {r: int((only.root == r).sum()) for r in args.roots},
            "dropped_days_by_root_and_rule": {r: {name: int(reasons.loc[reasons.root == r, name].sum()) for name in checks} for r in args.roots},
            "dropped_days_by_number_of_roots_failing": {str(k): int(v) for k, v in by_day.size().value_counts().sort_index().items()},
            "per_root": {r: {"traded_share": float(traded[..., i].mean()), "zero_return_share": float((ret[..., i] == 0).mean()),
                             "annualised_session_vol": float(np.sqrt((ret[..., i] ** 2).sum(1).mean() * 252)),
                             "max_abs_one_minute_return": float(np.abs(ret[..., i]).max()), "days_on_second_ranked": int((rank[:, i] == 1).sum())}
                         for i, r in enumerate(args.roots)},
        }
        import json
        out.with_name(out.stem + "_report.json").write_text(json.dumps(report, indent=1, default=str))

    print(f"session {args.session[0]}-{args.session[1]} Chicago: {len(weekdays)} weekdays with any data, {len(days)} kept, "
          f"{ret.shape[1]} one-minute returns per day, {ret.shape[2]} assets")
    print(f"dropped {len(dropped)} weekdays:")
    for d, row in dropped.iterrows():
        print(f"  {d.date()} {row.weekday[:3]}  {row.assets_failing[:150]}")
    print("per asset: share of minutes with a trade, share of zero returns, annualised session volatility, "
          "largest one-minute move, days on the second-ranked contract")
    for i, r in enumerate(args.roots):
        vol = np.sqrt((ret[..., i] ** 2).sum(1).mean() * 252)
        print(f"  {r:4s} traded {traded[..., i].mean():.3f}   zero {(ret[..., i] == 0).mean():.3f}   vol {vol:.3f}   "
              f"max |r| {np.abs(ret[..., i]).max():.4f}   v.1 days {int((rank[:, i] == 1).sum())}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
