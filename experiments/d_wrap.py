"""d_wrap: the closing checks of the option quote tables of the twelve funds (A22) and the month table of the quoted
width. Reads only; writes text and csv files under results/d_dispersion/. No request to the vendor is made here and
no table under data/sopt_quotes/ is written.

    py -m experiments.d_wrap verify      # per period: ledger against plan, records against tables, days, raw files
    py -m experiments.d_wrap widen       # by fund and month: the at-the-money straddle's quoted width and sizes, and
                                         # the fund's own quoted spread on its listing venue (side file `minute_quotes`)
"""
from __future__ import annotations

import argparse
import collections

import numpy as np
import pandas as pd

from experiments import d_build as B
from experiments import d_ledger as L

SIDE = B.ROOT / "data" / "eq_grid" / "side"          # read only: the side files of experiments/s_build.py


def table_days(path) -> dict:
    """Rows per day of a table, from its row groups (one per day); the day is read from the group itself."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    out = collections.Counter()
    groups = collections.Counter()
    for g in range(f.metadata.num_row_groups):
        d = f.read_row_group(g, columns=["day"]).column("day").unique()
        if len(d) != 1:
            raise RuntimeError(f"{path}: row group {g} holds {len(d)} days")
        day = str(d[0].as_py())
        out[day] += f.metadata.row_group(g).num_rows
        groups[day] += 1
    if any(v != 1 for v in groups.values()):
        raise RuntimeError(f"{path}: a day sits in more than one row group")
    if list(out) != sorted(out):
        raise RuntimeError(f"{path}: days out of order")
    return out


def verify(args) -> None:
    led = pd.DataFrame(L.rows())
    for c in ("quote_usd", "cumulative_usd"):
        led[c] = led[c].astype(float)
    lines = [f"verify at {B.now()} (read only)", ""]
    asked_all = led[led["status"] == "asked"]
    lines.append(f"ledger: {len(led)} lines; asked {len(asked_all)}, done {int((led['status'] == 'done').sum())}, failed {int((led['status'] == 'failed').sum())}, "
                 f"refused {int((led['status'] == 'refused').sum())}; attempts above 1: {int((asked_all['attempt'].astype(int) > 1).sum())}; "
                 f"sum of the quotes of the requests made ${asked_all['quote_usd'].sum():.6f}; last cumulative ${asked_all['cumulative_usd'].iloc[-1]:.6f}; "
                 f"first line {led['time'].iloc[0]}, last line {led['time'].iloc[-1]}; largest request ${asked_all['quote_usd'].max():.6f}")
    free = B.RAW / "free_requests.csv"
    if free.exists():
        fr = pd.read_csv(free)
        qcol = [c for c in fr.columns if "quote" in c or "usd" in c or "cost" in c]
        lines.append(f"free requests (bars of the listing venue): {len(fr)} lines; " + "; ".join(f"sum of {c} {fr[c].astype(float).sum():.6f}, max {fr[c].astype(float).max():.6f}" for c in qcol))
    lines.append("")
    tot = collections.Counter()
    for period in B.PERIODS:
        td = B.test_days(period)
        plan = pd.read_csv(B.plan_file(period, "full"))
        l = led[led["period"] == period]
        asked, done, failed = l[l["status"] == "asked"], l[l["status"] == "done"], l[l["status"] == "failed"]
        st = pd.DataFrame(list(B.tidied(period).values())).drop_duplicates("day", keep="last").set_index("day")
        rows, brows, sizes = collections.Counter(), collections.Counter(), 0
        missing = {}
        for fund in B.FUNDS:
            a = table_days(B.TIDY / period / f"{fund}.parquet")
            b = table_days(B.TIDY / period / f"{fund}_bounds.parquet")
            rows.update(a), brows.update(b)
            sizes += (B.TIDY / period / f"{fund}.parquet").stat().st_size + (B.TIDY / period / f"{fund}_bounds.parquet").stat().st_size
            miss = sorted(set(td) - set(a))
            if miss or set(a) - set(td) or set(b) - set(td):
                missing[fund] = dict(no_rows=miss, no_bound_rows=sorted(set(td) - set(b)), extra=sorted((set(a) | set(b)) - set(td)))
        d_led = done.set_index("day")
        delivered = d_led["records"].astype(int)
        checks = {
            "plan days = test days": sorted(plan["day"]) == td,
            "one request made per test day": sorted(asked["day"]) == td,
            "every request done, none failed": sorted(done["day"]) == td and len(failed) == 0,
            "quote in the ledger = quote in the plan, every day": bool(np.allclose(asked.set_index("day")["quote_usd"].reindex(td), plan.set_index("day")["quote_usd"].reindex(td), rtol=0, atol=6e-10)),      # the ledger keeps nine decimals
            "day statistics for every test day, each ok": sorted(st.index) == td and bool((st["ok"] == "True").all()),
            "records delivered (ledger) = records read (day statistics), every day": bool((delivered.reindex(td) == st["records"].astype(int).reindex(td)).all()),
            "records delivered = rows in the tables, every day": bool((delivered.reindex(td) == pd.Series(rows).reindex(td)).all()),
            "boundary rows = day statistics, every day": bool((st["bound_rows"].astype(int).reindex(td) == pd.Series(brows).reindex(td)).all()),
            "no unmatched record, no stamp off the minute": int(st["unmatched"].astype(int).sum()) == 0 and int(st["off_minute"].astype(int).sum()) == 0,
            "no table day outside the test days": not any(m["extra"] for m in missing.values()),
        }
        raw = sorted(p.name for p in (B.RAW / "cbbo" / period).glob("*")) if (B.RAW / "cbbo" / period).exists() else []
        parts = sorted(str(p) for p in (B.TIDY / period).rglob("*") if p.is_file() and not (p.parent == B.TIDY / period and p.suffix == ".parquet"))
        n, nb = int(sum(rows.values())), int(sum(brows.values()))
        quoted = int(asked["records_quoted"].astype(int).sum())
        lines.append(f"## {period}: test days {td[0]} to {td[-1]}")
        for k, v in checks.items():
            lines.append(f"   {'ok  ' if v else 'FAIL'} {k}")
        lines.append(f"   requests {len(asked)}, quotes ${asked['quote_usd'].sum():.6f} (plan ${plan['quote_usd'].sum():.6f}); records by the vendor's count {quoted:,}, "
                     f"delivered {int(delivered.sum()):,} ({100 * (quoted / max(int(delivered.sum()), 1) - 1):.2f}% fewer than counted); "
                     f"symbols asked {int(st['symbols_asked'].astype(int).sum()):,}, with records {int(st['symbols_with_records'].astype(int).sum()):,}")
        lines.append(f"   stamps: first minute {sorted(collections.Counter(st['first_minute'].astype(int)).items())}, last minute "
                     f"{sorted(collections.Counter(st['last_minute'].astype(int)).items())}, distinct stamps a day {sorted(collections.Counter(st['stamps'].astype(int)).items())}")
        odd = st[(st["first_minute"].astype(int) != 571) | (st["last_minute"].astype(int) != 855) | (st["stamps"].astype(int) != 285)]
        for d, r in odd.iterrows():
            lines.append(f"   day with other stamps: {d}{' (early close)' if d in B.EARLY_CLOSE else ''}: first {int(r['first_minute']) // 60:02d}:{int(r['first_minute']) % 60:02d}, "
                         f"last {int(r['last_minute']) // 60:02d}:{int(r['last_minute']) % 60:02d}, {r['stamps']} stamps, {int(r['records']):,} records, {r['symbols_asked']} symbols")
        lines.append(f"   two-sided share of the records, by day: min {st['two_sided'].astype(float).min():.3f}, median {st['two_sided'].astype(float).median():.3f}")
        lines.append(f"   raw files left: {len(raw)} {raw[:5]}; other files in the table folder: {len(parts)} {parts[:5]}")
        for fund, m in missing.items():
            lines.append(f"   {fund}: test days with no row in its table {len(m['no_rows'])} {m['no_rows'][:12]}; with no boundary row {len(m['no_bound_rows'])} {m['no_bound_rows'][:12]}")
        if all(checks.values()) and not raw and not parts:
            lines.append(f"{period}: TABLES COMPLETE: {len(td)} days, {int(delivered.sum()):,} records delivered = {n:,} rows in the tables; "
                         f"{nb:,} boundary rows; {sizes / 1e6:,.0f} MB in {B.TIDY / period}")
        else:
            lines.append(f"{period}: NOT COMPLETE (see the lines above)")
        lines.append("")
        tot.update(days=len(td), requests=len(asked), records=n, bound_rows=nb, bytes=sizes, quoted=quoted)
        tot["usd"] += float(asked["quote_usd"].sum())
    lines.append(f"all four: {tot['days']} days, {tot['requests']} requests, ${tot['usd']:.6f}, {tot['records']:,} records = rows ({tot['quoted']:,} by the vendor's count; "
                 f"{tot['records'] * 80 / 1e9:.3f} GB at 80 bytes a record), {tot['bound_rows']:,} boundary rows, tables {tot['bytes'] / 1e9:.3f} GB on disk; "
                 f"{B.free_gib():.2f} GiB free")
    text = "\n".join(lines) + "\n"
    (B.OUT / "verify.txt").write_text(text)
    print(text)


def fund_spread(period: str, tdays: list[str]) -> pd.DataFrame:
    """Per fund and test day, from the minute quotes of experiments/s_build.py (side file (d): the fund's quote on its
    listing venue at 09:35 + m minutes, m = 0..280): mean and median quoted spread in dollars and over the mid."""
    with np.load(SIDE / f"{period}_minute_quotes.npz", allow_pickle=False) as z:
        dates = [str(d)[:10] for d in z["dates"]]
        funds = [str(f) for f in z["funds"]]
        bid, ask = z["bid"].astype(float), z["ask"].astype(float)
    rows = []
    want = set(tdays)
    for i, d in enumerate(dates):
        if d not in want:
            continue
        for j, f in enumerate(funds):
            b, a = bid[i, :, j], ask[i, :, j]
            ok = np.isfinite(b) & np.isfinite(a) & (b > 0) & (a >= b)
            if not ok.any():
                continue
            s, m = a[ok] - b[ok], 0.5 * (a[ok] + b[ok])
            rows.append((period, d, f, int(ok.sum()), float(s.mean()), float(np.median(s)), float((s / m).mean() * 1e4), float(np.median(s / m) * 1e4),
                         float((s > 0.0105).mean()), float(np.median(m))))
    return pd.DataFrame(rows, columns=["period", "day", "fund", "minutes", "spread_mean", "spread_median", "spread_bp_mean", "spread_bp_median", "share_above_1c", "mid"])


def widen(args) -> None:
    T, F = [], []
    for period in B.PERIODS:
        t = pd.read_parquet(B.OUT / "inventory" / f"stamps_{period}.parquet")
        t = t[(t["which"] == "trade") & t["bought"]].copy()
        bb = pd.concat([pd.read_parquet(B.TIDY / period / f"{f}_bounds.parquet", columns=["day", "stamp_minute", "family", "expiry_date", "strike", "cp", "bid_size", "ask_size"])
                        for f in B.FUNDS], ignore_index=True).rename(columns={"family": "fund", "strike": "K"})
        for c in ("day", "fund", "expiry_date", "cp"):
            bb[c] = bb[c].astype(str)
        bb["stamp_minute"] = bb["stamp_minute"].astype(int)
        for cp in "CP":
            leg = bb[bb["cp"] == cp].drop(columns="cp").rename(columns={"bid_size": f"{cp}bs", "ask_size": f"{cp}as"})
            t = t.merge(leg, on=["day", "fund", "expiry_date", "stamp_minute", "K"], how="left")
        T.append(t)
        td = B.test_days(period)
        fs = fund_spread(period, td)
        print(f"{period}: {len(t):,} boundaries of the trade's expiry; fund quotes on {fs['day'].nunique()} of {len(td)} test days "
              f"(without: {sorted(set(td) - set(fs['day']))[:10]})", flush=True)
        F.append(fs)
    T, F = pd.concat(T, ignore_index=True), pd.concat(F, ignore_index=True)
    T["month"], F["month"] = T["day"].str[:7], F["day"].str[:7]
    T["width"] = np.where(T["ok"], (T["Ca"] - T["Cb"]) + (T["Pa"] - T["Pb"]), np.nan)
    ok = T[T["ok"]]
    sizes = pd.concat([ok[["period", "month", "fund", "Cbs", "Cas"]].rename(columns={"Cbs": "bid_size", "Cas": "ask_size"}),
                       ok[["period", "month", "fund", "Pbs", "Pas"]].rename(columns={"Pbs": "bid_size", "Pas": "ask_size"})], ignore_index=True)

    def table(keys):
        a = T.groupby(keys).agg(days=("day", "nunique"), boundaries=("ok", "size"), two_sided=("ok", "mean"), width_usd=("width", "median"), mid_usd=("mid", "median"),
                                width_over_mid=("spr", "median"), fund_price=("S", "median"), days_to_expiry=("dte", "median"))
        s = sizes.groupby(keys).agg(bid_size=("bid_size", "median"), ask_size=("ask_size", "median"))
        f = F.groupby(keys).agg(fund_days=("day", "nunique"), fund_spread_cents=("spread_mean", lambda x: 100 * x.mean()), fund_spread_median_cents=("spread_median", lambda x: 100 * x.median()),
                                fund_spread_bp=("spread_bp_mean", "mean"), fund_spread_median_bp=("spread_bp_median", "median"), fund_share_above_1c=("share_above_1c", "mean"))
        return a.join(s).join(f).reset_index()

    m = table(["period", "month", "fund"])
    m.to_csv(B.OUT / "widening_month.csv", index=False)
    p = table(["period", "fund"])
    p.to_csv(B.OUT / "widening_period.csv", index=False)
    lines = ["# The quoted width of the at-the-money straddle by fund and month (four periods, test days)", "",
             "Straddle: call and put of the expiry of the trade (sector fund: its nearest expiry after the session; SPY: the sectors' most frequent nearest date) at the "
             "listed strike nearest the fund's price, at the five window boundaries (09:35, 10:45, 11:55, 13:05, 14:15 New York), boundaries with a two-sided quote on both "
             "legs. Width = call ask - bid plus put ask - bid, in dollars per share. Sizes: contracts at the best bid and at the best ask, median over the two legs. "
             "Fund: its own quote on its listing venue at every minute 09:35 to 14:15 (the side file `minute_quotes` of `experiments/s_build.py`), mean of ask - bid.", ""]
    months = sorted(m["month"].unique())
    per = dict(zip(m["month"], m["period"]))

    def pivot(col, title, fmt):
        pv = m.pivot(index="month", columns="fund", values=col).reindex(index=months, columns=B.FUNDS)
        out = [f"## {title}", "", "| month | period | " + " | ".join(B.FUNDS) + " |", "|---|---|" + "---|" * len(B.FUNDS)]
        for mo in months:
            out.append(f"| {mo} | {per[mo]} | " + " | ".join("" if pd.isna(v) else fmt(v) for v in pv.loc[mo]) + " |")
        return out + [""]

    lines += pivot("width_usd", "Median quoted width of the straddle, dollars", lambda v: f"{v:.2f}")
    lines += pivot("width_over_mid", "Median quoted width over the straddle's mid, percent", lambda v: f"{100 * v:.0f}")
    lines += pivot("bid_size", "Median size at the best bid of a leg, contracts", lambda v: f"{v:.0f}")
    lines += pivot("ask_size", "Median size at the best ask of a leg, contracts", lambda v: f"{v:.0f}")
    lines += pivot("two_sided", "Share of boundaries with a two-sided straddle, percent", lambda v: f"{100 * v:.0f}")
    lines += pivot("fund_spread_cents", "The fund itself: mean quoted spread on its listing venue, cents", lambda v: f"{v:.2f}")
    lines += pivot("fund_spread_bp", "The fund itself: mean quoted spread over its mid, basis points", lambda v: f"{v:.2f}")
    lines += pivot("fund_price", "The fund's price (median over the boundaries), dollars", lambda v: f"{v:.0f}")
    lines += pivot("days_to_expiry", "Median calendar days to the expiry of the trade", lambda v: f"{v:.0f}")
    lines += ["## By period", "", "| period | fund | boundaries | two-sided | width, $ | mid, $ | width over mid | bid size | ask size | fund spread, cents | fund spread, bp |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in p.itertuples():
        lines.append(f"| {r.period} | {r.fund} | {r.boundaries} | {100 * r.two_sided:.1f}% | {r.width_usd:.2f} | {r.mid_usd:.2f} | {100 * r.width_over_mid:.1f}% | {r.bid_size:.0f} | "
                     f"{r.ask_size:.0f} | {r.fund_spread_cents:.2f} | {r.fund_spread_bp:.2f} |")
    (B.OUT / "WIDENING_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def stamps(args) -> None:
    """By month, from the day statistics: how many of the symbols have a record at every stamp of the day."""
    rows = []
    for period in B.PERIODS:
        st = pd.DataFrame(list(B.tidied(period).values())).drop_duplicates("day", keep="last")
        for c in ("symbols_with_records", "symbols_every_stamp", "records", "stamps"):
            st[c] = st[c].astype(int)
        st["two_sided"] = st["two_sided"].astype(float)
        st["month"] = st["day"].str[:7]
        g = st.groupby("month").agg(days=("day", "size"), symbols=("symbols_with_records", "sum"), every=("symbols_every_stamp", "sum"), records=("records", "sum"),
                                    cells=("stamps", lambda x: 0), two_sided=("two_sided", "mean")).reset_index()
        g["cells"] = [int((st[st["month"] == m]["symbols_with_records"] * st[st["month"] == m]["stamps"]).sum()) for m in g["month"]]
        g.insert(0, "period", period)
        rows.append(g)
    t = pd.concat(rows, ignore_index=True)
    t["share_every_stamp"] = t["every"] / t["symbols"]
    t["fill"] = t["records"] / t["cells"]
    t.to_csv(B.OUT / "stamps_month.csv", index=False)
    lines = ["| month | period | days | symbol-days | with a record at every stamp | records / (symbols x stamps) | two-sided share of records |", "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| {r.month} | {r.period} | {r.days} | {r.symbols:,} | {100 * r.share_every_stamp:.1f}% | {100 * r.fill:.1f}% | {100 * r.two_sided:.1f}% |")
    (B.OUT / "STAMPS_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def timing(args) -> None:
    """Which instant a record describes, from the tables (no raw file is needed): the forward implied by the call and
    put mids of one strike (within 1% of the fund) against the fund's one-second mid at stamp + lag (the grid
    of data/eq_grid, read only), on sample days of every period."""
    lags = list(range(-120, 121, 10))
    res = []
    for period in B.PERIODS:
        td = B.test_days(period)
        for day in [td[i] for i in range(3, len(td), max(len(td) // args.days, 1))][:args.days]:
            gm = B.grid_mid(day)
            if gm is None:
                print(f"{period} {day}: no one-second quotes of the funds", flush=True)
                continue
            for fund in B.FUNDS:
                o = pd.read_parquet(B.TIDY / period / f"{fund}.parquet", columns=["day", "minute", "expiry_rank", "strike", "cp", "bid", "ask"], filters=[("day", "=", day)])
                two = B.two_sided(o["bid"].to_numpy(float), o["ask"].to_numpy(float))
                o = o[two & (o["minute"] >= 9 * 60 + 33) & (o["minute"] <= 14 * 60 + 13)].assign(mid=lambda x: 0.5 * (x["bid"] + x["ask"]), cp=lambda x: x["cp"].astype(str))
                if not len(o):
                    continue
                g = o.pivot_table(index=["expiry_rank", "strike", "minute"], columns="cp", values="mid").dropna().reset_index()
                if not len(g) or "C" not in g or "P" not in g:
                    continue
                g["fwd"] = g["strike"] + g["C"] - g["P"]
                sec = (g["minute"].to_numpy() - (9 * 60 + 29)) * 60
                s0 = B.mid_at(gm, fund, sec)
                g = g[np.abs(g["strike"].to_numpy() / s0 - 1) < 0.01]
                if len(g) < 50:
                    continue
                sec = (g["minute"].to_numpy() - (9 * 60 + 29)) * 60
                key = (g["expiry_rank"].astype(str) + "_" + g["strike"].astype(str)).to_numpy()
                row = dict(period=period, day=day, fund=fund, pairs=len(g))
                for lag_s in lags:
                    e = pd.Series(g["fwd"].to_numpy() - B.mid_at(gm, fund, sec + lag_s))
                    e = e - e.groupby(key).transform("median")
                    row[lag_s] = float(np.sqrt(np.nanmean(e ** 2)) / np.nanmedian(s0) * 1e4)
                res.append(row)
            print(f"{period} {day} done", flush=True)
    t = pd.DataFrame(res)
    t.to_csv(B.OUT / "timing_days.csv", index=False)
    m = t.groupby(["period", "fund"])[lags].mean()
    m.insert(0, "days", t.groupby(["period", "fund"]).size())
    m["best_lag"] = m[lags].idxmin(axis=1)
    pd.set_option("display.width", 250, "display.max_rows", 400)
    show = ["days"] + [x for x in lags if x % 20 == 0] + ["best_lag"]
    text = ("implied forward (strike + call mid - put mid) against the fund's one-second mid at stamp + lag seconds: root mean square in basis points,\n"
            "after removing each pair's median; mean over the sample days of the period\n" + m[show].round(2).to_string() + "\n")
    (B.OUT / "timing.txt").write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify").set_defaults(fn=verify)
    sub.add_parser("widen").set_defaults(fn=widen)
    sub.add_parser("stamps").set_defaults(fn=stamps)
    p = sub.add_parser("timing")
    p.add_argument("--days", type=int, default=6)
    p.set_defaults(fn=timing)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
