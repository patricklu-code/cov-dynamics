"""o_look: read the option definitions downloaded by o_download (data/raw_opt/) and tabulate. No vendor call here.

    py -m experiments.o_look families             # the sample days in data/raw_opt/def_samples/ -> results/o_options/families.csv

For each sample day: the calls and puts (instrument class C / P) whose underlying is an outright future of one of
the 18 roots, by root and product code (`asset`, the parent symbol is `<asset>.OPT`): instruments, expiries, the
nearest expiries with their Chicago time, strike range, a sample symbol.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import databento as db
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OWN = ROOT / "data" / "raw_opt"
OUT = ROOT / "results" / "o_options"
ROOTS = ["BTC", "ETH", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
FUT = re.compile(r"^(" + "|".join(ROOTS) + r")[FGHJKMNQUVXZ]\d{1,2}$")
KEEP = ["raw_symbol", "instrument_id", "instrument_class", "asset", "group", "exchange", "security_type", "cfi", "underlying",
        "underlying_id", "expiration", "activation", "strike_price", "min_price_increment", "unit_of_measure_qty",
        "contract_multiplier", "user_defined_instrument"]


def options_of_day(path: Path) -> pd.DataFrame:
    df = db.DBNStore.from_file(path).to_df()
    df = df[[c for c in KEEP if c in df.columns]]
    df = df[df["instrument_class"].astype(str).isin(["C", "P"])]
    m = df["underlying"].astype(str).str.extract(FUT)[0]
    df = df[m.notna()].assign(root=m[m.notna()])
    return df.drop_duplicates("raw_symbol", keep="last")


def families() -> None:
    rows = []
    for path in sorted((OWN / "def_samples").glob("*.dbn.zst")):
        day = path.name[:10]
        opt = options_of_day(path)
        opt.to_parquet(OWN / "def_samples" / f"{day}_options.parquet")
        t0 = pd.Timestamp(day, tz="UTC")
        for (root, asset), g in opt.groupby(["root", "asset"]):
            exp = g["expiration"].dt.tz_convert("America/Chicago")
            live = sorted(e for e in exp.unique() if e >= t0)
            times = sorted({e.strftime("%H:%M") for e in exp})
            rows.append(dict(day=day, root=root, asset=asset, exchange=g["exchange"].iloc[0], group=g["group"].iloc[0],
                             instruments=len(g), calls=int((g["instrument_class"].astype(str) == "C").sum()),
                             expiries=exp.nunique(), expiry_times_chicago=" ".join(times),
                             next_expiries=" ".join(e.strftime("%m-%d(%a)") for e in live[:4]),
                             last_expiry=str(exp.max())[:10], underlyings=" ".join(sorted(g["underlying"].astype(str).unique())[:4]),
                             strike_min=g["strike_price"].min(), strike_max=g["strike_price"].max(),
                             tick=g["min_price_increment"].min(), sample=g["raw_symbol"].iloc[len(g) // 2]))
        print(f"{day}: {len(opt):,} calls and puts on outright futures of the 18 roots", flush=True)
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "families.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 2000, "display.max_colwidth", 60)
    for day, g in t.groupby("day"):
        print(f"\n== {day}")
        print(g.drop(columns=["day", "group", "strike_min", "strike_max", "tick", "calls"]).to_string(index=False))
    first = t.groupby(["root", "asset"])["day"].agg(["min", "max", "count"]).reset_index()
    first.to_csv(OUT / "families_first_seen.csv", index=False)
    print("\n== first and last sample day by family")
    print(first.to_string(index=False))


def parents() -> None:
    """Candidate parent symbols by root: the product codes seen on the sample days, completed by pattern (the week
    digit 1 to 5; the day of month 01 to 31 of the daily families). A candidate is only a guess until a metadata
    call finds records under it (o_quote count)."""
    import json
    t = pd.read_csv(OUT / "families.csv", dtype=str)
    out = {}
    for root in ROOTS:
        seen = set(t.loc[t["root"] == root, "asset"])
        cand = set(seen)
        for a in seen:
            if re.fullmatch(r"[A-Z]\d\d", a):
                cand |= {f"{a[0]}{k:02d}" for k in range(1, 32)}
            elif a != root:
                for i, ch in enumerate(a):
                    if ch in "12345":
                        cand |= {a[:i] + d + a[i + 1:] for d in "12345"}
        out[root] = dict(seen=sorted(seen), candidates=sorted(cand))
        print(f"{root:4s} seen {len(seen):3d}  candidates {len(cand):3d}")
    (OUT / "parents_candidates.json").write_text(json.dumps(out, indent=1))
    print("total candidates", sum(len(v["candidates"]) for v in out.values()))


PERIODS = {"2024-26": ("2024-11-01", "2026-11-01"), "2022-24": ("2022-11-01", "2024-11-01"), "2020-22": ("2020-11-01", "2022-11-01"),
           "2018-20": ("2018-11-01", "2020-11-01"), "2016-18": ("2016-11-01", "2018-11-01"), "2010-16": ("2010-06-06", "2016-11-01")}


def grid() -> None:
    """The quote requests of step 3 (a, b, c): per root (all its candidate parents in one request) and period."""
    import json
    cand = json.loads((OUT / "parents_candidates.json").read_text())
    spec = []
    for schema in ("definition", "bbo-1m", "tbbo", "trades"):
        for period, (start, end) in PERIODS.items():
            if period == "2010-16" and schema in ("tbbo", "trades"):
                continue
            for root in ROOTS:
                if cand[root]["candidates"]:
                    spec.append(dict(tag=f"{root}|{period}", symbols=[f"{a}.OPT" for a in cand[root]["candidates"]], stype="parent",
                                     schema=schema, start=start, end=end))
    (OUT / "grid_main.json").write_text(json.dumps(spec))
    print(len(spec), "requests")


def straddle() -> None:
    """Quotes only: the at-the-money straddle of the nearest expiry at five times of one day (root, day on the command
    line), from the narrowed bbo-1m file and its selection table. No profit, no forecast.

    The futures price at time T is the close of the one-minute bar that ends at T (bars are stamped at their start).
    The option record used is the one stamped T. As a check of that stamp, the forward implied by the mid quotes
    (call - put + strike) is printed next to the futures price at T and one minute later."""
    root, day = sys.argv[2], sys.argv[3]
    times = sys.argv[4:] or ["08:35", "09:45", "10:55", "12:05", "13:15"]
    d = OWN / "narrow" / root
    q = db.DBNStore.from_file(d / f"{day}.bbo-1m.dbn.zst").to_df()
    sel = pd.concat(pd.read_parquet(p) for p in sorted(d.glob("select_*.parquet")))
    sel = sel[sel["day"] == day].drop_duplicates("raw_symbol")
    under = int(sel.loc[sel["expiry_rank"] == 1, "underlying_id"].iloc[0])
    bars_dir = ROOT / "data" / "raw" / "GLBX.MDP3" / "ohlcv-1m"
    fut = pd.concat(db.DBNStore.from_file(f).to_df() for f in (bars_dir / f"{root}.dbn.zst", bars_dir / f"{root}.v1.dbn.zst"))
    fut = fut[fut["instrument_id"] == under]["close"]
    fut = fut[~fut.index.duplicated()]
    near = sel[sel["expiry_rank"] == 1]
    exp = pd.Timestamp(near["expiration"].iloc[0]).tz_convert("America/Chicago")
    rows = []
    for hm in times:
        t = pd.Timestamp(f"{day} {hm}", tz="America/Chicago").tz_convert("UTC")
        f_t = float(fut.get(t - pd.Timedelta(minutes=1), float("nan")))
        f_next = float(fut.get(t, float("nan")))
        # one family if several expire together: the one with the most strikes
        fam = near["asset"].value_counts().index[0]
        n = near[near["asset"] == fam]
        k = float(n.loc[(n["strike_price"] - f_t).abs().idxmin(), "strike_price"])
        leg = {}
        for cp in ("C", "P"):
            sym = n[(n["strike_price"] == k) & (n["instrument_class"] == cp)]["raw_symbol"].iloc[0]
            r = q[(q["symbol"] == sym) & (q.index == t)]
            leg[cp] = (sym, r.iloc[-1] if len(r) else None)
        ok = all(v[1] is not None and v[1]["bid_px_00"] == v[1]["bid_px_00"] and v[1]["ask_px_00"] == v[1]["ask_px_00"] for v in leg.values())
        bid = sum(float(v[1]["bid_px_00"]) for v in leg.values()) if ok else float("nan")
        ask = sum(float(v[1]["ask_px_00"]) for v in leg.values()) if ok else float("nan")
        mid = (bid + ask) / 2
        fwd = ((leg["C"][1]["bid_px_00"] + leg["C"][1]["ask_px_00"]) / 2 - (leg["P"][1]["bid_px_00"] + leg["P"][1]["ask_px_00"]) / 2 + k) if ok else float("nan")
        rows.append(dict(time_chicago=hm, future=f_t, strike=k, call=leg["C"][0], put=leg["P"][0],
                         call_bid=leg["C"][1]["bid_px_00"] if leg["C"][1] is not None else None,
                         call_ask=leg["C"][1]["ask_px_00"] if leg["C"][1] is not None else None,
                         put_bid=leg["P"][1]["bid_px_00"] if leg["P"][1] is not None else None,
                         put_ask=leg["P"][1]["ask_px_00"] if leg["P"][1] is not None else None,
                         call_bid_size=leg["C"][1]["bid_sz_00"] if leg["C"][1] is not None else None,
                         call_ask_size=leg["C"][1]["ask_sz_00"] if leg["C"][1] is not None else None,
                         bid=bid, ask=ask, mid=mid, spread_over_mid=(ask - bid) / mid if ok else float("nan"), two_sided=ok,
                         implied_forward=fwd, future_one_minute_later=f_next))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"straddle_{root}_{day}.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"{root} {day}: nearest expiry {exp:%Y-%m-%d %H:%M} Chicago, family {fam}, underlying instrument {under}")
    print(t.drop(columns=["call", "put"]).to_string(index=False))
    # coverage of the whole day, same file: share of minutes with a two-sided quote, by distance from the money
    legs = near.set_index("raw_symbol")
    qq = q[q["symbol"].isin(legs.index)]
    two = (qq["bid_px_00"].notna() & qq["ask_px_00"].notna())
    print(f"all {legs.shape[0]} near-the-money options of that expiry, 08:30-13:20: two-sided on {two.mean():.1%} of {len(qq):,} minute records")


def tables() -> None:
    """The step-3 quotes (results/o_options/quotes.jsonl, tags `<root>|<period>`) as markdown tables by schema."""
    import json
    rows = [json.loads(x) for x in (OUT / "quotes.jsonl").read_text().splitlines()]
    q = pd.DataFrame([r for r in rows if "|" in r["tag"]])
    q[["root", "period"]] = q["tag"].str.split("|", expand=True)
    q = q.drop_duplicates(["root", "period", "schema"], keep="last")
    q["gb"] = q["bytes"] / 1e9 if "bytes" in q else float("nan")
    periods = list(PERIODS)
    lines = []
    for schema in ("definition", "bbo-1m", "tbbo", "trades"):
        s = q[q["schema"] == schema]
        if not len(s):
            continue
        lines += [f"\n### `{schema}` by parent, all option families of the root (dollars; GB uncompressed; million records)\n",
                  "| root | " + " | ".join(p for p in periods if p in set(s["period"])) + " |",
                  "|---|" + "---|" * len([p for p in periods if p in set(s["period"])])]
        for root in ROOTS + ["all"]:
            cells = []
            for p in periods:
                if p not in set(s["period"]):
                    continue
                x = s[s["period"] == p] if root == "all" else s[(s["period"] == p) & (s["root"] == root)]
                x = x[x["cost_usd"].notna()] if "cost_usd" in x else x.iloc[:0]
                if not len(x):
                    cells.append("none listed" if root != "all" else "")
                else:
                    cells.append(f"${x['cost_usd'].sum():.2f}; {x['gb'].sum():,.1f} GB; {x['records'].sum() / 1e6:,.0f} M")
            lines.append(f"| {'**all 18**' if root == 'all' else root} | " + " | ".join(cells) + " |")
    (OUT / "quotes_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nasked", q["asked"].min(), "to", q["asked"].max(), "; non-zero quotes:", int((q["cost_usd"].fillna(0) != 0).sum()),
          "; refused:", int(q["cost_usd"].isna().sum()), "; errors other than unresolved symbols:",
          int((q["cost_usd"].isna() & ~q.get("error", pd.Series("", index=q.index)).fillna("").str.contains("symbology")).sum()))


def famtable() -> None:
    """results/o_options/families.csv (17 sample days, one per year 2010 to 2026) by root and family pattern
    (# = week of the month 1 to 5, dd = day of the month): first and last sample year seen, expiry times, size."""
    t = pd.read_csv(OUT / "families.csv", dtype=str)
    t["year"] = t["day"].str[:4]

    def pat(a: str, root: str) -> str:
        if re.fullmatch(r"[A-Z]\d\d", a):
            return a[0] + "dd"
        return a if a == root else re.sub(r"[1-5]", "#", a)

    t["fam"] = [pat(a, r) for a, r in zip(t["asset"], t["root"])]
    lines = ["| root | family (parent `<code>.OPT`) | sample years seen | of 17 | expiry time, Chicago | most instruments on a sample day | example | underlying then |",
             "|---|---|---|---|---|---|---|---|"]
    for root in ROOTS:
        g = t[t["root"] == root]
        fams = sorted(g["fam"].unique(), key=lambda f: (g[g["fam"] == f]["year"].min(), f))
        for fam in fams:
            h = g[g["fam"] == fam].sort_values("day")
            ys = sorted(h["year"].unique())
            times = sorted(set(" ".join(h["expiry_times_chicago"]).split()))
            lines.append(f"| {root} | `{fam}` | {ys[0]} to {ys[-1]} | {len(ys)} | {' '.join(times)} | {h['instruments'].astype(int).max():,} | "
                         f"`{h['sample'].iloc[-1]}` | {h['underlyings'].iloc[-1].split()[0]} |")
    (OUT / "families_table.md").write_text("\n".join(lines) + "\n")
    print(len(lines) - 2, "family patterns")


if __name__ == "__main__":
    {"families": families, "parents": parents, "grid": grid, "straddle": straddle, "tables": tables, "famtable": famtable}[sys.argv[1]]()
