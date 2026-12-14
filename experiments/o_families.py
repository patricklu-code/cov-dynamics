"""The fixed family list of the A20 note (c) and the A21 note: results/o_options/families_a20.csv.

    .venv/bin/python -m experiments.o_families            writes the list and families_a20.md (refused if the list exists)
    .venv/bin/python -m experiments.o_families --check    recomputes and compares with the list that is held; writes nothing

Input: the development tables data/opt_quotes/dev/<root>.parquet alone (results/o_options/DATA.md), and of them the
columns day, expiry, expiry_rank, family, underlying_is_panel, primary, bid, ask. Counts only: bid and ask are read
for the two-sided test (both present, bid > 0, ask >= bid) and for nothing else; no forecast, no futures price, no
profit is read, and the list is written before the first trade is computed.

The rule (lead, 2026-11-30). A family is the exchange's code with every digit replaced by # (E1A, E2A -> E#A). For
every root, the families that appear in the tables with expiry_rank == 1 on at least one day. They are ranked by
their number of two-sided quote rows in the tables (every row of the family, at either expiry rank; the tables hold
the two nearest expiry stamps of each day); ties: more days present, then the name. use = 0 for
  off_panel   less than one half of the family's quote rows are on the contract of the panel (written on another future);
  vol_quoted  one of the five currencies and the code begins with V (quoted in volatility);
  daily       a daily-option family (a letter and two digits, ICD, KDB)
(the data step leaves the last two out already; they are tested here in case one slipped through).
The driver (experiments/o_trade.py) leaves the families with use = 0 out and takes, among the families expiring at the
nearest stamp, the one of best rank. The list is held for every period.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QUOTES = ROOT / "data" / "opt_quotes" / "dev"
OUT = ROOT / "results" / "o_options" / "families_a20.csv"
NOTE = ROOT / "results" / "o_options" / "families_a20.md"
ROOTS = ["BTC", "ETH", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
CURRENCIES = ("6E", "6J", "6B", "6A", "6C")
DAILY = re.compile(r"^([A-Z]##|ICD|KDB)$")
COLS = ["day", "expiry", "expiry_rank", "family", "underlying_is_panel", "primary", "bid", "ask"]
KEYS = ["day", "expiry", "expiry_rank", "family", "underlying_is_panel", "primary"]
LIST_COLS = ["root", "family", "rank", "use", "why", "rows_two_sided", "rows", "days", "days_rank1", "rows_two_sided_rank1", "panel_share", "panel_share_days"]


def pattern(code) -> str:
    return re.sub(r"\d", "#", str(code))


def why_not(root: str, family: str, panel_share: float) -> str:
    """Why a family is not used ("" when it is)."""
    if root in CURRENCIES and family.startswith("V"):
        return "vol_quoted"
    if DAILY.match(family):
        return "daily"
    if not panel_share >= 0.5:
        return "off_panel"
    return ""


def counts(root: str, folder: Path | None = None) -> pd.DataFrame:
    """Per day, expiry stamp, expiry rank, family code, underlying_is_panel and primary flag of one root: quote rows
    and two-sided quote rows. One row group (a day) at a time."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile((folder or QUOTES) / f"{root}.parquet")
    parts = []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=COLS)
        if not t.num_rows:
            continue
        bid, ask = pc.cast(t["bid"], "float64"), pc.cast(t["ask"], "float64")
        two = pc.fill_null(pc.and_(pc.and_(pc.greater(bid, 0.0), pc.greater_equal(ask, bid)), pc.and_(pc.is_finite(bid), pc.is_finite(ask))), False)
        t = t.select(KEYS).append_column("two", pc.cast(two, "int64"))
        parts.append(t.group_by(KEYS).aggregate([("two", "count"), ("two", "sum")]).to_pandas())
    d = pd.concat(parts, ignore_index=True).rename(columns={"two_count": "rows", "two_sum": "two"})
    d["day"] = d["day"].astype(str).str.slice(0, 10)
    d.insert(0, "root", root)
    return d


def family_list(c: pd.DataFrame) -> pd.DataFrame:
    """The list from the counts of counts() (any number of roots)."""
    c = c.assign(family=c["family"].map(pattern), panel=c["underlying_is_panel"].astype(bool), r1=c["expiry_rank"].astype(int) == 1)
    c["cell"] = c["day"] + " " + c["expiry"].astype(str)
    rows = []
    for (root, fam), g in c.groupby(["root", "family"], sort=True):
        if not g["r1"].any():
            continue
        cells = g.groupby("cell")["panel"].first()
        share = float(g.loc[g["panel"], "rows"].sum() / g["rows"].sum())
        rows.append({"root": root, "family": fam, "rows_two_sided": int(g["two"].sum()), "rows": int(g["rows"].sum()), "days": int(g["day"].nunique()),
                     "days_rank1": int(g.loc[g["r1"], "day"].nunique()), "rows_two_sided_rank1": int(g.loc[g["r1"], "two"].sum()),
                     "panel_share": share, "panel_share_days": float(cells.mean()), "why": why_not(root, fam, share)})
    out = pd.DataFrame(rows)
    out["use"] = (out["why"] == "").astype(int)
    out = out.sort_values(["root", "rows_two_sided", "days", "family"], ascending=[True, False, False, True], kind="stable")
    out["rank"] = out.groupby("root").cumcount() + 1
    order = {r: k for k, r in enumerate(ROOTS)}
    out["_o"] = out["root"].map(lambda r: order.get(r, len(order)))
    return out.sort_values(["_o", "root", "rank"], kind="stable")[LIST_COLS].reset_index(drop=True)


def against_primary(c: pd.DataFrame, lst: pd.DataFrame) -> pd.DataFrame:
    """Per root and expiry rank (1: the nearest stamp of the day, 2: the next): days; days with more than one family
    at the stamp; days on which the list's choice (best rank with use = 1 among the families at the stamp) is not the
    family the table flags `primary`; days on which no family at the stamp has use = 1; days without a flagged family."""
    rank = {(r, f): (k if u else np.inf) for r, f, k, u in zip(lst["root"], lst["family"], lst["rank"], lst["use"])}
    c = c.assign(pat=c["family"].map(pattern))
    c["rk"] = [rank.get(k, np.inf) for k in zip(c["root"], c["pat"])]
    f = c.groupby(["root", "expiry_rank", "day", "pat"], sort=True).agg(rk=("rk", "min"), primary=("primary", "max"), two=("two", "sum")).reset_index()
    rows = []
    for (root, er), g in f.groupby(["root", "expiry_rank"], sort=False):
        days = g.groupby("day")
        n_fam = days["pat"].nunique()
        best = g.loc[days["rk"].idxmin()].set_index("day")
        mine = best["pat"].where(np.isfinite(best["rk"]))
        flag = g[g["primary"].astype(bool)].drop_duplicates("day").set_index("day")["pat"].reindex(best.index)
        diff = mine.notna() & flag.notna() & (mine != flag)
        ex = (mine[diff] + " for " + flag[diff]).value_counts()
        rows.append({"root": root, "expiry_rank": int(er), "days": len(best), "days_two_families": int((n_fam > 1).sum()), "days_differ": int(diff.sum()),
                     "days_no_use": int(mine.isna().sum()), "days_no_flag": int(flag.isna().sum()),
                     "list_for_primary": "; ".join(f"{k} ({v})" for k, v in ex.items())})
    out = pd.DataFrame(rows)
    order = {r: k for k, r in enumerate(ROOTS)}
    return out.sort_values("root", key=lambda s: s.map(order), kind="stable").sort_values("expiry_rank", kind="stable").reset_index(drop=True)


def md(df: pd.DataFrame) -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{v:.3f}"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)])


def note(lst: pd.DataFrame, cmp: pd.DataFrame, sha: str, days: int, missing) -> list[str]:
    c1, c2 = cmp[cmp["expiry_rank"] == 1].drop(columns="expiry_rank"), cmp[cmp["expiry_rank"] == 2].drop(columns="expiry_rank")
    return ["# The family list of the A20 note (c): `families_a20.csv`", "",
            f"Written {pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')} by `experiments/o_families.py` from the development tables "
            f"`data/opt_quotes/dev/` alone ({days} days), before any trade was computed; sha256 of the csv `{sha}`. Counts only: no price was "
            "read beyond the two-sided test (bid and ask present, bid > 0, ask >= bid). The list is held for every period.", "",
            "Rule: a family is the exchange's code with digits written #. For every root, the families that appear with `expiry_rank == 1`; "
            "`rank` by the number of two-sided quote rows of the family in the tables (`rows_two_sided`; ties: more `days`, then the name). "
            "`use` = 0 (`why`): `off_panel`, less than half of the family's quote rows are on the panel's contract (`panel_share`; "
            "`panel_share_days` is the same share over the family's day-expiry cells); `vol_quoted`; `daily`. `days_rank1`, "
            "`rows_two_sided_rank1`: the days and the two-sided rows on which the family expires at the nearest stamp.", "",
            "Roots without a table: " + (", ".join(missing) or "none") + ".", "", md(lst), "",
            "## Against the table's own `primary` flag", "",
            "The driver takes, among the families expiring at the nearest stamp, the one of best rank with `use` = 1. The data table flags one "
            "family per day and stamp as `primary` (front future, then most two-sided records of the day, then most strikes); that flag is not "
            "used for trades. At the nearest stamp of each day: `days_two_families`, days with more than one family at the stamp; `days_differ`, "
            "days on which the list's choice is not the flagged family; `days_no_use`, days on which no family at the stamp has `use` = 1 (the "
            "driver then finds no option at that stamp and goes to the next stamp at which it has one); `list_for_primary`, which family the "
            "list takes for which flagged one (days).", "",
            md(c1), "", "The same at the second stamp of each day (the driver gets there only on the `days_no_use` of the nearest stamp):", "", md(c2), ""]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="recompute and compare with the list that is held; write nothing")
    a = ap.parse_args(argv)
    if OUT.exists() and not a.check:
        raise SystemExit(f"refused: {OUT} exists and is held for every period (use --check to compare)")
    roots = [r for r in ROOTS if (QUOTES / f"{r}.parquet").exists()]
    c = pd.concat([counts(r) for r in roots], ignore_index=True)
    lst = family_list(c)
    if a.check:
        held = pd.read_csv(OUT, dtype={"root": str, "family": str}, keep_default_na=False)
        same = held[["root", "family", "rank", "use"]].astype(str).equals(lst[["root", "family", "rank", "use"]].astype(str))
        print("the held list is what the development tables give" if same else "the held list DIFFERS from what the development tables give")
        return
    text = lst.to_csv(index=False, float_format="%.6f")
    OUT.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    NOTE.write_text("\n".join(note(lst, against_primary(c, lst), sha, int(c["day"].nunique()), [r for r in ROOTS if r not in roots])) + "\n")
    print(f"{OUT}: {len(lst)} families of {len(roots)} roots, {int((lst['use'] == 0).sum())} not used; sha256 {sha}")


if __name__ == "__main__":
    main()
