"""Tests of experiments/o_trade.py: the freeze, the family step, and the loader against tables written in the layout
of results/o_options/DATA.md and results/o_options/forecasts/README.md (synthetic market, temporary folders)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments import o_trade as ot
from spdcov import optvar as ov

NAMES = {"R1": "ES", "R2": "NQ", "R3": "GC", "R4": "SI"}
TRAIN, TEST = 40, 60
BOUNDS = [515 + 35 * k for k in range(9)]                    # 08:35, 09:10, .., 13:15 Chicago


def _bounds(rec: pd.DataFrame, by: list) -> pd.DataFrame:
    """A boundary table as results/o_options/DATA.md describes it, from the records, with pandas (not the mechanics):
    per instrument (`by`), day and boundary the last record of the day's rows at or before the boundary; `ts_utc` is
    the boundary instant, `quote_ts_utc` the record's time, `age_min` the minutes between them. No row where no
    record stands."""
    inst = rec[["day", *by]].drop_duplicates()
    midnight = pd.to_datetime(inst["day"])                         # the wall clock of Chicago, then the zone: right on the days the clocks change
    grid = pd.concat([inst.assign(stamp=f"{m // 60:02d}:{m % 60:02d}", stamp_minute=np.int16(m),
                                  bts=(midnight + pd.Timedelta(minutes=m)).dt.tz_localize("America/Chicago").dt.tz_convert("UTC").dt.as_unit("ns"))
                      for m in BOUNDS], ignore_index=True)
    r = rec.rename(columns={"ts_utc": "quote_ts_utc"})
    r["quote_ts_utc"] = pd.to_datetime(r["quote_ts_utc"], utc=True).dt.as_unit("ns")
    b = pd.merge_asof(grid.sort_values("bts", kind="stable"), r.sort_values("quote_ts_utc", kind="stable"), left_on="bts", right_on="quote_ts_utc", by=["day", *by])
    b = b[b["quote_ts_utc"].notna()].copy()
    b["age_min"] = ((b["bts"] - b["quote_ts_utc"]).dt.total_seconds() / 60.0).astype("int16")
    return b.rename(columns={"bts": "ts_utc"}).sort_values(["day", "stamp_minute"], kind="stable").reset_index(drop=True)


def _by_day(t: pd.DataFrame, path) -> None:
    """One row group per day, as the data build writes its tables."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.Table.from_pandas(t, preserve_index=False).schema
    with pq.ParquetWriter(path, schema) as wr:
        for _, d in t.groupby("day", sort=True):
            wr.write_table(pa.Table.from_pandas(d, schema=schema, preserve_index=False))


# ------------------------------------------------------------------ the freeze

def test_series_names_and_periods():
    assert ot.period_of("tick_w70") == ("dev", "w70", "dev") and ot.period_of("tick_w35") == ("dev", "w35", "dev_w35")
    assert ot.period_of("hold_tick_half") == ("hold", "half", "hold_half") and ot.period_of("f2_tick_w70") == ("f2", "w70", "f2")
    for bad in ("tick_w70x", "xtick_w70", "hold_tick", "../tick_w70", "tick_w15", "HOLD_tick_w70", ""):
        with pytest.raises(ValueError):
            ot.period_of(bad)


def test_the_freeze(tmp_path):
    files = [tmp_path / n for n in ("a.py", "b.py", "c.py")]
    for k, f in enumerate(files):
        f.write_bytes(b"x = %d\n" % k)
    import hashlib
    h = hashlib.sha256(b"x = 0\nx = 1\nx = 2\n").hexdigest()
    assert ot.code_hash(files) == h and ot.code_hash(files[::-1]) != h              # the order of the files counts
    assert ot.guard("tick_w70", None, files) == h and ot.guard("tick_half", None, files) == h
    assert ot.guard("hold_tick_w70", h, files) == h and ot.guard("f1_tick_w35", h.upper() + " ", files) == h
    for series, frozen in (("hold_tick_w70", None), ("pre17_tick_w70", "0" * 64), ("f2_tick_half", h[:-1]),
                           ("tick_w70", "0" * 64),                              # a wrong hash is refused on any series
                           ("other_w70", h)):
        with pytest.raises(SystemExit, match="refused"):
            ot.guard(series, frozen, files)
    files[1].write_bytes(b"x = 1 \n")                                               # one byte more: the old hash no longer runs
    with pytest.raises(SystemExit, match="refused"):
        ot.guard("hold_tick_w70", h, files)
    assert len(ot.code_hash()) == 64 and [p.name for p in ot.CODE] == ["optvar.py", "optbook.py", "o_trade.py"]


def test_boundary_minutes():
    assert ot.boundary_minutes(70, 4).tolist() == [515, 585, 655, 725, 795] and ot.boundary_minutes(140, 2).tolist() == [515, 655, 795]
    assert ot.boundary_minutes(35, 8).tolist() == BOUNDS                              # the nine stamps of the data build's boundary tables


# ------------------------------------------------------------------ the families

def _rules(rows):
    d = pd.DataFrame(rows, columns=["root", "family", "rank", "use"])
    import re
    d["regex"] = [re.compile("^" + re.escape(f).replace(r"\#", r"\d") + "$") for f in d["family"]]
    return d


def test_family_step():
    rules = _rules([("ES", "E#A", 1, 1), ("ES", "E#B", 2, 1), ("ES", "EW", 3, 1), ("ES", "VX#", 1, 0)])
    # on the list with use = 1: its rank; on the list with use = 0: 0 (left out); not on the list: absent
    assert ot.family_ranks(["E1A", "E4A", "E2B", "EW", "EW1", "E12A", "VX3", "XE1A", "e1a"], rules) == {"E1A": 1, "E4A": 1, "E2B": 2, "EW": 3, "VX3": 0}
    assert ot.family_ranks(["E1A"], None) == {} and ot.family_ranks(["E1A"], rules.iloc[:0]) == {}
    e1, e2 = pd.Timestamp("2025-06-06 20:00", tz="UTC"), pd.Timestamp("2025-06-09 20:00", tz="UTC")
    cols = ["day", "expiry", "family", "underlying", "underlying_is_panel", "panel_symbol"]
    P, N, O, FAR = ("ESM5", True, "ESM5"), ("ESU5", False, "ESM5"), ("ESH5", False, "ESM5"), ("ESZ6", False, "ESM5")   # panel, next, the one left, far
    day = "2025-06-05"
    o = pd.DataFrame([(day, e1, "E1A", *P), (day, e1, "E2B", *P), (day, e1, "ZZ9", *P),      # listed first, listed second, absent on the panel: after both
                      (day, e2, "E2B", *P), (day, e2, "VX3", *P),                           # use = 0 is left out whatever its rank
                      ("2025-06-06", e1, "ZZ9", *N), ("2025-06-06", e1, "YY9", *O), ("2025-06-06", e1, "XX9", *FAR),   # only absent families: by name
                      ("2025-06-06", e2, "QQ1", *FAR), ("2025-06-06", e2, "QQ1", *P)],      # one option of the family on a far contract: not used
                     columns=cols)
    nxt = {"ESM5": "ESU5"}
    assert ot.choose_families(o, rules, nxt).tolist() == ["kept", "second", "second", "kept", "not_used", "second", "kept_absent", "absent_far",
                                                         "absent_far", "absent_far"]
    # without the period's roll table the next contract is not known: the family on it is not used; the one left still is
    assert ot.choose_families(o, rules, None).tolist()[5:8] == ["absent_far", "kept_absent", "absent_far"]
    assert ot.choose_families(o, rules.iloc[:0], nxt).tolist()[:5] == ["kept_absent", "second", "second", "kept_absent", "second"]   # no list: by name
    tie = pd.DataFrame([(day, e1, "E1A", *P), (day, e1, "E4A", *P)], columns=cols)
    with pytest.raises(ValueError, match="does not order"):
        ot.choose_families(tie, rules, nxt)


def test_front_contracts():
    assert ot.contract_month("ESZ5", 2025) == 12 * 2025 + 11 and ot.contract_month("NGV26", 2025) == 12 * 2026 + 9
    assert ot.contract_month("ESH0", 2010) == 12 * 2010 + 2 and ot.contract_month("ESZ9", 2010) == 12 * 2009 + 11       # the year before is allowed
    assert ot.contract_month("ESH6", 2025) == 12 * 2026 + 2 and ot.contract_month("ES", 2025) is None and ot.contract_month("ESZ", 2025) is None
    assert ot.is_front("ESZ5", "ESZ5", None, 2025) and ot.is_front("ESH6", "ESZ5", "ESH6", 2025) and not ot.is_front("ESH6", "ESZ5", None, 2025)
    assert ot.is_front("ESU5", "ESZ5", None, 2025) and not ot.is_front("ESM6", "ESZ5", "ESH6", 2025) and not ot.is_front("??", "ESZ5", None, 2025)
    assert ot.is_front("NGX25", "NGZ25", None, 2025) and ot.is_front("CLZ5", "CLF6", None, 2025) and not ot.is_front("CLG6", "CLF6", None, 2026)
    days = ["2025-09-01", "2025-09-02", "2025-09-12", "2025-09-15", "2025-12-12", "2025-12-15"]
    assert ot.next_panel(days[::-1], ["ESH6", "ESZ5", "ESZ5", "ESZ5", "ESU5", "ESU5"]) == {"ESU5": "ESZ5", "ESZ5": "ESH6"}
    assert ot.next_panel([], []) == {}


def test_family_list_file(tmp_path):
    p = tmp_path / "fam.csv"
    p.write_text("root,family,rank\nES,E#A,1\nES,EW,2\n6E,#EU,1\n")
    d = ot.load_family_list(p)
    assert d["use"].tolist() == [1, 1, 1] and ot.family_ranks(["E3A", "EW", "4EU", "EUU"], d[d["root"] == "6E"]) == {"4EU": 1}
    p.write_text("root,family,rank,use,why\nZC,OZC,1,1,\nZC,OCD,2,0,off_panel\n")                # the file of experiments/o_families.py
    d = ot.load_family_list(p)
    assert d["use"].tolist() == [1, 0] and ot.family_ranks(["OZC", "OCD", "4HC"], d) == {"OZC": 1, "OCD": 0}
    p.write_text("root,family\nES,E#A\n")
    with pytest.raises(ValueError, match="rank"):
        ot.load_family_list(p)


def test_family_list_from_counts(tmp_path, monkeypatch, capsys):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from experiments import o_families as of

    assert of.pattern("E12A") == "E##A" and of.pattern("4EU") == "#EU" and of.pattern("OZC") == "OZC"
    assert of.why_not("6E", "VX#", 1.0) == "vol_quoted" and of.why_not("ES", "VX#", 1.0) == "" and of.why_not("CL", "ICD", 1.0) == "daily"
    assert of.why_not("ES", "A##", 1.0) == "daily" and of.why_not("ZC", "OCD", 0.49) == "off_panel" and of.why_not("ZC", "OZC", 0.5) == ""
    e = [pd.Timestamp(f"2025-06-0{k} 20:00", tz="UTC") for k in (2, 3, 4, 5)]
    rows = [  # day, expiry, rank, family, on panel, primary, bid, ask
        ("2025-06-02", e[0], 1, "E1A", True, False, 1.0, 2.0), ("2025-06-02", e[0], 1, "E1A", True, False, 0.0, 2.0),      # a zero bid is one-sided
        ("2025-06-02", e[0], 1, "E1A", True, False, None, 2.0), ("2025-06-02", e[0], 1, "E1A", True, False, 3.0, 2.0),    # no bid; crossed
        ("2025-06-02", e[0], 1, "E1A", True, False, 2.0, 2.0),                                                              # locked counts
        ("2025-06-02", e[0], 1, "EW1", True, True, 1.0, 2.0), ("2025-06-02", e[0], 1, "EW1", True, True, 1.0, 2.0), ("2025-06-02", e[0], 1, "EW1", True, True, 1.0, 2.0),
        ("2025-06-02", e[1], 2, "E1B", True, True, 1.0, 2.0),                                                               # E#B is never at rank 1
        ("2025-06-03", e[1], 1, "OCD", False, True, 1.0, 2.0), ("2025-06-03", e[1], 1, "OCD", False, True, 1.0, 2.0), ("2025-06-03", e[1], 1, "OCD", False, True, 1.0, 2.0),
        ("2025-06-03", e[1], 1, "OCD", False, True, 1.0, 2.0), ("2025-06-03", e[1], 1, "E2A", True, False, 1.0, 2.0),
        ("2025-06-03", e[2], 2, "EW1", True, True, 1.0, 2.0),
        ("2025-06-04", e[2], 1, "OCD", False, True, 1.0, 2.0), ("2025-06-04", e[3], 2, "E1A", True, True, None, None)]
    t = pd.DataFrame(rows, columns=["day", "expiry", "expiry_rank", "family", "underlying_is_panel", "primary", "bid", "ask"])
    t["strike"] = 1.0                                                                               # a column the script does not read
    with pq.ParquetWriter(tmp_path / "ES.parquet", pa.Table.from_pandas(t.iloc[:0], preserve_index=False).schema) as wr:
        for _, d in t.groupby("day", sort=True):
            wr.write_table(pa.Table.from_pandas(d, preserve_index=False))
    c = of.counts("ES", tmp_path)
    k = c.set_index(["day", "family", "expiry_rank"])
    assert k.loc[("2025-06-02", "E1A", 1), ["rows", "two"]].tolist() == [5, 2] and k.loc[("2025-06-04", "E1A", 2), ["rows", "two"]].tolist() == [1, 0]
    assert c["rows"].sum() == len(t) and c["two"].sum() == 13
    lst = of.family_list(c).set_index("family")
    # ranked by two-sided rows: OCD 5, EW# 4 (3 at rank 1, 1 at rank 2), E#A 3; E#B never at rank 1: not on the list
    assert list(lst.index) == ["OCD", "EW#", "E#A"] and lst["rank"].tolist() == [1, 2, 3] and lst["use"].tolist() == [0, 1, 1]
    assert lst["why"].tolist() == ["off_panel", "", ""] and lst["rows_two_sided"].tolist() == [5, 4, 3] and lst["rows"].tolist() == [5, 4, 7]
    assert lst["days"].tolist() == [2, 2, 3] and lst["days_rank1"].tolist() == [2, 1, 2] and lst["rows_two_sided_rank1"].tolist() == [5, 3, 3]
    assert lst["panel_share"].tolist() == [0.0, 1.0, 1.0]
    # ties: more days, then the name
    tie = pd.DataFrame({"root": "ES", "day": ["d1", "d1", "d2", "d1", "d1"], "expiry": e[0], "expiry_rank": 1, "family": ["B1", "A1", "A2", "C1", "D1"],
                        "underlying_is_panel": True, "primary": False, "rows": 2, "two": [2, 1, 1, 2, 3]})
    assert of.family_list(tie)["family"].tolist() == ["D#", "A#", "B#", "C#"]
    cmp = of.against_primary(c, of.family_list(c)).set_index("expiry_rank")
    # nearest stamp: 06-02 the list takes EW# (flagged EW#); 06-03 the list takes E#A, the flag is on OCD; 06-04 only OCD: nothing to use
    assert cmp.loc[1, ["days", "days_two_families", "days_differ", "days_no_use", "days_no_flag"]].tolist() == [3, 2, 1, 1, 0]
    assert cmp.loc[1, "list_for_primary"] == "E#A for OCD (1)"
    assert cmp.loc[2, ["days", "days_differ", "days_no_use"]].tolist() == [3, 0, 1]                # E#B is not on the list
    # the script: writes the list once, then refuses; --check compares
    for name, v in (("QUOTES", tmp_path), ("OUT", tmp_path / "families_a20.csv"), ("NOTE", tmp_path / "families_a20.md")):
        monkeypatch.setattr(of, name, v)
    of.main([])
    held = ot.load_family_list(tmp_path / "families_a20.csv")
    assert held[["family", "rank", "use"]].values.tolist() == [["OCD", 1, 0], ["EW#", 2, 1], ["E#A", 3, 1]]
    assert "E#A for OCD (1)" in (tmp_path / "families_a20.md").read_text() and "3 families of 1 roots, 1 not used" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="refused"):
        of.main([])
    of.main(["--check"])
    assert "is what the development tables give" in capsys.readouterr().out
    (tmp_path / "families_a20.csv").write_text((tmp_path / "families_a20.csv").read_text().replace("EW#,2,1", "EW#,2,0"))
    of.main(["--check"])
    assert "DIFFERS" in capsys.readouterr().out


# ------------------------------------------------------------------ the loader, end to end

def _write_inputs(root_dir):
    """A synthetic market written the way the two data builds write theirs (records, boundary tables, a futures table
    with gaps and pre-session rows); returns what ov.trade_table should see: the records themselves."""
    from experiments.o_synth import make_world

    w = make_world(n_roots=4, n_days=TRAIN + TEST, n_slots=4, L=70, seed=21, groups=((0, 1), (2, 3)), rho=0.9, drop=0.01)
    ren = lambda d: d.assign(root=d["root"].map(NAMES))
    win, q, fut = ren(w["windows"]), ren(w["quotes"]), ren(w["fut"])
    roots = list(NAMES.values())
    day_str = lambda s: pd.to_datetime(s).dt.strftime("%Y-%m-%d")
    win["day"], q["day"] = day_str(win["day"]), day_str(q["day"])
    index = w["index"].assign(day=day_str(w["index"]["day"]))
    days = pd.unique(index["day"])
    test_days = set(days[TRAIN:])
    is_test = index["day"].isin(test_days).to_numpy()
    rows = np.flatnonzero(is_test)
    T, n = len(index), len(roots)
    wide = lambda c: win.pivot(index=["day", "slot"], columns="root", values=c).loc[list(zip(index["day"], index["slot"])), roots].to_numpy()
    one = win[win["root"] == "ES"].set_index(["day", "slot"]).loc[list(zip(index["day"], index["slot"]))]
    text = lambda s: pd.to_datetime(s).dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()[rows].astype("U")
    good, poor = wide("f_good")[rows], wide("f_poor")[rows]
    diag = lambda v: v[:, :, None] * np.eye(n)[None]
    fvar = np.stack([good, poor, poor, good, poor])
    F = np.stack([w["F_good"][rows], diag(poor), diag(poor), w["F_true"][rows], diag(poor)])
    for k in range(5):                                               # every matrix carries its model's variances on the diagonal
        F[k][:, np.arange(n), np.arange(n)] = fvar[k]
    fdir, qdir = root_dir / "forecasts_opt", root_dir / "opt_quotes" / "dev"
    fdir.mkdir(parents=True), qdir.mkdir(parents=True)
    np.savez(fdir / "tick_w70.npz", roots=np.array(roots), models=np.array(ot.MODELS), date=index["day"].to_numpy()[rows].astype("U"),
             slot=index["slot"].to_numpy()[rows], test=rows, start_utc=text(one["start"]), end_utc=text(one["end"]),
             start_utc_ns=ov._ns(one["start"])[rows] // 1000, end_utc_ns=ov._ns(one["end"])[rows] // 1000, fvar=fvar, rvar=wide("rv")[rows],
             rvar_at_floor=np.zeros((len(rows), n), bool), F=F, C=w["C"][rows], all_date=index["day"].to_numpy().astype("U"),
             all_slot=index["slot"].to_numpy(), all_rvar=wide("rv"), all_rvar_at_floor=np.zeros((T, n), bool), window_minutes=70, windows_per_day=4,
             series="tick_w70")
    q = q[q["day"].isin(test_days)].reset_index(drop=True)
    chi = lambda s: pd.to_datetime(s).dt.tz_convert("America/Chicago")
    rng, FUT = np.random.default_rng(3), []
    for root in roots:
        g = q[q["root"] == root]
        loc = chi(g["ts"])
        base = pd.DataFrame({"day": g["day"].to_numpy(), "ts_utc": g["ts"].to_numpy(), "ts_chicago": loc.dt.strftime("%Y-%m-%dT%H:%M:%S%z").to_numpy(),
                             "minute": (loc.dt.hour * 60 + loc.dt.minute).to_numpy().astype("int16"), "expiry": g["expiry"].to_numpy(),
                             "days_to_expiry": ((g["expiry"] - g["ts"]).dt.total_seconds() / 86400.0).to_numpy(),
                             "expiry_rank": g.groupby("day")["expiry"].rank(method="dense").to_numpy().astype("int8"), "strike": g["strike"].to_numpy(),
                             "cp": g["cp"].to_numpy(), "bid": g["bid"].to_numpy(), "ask": g["ask"].to_numpy(), "bid_size": 1, "ask_size": 1,
                             "underlying": root + "Z5", "instrument_id": 1, "underlying_id": 2, "exercise": "A",
                             "panel_symbol": root + ("H6" if root == "GC" else "Z5"),
                             "underlying_is_panel": root != "GC"})          # GC: the options are on the contract the panel has left
        # the table's own flag points at E3C everywhere: the driver must not read it
        fams = [base.assign(family="E1A", parent="E1A.OPT", primary=False, raw_symbol="a"),
                base.assign(family="E2B", parent="E2B.OPT", primary=False, raw_symbol="b"),        # the same stamp, second on the list
                base.assign(family="E3C", parent="E3C.OPT", primary=True, raw_symbol="d"),         # first on the list, use = 0
                base.assign(family="ZZ9", parent="ZZ9.OPT", primary=False, raw_symbol="c")]        # not on the list, on a front contract: last
        if root == "ES":                                                                           # not on the list, on a far contract
            fams.append(base.assign(family="YY9", parent="YY9.OPT", primary=False, raw_symbol="e", underlying="ESZ7", underlying_is_panel=False))
        t = pd.concat(fams, ignore_index=True).sort_values(["day", "ts_utc"], kind="stable")
        _by_day(t, qdir / f"{root}.parquet")                         # the records: a row that is missing means the quote did not change
        _by_day(_bounds(t, ["family", "expiry", "strike", "cp"]), qdir / f"{root}_bounds.parquet")
        f = fut[fut["root"] == root]
        f = f[day_str(chi(f["ts"]).dt.tz_localize(None)).isin(test_days).to_numpy()]
        loc = chi(f["ts"])
        # the future has a record only in a minute with a change (four in five), and always one at the open
        f = f[(rng.random(len(f)) > 0.2) | ((loc.dt.hour * 60 + loc.dt.minute) == 515).to_numpy()]
        loc = chi(f["ts"])
        ft = pd.DataFrame({"day": loc.dt.strftime("%Y-%m-%d").to_numpy(), "ts_utc": f["ts"].to_numpy(), "ts_chicago": loc.dt.strftime("%Y-%m-%dT%H:%M:%S%z").to_numpy(),
                           "minute": (loc.dt.hour * 60 + loc.dt.minute).to_numpy().astype("int16"), "symbol": root + "Z5", "instrument_id": 2,
                           "bid": f["bid"].to_numpy(), "ask": f["ask"].to_numpy(), "mid": f["mid"].to_numpy(), "bid_size": 1, "ask_size": 1,
                           "is_underlying": root != "SI", "is_panel": root != "GC", "pre_session": False})
        if root == "NQ":
            # on every fifth day the future is silent from the open to 08:44: what stands at 08:35 is a record of 07:55, a pre-session row
            early = ft[ft["minute"] < 525]
            quiet = set(sorted(test_days)[::5])
            first = early[early["day"].isin(quiet)].groupby("day", sort=False).head(1)
            pre = first.assign(ts_utc=first["ts_utc"] - pd.to_timedelta(first["minute"] - 475, unit="min"), minute=np.int16(475), pre_session=True)
            ft = pd.concat([pre, ft[~(ft["day"].isin(quiet) & (ft["minute"] < 525))]], ignore_index=True).sort_values("ts_utc", kind="stable").reset_index(drop=True)
            assert len(pre) == len(quiet) == TEST // 5
        FUT.append(ft[["ts_utc", "bid", "ask", "mid"]].rename(columns={"ts_utc": "ts"}).assign(root=root))
        # a second future in every file, at other prices; for SI the flag is_underlying sits on it and not on the option's own
        # future, as in the development tables on days with two futures: the option must still find its own future by symbol
        other = ft.assign(symbol=root + "H6", bid=ft["bid"] * 1.01, ask=ft["ask"] * 1.01, mid=ft["mid"] * 1.01, is_underlying=root == "SI",
                          is_panel=root == "GC")
        both = pd.concat([ft, other], ignore_index=True)
        _by_day(both, qdir / f"{root}_fut.parquet")
        _by_day(_bounds(both, ["symbol"]), qdir / f"{root}_fut_bounds.parquet")
    (root_dir / "families_a20.csv").write_text("root,family,rank,use\n" + "".join(f"{r},E#C,1,0\n{r},E#A,2,1\n{r},E#B,3,1\n" for r in roots))
    # what the mechanics should be given: forecasts on the test windows only, the option records and the futures records of the test days
    exp_win = win.assign(no_history=~win["day"].isin(test_days).to_numpy())
    cols = {"har_matrix": "f_good", "har_geocorr": "f_poor", "fin_riem_ar_xs": "f_poor", "r3_rob_slot": "f_good", "r3_avg": "f_poor"}
    for m, c in cols.items():
        exp_win["f_" + m] = np.where(exp_win["no_history"], np.nan, exp_win[c])
    return exp_win, q, pd.concat(FUT, ignore_index=True), roots, test_days


def _copy_period(d, period: str, prefix: str) -> None:
    """The same market as another period: the tables copied, the forecast file under the period's name."""
    import shutil
    if (d / "opt_quotes" / period).exists():
        return
    shutil.copytree(d / "opt_quotes" / "dev", d / "opt_quotes" / period)
    with np.load(d / "forecasts_opt" / "tick_w70.npz") as z:
        np.savez(d / "forecasts_opt" / f"{prefix}tick_w70.npz", **{k: (np.array(f"{prefix}tick_w70") if k == "series" else z[k]) for k in z.files})


@pytest.fixture(scope="module")
def market(tmp_path_factory):
    d = tmp_path_factory.mktemp("o_trade")
    return (d, *_write_inputs(d))


def _point(monkeypatch, d):
    monkeypatch.setattr(ot, "FORECASTS", d / "forecasts_opt")
    monkeypatch.setattr(ot, "QUOTES", d / "opt_quotes")
    monkeypatch.setattr(ot, "OUT", d / "results")
    monkeypatch.setattr(ot, "KEEP", d / "keep")
    monkeypatch.setattr(ot, "FAMILIES", d / "families_a20.csv")
    monkeypatch.setattr(ot, "FREEZE", d / "FREEZE.md")
    monkeypatch.setattr(ot, "OTHER", [])


def test_windows_from_the_forecast_file(market, monkeypatch):
    d, exp_win, q, fut, roots, test_days = market
    _point(monkeypatch, d)
    fc = ot.load_forecasts("tick_w70")
    w, index, info = ot.build_windows(fc)
    assert info["roots"] == roots and info["L"] == 70 and info["K"] == 4 and info["test_windows"] == 4 * TEST and info["test_days"] == TEST
    assert info["start_utc_ns_unit"] == pytest.approx(1000.0)                        # the file's integer stamps are not nanoseconds
    assert len(w) == 4 * (TRAIN + TEST) * 4 and len(index) == 4 * TEST and set(index["day"]) == test_days
    e = exp_win.sort_values(["day", "slot", "root"]).reset_index(drop=True)
    g = w.sort_values(["day", "slot", "root"]).reset_index(drop=True)
    for c in ("start", "end", "session_end"):
        assert np.array_equal(ov._ns(g[c]), ov._ns(e[c]))                            # 08:35 Chicago + slot x 70 minutes, summer and winter
    assert np.array_equal(g["rv"].to_numpy(), e["rv"].to_numpy()) and np.array_equal(g["no_history"].to_numpy(), e["no_history"].to_numpy())
    assert np.array_equal(g["f_r3_rob_slot"].to_numpy(), e["f_r3_rob_slot"].to_numpy(), equal_nan=True) and g.loc[g["no_history"], "f_har_matrix"].isna().all()
    bad = dict(fc)
    bad["start_utc"] = np.roll(fc["start_utc"], 1)
    with pytest.raises(ValueError, match="stamps differ"):
        ot.build_windows(bad)
    bad = dict(fc)
    bad["slot"] = (fc["slot"] + 1) % 4
    with pytest.raises(ValueError, match="own date and slot"):
        ot.build_windows(bad)
    monkeypatch.setattr(ot, "FORECASTS", d / "nowhere")
    with pytest.raises(FileNotFoundError):
        ot.load_forecasts("tick_w70")


def test_run_from_the_tidy_tables(market, monkeypatch):
    d, exp_win, q, fut, roots, test_days = market
    _point(monkeypatch, d)
    models = {m: "f_" + m for m in ot.MODELS}
    want, _, wwin, wliq = ov.trade_table(exp_win, q, fut, models, details=True)
    want = want[want["reason"] != "no_history"].reset_index(drop=True)
    assert want["traded"].sum() > 3000
    log = []
    ot.run("tick_w70", 200, sha="s", log=log.append)
    out, keep = d / "results" / "dev", d / "keep" / "dev"
    got = pd.read_parquet(keep / "trades.parquet")
    key = ["model", "root", "day", "slot"]
    a, b = got.sort_values(key).reset_index(drop=True), want.sort_values(key).reset_index(drop=True)
    assert len(a) == len(b) == 7 * 4 * 4 * TEST and np.array_equal(a["traded"].to_numpy(), b["traded"].to_numpy()) and list(a["reason"]) == list(b["reason"])
    for c in ("z", "long_b", "cost_b", "gross_b", "net_b", "b", "cls"):
        assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-12, atol=0, equal_nan=True), c
    assert np.array_equal(a["primary"].to_numpy(bool), b["primary"].to_numpy(bool))
    # the tables that are written
    meas = pd.read_csv(out / "a20_measures_primary.csv", index_col=0)
    ref = ov.measures(want)
    assert list(meas.index) == ot.MODELS + [ov.REF, ov.ORACLE] and np.allclose(meas["mean_gross"], ref["mean_gross"]) and np.allclose(meas["sharpe_net"], ref["sharpe_net"])
    assert meas.loc[ov.ORACLE, "sharpe_gross"] > meas.loc["har_matrix", "sharpe_gross"] > meas.loc["har_geocorr", "sharpe_gross"]
    assert meas.loc["har_matrix", "mean_gross"] == pytest.approx(meas.loc["r3_rob_slot", "mean_gross"])        # the same forecast variances
    counts = pd.read_csv(out / "counts_by_root_model_reason.csv", index_col=[0, 1])
    assert (counts["windows"] == 4 * TEST).all() and "no_history" not in counts.columns and counts.index.names == ["root", "model"]
    assert counts.loc[("ES", "har_matrix"), "traded"] == b[(b["root"] == "ES") & (b["model"] == "har_matrix")]["traded"].sum()
    samples = pd.read_csv(out / "samples_by_root.csv", index_col=0)
    assert samples.loc["GC", "off_panel"] == 1.0 and samples.loc["ES", "off_panel"] == 0.0 and (samples["windows"] == 4 * TEST).all()
    liq = pd.read_csv(out / "liquidity.csv", index_col=0)
    assert liq["passes"].all() and np.allclose(liq["share"], wliq["share"]) and (liq["windows"] == samples["primary"]).all()
    fam = pd.read_csv(out / "families.csv", index_col=[0, 1, 2, 3])
    assert set(fam.index.get_level_values("what")) == {"kept", "second", "not_used", "absent_far"}
    assert set(fam.index.get_level_values("family")) == {"E#A", "E#B", "E#C", "ZZ#", "YY#"}
    assert fam.loc[("ES", "E#A", True, "kept"), "days"] == TEST
    assert fam.loc[("ES", "E#B", True, "second"), "option_days"] == fam.loc[("ES", "E#A", True, "kept"), "option_days"]
    assert ("ES", "E#C", True, "not_used") in fam.index and ("GC", "ZZ#", False, "second") in fam.index and ("ES", "YY#", False, "absent_far") in fam.index
    assert [k[0] for k in fam.index if k[1] == "YY#"] == ["ES"] and {k[1] for k in fam.index if not k[2]} == {"ZZ#", "YY#"}
    diag = pd.read_csv(out / "diagnostics_by_root.csv", index_col=0)
    # put-call parity holds where the future has a record in the start's minute (four windows in five): the median; one window in
    # five reads a future a minute or more old against option quotes of the minute, and is off by more than the quoted spread
    assert (diag["parity_median"].abs() < 0.5).all() and (diag["parity_abs_p95"] > 0.5).all()
    assert (diag["hours_median"] < 7).all() and (diag["two_sided_both"] > 0.99).all()
    # the strike is the nearest of the root's grid: never further than half a step (10, 20, 40, 10 basis points here)
    assert (diag["money_bp_max"] <= np.array([5.0, 20.0, 10.0, 5.0]) + 1e-6).all() and list(diag.index) == ["ES", "GC", "NQ", "SI"]
    # standing quotes: a record that is missing at a boundary leaves the quote of an earlier boundary (70, 140, .. minutes old);
    # NQ's future is read from a pre-session record 40 minutes before the open on every fifth day
    assert diag["age_max"].max() >= 70 and diag["older_2min_start"].sum() > 0 and (diag["older_2min_start"] < 0.10).all()
    assert diag.loc["NQ", "fut_age_max"] == 40 and (diag.drop("NQ")["fut_age_max"] < 15).all() and (diag["fut_no_mid"] == 0).all()
    ww = pd.read_parquet(keep / "windows.parquet")
    assert (ww["stale0"] >= 70).sum() > 3 and set(ww["stale0"].dropna().astype(int)) <= {0, 70, 140, 210} and (ww["status"] == "ok").mean() > 0.95
    assert np.array_equal(ww.sort_values(["root", "day", "slot"])["stale0"].to_numpy(float),
                          wwin[~wwin["no_history"]].sort_values(["root", "day", "slot"])["stale0"].to_numpy(float), equal_nan=True)
    first = ww[(ww["root"] == "NQ") & (ww["slot"] == 0)].sort_values("day")
    assert (first["fut_stale0"].to_numpy()[::5] == 40).all() and np.isfinite(first["S0"]).all() and not first["status"].isin(["no_futures"]).any()
    exps = pd.read_csv(out / "expiries_by_root.csv")
    assert set(exps["family"]) == {"E#A"} and set(exps["expiry_time"]) == {"15:00"} and set(exps["sample"]) == {"primary"}
    # A21 is withdrawn: nothing of it is run or written, and the driver does not import its module
    assert not list(out.glob("a21*")) and not list(keep.glob("a21*")) and not hasattr(ot, "ob")
    rep = (out / "REPORT.md").read_text()
    assert "development run, not frozen" in rep and "families_a20.csv" in rep and "not nanoseconds" in rep
    assert "A21 is withdrawn and is not run" in rep and "## A21" not in rep and "wide_start" in rep and "SIDE RUN" not in rep
    import hashlib
    import json
    meta = json.loads((out / "run.json").read_text())
    assert meta["code_sha256"] == "s" and meta["roots_without_table"] == [] and meta["frozen"] is False and meta["side_run"] is False
    assert meta["families_sha256"] == hashlib.sha256((d / "families_a20.csv").read_bytes()).hexdigest()
    assert meta["forecast_sha256"] == hashlib.sha256((d / "forecasts_opt" / "tick_w70.npz").read_bytes()).hexdigest()
    assert ww["family"].dropna().eq("E1A").all()                                                                   # not the flagged family
    # a root without a table: its windows have no option; a subset of roots
    ot.run("tick_w70", 50, roots_only=["ES", "NQ", "ZC"], sha="s", log=log.append)
    assert set(pd.read_parquet(keep / "trades.parquet")["root"]) == {"ES", "NQ"}
    (d / "opt_quotes" / "dev" / "SI.parquet").rename(d / "opt_quotes" / "dev" / "SI.off")
    try:
        ot.run("tick_w70", 50, sha="s", log=log.append)
        c = pd.read_csv(out / "counts_by_root_model_reason.csv", index_col=[0, 1])
        assert c.loc[("SI", "har_matrix"), "illiquid_root"] == 4 * TEST and json.loads((out / "run.json").read_text())["roots_without_table"] == ["SI"]
    finally:
        (d / "opt_quotes" / "dev" / "SI.off").rename(d / "opt_quotes" / "dev" / "SI.parquet")
    # without the list the run stops, and says what it needs
    (d / "families_a20.csv").rename(d / "families.off")
    try:
        with pytest.raises(SystemExit, match="no family list"):
            ot.run("tick_w70", 50, log=log.append)
        with pytest.raises(SystemExit, match="no family list"):                                # before any table is read, also with --check
            ot.main(["--series", "tick_w70", "--check"])
    finally:
        (d / "families.off").rename(d / "families_a20.csv")


def test_main_refuses_other_periods(market, monkeypatch, capsys):
    d = market[0]
    _point(monkeypatch, d)
    with pytest.raises(SystemExit, match="refused"):
        ot.main(["--series", "hold_tick_w70"])
    with pytest.raises(SystemExit, match="refused"):
        ot.main(["--series", "hold_tick_w70", "--frozen", "0" * 64])
    with pytest.raises(SystemExit):                                    # the choice of the families is not an option any more
        ot.main(["--series", "tick_w70", "--families", "primary"])
    capsys.readouterr()
    ot.main(["--hash"])
    assert capsys.readouterr().out.strip() == ot.code_hash()
    with pytest.raises(FileNotFoundError):                             # the right hash passes the guard; this folder has no such forecasts
        ot.main(["--series", "f2_tick_w70", "--frozen", ot.code_hash(), "--check"])
    with pytest.raises(SystemExit, match="no FREEZE.md"):              # the right hash, but nothing is frozen yet
        ot.main(["--series", "f2_tick_w70", "--frozen", ot.code_hash()])
    with pytest.raises(SystemExit, match="refused"):                   # the pooled table needs the hash too
        ot.main(["--pool", "w70"])
    with pytest.raises(SystemExit, match="refused"):
        ot.main(["--series", "nothing", "--quotes-only"])
    ot.main(["--series", "tick_w70", "--check"])
    assert "roots without an option table: none" in capsys.readouterr().out


# ------------------------------------------------------------------ quotes only (A20/A21 note 2, j)

PRICED = {"b", "iv0", "iv1", "T0", "pnl", "pnl_b", "pnl_var", "cost", "cost_b", "cost_fut", "rv", "rv_hedge", "z", "x", "long_b", "gross_b", "net_b",
          "mean_long", "mean_gross", "mean_net", "sharpe_gross", "sharpe_net", "rank_corr", "mean_abs_z", "with_b", "iv0_median", "cost_b_median",
          "x_oracle_median", "traded", "short_history", "illiquid_root"}


def test_quotes_only_reads_quotes_and_prices_nothing(market, monkeypatch, capsys):
    import json
    d, exp_win, q, fut, roots, test_days = market
    _point(monkeypatch, d)
    _copy_period(d, "hold", "hold_")
    models = {m: "f_" + m for m in ot.MODELS}
    _, _, wwin, wliq = ov.trade_table(exp_win, q, fut, models, details=True)        # the full mechanics, for the comparison below
    wwin = wwin[~wwin["no_history"]]

    def never(name):
        def f(*a, **k):
            raise AssertionError(f"--quotes-only reached {name}")
        return f
    # everything that prices a straddle, forms a signal or measures a profit raises; so does everything that needs the hash
    for name in ("trade_table", "window_table", "window_trade", "hedged_straddle", "implied_vol", "price", "straddle_price", "straddle_gamma",
                 "straddle_delta", "straddle_vega", "add_signals", "position_why", "position", "earlier_mean", "earlier_med_mad", "log_ratio",
                 "per_trade", "skip_counts", "measures", "measures_by", "paired_table", "daily_sums", "boot_stats", "sharpe", "rank_corr"):
        assert callable(getattr(ov, name)), name
        monkeypatch.setattr(ov, name, never("optvar." + name))
    for name in ("run", "pool", "guard", "check_freeze", "diagnostics", "verdicts", "report", "pairs_of"):
        assert callable(getattr(ot, name)), name
        monkeypatch.setattr(ot, name, never("o_trade." + name))
    seen = {}
    build, load = ot.build_windows, np.load

    class Watched:                                                     # the forecast file, with a record of the arrays that are read
        def __init__(self, z):
            self.z, self.files = z, z.files
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.z.close()
        def __getitem__(self, k):
            seen.setdefault("read", set()).add(k)
            return self.z[k]
    monkeypatch.setattr(ot.np, "load", lambda *a, **k: Watched(load(*a, **k)))
    monkeypatch.setattr(ot, "build_windows", lambda fc, values=True: seen.update(keys=set(fc), values=values) or build(fc, values))
    assert not (d / "FREEZE.md").exists()
    ot.main(["--series", "hold_tick_w70", "--quotes-only"])            # not the development period, no hash, nothing frozen
    monkeypatch.setattr(ot.np, "load", load)
    assert seen["values"] is False and seen["keys"] == seen["read"] == set(ot.STAMP_KEYS)
    assert not seen["read"] & {"fvar", "rvar", "F", "C", "all_rvar", "rvar_at_floor", "all_rvar_at_floor"}
    out = d / "results" / "quotes" / "hold"
    assert sorted(p.name for p in out.iterdir()) == ["QUOTES.md", "expiries_by_root.csv", "families.csv", "families_not_on_list.csv", "futures_check.csv",
                                                     "liquidity.csv", "quotes_by_root.csv", "run.json", "samples_by_root.csv", "windows_by_root_status.csv"]
    assert not (d / "results" / "hold").exists() and not (d / "keep" / "hold").exists()         # no table of a run, no per-trade table
    for p in out.glob("*.csv"):
        cols = set(pd.read_csv(p, nrows=0).columns)
        assert not cols & PRICED and not [c for c in cols if c.startswith(("f_", "z_", "x_", "why_", "pnl", "gross", "net"))], p.name
    text = (out / "QUOTES.md").read_text()
    assert "No payoff, no profit" in text and "## Liquidity rule" in text and "Families met that are not on the list" in text
    meta = json.loads((out / "run.json").read_text())
    assert meta["mode"] == "quotes-only" and meta["period"] == "hold" and "frozen" not in meta and "n_boot" not in meta
    # the same choice of options, the same quotes and the same liquidity rule as the full mechanics give on this market
    liq = pd.read_csv(out / "liquidity.csv", index_col=0)
    assert list(liq.index) == list(wliq.index) and np.allclose(liq["share"], wliq["share"]) and np.allclose(liq["spread"], wliq["spread"])
    assert np.array_equal(liq["passes"].to_numpy(bool), wliq["passes"].to_numpy(bool)) and (liq["windows"] == wliq["windows"]).all()
    st = pd.read_csv(out / "windows_by_root_status.csv", index_col=0)
    # a window keeps its status but for the reasons that need a price (bad_iv, no_gamma, no_profit), which this mode cannot see
    odd = wwin["status"].isin(["bad_iv", "no_gamma", "no_profit"]).to_numpy()
    full = wwin[~odd].groupby(["root", "status"]).size().unstack(fill_value=0)
    assert (st.sum(axis=1) == 4 * TEST).all() and not set(st.columns) & {"bad_iv", "no_gamma", "no_profit"}
    for c in full.columns:
        assert (st[c] >= full[c]).all(), c
    assert st.to_numpy().sum() - full.to_numpy().sum() == odd.sum() and (st["ok"] > 0.95 * 4 * TEST).all()
    qd = pd.read_csv(out / "quotes_by_root.csv", index_col=0)
    assert (qd["windows"] == liq["windows"]).all() and np.allclose(qd["two_sided_both"], liq["share"]) and (qd["wide_start"] == 0).all()
    assert qd.loc["NQ", "fut_age_max"] == 40 and qd["age_max"].max() >= 70
    chk = pd.read_csv(out / "futures_check.csv", index_col=0)
    assert (chk["boundary_rows"] == 2 * 9 * TEST).all() and (chk[["no_record", "differ", "age_differs"]] == 0).all().all()
    absent = pd.read_csv(out / "families_not_on_list.csv")
    assert set(absent["family"]) == {"ZZ#", "YY#"} and not absent["listed"].any()
    assert set(pd.read_csv(out / "expiries_by_root.csv")["family"]) == {"E#A"}
    assert "passes the liquidity rule: ES, GC, NQ, SI" in capsys.readouterr().out


# ------------------------------------------------------------------ the freeze file, the frozen runs, the pooled table

def test_freeze_frozen_runs_and_pool(market, monkeypatch, tmp_path, capsys):
    import json
    d = market[0]
    _point(monkeypatch, d)
    code = [tmp_path / n for n in ("optvar.py", "optbook.py", "o_trade.py")]
    for k, f in enumerate(code):
        f.write_bytes(b"x = %d\n" % k)
    monkeypatch.setattr(ot, "CODE", code)
    monkeypatch.setattr(ot, "POOLED", ["hold", "pre17"])
    _copy_period(d, "hold", "hold_")
    _copy_period(d, "pre17", "pre17_")
    sha = ot.code_hash()
    hold, pre17 = ["--series", "hold_tick_w70", "--n-boot", "60", "--frozen"], ["--series", "pre17_tick_w70", "--n-boot", "60", "--frozen"]
    with pytest.raises(SystemExit, match="no FREEZE.md"):              # nothing is run frozen before the freeze is written
        ot.main(hold + [sha])
    with pytest.raises(SystemExit, match="no FREEZE.md"):
        ot.main(["--pool", "w70", "--frozen", sha])
    ot.main(["--freeze"])
    h, files = ot.read_freeze()
    assert h == sha and f"{sha}  FROZEN" in (d / "FREEZE.md").read_text() and sha in capsys.readouterr().out
    assert set(files) == {"optvar.py", "optbook.py", "o_trade.py", "families_a20.csv", "tick_w70.npz", "hold_tick_w70.npz", "pre17_tick_w70.npz"}
    assert files["optbook.py"] == ot.file_hash(code[1]) and files["families_a20.csv"] == ot.file_hash(d / "families_a20.csv")
    assert files["hold_tick_w70.npz"] == ot.file_hash(d / "forecasts_opt" / "hold_tick_w70.npz")
    with pytest.raises(SystemExit, match="written once"):
        ot.main(["--freeze"])
    # a file that is not the frozen one stops the run: the forecast file, the family list, the code
    for path, what in ((d / "forecasts_opt" / "hold_tick_w70.npz", "hold_tick_w70.npz"), (d / "families_a20.csv", "families_a20.csv")):
        raw = path.read_bytes()
        path.write_bytes(raw + b"\n")
        try:
            with pytest.raises(SystemExit, match=f"{what} is not the file of FREEZE.md"):
                ot.main(hold + [sha])
        finally:
            path.write_bytes(raw)
    code[0].write_bytes(b"x = 9\n")
    with pytest.raises(SystemExit, match="does not match the code"):
        ot.main(hold + [sha])
    with pytest.raises(SystemExit, match="is not the code of FREEZE.md"):
        ot.main(hold + [ot.code_hash()])
    with pytest.raises(SystemExit, match="refused"):
        ot.main(["--pool", "w70", "--frozen", sha])
    code[0].write_bytes(b"x = 0\n")
    assert ot.code_hash() == sha and not (d / "results" / "hold").exists()
    # a frozen run takes every root, and a period is run once
    with pytest.raises(SystemExit, match="every root"):
        ot.main(hold + [sha, "--roots", "ES,NQ"])
    ot.main(hold + [sha])
    with pytest.raises(SystemExit, match="is run once"):
        ot.main(hold + [sha])
    meta = json.loads((d / "results" / "hold" / "run.json").read_text())
    assert meta["frozen"] is True and meta["code_sha256"] == sha and meta["period"] == "hold" and meta["forecast_sha256"] == files["hold_tick_w70.npz"]
    assert "(frozen: given with `--frozen` and matched; this period is run once)" in (d / "results" / "hold" / "REPORT.md").read_text()
    ot.main(["--series", "tick_w70", "--n-boot", "60", "--frozen", sha])   # the development period may be run again: it is not held to one run
    # the pooled table: every period must have been run with the frozen code
    with pytest.raises(SystemExit, match="pre17 has not been run"):
        ot.main(["--pool", "w70", "--frozen", sha, "--n-boot", "60"])
    ot.main(pre17 + [sha])
    ot.main(["--pool", "w70", "--frozen", sha, "--n-boot", "60"])
    out = d / "results" / "pooled"
    one = pd.read_csv(d / "results" / "hold" / "a20_measures_primary.csv", index_col=0)
    meas = pd.read_csv(out / "a20_measures_pooled.csv", index_col=0)
    byp = pd.read_csv(out / "a20_measures_by_period.csv", index_col=[0, 1])
    names = ot.MODELS + [ov.REF, ov.ORACLE]
    assert list(meas.index) == names and list(byp.index.get_level_values(0).unique()) == ["hold", "pre17"]
    for p in ("hold", "pre17"):                                        # the two periods hold the same market: the same figures, twice
        assert np.allclose(byp.loc[p].loc[names, ot.COLS].to_numpy(float), one.loc[names, ot.COLS].to_numpy(float), equal_nan=True)
    assert (meas["trades"] == 2 * one["trades"]).all() and (meas["days"] == 2 * one["days"]).all()
    assert np.allclose(meas["mean_gross"], one["mean_gross"]) and np.allclose(meas["mean_net"], one["mean_net"])
    assert np.allclose(meas["rank_corr"], one["rank_corr"], atol=1e-9) and np.allclose(meas["sharpe_gross"], one["sharpe_gross"], rtol=0.02)
    # the pooled interval: both periods resampled, each inside itself
    num = lambda t: t.assign(**{c: pd.to_numeric(t[c], errors="coerce") for c in ("diff", "lo", "hi")})
    pp = num(pd.read_csv(out / "a20_paired_pooled.csv", keep_default_na=False))
    pb = num(pd.read_csv(out / "a20_paired_by_period.csv", keep_default_na=False))
    row = lambda t, **k: t[np.logical_and.reduce([(t[c] == v).to_numpy() for c, v in k.items()])].iloc[0]
    a = row(pp, model="har_matrix", ref="", stat="mean_gross")
    b = row(pb, model="har_matrix", ref="", stat="mean_gross", period="hold")
    assert a["diff"] == pytest.approx(b["diff"]) == pytest.approx(meas.loc["har_matrix", "mean_gross"]) and a["lo"] < a["diff"] < a["hi"]
    assert set(pp["ref"]) == {"", "har_matrix", ov.REF} and set(pb["period"]) == {"hold", "pre17"}
    br = pd.read_csv(out / "a20_measures_by_root.csv", index_col=[0, 1])
    # by root every trade of the root counts; pooled, the days from the first on which every model trades
    assert set(br.index.get_level_values(0)) == {"ES", "NQ", "GC", "SI"} and br["trades"].groupby(level=1).sum().loc["har_matrix"] >= meas.loc["har_matrix", "trades"]
    pr = pd.read_csv(out / "a20_paired_by_root.csv", keep_default_na=False)
    assert set(pr["root"]) == {"ES", "NQ", "GC", "SI"} and set(pr["ref"]) == {"har_matrix", ov.REF}
    passes = pd.read_csv(out / "passes_by_root_period.csv", index_col=0)
    assert list(passes.columns) == ["hold", "pre17"] and passes.to_numpy(bool).all()
    tr = pd.read_csv(out / "trades_by_root_period.csv", index_col=0)
    assert tr["hold"].sum() >= one.loc["har_matrix", "trades"] > 300 and (tr["hold"] == tr["pre17"]).all()
    runs = pd.read_csv(out / "runs.csv", index_col=0)
    assert list(runs.index) == ["hold", "pre17"] and (runs["test_days"] == TEST).all()
    v = pd.read_csv(out / "a20_verdicts.csv", index_col=0)
    assert list(v.index) == [1, 2, 3, 4, 5] and set(v["verdict"]) <= {"met", "not met"}
    want = ot.verdicts(meas, pp)
    assert list(v["verdict"]) == list(want["verdict"])
    rep = (out / "REPORT.md").read_text()
    assert "## The five predictions of A20" in rep and rep.count("**MET.**") + rep.count("**NOT MET.**") == 5 and "SIDE RUN" not in rep
    assert "blocks drawn inside each period" in rep and "## By root and period" in rep
    # a period that was run with other code is not pooled
    rj = d / "results" / "pre17" / "run.json"
    raw = rj.read_text()
    rj.write_text(raw.replace(sha, "0" * 64))
    try:
        with pytest.raises(SystemExit, match="pre17 was not run with the frozen code"):
            ot.main(["--pool", "w70", "--frozen", sha, "--n-boot", "60"])
    finally:
        rj.write_text(raw)
    with pytest.raises(SystemExit, match="hold_half has not been run"):          # the side runs have their own folders
        ot.main(["--pool", "half", "--frozen", sha, "--n-boot", "60"])


def test_verdicts_as_written():
    names = ot.MODELS + [ov.REF, ov.ORACLE]                       # har_matrix, har_geocorr, fin_riem_ar_xs, r3_rob_slot, r3_avg, ref, oracle
    base = {"rank_corr": [0.030, 0.040, 0.050, 0.045, 0.060, 0.040, 0.500], "sharpe_gross": [1.0, 1.0, 1.0, 1.5, 1.0, 0.5, 6.0],
            "mean_net": [-0.9, -0.9, -0.9, -0.9, -0.9, -1.0, -0.01], "sharpe_net": [-10.0] * 7}
    ci = {"sharpe_gross": (0.5, -0.5, 1.5), "rank_corr": (0.015, -0.010, 0.040)}

    def v(ci=ci, **change):
        m = pd.DataFrame(base, index=names)
        for col, cells in change.items():
            for name, val in cells.items():
                m.loc[name, col] = val
        p = pd.DataFrame([("r3_rob_slot", "har_matrix", s, *x) for s, x in ci.items()], columns=["model", "ref", "stat", "diff", "lo", "hi"])
        out = ot.verdicts(m, p)
        return out["verdict"].tolist(), out
    met = ["met"] * 5
    but = lambda k: [("not met" if i == k else "met") for i in range(1, 6)]
    got, t = v()
    assert got == met and list(t.index) == [1, 2, 3, 4, 5] and list(t["statement"]) == [ot.PREDICTIONS[k] for k in range(1, 6)]
    assert "oracle, Sharpe before costs 6.00" in t.loc[1, "figure"] and "In 0.02..0.10: 5 of 5; Sharpe positive: 5 of 5" in t.loc[2, "figure"]
    assert "difference +0.015 [-0.010, +0.040] (inside 0.00..0.02)" in t.loc[4, "figure"] and "reference +0.040, r3_rob_slot +0.045, 70% of it" in t.loc[5, "figure"]
    assert v(sharpe_gross={ov.ORACLE: 5.0})[0] == but(1)                                    # above 5, not 5
    assert v(rank_corr={"har_geocorr": 0.019})[0] == but(2) and v(rank_corr={"r3_avg": 0.101})[0] == but(2)
    assert v(sharpe_gross={"fin_riem_ar_xs": 0.0})[0] == but(2) and v(sharpe_gross={"r3_avg": -0.2})[0] == but(2)
    assert v(sharpe_gross={ov.REF: -3.0}, rank_corr={ov.ORACLE: 0.9})[0] == met              # the reference and the oracle are not "every model"
    assert v(mean_net={"har_matrix": 0.0})[0] == but(3) and v(mean_net={ov.ORACLE: 0.5, ov.REF: 0.5})[0] == met
    # 4: both halves; the first is the difference itself, the second the interval
    assert v(rank_corr={"r3_rob_slot": 0.025})[0] == but(4)                                 # lower than HAR matrix (and the reference still passes 5)
    assert v(rank_corr={"r3_rob_slot": 0.055})[0] == but(4)                                 # higher by more than 0.02
    assert v(ci={**ci, "sharpe_gross": (0.5, 0.1, 1.5)})[0] == but(4) and v(ci={**ci, "sharpe_gross": (-0.5, -1.5, -0.1)})[0] == but(4)
    assert v(ci={**ci, "rank_corr": (0.015, 0.001, 0.040)})[0] == met                       # the interval of the rank correlation is not in the prediction
    # 5: the inequality as written
    assert v(rank_corr={ov.REF: 0.031})[0] == but(5) and v(rank_corr={ov.REF: 0.032})[0] == met
    got, t = v(rank_corr={"r3_rob_slot": -0.010, "har_matrix": -0.020, ov.REF: -0.050})
    assert got == ["met", "not met", "met", "met", "not met"] and "not positive" in t.loc[5, "figure"]
    got, t = v(rank_corr={"r3_rob_slot": -0.010, "har_matrix": -0.020, ov.REF: -0.005})
    assert got == ["met", "not met", "met", "met", "met"] and "not positive" in t.loc[5, "figure"]
