"""s_download: one-second quotes of the twelve funds of A22, one request per trading day, only when quoted at no charge.

    py -m experiments.s_download probe --day 2018-11-01          # one day, raw file kept in the staging folder, described
    py -m experiments.s_download book --day 2018-11-01 --symbol SPY --clock 10:00:00 10:02:00
                                                                 # mbp-1 of one fund for a few minutes against the bbo-1s
                                                                 # records of the probe: what the stamp of a record means
    py -m experiments.s_download run [--start D --end D] [--jobs 6]   # every trading day not yet in the registry
    py -m experiments.s_download status
    py -m experiments.s_download place                           # staged grids and registry -> data/, while FLOOR_GIB stay free

Request (results/s_sectors/PLAN.md): dataset ARCX.PILLAR, schema bbo-1s, raw symbols, 09:29:00 to 14:16:00 New York.

Guard. Before every request (and before every retry) `metadata.get_cost` of the identical query; unless the answer is
exactly 0.0 a STOP file is written, every worker stops before its next request and nothing is requested (the guard
of experiments/o_download.py). The dataset is fixed in this file; OPRA.PILLAR cannot be requested from here. The key
is read as pipeline/download.py reads it (`KEY_FILE.read_text().strip()` straight into the vendor client), never
printed.

Disk. Raw files are written to the staging folder, read, turned into the grid of the day, the grid is read back and
compared with every raw record, and the raw file is deleted. Grids and the registry are staged there too and moved
to data/eq_grid and data/raw_eq by `place` only while the move leaves FLOOR_GIB free on the disk.
Staging folder: data/raw_eq/stage, on the disk. Until 2026-11-30 it was in memory; the staged registry and 71
staged grids were lost on that day (experiments/s_recover.py).

Grid of a day (`<date>.npz`, read with `load_grid`): for each fund (the order of `symbols`) and each second stamp of
the request (n_sec = 17,220, stamp k = 09:29:00 + k seconds, New York) the bid and the ask of the record whose
`ts_recv` is that stamp, as integers in `unit` (10^-9 dollars per unit; 10,000,000 = cents), -1 where the record
has no price on that side, -2 where there is no record. Stored as: first differences of the forward-filled bid,
the forward-filled ask minus bid, and three bit masks (record present, bid undefined, ask undefined). Records that
share a second with another record of the same fund, or whose stamp is not a whole second, are kept in full in
`x_*` (fund, nanoseconds after the first stamp, bid, ask, in file order); the grid holds the last of them.
Not kept: sizes, the trade fields (`price`, `size`, `side`, `ts_event`), flags, sequence numbers.

Registry (`registry.jsonl`): one line per request: date, query, quote, records quoted and received, bytes and sha256
of the raw file, UTC time, grid file with its sha256, whether the grid reproduced every raw record, records by fund.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from experiments import s_periods as sp

ROOT = sp.ROOT
DATASET = "ARCX.PILLAR"
SCHEMA = "bbo-1s"
SYMBOLS = list(sp.FUNDS)
STAGE = Path(os.environ.get("S_SECTORS_STAGE", str(ROOT / "data" / "raw_eq" / "stage")))
RAW_STAGE = STAGE / "raw_eq"
GRID_STAGE = STAGE / "eq_grid"
GRID_DISK = ROOT / "data" / "eq_grid"
REG_STAGE = RAW_STAGE / "registry.jsonl"
REG_DISK = ROOT / "data" / "raw_eq" / "registry.jsonl"
STOP = STAGE / "STOP"
FLOOR_GIB = 40.0                # free space on the disk that a copy must leave
STAGE_FLOOR_GIB = 8.0 if str(STAGE).startswith("/dev/shm") else FLOOR_GIB + 1.0    # free space in the staging folder below which nothing is downloaded
NS = 1_000_000_000
UNDEF_PX = np.iinfo(np.int64).max
NOREC, UNDEF = -2, -1
N_SEC = 17220                   # 09:29:00 .. 14:15:59


# ------------------------------------------------------------------ small helpers


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def free_gib(path: Path) -> float:
    p = path
    while not p.exists():
        p = p.parent
    st = os.statvfs(p)
    return st.f_bavail * st.f_frsize / 2 ** 30


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def client():
    import databento as db
    from pipeline import download as dl
    return db.Historical(dl.KEY_FILE.read_text().strip())


def query(day: str, symbols: list[str] | None = None, schema: str = SCHEMA, clock: tuple[str, str] = sp.REQUEST) -> dict:
    import pandas as pd
    iso = lambda c: pd.Timestamp(f"{day} {c}").tz_localize(sp.TZ).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")
    return dict(dataset=DATASET, symbols=list(symbols or SYMBOLS), stype_in="raw_symbol", schema=schema, start=iso(clock[0]), end=iso(clock[1]))


def guard(c, q: dict) -> float:
    """Price the identical query; stop everything unless the quote is exactly zero."""
    if STOP.exists():
        raise SystemExit(f"s_download: {STOP} exists ({STOP.read_text().strip()}): nothing requested")
    if q["dataset"] != DATASET or "OPRA" in str(q["dataset"]).upper():
        raise SystemExit("s_download: only ARCX.PILLAR is requested from here")
    cost = float(c.metadata.get_cost(**q))
    if cost != 0.0:
        STOP.parent.mkdir(parents=True, exist_ok=True)
        STOP.write_text(f"{now()} quote ${cost!r} for {q['schema']} {q['start']}..{q['end']}\n")
        raise SystemExit(f"s_download: quote ${cost!r} is not $0.00: nothing requested ({q['schema']} {q['start']}..{q['end']})")
    if free_gib(STAGE) < STAGE_FLOOR_GIB:
        raise SystemExit(f"s_download: {free_gib(STAGE):.1f} GiB left in {STAGE}: nothing requested")
    return cost


def fetch(c, q: dict, out: Path, tries: int = 4) -> tuple[float, int]:
    """Guarded download of one query to `out`. Returns (quote, records quoted)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    err = None
    for k in range(tries):
        cost = guard(c, q)
        try:
            n = int(c.metadata.get_record_count(**q))
            tmp.unlink(missing_ok=True)
            c.timeseries.get_range(**q, path=tmp)
            tmp.rename(out)
            return cost, n
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001  network or server error: priced again, then asked again
            err = exc
            tmp.unlink(missing_ok=True)
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"{q['schema']} {q['start']}: {type(err).__name__}: {str(err)[:200]}")


def read_raw(path: Path):
    """Records of a raw file, the instrument id -> symbol map of the file, symbols the vendor did not find."""
    import databento as db
    store = db.DBNStore.from_file(path)
    a = store.to_ndarray()
    iid = {}
    for sym, spans in store.mappings.items():
        for m in spans:
            iid[int(m["symbol"])] = str(sym)
    missing = list((store.symbology or {}).get("not_found", [])) + list((store.symbology or {}).get("partial", []))
    return a, iid, missing


# ------------------------------------------------------------------ the grid of a day


def _ffill(v: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Forward fill along axis 1 where `bad`; leading entries take the first good value; rows without one are 0."""
    n = v.shape[1]
    idx = np.where(~bad, np.arange(n)[None], -1)
    np.maximum.accumulate(idx, axis=1, out=idx)
    has = (~bad).any(1)
    first = (~bad).argmax(1)
    idx = np.where(idx < 0, first[:, None], idx)
    out = np.take_along_axis(v, idx, 1)
    out[~has] = 0
    return out


def build_grid(a: np.ndarray, iid: dict, t0: int, n_sec: int = N_SEC) -> dict:
    """The arrays of the grid file from the records of one day."""
    pos = {s: i for i, s in enumerate(SYMBOLS)}
    ids = a["instrument_id"].astype(np.int64)
    col = np.zeros(len(a), np.int64)
    for u in np.unique(ids):
        col[ids == u] = pos[iid[int(u)]]
    off = a["ts_recv"].astype(np.int64) - t0
    sec = off // NS
    if len(a) and not ((sec >= 0) & (sec < n_sec)).all():
        raise ValueError("a record outside the requested interval")
    bid_px, ask_px = a["bid_px_00"].astype(np.int64), a["ask_px_00"].astype(np.int64)
    defined = np.concatenate([bid_px[bid_px != UNDEF_PX], ask_px[ask_px != UNDEF_PX]])
    if len(defined) and defined.min() < 0:
        raise ValueError("negative price")
    unit = next(u for u in (10_000_000, 100_000, 1) if not len(defined) or (defined % u == 0).all())
    cell = col * n_sec + sec
    count = np.bincount(cell, minlength=len(SYMBOLS) * n_sec)
    odd = np.zeros(len(SYMBOLS) * n_sec, bool)
    odd[cell[(off % NS) != 0]] = True
    odd |= count > 1
    bid = np.full(len(SYMBOLS) * n_sec, NOREC, np.int64)
    ask = np.full(len(SYMBOLS) * n_sec, NOREC, np.int64)
    bid[cell] = np.where(bid_px == UNDEF_PX, UNDEF, bid_px // unit)     # later records of a cell overwrite earlier ones
    ask[cell] = np.where(ask_px == UNDEF_PX, UNDEF, ask_px // unit)
    bid, ask = bid.reshape(len(SYMBOLS), n_sec), ask.reshape(len(SYMBOLS), n_sec)
    x = np.flatnonzero(odd[cell])
    present, bu, au = bid != NOREC, bid == UNDEF, ask == UNDEF
    bf, af = _ffill(bid, ~present | bu), _ffill(ask, ~present | au)
    dbid, spr = np.diff(bf, axis=1, prepend=0), af - bf
    small = lambda v: v.astype(np.int32) if np.abs(v).max(initial=0) < 2 ** 31 - 1 else v
    by_iid = {s: [int(k) for k, v in iid.items() if v == s] for s in SYMBOLS}
    return {"dbid": small(dbid), "spr": small(spr), "present": np.packbits(present), "bid_undef": np.packbits(bu), "ask_undef": np.packbits(au),
            "unit": np.int64(unit), "t0_ns": np.int64(t0), "n_sec": np.int64(n_sec), "symbols": np.array(SYMBOLS),
            "iid": np.array([by_iid[s][0] if by_iid[s] else -1 for s in SYMBOLS], np.int64),
            "x_col": col[x].astype(np.uint8), "x_off": off[x], "x_bid": bid_px[x], "x_ask": ask_px[x]}


def load_grid(path: Path) -> dict:
    """bid, ask (funds, n_sec) int64 in `unit` (-1 no price, -2 no record), and the rest of the file."""
    with np.load(path) as z:
        g = {k: z[k] for k in z.files}
    n, n_sec = len(g["symbols"]), int(g["n_sec"])
    bits = lambda k: np.unpackbits(g[k], count=n * n_sec).astype(bool).reshape(n, n_sec)
    present, bu, au = bits("present"), bits("bid_undef"), bits("ask_undef")
    bf = np.cumsum(g["dbid"].astype(np.int64), axis=1)
    af = bf + g["spr"].astype(np.int64)
    g["bid"] = np.where(present, np.where(bu, UNDEF, bf), NOREC)
    g["ask"] = np.where(present, np.where(au, UNDEF, af), NOREC)
    g["symbols"] = [str(s) for s in g["symbols"]]
    return g


def grid_records(g: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every record of the day from the grid: fund index, nanoseconds after the first stamp, bid and ask in 10^-9
    dollars (the vendor's undefined price where there is none), ordered by fund and time (file order inside a second)."""
    n_sec, unit = int(g["n_sec"]), int(g["unit"])
    col, sec = np.nonzero(g["bid"] != NOREC)
    odd = np.zeros(g["bid"].shape, bool)
    if len(g["x_col"]):
        odd[g["x_col"].astype(np.int64), g["x_off"] // NS] = True
    keep = ~odd[col, sec]
    col, sec = col[keep], sec[keep]
    px = lambda v: np.where(v == UNDEF, UNDEF_PX, v * unit)
    c = np.r_[col, g["x_col"].astype(np.int64)]
    o = np.r_[sec * NS, g["x_off"].astype(np.int64)]
    b = np.r_[px(g["bid"][col, sec]), g["x_bid"].astype(np.int64)]
    k = np.r_[px(g["ask"][col, sec]), g["x_ask"].astype(np.int64)]
    order = np.lexsort((o, c))                       # stable: records of one second keep their order
    return c[order], o[order], b[order], k[order]


def verify(a: np.ndarray, iid: dict, t0: int, g: dict) -> bool:
    pos = {s: i for i, s in enumerate(g["symbols"])}
    ids = a["instrument_id"].astype(np.int64)
    col = np.zeros(len(a), np.int64)
    for u in np.unique(ids):
        col[ids == u] = pos[iid[int(u)]]
    off = a["ts_recv"].astype(np.int64) - t0
    order = np.lexsort((off, col))
    c, o, b, k = grid_records(g)
    return bool(len(c) == len(a) and np.array_equal(c, col[order]) and np.array_equal(o, off[order])
                and np.array_equal(b, a["bid_px_00"].astype(np.int64)[order]) and np.array_equal(k, a["ask_px_00"].astype(np.int64)[order]))


def grid_file(day: str) -> Path | None:
    """The grid of a day: on the disk when it has been placed, else staged."""
    for base in (GRID_DISK, GRID_STAGE):
        p = base / day[:4] / f"{day}.npz"
        if p.exists():
            return p
    return None


# ------------------------------------------------------------------ registry


def registry() -> dict:
    """date -> line, from the disk and the staged file (the staged line wins)."""
    out = {}
    for p in (REG_DISK, REG_STAGE):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[r["key"]] = r
    return out


def append_registry(row: dict) -> None:
    REG_STAGE.parent.mkdir(parents=True, exist_ok=True)
    with open(REG_STAGE, "a") as fh:
        fh.write(json.dumps(row) + "\n")


# ------------------------------------------------------------------ one day


def do_day(day: str) -> dict:
    t0w = time.time()
    try:
        c = client()
        q = query(day)
        raw = RAW_STAGE / f"{day}.{SCHEMA}.dbn.zst"
        cost, n_quoted = fetch(c, q, raw)
        a, iid, missing = read_raw(raw)
        t0 = sp.utc_ns(day, sp.REQUEST[0])
        row = {"key": day, "kind": "day", "date": day, "query": q, "quote_usd": cost, "records_quoted": n_quoted, "records": int(len(a)),
               "raw_bytes": raw.stat().st_size, "raw_sha256": sha256(raw), "at": now(), "not_found": missing}
        out = GRID_STAGE / day[:4] / f"{day}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp.npz")
        arrays = build_grid(a, iid, t0)
        np.savez_compressed(tmp, date=np.array(day), **arrays)
        g = load_grid(tmp)
        ok = verify(a, iid, t0, g)
        if not ok:
            tmp.unlink(missing_ok=True)
            row.update({"verified": False, "raw_deleted": False, "raw_kept": str(raw)})
            return row
        os.replace(tmp, out)
        per = np.bincount(np.nonzero(g["bid"] != NOREC)[0], minlength=len(SYMBOLS))
        row.update({"verified": True, "grid": f"eq_grid/{day[:4]}/{day}.npz", "grid_bytes": out.stat().st_size, "grid_sha256": sha256(out),
                    "unit": int(g["unit"]), "odd_records": int(len(g["x_col"])), "records_by_fund": {s: int(n) for s, n in zip(SYMBOLS, per)},
                    "funds_in_file": sorted(set(iid.values())), "seconds": round(time.time() - t0w, 1)})
        raw.unlink()
        row["raw_deleted"] = True
        return row
    except SystemExit as exc:
        return {"key": day, "stop": str(exc)}
    except Exception as exc:  # noqa: BLE001  reported; the day is asked again by the next run
        return {"key": day, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def run(args) -> None:
    from multiprocessing import get_context
    if args.jobs > 8:
        raise SystemExit("at most 8 processes")
    done = {k for k, r in registry().items() if r.get("kind") == "day" and r.get("verified")}
    days = [d for d in sp.trading_days(args.start, args.end) if d not in done]
    print(f"{now()} run: {len(days)} days to request ({len(done)} in the registry), {args.jobs} processes, stage {STAGE} "
          f"({free_gib(STAGE):.1f} GiB free), disk {free_gib(ROOT):.2f} GiB free", flush=True)
    if not days:
        return
    n_ok = n_err = 0
    total = 0.0
    with get_context("spawn").Pool(args.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(do_day, days), 1):
            if "stop" in row:
                print(f"{now()} STOP at {row['key']}: {row['stop']}", flush=True)
                pool.terminate()
                raise SystemExit(2)
            if "error" in row:
                n_err += 1
                print(f"{now()} {row['key']} ERROR {row['error']}", flush=True)
                continue
            append_registry(row)
            total += row["quote_usd"]
            n_ok += 1
            if not row["verified"]:
                print(f"{now()} {row['key']} GRID DOES NOT REPRODUCE THE RAW FILE; raw kept at {row['raw_kept']}", flush=True)
            if i % 25 == 0 or i == len(days) or row["records"] != row["records_quoted"] or row.get("odd_records") or row["not_found"]:
                print(f"{now()} {i}/{len(days)} {row['key']} records {row['records']:,} (quoted {row['records_quoted']:,}) raw {row['raw_bytes'] / 1e6:.1f} MB "
                      f"grid {row.get('grid_bytes', 0) / 1e3:.0f} kB odd {row.get('odd_records')} not found {row['not_found']} "
                      f"quotes so far ${total:.2f}", flush=True)
    print(f"{now()} run done: {n_ok} days registered, {n_err} errors, sum of quotes ${total:.2f}", flush=True)


# ------------------------------------------------------------------ probes


def describe(a: np.ndarray, iid: dict, day: str) -> None:
    import pandas as pd
    print("dtype:", a.dtype.names)
    print("records:", len(a), "instrument ids:", iid)
    ts, te = a["ts_recv"].astype(np.int64), a["ts_event"].astype(np.int64)
    t0 = sp.utc_ns(day, sp.REQUEST[0])
    s0, s1 = sp.utc_ns(day, "09:30:00"), sp.utc_ns(day, "14:15:00")
    print("first / last ts_recv (New York):", pd.Timestamp(ts.min(), tz="UTC").tz_convert(sp.TZ), pd.Timestamp(ts.max(), tz="UTC").tz_convert(sp.TZ))
    print("share of ts_recv on a whole second:", float(((ts - t0) % NS == 0).mean()))
    print("first five records:")
    for r in a[:5]:
        print("  ", {k: (int(r[k]) if a.dtype[k].kind in "iu" else r[k]) for k in a.dtype.names})
    rows = []
    for u in np.unique(a["instrument_id"]):
        m = a["instrument_id"] == u
        t, e = ts[m], te[m]
        b, k = a["bid_px_00"][m].astype(np.int64), a["ask_px_00"][m].astype(np.int64)
        bs, ks = a["bid_sz_00"][m].astype(np.int64), a["ask_sz_00"][m].astype(np.int64)
        core = (t >= s0) & (t <= s1)
        sec = (t - t0) // NS
        same_px = (b[1:] == b[:-1]) & (k[1:] == k[:-1])
        same_all = same_px & (bs[1:] == bs[:-1]) & (ks[1:] == ks[:-1]) & (e[1:] == e[:-1])
        age = (t - e) / 1e9
        rows.append({"symbol": iid[int(u)], "records": int(m.sum()), "records 09:30-14:15": int(core.sum()), "share of the 17,101 seconds": core.sum() / 17101,
                     "two in one second": int((np.diff(sec) == 0).sum()), "largest step between stamps, s": float(np.diff(t).max() / 1e9),
                     "same prices as the record before": float(same_px.mean()), "nothing changed": float(same_all.mean()),
                     "bid undefined": int((b == UNDEF_PX).sum()), "ask undefined": int((k == UNDEF_PX).sum()), "crossed or locked": int(((b >= k) & (b != UNDEF_PX) & (k != UNDEF_PX)).sum()),
                     "median spread, cents": float(np.median((k - b)[(b != UNDEF_PX) & (k != UNDEF_PX)]) / 1e7),
                     "ts_recv - ts_event: median s": float(np.median(age)), "min s": float(age.min()), "max s": float(age.max()),
                     "ts_event undefined": int((e == np.iinfo(np.uint64).max).sum() + (e <= 0).sum()),
                     "price = bid or ask or between": float(((a["price"][m].astype(np.int64) >= b) & (a["price"][m].astype(np.int64) <= k)).mean()),
                     "cents only": bool(((b[b != UNDEF_PX] % 10_000_000) == 0).all() and ((k[k != UNDEF_PX] % 10_000_000) == 0).all())})
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        print(pd.DataFrame(rows).set_index("symbol").T.to_string())


def probe(args) -> None:
    c = client()
    q = query(args.day)
    raw = STAGE / "probe" / f"{args.day}.{SCHEMA}.dbn.zst"
    if not raw.exists():
        cost, n = fetch(c, q, raw)
        append_registry({"key": f"probe|{args.day}", "kind": "probe", "date": args.day, "query": q, "quote_usd": cost, "records_quoted": n,
                         "raw_bytes": raw.stat().st_size, "raw_sha256": sha256(raw), "at": now()})
        print(f"{args.day}: quote ${cost:.2f}, {n:,} records quoted, {raw.stat().st_size / 1e6:.2f} MB", flush=True)
    a, iid, missing = read_raw(raw)
    print("query:", q, "not found:", missing)
    describe(a, iid, args.day)
    t0 = sp.utc_ns(args.day, sp.REQUEST[0])
    tmp = STAGE / "probe" / f"{args.day}.npz"
    t = time.time()
    np.savez_compressed(tmp, date=np.array(args.day), **build_grid(a, iid, t0))
    g = load_grid(tmp)
    print(f"grid: {tmp.stat().st_size / 1e3:.0f} kB, unit {int(g['unit'])}, odd records {len(g['x_col'])}, reproduces the raw records: "
          f"{verify(a, iid, t0, g)} ({time.time() - t:.1f} s)")


def book(args) -> None:
    """Which book a bbo-1s record shows: mbp-1 of one fund for a short interval against the probe file of the day."""
    c = client()
    q = query(args.day, [args.symbol], "mbp-1", tuple(args.clock))
    tag = f"{args.day}.{args.symbol}.{args.clock[0].replace(':', '')}"
    raw = STAGE / "probe" / f"{tag}.mbp-1.dbn.zst"
    if not raw.exists():
        cost, n = fetch(c, q, raw)
        append_registry({"key": f"book|{tag}", "kind": "probe", "date": args.day, "query": q, "quote_usd": cost, "records_quoted": n,
                         "raw_bytes": raw.stat().st_size, "raw_sha256": sha256(raw), "at": now()})
        print(f"{tag}: quote ${cost:.2f}, {n:,} records quoted, {raw.stat().st_size / 1e6:.2f} MB", flush=True)
    m, _, _ = read_raw(raw)
    a, iid, _ = read_raw(STAGE / "probe" / f"{args.day}.{SCHEMA}.dbn.zst")
    sym = {v: k for k, v in iid.items()}[args.symbol]
    a = a[a["instrument_id"] == sym]
    lo, hi = sp.utc_ns(args.day, args.clock[0]), sp.utc_ns(args.day, args.clock[1])
    a = a[(a["ts_recv"].astype(np.int64) > lo + NS) & (a["ts_recv"].astype(np.int64) < hi)]
    print("mbp-1 fields:", m.dtype.names, "records:", len(m), "; bbo-1s records compared:", len(a))
    res = {}
    for name in ("ts_recv", "ts_event"):
        tm = m[name].astype(np.int64)
        order = np.argsort(tm, kind="stable")
        tm, mb, mk = tm[order], m["bid_px_00"].astype(np.int64)[order], m["ask_px_00"].astype(np.int64)[order]
        for label, shift in (("last book before the stamp", 0), ("last book before the stamp minus 1 s", -NS), ("last book at or before stamp + 1 s", NS)):
            i = np.searchsorted(tm, a["ts_recv"].astype(np.int64) + shift, "left") - 1
            ok = i >= 0
            same = (mb[i[ok]] == a["bid_px_00"].astype(np.int64)[ok]) & (mk[i[ok]] == a["ask_px_00"].astype(np.int64)[ok])
            res[f"{label} ({name} of mbp-1)"] = (int(same.sum()), int(ok.sum()))
    for k, (s, n) in res.items():
        print(f"  bid and ask equal to the {k}: {s} of {n}")
    # how often the top of book changes price inside a second, to tell the hypotheses apart
    tm = np.sort(m["ts_recv"].astype(np.int64))
    print("  mbp-1 records per second:", len(m) / ((hi - lo) / NS))


def status(args) -> None:
    reg = registry()
    days = [r for r in reg.values() if r.get("kind") == "day"]
    want = sp.trading_days()
    have = {r["date"] for r in days if r.get("verified")}
    staged = sum(1 for d in have if (GRID_STAGE / d[:4] / f"{d}.npz").exists())
    on_disk = sum(1 for d in have if (GRID_DISK / d[:4] / f"{d}.npz").exists())
    print(f"{now()} registry: {len(reg)} lines; days verified {len(have)} of {len(want)}; grids staged {staged}, on disk {on_disk}; "
          f"sum of quotes ${sum(r['quote_usd'] for r in reg.values()):.2f}; largest quote ${max([r['quote_usd'] for r in reg.values()] or [0]):.2f}")
    print(f"records {sum(r['records'] for r in days):,}; raw bytes {sum(r['raw_bytes'] for r in days) / 1e9:.2f} GB; grid bytes "
          f"{sum(r.get('grid_bytes', 0) for r in days) / 1e6:.0f} MB; not verified {sum(1 for r in days if not r.get('verified'))}; "
          f"records != quoted {sum(1 for r in days if r['records'] != r['records_quoted'])}; days with odd records {sum(1 for r in days if r.get('odd_records'))}")
    print(f"stage {STAGE}: {free_gib(STAGE):.1f} GiB free; disk: {free_gib(ROOT):.2f} GiB free; STOP file: {STOP.exists()}")
    missing = [d for d in want if d not in have]
    print(f"missing days: {len(missing)} {missing[:12]}")


def place(args) -> None:
    """Staged grids and the registry -> data/eq_grid, data/raw_eq, each copy only if it leaves FLOOR_GIB free."""
    moved = left = 0
    done = {k for k, r in registry().items() if r.get("kind") == "day" and r.get("verified")}
    files = [p for p in sorted(GRID_STAGE.glob("*/*.npz")) if p.name[:-4] in done]     # finished days only: safe while a run goes on
    for src in files:
        dst = GRID_DISK / src.parent.name / src.name
        if free_gib(ROOT) - src.stat().st_size / 2 ** 30 < args.floor:
            left += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        if sha256(tmp) != sha256(src):
            tmp.unlink()
            raise SystemExit(f"{src}: the copy differs")
        os.replace(tmp, dst)
        src.unlink()
        moved += 1
    if args.grids_only:                                      # while a run appends to the staged registry
        pass
    elif REG_STAGE.exists() and free_gib(ROOT) - REG_STAGE.stat().st_size / 2 ** 30 >= args.floor:
        reg = registry()
        REG_DISK.parent.mkdir(parents=True, exist_ok=True)
        tmp = REG_DISK.with_name(REG_DISK.name + ".part")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in reg.values()))
        os.replace(tmp, REG_DISK)
        REG_STAGE.unlink()
        print(f"registry: {len(reg)} lines -> {REG_DISK}")
    print(f"{now()} place: {moved} grids moved to {GRID_DISK}, {left} left staged (floor {args.floor} GiB; disk {free_gib(ROOT):.2f} GiB free)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["probe", "book", "run", "status", "place"])
    ap.add_argument("--day")
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--clock", nargs=2, default=["10:00:00", "10:02:00"])
    ap.add_argument("--start", default=sp.SPAN[0])
    ap.add_argument("--end", default=sp.SPAN[1])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--floor", type=float, default=FLOOR_GIB)
    ap.add_argument("--grids-only", action="store_true", help="place: leave the registry staged (a run is appending to it)")
    args = ap.parse_args()
    {"probe": probe, "book": book, "run": run, "status": status, "place": place}[args.command](args)


if __name__ == "__main__":
    main()
