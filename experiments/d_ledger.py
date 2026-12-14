"""d_ledger: the request log of the sector option quotes (amendment A22; the driver stops at the limit `STOP_AT`).

One file, data/raw_sopt/ledger.csv, append-only, one line per event of a billed request:

    asked    written BEFORE the request is sent, with the quote of the identical request (the vendor's cost call) and
             the cumulative total including it
    done     the request delivered its records
    failed   the request raised; it is assumed billed (its `asked` line stays in the total)
    refused  the driver did not send the request: the total of the requests made plus this quote would pass `STOP_AT`

The total of requests made is the sum of the quotes of all `asked` lines: done, failed, and asked-but-never-closed
(a process that died in between) alike. A retry is a new `asked` line and counts again. Every read-check-append
runs under an exclusive lock on data/raw_sopt/ledger.lock, so parallel processes cannot pass the limit together.
No vendor call in this file.
"""
from __future__ import annotations

import contextlib
import csv
import fcntl
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_sopt"
LEDGER = RAW / "ledger.csv"
LOCK = RAW / "ledger.lock"
STOP_AT = 45.00
FIELDS = ["time", "request_id", "period", "day", "part", "attempt", "symbols", "symbols_sha1", "start", "end", "quote_usd",
          "cumulative_usd", "status", "records_quoted", "records", "note"]


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@contextlib.contextmanager
def locked():
    RAW.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    with LEDGER.open(newline="") as f:
        return list(csv.DictReader(f))


def made(rs: list[dict]) -> float:
    """Sum of the quotes of the requests made: every `asked` line."""
    return sum(float(r["quote_usd"]) for r in rs if r["status"] == "asked")


def _append(row: dict) -> None:
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
        f.flush()
        os.fsync(f.fileno())


def ask(period: str, day: str, part: int, n_symbols: int, sha1: str, start: str, end: str, quote: float, records_quoted: int,
        note: str = "") -> tuple[bool, str, float]:
    """Book a request before it is sent. Returns (allowed, request id, total of requests made after this line)."""
    if not (quote == quote and quote >= 0.0):
        raise ValueError(f"d_ledger: not a quote: {quote!r}")
    with locked():
        rs = rows()
        total = made(rs)
        attempt = 1 + sum(1 for r in rs if r["status"] == "asked" and r["period"] == period and r["day"] == day and int(r["part"]) == part)
        rid = f"{period}-{day}-p{part}-a{attempt}"
        row = dict(time=now(), request_id=rid, period=period, day=day, part=part, attempt=attempt, symbols=n_symbols, symbols_sha1=sha1,
                   start=start, end=end, quote_usd=f"{quote:.9f}", records_quoted=records_quoted, note=note)
        if total + quote > STOP_AT:
            _append(dict(row, status="refused", cumulative_usd=f"{total:.9f}"))
            return False, rid, total
        _append(dict(row, status="asked", cumulative_usd=f"{total + quote:.9f}"))
        return True, rid, total + quote


def close(rid: str, status: str, records: int | str = "", note: str = "") -> float:
    """The outcome of a booked request: `done` or `failed`. The total does not change (a failure is assumed billed)."""
    if status not in ("done", "failed"):
        raise ValueError(status)
    with locked():
        rs = rows()
        a = [r for r in rs if r["request_id"] == rid and r["status"] == "asked"]
        if len(a) != 1:
            raise RuntimeError(f"d_ledger: {len(a)} asked lines for {rid}")
        total = made(rs)
        _append(dict(a[0], time=now(), status=status, cumulative_usd=f"{total:.9f}", records=records, note=note))
        return total


def state() -> dict:
    rs = rows()
    by = {}
    for r in rs:
        by[r["status"]] = by.get(r["status"], 0) + 1
    closed = {r["request_id"] for r in rs if r["status"] in ("done", "failed")}
    return dict(made_usd=made(rs), lines=by, done={(r["period"], r["day"], int(r["part"])) for r in rs if r["status"] == "done"},
                failed_usd=sum(float(r["quote_usd"]) for r in rs if r["status"] == "failed"),
                open=[r["request_id"] for r in rs if r["status"] == "asked" and r["request_id"] not in closed])


if __name__ == "__main__":
    s = state()
    print(f"ledger: requests made ${s['made_usd']:.6f} (stop at ${STOP_AT:.2f}); lines {s['lines']}; failed ${s['failed_usd']:.6f}; "
          f"asked and not closed: {s['open']}")
