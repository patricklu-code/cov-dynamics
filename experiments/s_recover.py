"""s_recover: rebuilds the registry of the day requests from the files on the disk.

    py -m experiments.s_recover            # -> data/raw_eq/registry.jsonl (refuses when it exists)

The first registry file (1,992 day lines and 4 probe lines) was lost on 2026-11-30, with the grids not yet moved
to the disk. Kept: every grid in data/eq_grid/, the series and side files of s1..s3, the two run logs, the code.

What this writes. One line per day whose grid is on the disk, from two sources:
  - the run logs logs/s_download_run.log and logs/s_download_run2.log, which printed one line per finished day
    (UTC time, records received, records quoted by the vendor, size of the raw file in MB, size of the grid in kB,
    odd records, symbols not found, sum of quotes so far), and the two days asked again by hand after a vendor
    time-out, whose lines went to the terminal and are in results/s_sectors/PROGRESS.md (RETRIED below);
  - the grid itself: records in it (must equal the records of the log line, or no line is written and the day is
    requested again), records by fund, unit, odd records, bytes (must round to the kB of the log line), sha256.
Fields that cannot be recovered are marked, not invented: `raw_sha256` is null and `raw_bytes` is the logged MB
(`raw_bytes_exact` false). `quote_usd` is 0.0 on the evidence of the logs: every line ends with a sum of quotes of zero
and the code stops the whole run before a request whose quote is not exactly 0.0. `verified` is true because a
grid gets its final name only after it has reproduced every record of the raw file (s_download.do_day), and the
copy to the disk was checked by sha256. `query` is what s_download.query returns for the day (the same function).
Every such line carries `recovered: true`. Days with no grid on the disk get no line: `s_download run` asks for
them again (priced first) and writes complete lines.
"""
from __future__ import annotations

import json
import re

import numpy as np

from experiments import s_download as sdl
from experiments import s_periods as sp

LOGS = ("logs/s_download_run.log", "logs/s_download_run2.log")
LINE = re.compile(r"^(\S+Z) \d+/\d+ (\d{4}-\d\d-\d\d) records ([\d,]+) \(quoted ([\d,]+)\) raw ([\d.]+) MB grid (\d+) kB odd (\d+) not found (\[.*?\]) "
                  r"quotes so far \$([\d.]+)$")
# asked again by hand after "504 The remote gateway timed out"; printed to the terminal (PROGRESS.md, 08:39 and 17:10 UTC)
RETRIED = {"2020-08-14": ("2026-11-30T08:30:53Z", 190508, 194374, 4.1, 91), "2025-04-10": ("2026-11-30T09:22:23Z", 204844, 209626, 5.9, 208)}


def logged() -> dict:
    out = {}
    for name in LOGS:
        for k, line in enumerate((sp.ROOT / name).read_text().splitlines(), 1):
            m = LINE.match(line)
            if not m:
                continue
            at, day, rec, quoted, mb, kb, odd, nf, total = m.groups()
            if float(total) != 0.0:
                raise SystemExit(f"{name}:{k}: a sum of quotes that is not $0.00")
            if day in out:
                raise SystemExit(f"{day}: two log lines")
            out[day] = {"at": at, "records": int(rec.replace(",", "")), "records_quoted": int(quoted.replace(",", "")), "raw_mb": float(mb),
                        "grid_kb": int(kb), "odd": int(odd), "not_found": json.loads(nf.replace("'", '"')), "source": f"{name}:{k}"}
    for day, (at, rec, quoted, mb, kb) in RETRIED.items():
        if day in out:
            raise SystemExit(f"{day}: retried day also in a log")
        out[day] = {"at": at, "records": rec, "records_quoted": quoted, "raw_mb": mb, "grid_kb": kb, "odd": 0, "not_found": [],
                    "source": "terminal output of the single-day run; results/s_sectors/PROGRESS.md"}
    return out


def main() -> None:
    if sdl.REG_DISK.exists() or sdl.REG_STAGE.exists():
        raise SystemExit(f"{sdl.REG_DISK} or {sdl.REG_STAGE} exists: nothing written")
    log = logged()
    want = sp.trading_days()
    rows, no_grid, no_line, mismatch = [], [], [], []
    for day in want:
        p = sdl.GRID_DISK / day[:4] / f"{day}.npz"
        if not p.exists():
            no_grid.append(day)
            continue
        if day not in log:
            no_line.append(day)
            continue
        e = log[day]
        g = sdl.load_grid(p)
        n = len(sdl.grid_records(g)[0])
        size = p.stat().st_size
        per = np.bincount(np.nonzero(g["bid"] != sdl.NOREC)[0], minlength=len(sdl.SYMBOLS))
        ok = (n == e["records"] and f"{size / 1e3:.0f}" == str(e["grid_kb"]) and g["symbols"] == sdl.SYMBOLS and str(g["date"]) == day
              and int(g["t0_ns"]) == sp.utc_ns(day, sp.REQUEST[0]) and len(g["x_col"]) == e["odd"])
        if not ok:
            mismatch.append((day, n, e["records"], size, e["grid_kb"]))
            continue
        rows.append({"key": day, "kind": "day", "date": day, "query": sdl.query(day), "quote_usd": 0.0, "records_quoted": e["records_quoted"],
                     "records": n, "raw_bytes": int(round(e["raw_mb"] * 1e6)), "raw_bytes_exact": False, "raw_sha256": None, "at": e["at"],
                     "not_found": e["not_found"], "verified": True, "grid": f"eq_grid/{day[:4]}/{day}.npz", "grid_bytes": size,
                     "grid_sha256": sdl.sha256(p), "unit": int(g["unit"]), "odd_records": int(len(g["x_col"])),
                     "records_by_fund": {s: int(k) for s, k in zip(sdl.SYMBOLS, per)}, "raw_deleted": True, "recovered": True,
                     "recovered_from": e["source"], "recovered_at": sdl.now()})
    if mismatch:
        print(f"grid and log line disagree, no line written (the day is requested again): {mismatch}")
    sdl.REG_DISK.parent.mkdir(parents=True, exist_ok=True)
    sdl.REG_DISK.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{sdl.now()} trading days {len(want)}; log lines {len(log)}; grids on the disk {len(want) - len(no_grid)}; registry lines written {len(rows)}; "
          f"grid without a log line {no_line}; grid and log disagree {len(mismatch)}")
    print(f"days without a grid on the disk ({len(no_grid)}; all with a log line: {all(d in log for d in no_grid)}): {' '.join(no_grid)}")
    extra = sorted(p.name[:-4] for p in sdl.GRID_DISK.glob("2*/*.npz") if p.name[:-4] not in want)
    print(f"grid files that are not trading days of the calendar: {extra}")


if __name__ == "__main__":
    main()
