"""s_periods: the four periods of amendment A22 (sector funds), made known to the frozen modules at run time.

    s1   2018-11-01 to 2020-10-31   data/cov/s1_tick_w70.npz
    s2   2020-11-01 to 2022-10-31   data/cov/s2_tick_w70.npz
    s3   2022-11-01 to 2024-10-31   data/cov/s3_tick_w70.npz
    s4   2024-11-01 to 2026-10-31   data/cov/s4_tick_w70.npz

The series are written by experiments/s_build.py from the one-second grids of experiments/s_download.py
(results/s_sectors/PLAN.md, DATA.md). No frozen file is edited and nothing is computed here. Use:

    from experiments import s_periods
    s_periods.register()
    from spdcov.data import standard_series
    s = standard_series("s1_tick_w70")      # also s2_, s3_, s4_; f1_*, f2_* and every older name as before

`register()` (idempotent; call it in every process that loads a name)
  1. imports experiments.r4_data_build, the import by which the frozen scorer (experiments/r4_final.py, `load`)
     registers f1 and f2: they stay registered exactly as there;
  2. puts a function in front of spdcov.data.split_name that knows the four prefixes and passes every other name
     to the function that was there.
`standard_series("s<k>_tick_w70")` then reads data/cov/s<k>_tick_w70.npz through spdcov.data.load_tick_series.
There is no one-minute bar panel for these periods (only quotes were requested): nothing is added to
spdcov.data.PANELS or TICK_PERIODS, `panel_for("s1_...")` does not exist, and the only base name is `tick_w70`.

The frozen scorer. experiments/r4_final.py accepts a name only under a period of its table PREFIX, which is filled at
run time as experiments/r5_final.py does for g1..g3. `scorer_prefixes()` returns the entries to add:
    {"s1": ("s1_",), ..., "s4": ("s4_",), "s": ("s1_", "s2_", "s3_", "s4_")}
With the period `s` the four series go into one call, so the scorer's tables are pooled over the four periods
(results/s_sectors/DATA.md, "How to point the scorer").

Worker processes: as in experiments/r5_periods.py (forks of a process that has run register(), or register() at the
start of the task).

Also here, because the download and the build share them: the funds, the calendar of the exchange and the session.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SECTORS = ["XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC"]   # the order of A22
INDEX = "SPY"
FUNDS = SECTORS + [INDEX]                                  # SPY is the twelfth asset of the side files
PERIODS = {"s1": ("2018-11-01", "2020-10-31"), "s2": ("2020-11-01", "2022-10-31"),
           "s3": ("2022-11-01", "2024-10-31"), "s4": ("2024-11-01", "2026-10-31")}
BASES = ("tick_w70",)
NAMES = tuple(f"{p}_{b}" for p in PERIODS for b in BASES)
SPAN = ("2018-11-01", "2026-10-31")
TZ = "America/New_York"
REQUEST = ("09:29:00", "14:16:00")                         # New York; the request of one day, end exclusive
SESSION = ("09:35:00", "14:15:00")                         # = 08:35 to 13:15 Chicago (pipeline.ticks.SESSION_START)

# NYSE full-day closures on weekdays, 2018-11-01 to 2026-10-31 (written from the exchange calendar, from memory;
# checked against the data by experiments/s_build.py: a requested day without records is reported).
HOLIDAYS = """
2018-11-22 2018-12-05 2018-12-25
2019-01-01 2019-01-21 2019-02-18 2019-04-19 2019-05-27 2019-07-04 2019-09-02 2019-11-28 2019-12-25
2020-01-01 2020-01-20 2020-02-17 2020-04-10 2020-05-25 2020-07-03 2020-09-07 2020-11-26 2020-12-25
2021-01-01 2021-01-18 2021-02-15 2021-04-02 2021-05-31 2021-07-05 2021-09-06 2021-11-25 2021-12-24
2022-01-17 2022-02-21 2022-04-15 2022-05-30 2022-06-20 2022-07-04 2022-09-05 2022-11-24 2022-12-26
2023-01-02 2023-01-16 2023-02-20 2023-04-07 2023-05-29 2023-06-19 2023-07-04 2023-09-04 2023-11-23 2023-12-25
2024-01-01 2024-01-15 2024-02-19 2024-03-29 2024-05-27 2024-06-19 2024-07-04 2024-09-02 2024-11-28 2024-12-25
2025-01-01 2025-01-09 2025-01-20 2025-02-17 2025-04-18 2025-05-26 2025-06-19 2025-07-04 2025-09-01 2025-11-27 2025-12-25
2026-01-01 2026-01-19 2026-02-16 2026-04-03 2026-05-25 2026-06-19 2026-07-03 2026-09-07
""".split()
# Early closes at 13:00 (left out of the series; not requested).
EARLY_CLOSES = """
2018-11-23 2018-12-24 2019-07-03 2019-11-29 2019-12-24 2020-11-27 2020-12-24 2021-11-26 2022-11-25
2023-07-03 2023-11-24 2024-07-03 2024-11-29 2024-12-24 2025-07-03 2025-11-28 2025-12-24
""".split()
# Market-wide circuit breakers (15-minute halts): the days of the exception of PLAN.md section 3.
HALT_DAYS = ("2020-03-09", "2020-03-12", "2020-03-16", "2020-03-18")


def weekdays(start: str, end: str) -> list[str]:
    """Monday to Friday from start to end, both inclusive."""
    d = np.arange(np.datetime64(start), np.datetime64(end) + 1)
    return [str(x) for x in d[np.is_busday(d)]]


def trading_days(start: str = SPAN[0], end: str = SPAN[1], early: bool = False) -> list[str]:
    """Weekdays less the holidays and, unless `early`, less the early closes."""
    out = set(HOLIDAYS) | (set() if early else set(EARLY_CLOSES))
    return [d for d in weekdays(start, end) if d not in out]


def period_of(day: str) -> str | None:
    for p, (a, b) in PERIODS.items():
        if a <= day <= b:
            return p
    return None


def utc_ns(day: str, clock: str) -> int:
    """UTC nanosecond of a New York wall-clock time on a day."""
    import pandas as pd
    return int(pd.Timestamp(f"{day} {clock}").tz_localize(TZ).tz_convert("UTC").tz_localize(None).as_unit("ns").value)


def scorer_prefixes() -> dict:
    """The entries for experiments.r4_final.PREFIX (added at run time by a wrapper, as experiments/r5_final.py does)."""
    out = {p: (p + "_",) for p in PERIODS}
    out["s"] = tuple(p + "_" for p in PERIODS)
    return out


def register() -> None:
    """Make the frozen modules know s1..s4 (and f1, f2, through the import the frozen scorer uses)."""
    import experiments.r4_data_build  # noqa: F401  (registers f1, f2 with spdcov.data; nothing is run)
    from spdcov import data as sd
    if all(sd.split_name(f"{p}_tick_w70") == (p + "_", "tick_w70") for p in PERIODS):
        return                                         # already in place (also when another wrapper sits in front)
    before = sd.split_name

    def split_name(name: str) -> tuple[str, str]:
        for p in PERIODS:
            if name.startswith(p + "_"):
                return p + "_", name[len(p) + 1:]
        return before(name)

    split_name._s = True
    for attr in ("_r4", "_r5", "_r6"):                 # keep the marks of the earlier wrappers visible on the outer function
        if getattr(before, attr, False):
            setattr(split_name, attr, True)
    sd.split_name = split_name
