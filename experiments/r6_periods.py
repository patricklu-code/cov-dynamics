"""r6_periods: the three periods of amendment A18 on repaired bars (amendment A19), made known to the frozen modules
at run time.

    h1   the dates of g1 (2014-11-01 to 2016-10-31)   data/panel/bars_1m_h1.npz
    h2   the dates of g2 (2012-11-01 to 2014-10-31)   data/panel/bars_1m_h2.npz
    h3   the dates of g3 (2010-11-01 to 2012-10-31)   data/panel/bars_1m_h3.npz

The panels are written by experiments/r6_data_build.py (the repair is described there and in
results/r5_data/FAULT.md). No frozen file is edited and nothing is computed here. Use:

    from experiments import r6_periods
    r6_periods.register()
    from spdcov.data import standard_series
    s = standard_series("h1_half")          # also h1_w70, h1_daily, and the same for h2, h3; g*, f1_*, f2_* as before

`register()` (idempotent; call it in every process that loads a name)
  1. calls experiments.r5_periods.register(): g1, g2, g3 and, through it, f1 and f2 stay registered exactly as there;
  2. adds `h1_`, `h2_`, `h3_` to spdcov.data.PANELS;
  3. puts a function in front of spdcov.data.split_name that knows the three prefixes and passes every other name
     to the function that was there.
There are no tick tables for these periods and no `h<k>_six35` (no bitcoin), as for g1, g2, g3.

Worker processes: as in experiments/r5_periods.py (forks of a process that has run register(), or register() at the
start of the task).
"""
from __future__ import annotations

from pathlib import Path

from experiments import r5_periods

ROOT = Path(__file__).resolve().parents[1]
SAME_DATES_AS = {"h1": "g1", "h2": "g2", "h3": "g3"}
PERIODS = {h: r5_periods.PERIODS[g] for h, g in SAME_DATES_AS.items()}
BASES = r5_periods.BASES
NAMES = tuple(f"{p}_{b}" for p in PERIODS for b in BASES)


def panel_path(period: str) -> Path:
    return ROOT / "data" / "panel" / f"bars_1m_{period}.npz"


def register() -> None:
    """Make the frozen modules know h1, h2, h3 (and g1, g2, g3, f1, f2 through r5_periods.register())."""
    r5_periods.register()
    from spdcov import data as sd
    for p in PERIODS:
        sd.PANELS[p + "_"] = panel_path(p)
    if all(sd.split_name(f"{p}_half") == (p + "_", "half") for p in PERIODS):
        return                                         # already in place (also when another wrapper sits in front)
    before = sd.split_name

    def split_name(name: str) -> tuple[str, str]:
        for p in PERIODS:
            if name.startswith(p + "_"):
                return p + "_", name[len(p) + 1:]
        return before(name)

    split_name._r6 = True
    sd.split_name = split_name
