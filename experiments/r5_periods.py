"""r5_periods: the three earlier bar-only periods of amendment A18, made known to the frozen modules at run time.

    g1   2014-11-01 to 2016-10-31   (request 2014-11-01 .. 2016-11-01)   data/panel/bars_1m_g1.npz
    g2   2012-11-01 to 2014-10-31   (request 2012-11-01 .. 2014-11-01)   data/panel/bars_1m_g2.npz
    g3   2010-11-01 to 2012-10-31   (request 2010-11-01 .. 2012-11-01)   data/panel/bars_1m_g3.npz

No frozen file is edited and nothing is computed here. Use:

    from experiments import r5_periods
    r5_periods.register()
    from spdcov.data import standard_series
    s = standard_series("g1_half")          # also g1_w70, g1_daily, and the same for g2, g3; f1_*, f2_* as before

`register()` (idempotent; call it in every process that loads a name)
  1. imports experiments.r4_data_build, the import by which the frozen scorer (experiments/r4_final.py, `load`)
     registers f1 and f2: they stay registered exactly as there;
  2. adds `g1_`, `g2_`, `g3_` to spdcov.data.PANELS;
  3. puts a function in front of spdcov.data.split_name that knows the three prefixes and passes every other name
     to the function that was there (the one of r4_data_build, then the frozen one).
standard_series, panel_for and the code that calls them look split_name and PANELS up in spdcov.data when they run,
so nothing else is needed for the bar names. There are no tick tables for these periods: nothing is added to
spdcov.data.TICK_PERIODS, and `g<k>_tick_*` names do not exist. `g<k>_six35` does not exist either (no bitcoin).

Worker processes. A process started fresh (joblib's default backend, a subprocess) has not run register(). Either
run the workers as forks of a process that has (`with joblib.parallel_config(backend="multiprocessing"):`, as
experiments/r4_data_build.py does for the tick tables), or call register() at the start of the task.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERIODS = {"g1": {"request": ("2014-11-01", "2016-11-01"), "days": ("2014-11-01", "2016-10-31")},
           "g2": {"request": ("2012-11-01", "2014-11-01"), "days": ("2012-11-01", "2014-10-31")},
           "g3": {"request": ("2010-11-01", "2012-11-01"), "days": ("2010-11-01", "2012-10-31")}}
BASES = ("half", "w70", "daily")                       # A18: 140 and 70 minutes primary, daily secondary
NAMES = tuple(f"{p}_{b}" for p in PERIODS for b in BASES)


def panel_path(period: str) -> Path:
    return ROOT / "data" / "panel" / f"bars_1m_{period}.npz"


def register() -> None:
    """Make the frozen modules know g1, g2, g3 (and f1, f2, through the import the frozen scorer uses)."""
    import experiments.r4_data_build  # noqa: F401  (registers f1, f2 with spdcov.data; nothing is run)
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

    split_name._r5 = True
    for attr in ("_r4",):                              # keep the mark of r4_data_build visible on the outer function
        if getattr(before, attr, False):
            setattr(split_name, attr, True)
    sd.split_name = split_name
