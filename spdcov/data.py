"""Load the return panel and build series of realized covariance matrices."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spdcov.rcov import realized_cov, shrink_to_diagonal

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "panel" / "bars_1m.npz"            # development panel: 463 days, 2024-11 to 2026-11
PANEL_V2 = ROOT / "data" / "panel" / "bars_1m_v2.npz"      # same period with the roll fix: 494 days
PANEL_HOLD = ROOT / "data" / "panel" / "bars_1m_hold.npz"  # 2022-11 to 2024-11, used for the final run only
PANEL_ALL = ROOT / "data" / "panel" / "bars_1m_all.npz"    # holdout followed by v2: 2022-11 to 2026-11 (descriptive work only)
PANEL_PRE = ROOT / "data" / "panel" / "bars_1m_pre.npz"      # 2021-02 to 2022-10, 18 roots: test period of round three
PANEL_PRE17 = ROOT / "data" / "panel" / "bars_1m_pre17.npz"  # 2020-11 to 2022-10 without ETH (17 roots)
PANELS = {"": PANEL, "v2_": PANEL_V2, "hold_": PANEL_HOLD, "all_": PANEL_ALL, "pre_": PANEL_PRE, "pre17_": PANEL_PRE17}
WIDE_PREFIXES = ("wide_", "hold_wide_", "pre_wide_")       # the wider universe; served by spdcov.wide
# Tick tables. The environment variable SPDCOV_TICK_PERIOD names the period; each period has its own panel (days,
# session and the contract of each day), its own folder data/ticks/<period>/ and its own prefix of the series names
# (`tick_*`, `hold_tick_*`, `pre_tick_*`, `pre17_tick_*`). pipeline.ticks, spdcov.rk and experiments.t_common read this.
TICK_PERIODS = {"": ("", PANEL_V2), "hold": ("hold_", PANEL_HOLD), "pre": ("pre_", PANEL_PRE), "pre17": ("pre17_", PANEL_PRE17)}


def tick_period(period: str | None = None) -> tuple[str, str, Path, Path]:
    """(period, prefix of the series names, panel file, folder of the tick tables) for SPDCOV_TICK_PERIOD."""
    import os
    period = os.environ.get("SPDCOV_TICK_PERIOD", "") if period is None else period
    if period not in TICK_PERIODS:
        raise SystemExit(f"SPDCOV_TICK_PERIOD must be one of {sorted(TICK_PERIODS)}")
    prefix, panel = TICK_PERIODS[period]
    return period, prefix, panel, ROOT / "data" / "ticks" / period

GROUPS = {
    "crypto": ["BTC", "ETH"], "fx": ["6E", "6J", "6B", "6A", "6C"], "energy": ["CL", "NG"],
    "metals": ["GC", "SI", "HG"], "grains": ["ZC", "ZS", "ZW"], "equity": ["ES", "NQ", "RTY"],
}
SIX = ["BTC", "6E", "CL", "GC", "ZC", "ES"]  # one liquid contract per group


@dataclass
class Panel:
    ret: np.ndarray      # (days, minutes, assets) one-minute log returns
    dates: np.ndarray    # (days,) datetime64[D]
    roots: list[str]
    minutes: np.ndarray  # (minutes,) minute of day (Chicago) at the end of each step

    def select(self, roots: list[str]) -> "Panel":
        idx = [self.roots.index(r) for r in roots]
        return Panel(self.ret[:, :, idx], self.dates, list(roots), self.minutes)


@dataclass
class CovSeries:
    """Realized covariance matrices in time order.

    cov[t] is the matrix of window slot[t] (0 = first window of the session) on day day[t]
    (an index into dates). Consecutive entries are consecutive windows; the step from the last
    window of a day to the first window of the next day crosses the overnight gap.
    """
    cov: np.ndarray    # (T, n, n)
    day: np.ndarray    # (T,)
    slot: np.ndarray   # (T,)
    dates: np.ndarray  # (days,)
    roots: list[str]
    window: int        # window length in minutes
    step: int          # return horizon in minutes (tick-based series: in seconds, see `label`)
    shrink: float
    label: str | None = None  # set for series loaded from data/cov (tick-based estimators)

    def __len__(self) -> int:
        return len(self.cov)

    @property
    def per_day(self) -> int:
        return int(self.slot.max()) + 1

    @property
    def name(self) -> str:
        if self.label is not None:
            return self.label
        return f"w{self.window}_r{self.step}_n{len(self.roots)}" + (f"_s{self.shrink:g}" if self.shrink else "")


def load_panel(path: Path | str = PANEL) -> Panel:
    z = np.load(path)
    return Panel(z["ret"], z["dates"], [str(r) for r in z["roots"]], z["minutes"])


def cov_series(panel: Panel, window: int, step: int = 1, shrink: float = 0.0, check_spd: bool = True) -> CovSeries:
    """Realized covariance on non-overlapping windows of `window` minutes from `step`-minute returns.

    shrink > 0 replaces each matrix C by (1 - shrink) C + shrink diag(C).
    With check_spd the function raises if any matrix is numerically singular.
    """
    c = realized_cov(panel.ret, window, step)
    if shrink:
        c = shrink_to_diagonal(c, shrink)
    days, k, n, _ = c.shape
    cov = c.reshape(days * k, n, n)
    if check_spd:
        w = np.linalg.eigvalsh(cov)
        bad = int((w[:, 0] <= 1e-12 * w[:, -1]).sum())
        if bad:
            raise ValueError(f"{bad} of {len(cov)} matrices are singular (window {window}, step {step}, shrink {shrink})")
    return CovSeries(cov, np.repeat(np.arange(days), k), np.tile(np.arange(k), days), panel.dates, panel.roots, window, step, shrink)


CONFIGS = {
    "daily": dict(roots=None, window=280, step=1, shrink=0.0),
    "half": dict(roots=None, window=140, step=1, shrink=0.0),
    "w70": dict(roots=None, window=70, step=1, shrink=0.05),
    "six35": dict(roots=SIX, window=35, step=1, shrink=0.05),
}


TICK_CONFIGS = ["tick_daily", "tick_half", "tick_w70", "tick_six35", "tick_w35", "tick_w15", "tick_six15"]


def load_tick_series(name: str) -> CovSeries:
    """A tick-based series from data/cov/<name>.npz (subsampled mid-quote returns; written by
    experiments.t04_series). Same layout as the bar-based series and the same days as the panel."""
    z = np.load(ROOT / "data" / "cov" / f"{name}.npz")
    return CovSeries(z["cov"], z["day"], z["slot"], z["dates"], [str(r) for r in z["roots"]], int(z["window"]),
                     float(z["step"]), float(z["shrink"]), label=name)


def split_name(name: str) -> tuple[str, str]:
    """`v2_w70` -> ("v2_", "w70"); `w70` -> ("", "w70"). The prefix names the panel (see PANELS)."""
    for prefix in ("v2_", "hold_", "all_", "pre17_", "pre_"):
        if name.startswith(prefix):
            return prefix, name[len(prefix):]
    return "", name


def panel_for(name: str) -> Panel:
    """The one-minute return panel behind a configuration name. The `tick_*` series cover the days of the v2
    panel and `hold_tick_*` those of the holdout panel."""
    if name.startswith(WIDE_PREFIXES):
        from spdcov import wide
        return wide.panel(name)
    prefix, base = split_name(name)
    if base.startswith("tick_") and prefix == "":
        prefix = "v2_"
    return load_panel(PANELS[prefix])


def standard_series(name: str, panel: Panel | None = None) -> CovSeries:
    """One of the named configurations shared by all experiments.

    `daily`, `half`, `w70`, `six35` on the development panel; the same with the prefix `v2_` (rebuilt panel) or
    `hold_` (the holdout period); `tick_*` and `hold_tick_*` for the tick-based series. `pre_`, `pre17_`: the
    test period of round three. `wide_*`, `hold_wide_*`, `pre_wide_*`: the wider universe (spdcov.wide)."""
    if name.startswith(WIDE_PREFIXES):
        from spdcov import wide
        return wide.series(name)
    prefix, base = split_name(name)
    if base.startswith("tick_"):
        return load_tick_series(name)
    cfg = CONFIGS[base]
    panel = panel_for(name) if panel is None else panel
    if cfg["roots"] is not None:
        panel = panel.select(cfg["roots"])
    s = cov_series(panel, cfg["window"], cfg["step"], cfg["shrink"])
    if prefix:
        s.label = name
    return s


def standard_folds(series: CovSeries):
    """The walk-forward folds shared by all experiments: 200 training days, then 20-day test blocks."""
    from spdcov.evaluate import walk_forward
    return walk_forward(series, first_train_days=200, test_days=20)


def forecast_path(config: str, model: str) -> Path:
    """results/forecasts/<config>/<model>.npz, holding F (T, n, n) aligned with the series (NaN where no
    forecast was made). A JSON file with the same stem describes the model."""
    return ROOT / "results" / "forecasts" / config / f"{model}.npz"


def save_forecast(config: str, model: str, f: np.ndarray, meta: dict) -> Path:
    import json
    path = forecast_path(config, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, F=f)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    return path
