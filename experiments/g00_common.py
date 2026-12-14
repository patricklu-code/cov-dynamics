"""Shared helpers of the geometry experiments (g01 ... g06): output folders, loading, pair sets, reports."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spdcov import diagnostics as dg
from spdcov.data import CONFIGS, GROUPS, cov_series, load_panel, panel_for, standard_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "g_geometry"
STANDARD = ["daily", "half", "w70", "six35"]
# The data family the experiments g01 ... g06 run on, set by the environment variable G_FAMILY:
#   ""         the development panel (463 days), output in results/g_geometry/<experiment>/
#   v2, hold, all   the rebuilt panel, the holdout period, the four years; output in <experiment>__<family>/
#   tick, hold_tick the tick-based series; there are no bar returns behind them, so everything that needs the
#                   split halves of a window is reported as NaN (g03, g04, g06 only)
# Inside an experiment the configurations keep their base names (daily, half, w70, six35).
FAMILY = os.environ.get("G_FAMILY", "")
FAMILIES = {"": "", "v2": "v2_", "hold": "hold_", "all": "all_", "tick": "tick_", "hold_tick": "hold_tick_"}
TICK = FAMILY in ("tick", "hold_tick")
JOBS = int(os.environ.get("G_JOBS", "8"))  # processes for pairwise distance matrices
GROUP_OF = {r: g for g, rs in GROUPS.items() for r in rs}
SEED = 20261128

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})


def full_name(base: str, family: str | None = None) -> str:
    """`w70` -> `hold_w70` for the family `hold` (the current family by default)."""
    return FAMILIES[FAMILY if family is None else family] + base


def family_panel():
    """The one-minute return panel of the current family (for the tick families: the bar panel of the same days)."""
    return load_panel() if FAMILY == "" else panel_for(full_name("daily"))


def outdir(name: str) -> Path:
    p = OUT / (name if FAMILY == "" else f"{name}__{FAMILY}")
    p.mkdir(parents=True, exist_ok=True)
    return p


class Report:
    """Collects the printed report of an experiment and writes it next to the numbers."""

    def __init__(self, folder: Path):
        self.folder, self.lines = folder, []

    def __call__(self, text: str = "") -> None:
        print(text, flush=True)
        self.lines.append(text)

    def table(self, header: list[str], rows: list[list], fmt: str = "{:.3f}") -> None:
        cells = [[c if isinstance(c, str) else fmt.format(c) for c in row] for row in rows]
        width = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(header)]
        self("  ".join(h.ljust(w) for h, w in zip(header, width)))
        for r in cells:
            self("  ".join(c.ljust(w) for c, w in zip(r, width)))

    def save(self) -> None:
        (self.folder / "report.txt").write_text("\n".join(self.lines) + "\n")


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, (np.datetime64,)):
        return str(o)
    return o


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(_plain(obj), indent=1))


def load_config(name: str, panel=None):
    """A standard configuration of the current family: (series, window returns (days, k, m, n), panel restricted
    to its assets). `panel` is the family's panel (family_panel()). For the tick families the last two are None."""
    if TICK:
        return standard_series(full_name(name)), None, None
    cfg = CONFIGS[name]
    panel = family_panel() if panel is None else panel
    p = panel.select(cfg["roots"]) if cfg["roots"] is not None else panel
    series = cov_series(p, cfg["window"], cfg["step"], cfg["shrink"])
    return series, dg.window_returns(p.ret, cfg["window"]), p


def pair_sets(series, rng: np.random.Generator, n_random: int = 20000) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Index pairs: consecutive windows (all, inside a day, across the night), the same slot on the next day,
    and random pairs."""
    t = len(series)
    k = series.per_day
    i = np.arange(t - 1)
    same_day = series.day[i] == series.day[i + 1]
    out = {"consecutive": (i, i + 1)}
    if k > 1:
        out["intraday"] = (i[same_day], i[same_day] + 1)
        out["overnight"] = (i[~same_day], i[~same_day] + 1)
    j = np.arange(t - k)
    out["next_day_same_slot"] = (j, j + k)
    a = rng.integers(0, t, n_random)
    b = rng.integers(0, t, n_random)
    keep = a != b
    out["random"] = (a[keep], b[keep])
    return out


def noise_d2_full(series, wr: np.ndarray, rng: np.random.Generator, n_pairs: int = 20000, fn=dg.d2_parts) -> dict[str, float]:
    """Measurement noise in the squared distance between two full-window matrices, by the additive odd/even
    split-half estimate of g01 on random pairs: observed - (halves of different windows - halves of one window).
    Half of it is the noise variance of one matrix (to first order). NaN when there are no bar returns (wr None)."""
    if wr is None:
        return {"airm": float("nan"), "level": float("nan"), "shape": float("nan")}
    t, m, n = len(series), series.window, len(series.roots)
    a, b = dg.split_half(wr.reshape(t, m, n), "oddeven", None, series.shrink)
    ok = np.flatnonzero(dg.spd_mask(a) & dg.spd_mask(b))
    i, j = rng.choice(ok, n_pairs), rng.choice(ok, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    obs = fn(series.cov[i], series.cov[j])
    cross = dg.split_half_cross(a, b, i, j, fn)
    noise = fn(a[ok], b[ok])
    return {k: float(obs[k].mean() - (cross[k].mean() - noise[k].mean())) for k in obs}


def savefig(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
