"""Shared helpers of the embedding / regime experiments (m01 ... m09): data loading, a cache of
distance matrices on the compute instance, plotting conventions and the list of checked market events."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spdcov import embed as em
from spdcov.data import GROUPS, CovSeries, load_panel, split_name, standard_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "m_embedding"
CACHE = Path(os.environ.get("SPDCOV_M_CACHE", "/tmp/spdcov_m_cache"))   # large arrays stay on the instance
BAR_CONFIGS = ("daily", "half", "w70", "six35")
# Every experiment loops over CONFIGS. `--configs=tick_daily,tick_w70 --tag=tick` on the command line of any
# experiment restricts the run to those series and writes to results/m_embedding/<experiment>_<tag>/, so that the
# bar-based results are not overwritten. The two values are passed to worker processes through the environment.
for _a in sys.argv[1:]:
    if _a.startswith("--configs="):
        os.environ["SPDCOV_M_CONFIGS"] = _a.split("=", 1)[1]
    elif _a.startswith("--tag="):
        os.environ["SPDCOV_M_TAG"] = _a.split("=", 1)[1]
CONFIGS = tuple(os.environ["SPDCOV_M_CONFIGS"].split(",")) if os.environ.get("SPDCOV_M_CONFIGS") else BAR_CONFIGS
TAG = os.environ.get("SPDCOV_M_TAG", "")
GEOMETRIES = em.GEOMETRIES
GEO_LABEL = {"airm": "affine-invariant", "logeuclid": "log-Euclidean", "euclid": "Euclidean"}
GEO_COLOR = {"airm": "#1f77b4", "logeuclid": "#2ca02c", "euclid": "#d62728"}
N_JOBS = int(os.environ.get("SPDCOV_M_NJOBS", "8"))    # worker processes per experiment (the brief allows 8)
SEED = 20261128

# Events. The dates were found in the data first (m02_events: highest level, farthest from the Frechet mean,
# largest step, largest single-asset variance ratio); the description was attributed afterwards. The 2025
# dates are widely reported events; the 2026 dates were looked up by web search on 2026-11-28 (Bloomberg,
# Reuters, Kitco, USDA WASDE, DTN reports of that day). sure=False: the date stands out in the data but the
# attribution was not verified. A date we expected to matter but that does not stand out at the daily level
# (the FOMC of 2024-12-18, whose statement comes 15 minutes before the session ends) is not listed.
EVENTS = {
    "2025-02-03": ("Canada/Mexico tariffs announced, then paused (6C)", True),
    "2025-04-04": ("tariff shock: China retaliates", True),
    "2025-04-07": ("tariff shock: peak equity volatility", True),
    "2025-04-09": ("tariff pause announced during the session", True),
    "2025-07-08": ("50% copper tariff announced (HG +10%)", True),
    "2025-07-30": ("refined copper exempted from the tariff (HG -20%)", True),
    "2026-01-12": ("USDA crop report raises corn yield (ZC -5%)", True),
    "2026-01-29": ("gold and silver fall from record highs within minutes", True),
    "2026-02-02": ("metals turmoil continues (SI); not checked day by day", False),
    "2026-03-09": ("oil reverses on Iran war de-escalation talk (CL)", True),
    "2026-10-09": ("USDA October report raises corn yield (ZC limit down)", True),
}


def out_dir(name: str) -> Path:
    p = OUT / (f"{name}_{TAG}" if TAG else name)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.datetime64, Path)):
        return str(o)
    return o


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(to_jsonable(obj), indent=1))


@dataclass
class Data:
    name: str
    series: CovSeries
    desc: dict            # scalar descriptors of every matrix
    date: np.ndarray      # (T,) datetime64[D] of every matrix
    weekday: np.ndarray   # (T,) 0 = Monday
    t_frac: np.ndarray    # (T,) position in the sample in [0, 1]

    @property
    def x(self) -> np.ndarray:
        return self.series.cov

    @property
    def n(self) -> int:
        return self.series.cov.shape[-1]

    @property
    def per_day(self) -> int:
        return self.series.per_day

    @property
    def n_days(self) -> int:
        return len(self.series.dates)

    def matrices(self, transform: str, fit: np.ndarray | None = None) -> np.ndarray:
        return em.transform(self.series.cov, self.series.slot, transform, fit)


_PANEL = None


def load(name: str) -> Data:
    global _PANEL
    if split_name(name)[0] or name.startswith("tick_"):
        s = standard_series(name)            # v2_, hold_, all_ and the tick series: the panel or file behind the name
    else:
        if _PANEL is None:
            _PANEL = load_panel()
        s = standard_series(name, _PANEL)
    date = s.dates[s.day].astype("datetime64[D]")
    weekday = ((date.astype("int64") + 3) % 7).astype(int)   # 1970-01-01 was a Thursday
    return Data(name, s, em.descriptors(s.cov, s.roots, GROUPS), date, weekday, np.arange(len(s)) / max(len(s) - 1, 1))


def distance(data: Data, transform: str, geometry: str, n_jobs: int = N_JOBS) -> np.ndarray:
    """Distance matrix of a standard configuration under a transform and a geometry, cached on disk under a
    key that includes a hash of the matrices (a rebuilt panel gives a new key)."""
    x = data.matrices(transform)
    key = hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]
    path = CACHE / f"{data.name}_{transform}_{geometry}_{key}.npy"
    if path.exists():
        return np.load(path)
    d = em.distance_matrix(x, geometry, n_jobs=n_jobs)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, d)
    os.replace(tmp, path)
    return d


def event_indices(data: Data) -> dict[str, np.ndarray]:
    """Indices of the matrices of each event day present in the sample."""
    out = {}
    for day in EVENTS:
        idx = np.flatnonzero(data.date == np.datetime64(day))
        if len(idx):
            out[day] = idx
    return out


# ------------------------------------------------------------------------------------------------ figures

def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
    return plt


def date_ticks(cbar, data: Data, n: int = 5) -> None:
    """Label a colour bar that encodes position in the sample with dates."""
    pos = np.linspace(0, 1, n)
    idx = np.round(pos * (len(data.date) - 1)).astype(int)
    cbar.set_ticks(pos)
    cbar.set_ticklabels([str(data.date[i])[:7] for i in idx])


COLOURINGS = {   # name -> (key into desc or special, colormap, colour bar label)
    "date": ("t_frac", "viridis", "date"),
    "slot": ("slot", "tab10", "slot of the day"),
    "level": ("level", "magma", "level (log det / n)"),
    "avg_corr": ("avg_corr", "coolwarm", "average correlation"),
    "eig1_share": ("eig1_share", "cividis", "variance share of first eigenvector"),
}


def colour_values(data: Data, name: str) -> np.ndarray:
    key = COLOURINGS[name][0]
    if key == "t_frac":
        return data.t_frac
    if key == "slot":
        return data.series.slot
    return data.desc[key]


def scatter(ax, y: np.ndarray, data: Data, colouring: str, s: float = 5.0, colorbar: bool = True, dims=(0, 1)):
    """One embedding coloured by one variable. Robust colour limits (2nd-98th percentile) for continuous ones."""
    import matplotlib.pyplot as plt
    v = colour_values(data, colouring)
    _, cmap, label = COLOURINGS[colouring]
    order = np.random.default_rng(0).permutation(len(y))       # so that no colour is systematically on top
    if colouring == "slot":
        k = data.per_day
        sc = ax.scatter(y[order, dims[0]], y[order, dims[1]], c=v[order], cmap=plt.get_cmap(cmap, max(k, 2)), vmin=-0.5,
                        vmax=max(k, 2) - 0.5, s=s, linewidths=0, alpha=0.8)
    else:
        lo, hi = (0, 1) if colouring == "date" else np.percentile(v, [2, 98])
        sc = ax.scatter(y[order, dims[0]], y[order, dims[1]], c=v[order], cmap=cmap, vmin=lo, vmax=hi, s=s, linewidths=0, alpha=0.8)
    if colorbar:
        cb = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(label)
        if colouring == "date":
            date_ticks(cb, data)
        elif colouring == "slot":
            cb.set_ticks(range(data.per_day))
        cb.outline.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    return sc


def mark_events(ax, y: np.ndarray, data: Data, dims=(0, 1), text: bool = True):
    """Circle the matrices of the event days and label them with the date."""
    for day, idx in event_indices(data).items():
        ax.scatter(y[idx, dims[0]], y[idx, dims[1]], s=22, facecolors="none", edgecolors="black", linewidths=0.6, zorder=5)
        if text:
            i = idx[0]
            ax.annotate(day[2:], (y[i, dims[0]], y[i, dims[1]]), fontsize=5.5, xytext=(3, 3), textcoords="offset points", zorder=6)
