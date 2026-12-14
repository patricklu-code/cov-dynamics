"""Shared pieces of the round-2 autoencoder experiments (a11 .. a14): half-sample matrices, task running.

Half-sample matrices. For every window of a standard series, two estimates of the same covariance from
complementary halves of the returns (alternate returns), each rescaled to the full window and treated
like the series itself (same shrinkage toward the diagonal):

    bar series   odd and even one-minute returns of the window (spdcov.diagnostics.split_half, the
                 construction validated in the geometry experiments)
    tick series  odd and even returns of the calendar grid at offset 0 (spdcov.rk.calendar_halves, stored
                 by experiments.t03_estimators in data/ticks/est), for the estimator of the series
                 (mid-quotes at 30 s for windows of 70 minutes and more, 15 s below). The delivered series
                 averages over all grid offsets, the halves cannot, so a half is noisier than "half the
                 data" suggests. A zero variance is set to the asset's smallest positive variance, as in
                 experiments.t04_series.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "a_autoencoder" / "round2"
EST_DIR = ROOT / "data" / "ticks" / "est"
MAX_JOBS = 8


def split(config: str) -> tuple[str, bool]:
    """'w70+slot' -> ('w70', True): chart by slot of the day."""
    return (config[:-5], True) if config.endswith("+slot") else (config, False)


def _fix_zero_variance(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero variances set to the asset's smallest positive variance; also the windows (days, k) without any."""
    v = np.diagonal(c, axis1=-2, axis2=-1)
    bad = v <= 0
    if not bad.any():
        return c, ~bad.any(-1)
    floor = np.where(v > 0, v, np.inf).min(axis=(0, 1))
    c = c.copy()
    i = np.arange(c.shape[-1])
    c[..., i, i] = np.where(bad, floor, v)
    return c, ~bad.any(-1)


def halves(name: str, series=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A, B, ok): A and B (T, n, n) aligned with standard_series(name).cov; ok (T,) is False for the windows in
    which an asset had no price change in one of the halves (its variance was replaced; such windows are left
    out of the noise2noise fits and scores)."""
    from spdcov import diagnostics as dg
    from spdcov.data import CONFIGS, panel_for, split_name, standard_series
    from spdcov.rcov import shrink_to_diagonal

    series = standard_series(name) if series is None else series
    prefix, base = split_name(name)            # "", "v2_" or "hold_" names the period; the estimates follow it
    if base.startswith("tick_"):
        est = "cal_mid_30s" if series.window >= 70 else "cal_mid_15s"
        panel = "six" if len(series.roots) == 6 else f"n{len(series.roots)}"     # n18; n17 for the pre17_ names
        sub = {"hold_": "hold", "pre_": "pre", "pre17_": "pre17"}.get(prefix)     # the period's folder of estimates
        est_dir = EST_DIR.parent / sub / "est" if sub else EST_DIR
        z = np.load(est_dir / f"{panel}_w{series.window}.npz")
        a, b = z[est + "_a"], z[est + "_b"]
    else:
        cfg = CONFIGS[base]
        panel = panel_for(name)
        if cfg["roots"] is not None:
            panel = panel.select(cfg["roots"])
        a, b = dg.split_half(dg.window_returns(panel.ret, cfg["window"]), "oddeven", None, 0.0)
    (a, ok_a), (b, ok_b) = _fix_zero_variance(a), _fix_zero_variance(b)
    if series.shrink:
        a, b = shrink_to_diagonal(a, series.shrink), shrink_to_diagonal(b, series.shrink)
    n = a.shape[-1]
    a, b, ok = a.reshape(-1, n, n), b.reshape(-1, n, n), (ok_a & ok_b).reshape(-1)
    assert a.shape == series.cov.shape, (a.shape, series.cov.shape)
    for m in (a, b):
        w = np.linalg.eigvalsh(m)
        assert (w[:, 0] > 1e-13 * w[:, -1]).all(), f"{name}: {(w[:, 0] <= 1e-13 * w[:, -1]).sum()} half-sample matrices are numerically singular"
    return a, b, ok


def airm_distances(w: np.ndarray) -> np.ndarray:
    """Symmetric AIRM distance matrix with a zero diagonal; above 4,000 matrices in row blocks."""
    from spdcov import airm
    n = len(w)
    if n <= 4000:
        d = airm.pairwise_dist(w)
        d = 0.5 * (d + d.T)
    else:
        d = np.zeros((n, n))
        for s in range(0, n, 256):
            blk = airm.pairwise_dist(w[s:s + 256], w[s:])
            d[s:s + 256, s:] = blk
        d = np.triu(d, 1)
        d = d + d.T
    np.fill_diagonal(d, 0.0)
    return d


def r2(pred: np.ndarray, target: np.ndarray) -> float:
    return float(1.0 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum())


def run_tasks(fn, tasks: list[tuple], jobs: int, parts: Path, force: bool = False) -> None:
    """Run fn(*task) for every task whose part file parts/<task joined by _>.json is missing; fn writes it."""
    from joblib import Parallel, delayed
    parts.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if force or not (parts / (part_name(t) + ".json")).exists()]
    print(f"{len(todo)} of {len(tasks)} tasks to run, {min(jobs, MAX_JOBS)} processes", flush=True)
    if todo:
        Parallel(n_jobs=min(jobs, MAX_JOBS, len(todo)))(delayed(fn)(*t) for t in todo)


def part_name(task: tuple) -> str:
    return "_".join(str(v) for v in task)


def write_part(parts: Path, task: tuple, obj: dict) -> None:
    parts.mkdir(parents=True, exist_ok=True)
    tmp = parts / (part_name(task) + ".tmp")
    tmp.write_text(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    tmp.rename(parts / (part_name(task) + ".json"))


def load_parts(parts: Path, key: str = "rows") -> list[dict]:
    out = []
    for p in sorted(parts.glob("*.json")):
        out += json.loads(p.read_text())[key]
    return out


class Clock:
    def __init__(self, label: str):
        self.label, self.t0 = label, time.time()

    def __call__(self, msg: str) -> None:
        print(f"  {self.label}: {msg} after {time.time() - self.t0:.0f} s", flush=True)

    @property
    def seconds(self) -> float:
        return round(time.time() - self.t0, 1)
