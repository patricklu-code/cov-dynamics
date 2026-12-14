"""Shared pieces of the round-three robust-filter experiments (r3_rob_*): series (with copper removed), reference
forecasts, per-observation losses, comparisons with intervals.

Names. Development: the `v2_*` bar series and the `tick_*` series. `nohg@<name>`: the same series with copper (HG)
removed from every matrix (17 assets). Validation: `hold_*`, `hold_tick_*` (only r3_rob_hold.py loads them).
Test names (`pre*`) are refused here: only the frozen script may load them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spdcov import evaluate as ev
from spdcov.data import CovSeries, forecast_path, panel_for, standard_folds, standard_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "r3_robust"
DEV_BARS = ["v2_daily", "v2_half", "v2_w70", "v2_six35"]
DEV_TICKS = ["tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15", "tick_six35", "tick_six15"]
DEV = DEV_BARS + DEV_TICKS
DEV18 = ["v2_daily", "v2_half", "v2_w70", "tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15"]
NOHG = ["nohg@" + c for c in DEV18]
HOLD = ["hold_daily", "hold_half", "hold_w70", "hold_six35", "hold_tick_daily", "hold_tick_half", "hold_tick_w70", "hold_tick_w35",
        "hold_tick_w15", "hold_tick_six35", "hold_tick_six15"]
REFS = ["base_har_arith", "base_har_geocorr", "base_har_wins99", "fin_riem_ar_xs", "base_ewma", "fin_le_kf_xs", "ae_final_tpca"]
MAIN_REFS = ["base_har_arith", "base_har_wins99", "base_har_geocorr", "fin_riem_ar_xs"]
SEED = 0


def base_name(name: str) -> str:
    return name.split("@", 1)[1] if "@" in name else name


def check_allowed(name: str, allow_hold: bool = False) -> None:
    b = base_name(name)
    if b.startswith("pre"):
        raise SystemExit(f"{name}: a test name; only experiments/r3_rob_final.py may load it")
    if b.startswith("hold") and not allow_hold:
        raise SystemExit(f"{name}: a validation name; only experiments/r3_rob_hold.py may load it")


def drop_assets(s: CovSeries, drop: list[str], label: str) -> CovSeries:
    keep = [i for i, r in enumerate(s.roots) if r not in drop]
    if len(keep) == len(s.roots):
        raise ValueError(f"{label}: none of {drop} in the series")
    cov = s.cov[:, keep][:, :, keep]
    return CovSeries(cov, s.day, s.slot, s.dates, [s.roots[i] for i in keep], s.window, s.step, s.shrink, label=label)


def get_series(name: str, allow_hold: bool = False) -> CovSeries:
    check_allowed(name, allow_hold)
    if name.startswith("nohg@"):
        return drop_assets(standard_series(base_name(name)), ["HG"], name)
    return standard_series(name)


def get_panel(name: str):
    p = panel_for(base_name(name))
    if name.startswith("nohg@"):
        p = p.select([r for r in p.roots if r != "HG"])
    return p


def ref_path(name: str, model: str) -> Path:
    if "@" in name:
        return OUT / "nohg" / "forecasts" / name.replace("@", "_") / f"{model}.npz"
    return forecast_path(name, model)


def load_ref(name: str, model: str, idx: np.ndarray) -> np.ndarray | None:
    p = ref_path(name, model)
    if not p.exists():
        return None
    with np.load(p) as z:
        f = z["F"][idx]
    if not np.isfinite(f).all():
        return None
    return f


def losses(f: np.ndarray, c: np.ndarray) -> dict:
    return {"qlike": ev.loss_qlike(f, c), "frobenius": ev.loss_frobenius(f, c)}


def ref_losses(name: str, series: CovSeries, idx: np.ndarray, models=REFS) -> dict:
    out = {}
    for m in models:
        f = load_ref(name, m, idx)
        if f is not None:
            out[m] = losses(f, series.cov[idx])
    return out


# ---------------------------------------------------------------------------------------------- comparisons

def boot_index(t: int, block: int, n_boot: int = 2000, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t / block))
    starts = rng.integers(0, t, (n_boot, n_blocks))
    return ((starts[:, :, None] + np.arange(block)[None, None]) % t).reshape(n_boot, -1)[:, :t]


def compare(a: np.ndarray, b: np.ndarray, bi: np.ndarray, fold_pos: list[np.ndarray]) -> dict:
    """A against B from per-window losses: ratio of means - 1, its 95% circular-block-bootstrap interval (the ratio
    of the bootstrap means), Diebold-Mariano (Newey-West, small-sample correction), folds in which A is better."""
    ma = np.concatenate([a[bi[i:i + 200]].mean(1) for i in range(0, len(bi), 200)])
    mb = np.concatenate([b[bi[i:i + 200]].mean(1) for i in range(0, len(bi), 200)])
    lo, hi = np.quantile(ma / mb - 1.0, [0.025, 0.975])
    dm = ev.diebold_mariano(a, b)
    return {"loss_A": float(a.mean()), "loss_B": float(b.mean()), "rel": float(a.mean() / b.mean() - 1.0), "lo": float(lo), "hi": float(hi),
            "dm": float(dm["stat"]), "p": float(dm["p"]), "wins": int(sum(a[p].mean() < b[p].mean() for p in fold_pos)), "folds": len(fold_pos)}


def fold_positions(folds, idx: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(np.isin(idx, f.test)) for f in folds]


def pooled(rel_by_config_fold: np.ndarray, n_boot: int = 5000, seed: int = SEED) -> dict:
    """Pooled relative difference over configurations and folds. Input (configs, folds): (mean loss of A in the
    fold - mean loss of B in the fold) / mean loss of B over the configuration. The folds are the same calendar
    blocks in every configuration, so the bootstrap resamples folds (columns), keeping the configurations of a fold
    together. NaN cells (a configuration with fewer folds) are ignored."""
    x = np.asarray(rel_by_config_fold, float)
    rng = np.random.default_rng(seed)
    f = x.shape[1]
    pick = rng.integers(0, f, (n_boot, f))
    means = np.array([np.nanmean(np.nanmean(x[:, p], axis=1)) for p in pick])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(np.nanmean(np.nanmean(x, axis=1))), "lo": float(lo), "hi": float(hi)}


def fold_rel(a: np.ndarray, b: np.ndarray, fold_pos: list[np.ndarray]) -> np.ndarray:
    return np.array([(a[p].mean() - b[p].mean()) / b.mean() for p in fold_pos])


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)
    path.write_text(json.dumps(obj, indent=1, default=default))


def setup(name: str, allow_hold: bool = False):
    """(series, folds, test index)."""
    s = get_series(name, allow_hold)
    folds = standard_folds(s)
    return s, folds, ev.test_index(folds)
