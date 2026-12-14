"""Shared pieces of the tick experiments (t01..t05): cached one-second grids, noise statistics, groups.

    python -m experiments.t_common [--rebuild trades quotes noise]   # caches in data/ticks/ (one-second grids, noise statistics)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from spdcov import rk
from spdcov.data import GROUPS, SIX

ROOT = Path(__file__).resolve().parents[1]
PERIOD = rk.PERIOD                             # "" first period, "hold" second, "pre" / "pre17" third (SPDCOV_TICK_PERIOD)
PREFIX = rk.PREFIX                             # prefix of the series names of the period: "", "hold_", "pre_", "pre17_"
OUT_FIRST = ROOT / "results" / "t_ticks"
OUT = OUT_FIRST / PERIOD                       # results/t_ticks/ or results/t_ticks/<period>/
TICKS_FIRST = ROOT / "data" / "ticks"
TICKS = rk.TICKS                               # data/ticks/ or data/ticks/<period>/
PANEL = rk.PANEL                               # bars_1m_v2.npz, bars_1m_hold.npz, bars_1m_pre.npz or bars_1m_pre17.npz
N_JOBS = int(os.environ.get("SPDCOV_JOBS", "8"))   # processes for the caches and the refresh-time estimators
WINDOWS = (280, 140, 70, 35, 15)
CAL_INTERVALS = (5, 10, 15, 30, 60)
GROUP_NAMES = list(GROUPS)


def roots_all() -> list[str]:
    return [str(r) for r in np.load(PANEL)["roots"]]


def group_of(roots: list[str]) -> np.ndarray:
    lookup = {r: g for g, (_, members) in enumerate(GROUPS.items()) for r in members}
    return np.array([lookup[r] for r in roots])


def _one_trade_grid(root: str) -> np.ndarray:
    return rk.trade_grid(rk.load_ticks([root]))[:, :, 0]


def trade_grid_cached(rebuild: bool = False) -> np.ndarray:
    """(days, 16801, assets) log last trade price at each second of the session, memory mapped."""
    path = TICKS / "grid_trades.npy"
    if rebuild or not path.exists():
        from joblib import Parallel, delayed
        cols = Parallel(n_jobs=N_JOBS)(delayed(_one_trade_grid)(r) for r in roots_all())
        np.save(path, np.stack(cols, axis=-1))
    return np.load(path, mmap_mode="r")


def quotes_available() -> bool:
    return all((TICKS / "quotes" / f"{r}.npz").exists() for r in roots_all())


def quote_grid_cached(rebuild: bool = False) -> np.ndarray:
    """(days, 16801, assets) log mid-quote at each second of the session, memory mapped."""
    path = TICKS / "grid_quotes.npy"
    if rebuild or not path.exists():
        grid, fresh = rk.quote_grid(roots_all())
        np.save(path, grid)
        np.save(TICKS / "grid_quotes_fresh.npy", fresh)
    return np.load(path, mmap_mode="r")


def noise_stats_cached(rebuild: bool = False) -> dict:
    path = TICKS / "noise_stats.npz"
    if rebuild or not path.exists():
        st = rk.noise_stats(rk.load_ticks(), trade_grid_cached())
        np.savez_compressed(path, **st)
    return dict(np.load(path))


def cols(roots: list[str]) -> list[int]:
    allr = roots_all()
    return [allr.index(r) for r in roots]


def save_json(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return path


def main() -> None:
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", nargs="*", default=[], choices=["trades", "quotes", "noise"], help="caches to rebuild")
    args = ap.parse_args()
    t0 = time.time()
    g = trade_grid_cached("trades" in args.rebuild)
    print(f"trade grid {g.shape}, NaN share {np.isnan(g).mean():.4f}, {time.time() - t0:.0f} s", flush=True)
    st = noise_stats_cached("noise" in args.rebuild or "trades" in args.rebuild)
    print("median trades per session:", dict(zip(roots_all(), np.median(st["trades"], 0).astype(int))), flush=True)
    if quotes_available():
        q = quote_grid_cached("quotes" in args.rebuild)
        print(f"quote grid {q.shape}, NaN share {np.isnan(q).mean():.4f}, {time.time() - t0:.0f} s", flush=True)
    else:
        print("quotes not consolidated yet")


if __name__ == "__main__":
    main()
