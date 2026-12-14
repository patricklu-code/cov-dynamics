"""Shared pieces of the f3 (parallel transport) experiments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spdcov import airm
from spdcov.data import ROOT

OUT = ROOT / "results" / "f3_transport"
CONFIGS = ("daily", "half", "w70", "six35")
BINS = (("0-50%", 0.0, 0.5), ("50-80%", 0.5, 0.8), ("80-95%", 0.8, 0.95), ("95-100%", 0.95, 1.0))


def out_dir(part: str, config: str | None = None) -> Path:
    p = OUT / part if config is None else OUT / part / config
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)
    path.write_text(json.dumps(obj, indent=1, default=default))


def pop_jobs(argv: list[str], default: int = 8) -> tuple[list[str], int]:
    if "--jobs" in argv:
        i = argv.index("--jobs")
        return argv[:i] + argv[i + 2:], int(argv[i + 1])
    return argv, default


def dist_from_train_mean(cov: np.ndarray, folds) -> np.ndarray:
    """For every test index t: affine-invariant distance of cov[t-1] (the last matrix before the target) from
    the Frechet mean of the fold's training matrices."""
    out = []
    for f in folds:
        m = airm.frechet_mean(cov[f.train])
        out.append(airm.dist(m, cov[f.test - 1]))
    return np.concatenate(out)


def quantile_bins(d: np.ndarray) -> dict:
    """Masks over the test observations for the classes of BINS (quantiles of d over all test observations)."""
    out = {}
    for name, lo, hi in BINS:
        a, b = np.quantile(d, lo), np.quantile(d, hi)
        out[name] = (d >= a) & ((d < b) if hi < 1 else (d <= b))
    return out
