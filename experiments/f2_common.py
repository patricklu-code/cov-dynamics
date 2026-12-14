"""Shared pieces of the f2 (mechanism and round-two models) experiments."""
from __future__ import annotations

from pathlib import Path

from experiments.f3_common import pop_jobs, write_json  # noqa: F401  (re-exported)
from spdcov.data import ROOT

OUT = ROOT / "results" / "f2_mechanism"
OUT_MODELS = ROOT / "results" / "f1_riemannian" / "round2"
CONFIGS = ("daily", "half", "w70", "six35")


def out_dir(part: str, config: str | None = None, root: Path = OUT) -> Path:
    p = root / part if config is None else root / part / config
    p.mkdir(parents=True, exist_ok=True)
    return p
