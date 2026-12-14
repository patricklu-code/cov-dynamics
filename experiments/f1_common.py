"""Shared pieces of the f1 (geometric forecasting) experiments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spdcov.data import ROOT
from spdcov.evaluate import diebold_mariano
from spdcov.riem_run import FAMILY_MODES, all_variants

OUT = ROOT / "results" / "f1_riemannian"
CONFIGS = ("daily", "half", "w70", "six35")
METRICS = ("frobenius", "qlike", "airm", "logeuclid", "gmv_var")
REFS = ("ref_persistence", "ref_ewma")
STEMS = ("ar", "ar_tf", "ar_slot", "ar_bc", "ar_vq", "ewma", "ewma_bc", "ewma_vq", "ewma_bcvq", "har", "har_tf", "har_bc", "har_vq", "har_bcvq")
FAMS = ("riem", "le", "euc")


def out_dir(config: str) -> Path:
    p = OUT / config
    p.mkdir(parents=True, exist_ok=True)
    return p


def dm_pairs(names: list[str], per_day: int) -> list[tuple[str, str]]:
    """The comparisons that are tested: (a, b), a negative statistic favours a."""
    var = all_variants(per_day)
    have = set(names)
    pairs = [(n, r) for n in names for r in REFS if n != r]
    for n in names:
        v = var[n]
        if v["mode"]:                                   # time-of-day variant against its base
            pairs.append((n, v["base"]))
        for suf in ("_bc", "_vq", "_bcvq", "_tf", "_slot", "_sw"):   # option against the plain model
            if v["mode"] == "" and n.endswith(suf) and n[: -len(suf)] in have:
                pairs.append((n, n[: -len(suf)]))
        if n.endswith("_bcvq") and n[:-2] in have:
            pairs.append((n, n[:-2]))
    for stem in STEMS:                                  # the three geometries, same model
        for mode in ("",) + tuple(sorted({m for ms in FAMILY_MODES.values() for m in ms})):
            suf = f"_{mode}" if mode else ""
            trio = [f"{f}_{stem}{suf}" for f in FAMS]
            pairs += [(a, b) for i, a in enumerate(trio) for b in trio[i + 1:] if a in have and b in have]
    modes = ("",) + tuple(sorted({m for ms in FAMILY_MODES.values() for m in ms}))
    for mode in modes:
        suf = f"_{mode}" if mode else ""
        for f in FAMS:                                  # level models against the step autoregression
            for a, b in (("ewma", "ar"), ("har", "ar"), ("ms", "ar"), ("msl", "ar"), ("ewma_bc", "ar_bc"), ("har_bc", "ar_bc"), ("ms_bc", "ar_bc")):
                pairs.append((f"{f}_{a}{suf}", f"{f}_{b}{suf}"))
        for a in ("riem_ar_bc", "riem_ewma_bc", "riem_har_bc", "riem_ms_bc", "le_ar_bc", "le_har_bc"):   # against the Euclidean smoother with the same options
            pairs.append((f"{a}{suf}", f"euc_ewma_bc{suf}"))
        for a in ("riem_ar", "riem_ewma", "riem_har", "riem_ms", "le_ar", "le_har"):
            pairs.append((f"{a}{suf}", f"euc_ewma{suf}"))
    pairs = [(a, b) for a, b in pairs if a in have and b in have]
    for a, b in (("riem_ms", "riem_ewma"), ("riem_ms", "riem_har"), ("riem_msl", "riem_ms"), ("riem_ms_bc", "riem_ewma_bc"),
                 ("riem_ms_bc", "riem_har_bc"), ("riem_har", "riem_ewma"), ("le_har", "le_ewma"), ("euc_har", "euc_ewma"),
                 ("riem_har_bc", "euc_har"), ("le_har_bc", "euc_har"), ("riem_ms_bc", "euc_har"), ("riem_ewma_bc", "euc_ewma")):
        if a in have and b in have:
            pairs.append((a, b))
    return list(dict.fromkeys(pairs))


def dm_rows(per_obs: dict, pairs) -> list[dict]:
    rows = []
    for a, b in pairs:
        for k in METRICS:
            d = diebold_mariano(per_obs[a][k], per_obs[b][k])
            rows.append({"a": a, "b": b, "loss": k, **d})
    return rows


def write_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)
    path.write_text(json.dumps(obj, indent=1, default=default))


def transforms(series) -> dict:
    """Fixed invertible matrices G for the equivariance experiment (S -> G S G').

    random:  Q1 diag(s) Q2 with singular values log-uniform in [1/2, 2] (condition number at most 4), seed 0
    rotate:  a random rotation, seed 1
    sumdiff: pairs of related assets replaced by their sum and difference
    units:   each asset divided by its typical volatility (square root of the mean realized variance over the
             first 200 days, which every fold's training set contains): a change of units
    """
    n = series.cov.shape[1]
    rng = np.random.default_rng(0)
    q1 = np.linalg.qr(rng.standard_normal((n, n)))[0]
    q2 = np.linalg.qr(rng.standard_normal((n, n)))[0]
    g_random = q1 @ np.diag(np.exp(rng.uniform(-np.log(2), np.log(2), n))) @ q2.T
    g_rot = np.linalg.qr(np.random.default_rng(1).standard_normal((n, n)))[0]
    g_sd = np.eye(n)
    pairs = [("ES", "NQ"), ("BTC", "ETH"), ("GC", "SI"), ("ZC", "ZS")] if n > 6 else [("BTC", "ES"), ("6E", "GC")]
    for a, b in pairs:
        i, j = series.roots.index(a), series.roots.index(b)
        g_sd[i, i], g_sd[i, j], g_sd[j, i], g_sd[j, j] = 1, 1, 1, -1
    first = series.day < 200
    g_units = np.diag(1 / np.sqrt(np.diag(series.cov[first].mean(0))))
    return {"random": g_random, "rotate": g_rot, "sumdiff": g_sd, "units": g_units}
