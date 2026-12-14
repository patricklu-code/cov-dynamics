"""The list of model variants of the geometric forecasting experiments and a parallel runner.

A variant name is `<base>` or `<base>_<mode>`; `<base>` is a key of `base_models(per_day)` and `<mode>` a key of
MODES (a time-of-day normalisation wrapped around the base model). Prefixes: `riem_` affine-invariant, `le_`
log-Euclidean, `euc_` Euclidean, `ref_` the two inline reference points (persistence, Euclidean EWMA).
"""
from __future__ import annotations

import time

import numpy as np

from spdcov.riem_models import HAR, EWMA, Ctx, Deseason, DiffAR, MultiScale, Persistence

LAGS = (1, 2, 4, 8, 16, 32, 64)
FIX_ALPHA = 0.12

# suffix -> SlotTransform mode
MODES = {"ds": "fr", "dt": "frt", "dx": "frtw", "dw": "wg", "dv": "vol", "da": "ar", "dl": "lm"}
MODE_TEXT = {
    "": "none",
    "ds": "slot Frechet mean, M_slot^-1/2 S M_slot^-1/2 (as specified)",
    "dt": "slot Frechet mean carried to the overall Frechet mean along the geodesic (equivariant)",
    "dx": "as dt, then whitening by the overall Frechet mean (equivariant coordinates for any rotation-equivariant model)",
    "dw": "whitening by the overall Frechet mean (no slot structure)",
    "dv": "division by slot-mean volatilities (diagonal)",
    "da": "slot arithmetic mean, A_slot^-1/2 S A_slot^-1/2",
    "dl": "subtraction of the slot mean of the matrix logs",
}
FAMILY_MODES = {"riem": ("ds", "dt"), "le": ("ds", "dt", "dx", "dw", "dl"), "euc": ("ds", "dt", "dx", "dw", "dv", "da")}
PREFIX = {"airm": "riem", "le": "le", "euc": "euc"}


def base_models(per_day: int) -> dict:
    """name -> {make, family, main, group, text}. `main` variants are also run under the time-of-day modes of
    their family; `group` collects variants that share features (one worker computes them once)."""
    reg: dict = {}

    def add(name, make, family, group, text, main=True):
        reg[name] = {"make": make, "family": family, "main": main, "group": group, "text": text}

    add("ref_persistence", lambda: Persistence(), "ref", "smooth", "F[t] = cov[t-1]", main=False)
    add("ref_ewma", lambda: EWMA("euc"), "ref", "smooth", "Euclidean EWMA, alpha chosen on the validation block (Frobenius)", main=False)
    for g, pre in PREFIX.items():
        grp = f"{pre}_ar"
        what = {"airm": "Log steps, parallel transport along the direct geodesic, Exp", "le": "differences of matrix logs",
                "euc": "differences, eigenvalues clipped at the smallest training eigenvalue"}[g]
        add(f"{pre}_ar", lambda g=g: DiffAR(g, lags=LAGS), pre, grp, f"step autoregression ({what}); scalar coefficients; p, ridge on validation (own loss)")
        add(f"{pre}_ar_tf", lambda g=g: DiffAR(g, lags=LAGS, struct="tf"), pre, grp, "step autoregression, separate coefficients for trace and trace-free parts")
        if per_day > 1:
            add(f"{pre}_ar_slot", lambda g=g: DiffAR(g, lags=LAGS, struct="slot"), pre, grp, "step autoregression, coefficients per window slot of the target")
        add(f"{pre}_ar_bc", lambda g=g: DiffAR(g, lags=LAGS, bc=True), pre, grp, "step autoregression with the Stein scale factor kappa")
        add(f"{pre}_ar_vq", lambda g=g: DiffAR(g, lags=LAGS, val="qlike"), pre, grp, "step autoregression, p and ridge chosen by validation QLIKE", main=False)
        for p in LAGS:
            add(f"{pre}_ar_p{p}", lambda g=g, p=p: DiffAR(g, lags=(p,), ridges=(0.0,), P=max(LAGS)), pre, grp,
                f"step autoregression with p = {p} fixed, no ridge (lag study)", main=False)
        sm = "smooth"
        add(f"{pre}_ewma", lambda g=g: EWMA(g), pre, sm, {"airm": "geodesic EWMA (recursive affine-invariant mean)", "le": "log-Euclidean EWMA", "euc": "Euclidean EWMA"}[g] + ", alpha on validation (own loss)")
        add(f"{pre}_ewma_bc", lambda g=g: EWMA(g, bc=True), pre, sm, "EWMA with the Stein scale factor kappa")
        add(f"{pre}_ewma_vq", lambda g=g: EWMA(g, val="qlike"), pre, sm, "EWMA, alpha chosen by validation QLIKE", main=False)
        add(f"{pre}_ewma_bcvq", lambda g=g: EWMA(g, bc=True, val="qlike"), pre, sm, "EWMA with kappa, alpha chosen by validation QLIKE", main=False)
        add(f"{pre}_ewma_fix", lambda g=g: EWMA(g, alphas=(FIX_ALPHA,)), pre, sm, f"EWMA with alpha = {FIX_ALPHA} fixed (equivariance check)", main=False)
        chart = {"airm": "tm", "le": "le", "euc": "euc"}[g]
        ctext = {"tm": "tangent space at the training Frechet mean", "le": "global log chart", "euc": "Euclidean"}[chart]
        add(f"{pre}_har", lambda c=chart: HAR(c), pre, sm, f"HAR in the {ctext}; horizons on validation (own loss)")
        add(f"{pre}_har_tf", lambda c=chart: HAR(c, struct="tf"), pre, sm, f"HAR in the {ctext}, separate coefficients for trace and trace-free parts")
        add(f"{pre}_har_bc", lambda c=chart: HAR(c, bc=True), pre, sm, "HAR with the Stein scale factor kappa")
        add(f"{pre}_har_vq", lambda c=chart: HAR(c, val="qlike"), pre, sm, "HAR, horizons chosen by validation QLIKE", main=False)
        add(f"{pre}_har_bcvq", lambda c=chart: HAR(c, bc=True, val="qlike"), pre, sm, "HAR with kappa, horizons chosen by validation QLIKE", main=False)
    add("riem_ar_sw", lambda: DiffAR("airm", lags=LAGS, transport="stepwise"), "riem", "riem_ar_sw", "step autoregression, parallel transport step by step along the path", main=False)
    add("riem_ms", lambda: MultiScale(), "riem", "smooth", "intrinsic HAR at S_{t-1}: directions to geodesic EWMA levels and the training Frechet mean")
    add("riem_ms_bc", lambda: MultiScale(bc=True), "riem", "smooth", "intrinsic HAR with the Stein scale factor kappa")
    add("riem_ms_bcvq", lambda: MultiScale(bc=True, val="qlike"), "riem", "smooth", "intrinsic HAR with kappa, spans chosen by validation QLIKE", main=False)
    add("riem_msl", lambda: MultiScale(base="level"), "riem", "smooth", "intrinsic HAR based at the fastest level instead of S_{t-1}")
    add("riem_msl_bc", lambda: MultiScale(base="level", bc=True), "riem", "smooth", "intrinsic HAR at the fastest level, with kappa")
    return reg


def all_variants(per_day: int) -> dict:
    """name -> {base, mode, family, main, group, text}."""
    reg = base_models(per_day)
    out = {name: {"base": name, "mode": "", **{k: v for k, v in spec.items() if k != "make"}} for name, spec in reg.items()}
    for name, spec in reg.items():
        if spec["main"]:
            for mode in FAMILY_MODES[spec["family"]]:
                out[f"{name}_{mode}"] = {"base": name, "mode": mode, "family": spec["family"], "main": False,
                                         "group": mode, "text": spec["text"] + "; time of day: " + MODE_TEXT[mode]}
    return out


# what goes to results/forecasts/<config>/ for the shared scoring script (the rest stays in results/f1_riemannian)
SAVE = [
    "ref_persistence", "ref_ewma",
    "riem_ar", "euc_ar", "le_ar", "riem_ar_sw", "riem_ar_tf", "le_ar_tf", "euc_ar_tf",
    "riem_ewma", "le_ewma", "riem_har", "le_har", "euc_har", "riem_ms",
    "riem_ewma_bc", "le_ewma_bc", "riem_har_bc", "le_har_bc", "riem_ms_bc",
    "riem_ar_dt", "riem_ewma_bc_dt", "riem_har_bc_dt", "riem_ms_bc_dt", "le_har_bc_dl", "le_ewma_bc_dl",
    "euc_ewma_dv", "euc_har_dv",
]


def _task(cov, slot, folds, fold_ids, items):
    per_day = int(slot.max()) + 1
    reg = base_models(per_day)
    ctx = Ctx(cov, slot)
    models = {name: Deseason(reg[base]["make"](), MODES[mode]) if mode else reg[base]["make"]() for name, base, mode in items}
    out = []
    for i in fold_ids:
        fold = folds[i]
        for name, m in models.items():
            t0 = time.time()
            params = m.fit(ctx, fold.train)
            f = m.predict(ctx, params, fold.test)
            d = m.describe(params)
            d.update(m.diagnostics(ctx, params, fold.test))
            d["sec"] = round(time.time() - t0, 3)
            out.append((name, i, f, d))
        ctx.clear_fold()
    return out


def run_models(cov: np.ndarray, slot: np.ndarray, folds, names=None, n_jobs: int = 8):
    """Run the named variants (default all) on the folds.

    Returns F: name -> (T, n, n) forecasts (NaN outside the test indices) and info: name -> one dict per fold.
    Variants without a time-of-day mode run one worker per feature group over all folds; the others one worker
    per (mode, fold), because the normalised series depends on the fold's training set."""
    from joblib import Parallel, delayed
    var = all_variants(int(slot.max()) + 1)
    names = list(var) if names is None else list(names)
    unknown = [n for n in names if n not in var]
    if unknown:
        raise KeyError(f"unknown variants: {unknown}")
    every = list(range(len(folds)))
    tasks = []
    for mode in sorted({var[n]["mode"] for n in names}):
        items = [(n, var[n]["base"], mode) for n in names if var[n]["mode"] == mode]
        if mode == "":
            for grp in sorted({var[n]["group"] for n, _, _ in items}):
                tasks.append((every, [it for it in items if var[it[0]]["group"] == grp]))
        else:
            tasks.extend(([i], items) for i in every)
    tasks.sort(key=lambda t: -len(t[0]) * len(t[1]))
    res = Parallel(n_jobs=min(n_jobs, len(tasks)))(delayed(_task)(cov, slot, folds, ids, items) for ids, items in tasks)
    F = {n: np.full(cov.shape, np.nan) for n in names}
    info = {n: [None] * len(folds) for n in names}
    for chunk in res:
        for name, i, f, d in chunk:
            F[name][folds[i].test] = f
            info[name][i] = d
    return F, info
