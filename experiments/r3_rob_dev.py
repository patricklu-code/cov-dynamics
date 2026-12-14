"""r3_rob_dev: development runs of the robust spectral filter (idea 1 of round three).

    py -m experiments.r3_rob_dev --round <r> --configs <names> [--jobs 6] [--folds N]

Each round is a set of named variants (see ROUNDS). Every variant is fitted per fold on the training indices
(alignment of the time of day, parameters by Stein loss), forecasts the fold's test block one step ahead, and its
per-window Stein and Frobenius losses are written to results/r3_robust/dev/<round>/<config>.npz with the chosen
parameters in <config>.json. Development names only (`v2_*`, `tick_*`, `nohg@...`).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import r3_rob_common as C
from spdcov import robust as rb
from spdcov.riem_round2 import Aligned, make_labels_slot, run_folds, sanitize

INF = np.inf
A9 = (0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7)
AL = (0.12, 0.2, 0.3, 0.45, 0.65, 0.9)
AS = (0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35)
LS = {"aL": AL, "aS": AS}
GEO = dict(p=0.0, psi="clip")


def aligned(m, stretch=True):
    return Aligned(m, make_labels_slot(20), "frtw", stretch=stretch, tag="slot_min")


def _one_label(ctx, train):
    return np.zeros(ctx.T, int)


def diag_aligned(m, mode="vg"):
    """Per-asset slot factors (not equivariant under a general congruence: the asset axes are used), then whitening
    by the Frechet mean of the training rows so that the filters start from the identity as elsewhere."""
    return Aligned(Aligned(m, _one_label, "frtw", tag="white"), make_labels_slot(20), mode, tag="slot_min_" + mode)


def FM(spec=None, grid=None, **kw):
    return rb.FilterModel(dict(GEO) if spec is None else spec, grid, **kw)


def round_r1(per_day, extra):
    """Structure of the filter, nothing robust yet."""
    add = dict(p=1.0, split=False, psi="none")
    return {
        "ew": aligned(FM(grid={"a": A9})),
        "ew_tr": aligned(FM(grid={"a": A9}, select="train")),
        "ls": aligned(FM(grid=LS)),
        "ls_tr": aligned(FM(grid=LS, select="train")),
        "ls_nok": aligned(FM(grid=LS, kappa=False)),
        "ls_nostretch": aligned(FM(grid=LS), stretch=False),
        "add": aligned(FM(add, {"aS": A9})),
        "add_tr": aligned(FM(add, {"aS": A9}, select="train")),
        "add_ls": aligned(FM(dict(p=1.0, split=True, psi="none"), LS)),
        "p05_ls": aligned(FM(dict(p=0.5, split=True, psi="none"), LS)),
        "p05_ls_tr": aligned(FM(dict(p=0.5, split=True, psi="none"), LS, select="train")),
        "mix": aligned(rb.MixModel(FM(grid={"a": (0.02, 0.03, 0.05, 0.08)}), FM(grid={"a": (0.2, 0.3, 0.45, 0.65)}), "fixed",
                                   w0=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0))),
        "mix_tr": aligned(rb.MixModel(FM(grid={"a": (0.02, 0.03, 0.05, 0.08)}, select="train"), FM(grid={"a": (0.2, 0.3, 0.45, 0.65)}, select="train"),
                                      "fixed", w0=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), select="train")),
    }


def round_r2(per_day, extra):
    """Robustness (ingredients a, b, d) on the level / shape filter `ls`: what the update, the scale factor and
    the selection are allowed to see."""
    none = dict(p=0.0, psi="none")
    add = dict(p=1.0, split=False, psi="none")
    CF = (0.0, 0.01, 0.03, 0.1)
    return {
        "ls": aligned(FM(grid=LS)),
        "c3": aligned(FM(grid={**LS, "c": (3.0,)})),
        "c4": aligned(FM(grid={**LS, "c": (4.0,)})),
        "c6": aligned(FM(grid={**LS, "c": (6.0,)})),
        "c4_1s": aligned(FM(dict(p=0.0, psi="clip", one_sided=True), {**LS, "c": (4.0,)})),
        "csel": aligned(FM(grid={**LS, "c": (3.0, 4.0, 6.0, INF)})),
        "norm2": aligned(FM(dict(p=0.0, psi="norm"), {**LS, "c": (2.0,)})),
        "normsel": aligned(FM(dict(p=0.0, psi="norm"), {**LS, "c": (1.5, 2.0, 3.0, INF)})),
        "add": aligned(FM(add, {"aS": A9})),
        "F": aligned(FM(dict(p=1.0, split=False, psi="F"), {"aS": A9, "c": CF})),
        "t": aligned(FM(dict(p=1.0, split=False, psi="t"), {"aS": A9, "c": CF})),
        "Fgeo": aligned(FM(dict(p=0.0, psi="F"), {**LS, "c": CF})),
        "cap4": aligned(FM(grid=LS, caps=(4.0,))),
        "capsel": aligned(FM(grid=LS, caps=(INF, 4.0))),
        "trim": aligned(FM(grid=LS, trim=0.01)),
        "c4_cap4": aligned(FM(grid={**LS, "c": (4.0,)}, caps=(4.0,))),
        "c4_cap4_trim": aligned(FM(grid={**LS, "c": (4.0,)}, caps=(4.0,), trim=0.01)),
        "edge": aligned(FM(none, {**LS, "aE": (0.0, 0.15, 0.3, 0.5)})),
        "disc": aligned(FM(grid=LS, select="disc")),
    }


MEM = {"b": (0.0, -0.3, -0.6), "beta": (0.1, 0.3)}


def round_r3(per_day, extra):
    """Dynamics: a memory term (two rates), the adaptive gain (ingredient c), a switching mixture."""
    slow = lambda **kw: FM(grid={"a": (0.02, 0.03, 0.05, 0.08)}, **kw)
    fast = lambda **kw: FM(grid={"a": (0.2, 0.3, 0.45, 0.65)}, **kw)
    return {
        "ls": aligned(FM(grid=LS)),
        "mem": aligned(FM(grid={**LS, **MEM})),
        "mem_tr": aligned(FM(grid={**LS, **MEM}, select="train")),
        "mem_disc": aligned(FM(grid={**LS, **MEM}, select="disc")),
        "cos": aligned(FM(dict(p=0.0, psi="clip", adapt="cos"), {**LS, "eta": (0.0, 0.15, 0.3), "leak": (0.9,), "beta": (0.3,)})),
        "cos_tr": aligned(FM(dict(p=0.0, psi="clip", adapt="cos"), {**LS, "eta": (0.0, 0.15, 0.3), "leak": (0.9,), "beta": (0.3,)}, select="train")),
        "cos97": aligned(FM(dict(p=0.0, psi="clip", adapt="cos"), {**LS, "eta": (0.0, 0.05, 0.1), "leak": (0.97,), "beta": (0.3,)})),
        "cusum": aligned(FM(dict(p=0.0, psi="clip", adapt="cusum"), {**LS, "eta": (0.0, 0.3, 0.6), "leak": (0.9,), "beta": (0.3,), "k0": (0.1,)})),
        "switch": aligned(rb.MixModel(slow(), fast(), "switch", taus=(2.0, 5.0, 10.0), biases=(0.0, 0.05), hl_sw_days=(0.5, 2.0))),
        "switch_tr": aligned(rb.MixModel(slow(select="train"), fast(select="train"), "switch", taus=(2.0, 5.0, 10.0), biases=(0.0, 0.05),
                                         hl_sw_days=(0.5, 2.0), select="train")),
    }


def round_r4(per_day, extra):
    """A bank of rates combined in the tangent space at the slowest state, weights by Stein loss."""
    BM = rb.BankModel
    R7 = (1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015)
    return {
        "ls": aligned(FM(grid=LS)),
        "mem": aligned(FM(grid={**LS, **MEM})),
        "bank1": aligned(BM(R7, split=False)),
        "bank": aligned(BM(R7)),
        "bank_id": aligned(BM(R7, identity=True)),
        "bank_d": aligned(BM(R7, disc_days=(20.0, 60.0, INF))),
        "bank_c4": aligned(BM(R7, c=(4.0,))),
        "bank_c4t": aligned(BM(R7, c=(4.0,), target="clean")),
        "bank_no1": aligned(BM(R7[1:])),
        "bank4": aligned(BM((1.0, 0.3, 0.1, 0.03))),
    }


def round_r5(per_day, extra):
    """The bank again: what the fit of the weights is allowed to see (the Stein loss is linear in the measurement)."""
    BM = rb.BankModel
    R7 = (1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015)
    R4 = (1.0, 0.3, 0.1, 0.03)
    clean = lambda rates, cf, **kw: aligned(BM(rates, target="clean", c_fit=(cf,), **kw))
    return {
        "mem": aligned(FM(grid={**LS, **MEM})),
        "b7_raw": aligned(BM(R7)),
        "b7_ls": aligned(BM(R7, target="ls")),
        "b7_f25": clean(R7, 2.5),
        "b7_f3": clean(R7, 3.0),
        "b7_f4": clean(R7, 4.0),
        "b7_f6": clean(R7, 6.0),
        "b7_f3_1": clean(R7, 3.0, split=False),
        "b7_f3_id": clean(R7, 3.0, identity=True),
        "b7_f3_c4": clean(R7, 3.0, c=(4.0,)),
        "b7_f3_c8": clean(R7, 3.0, c=(8.0,)),
        "b4_f3": clean(R4, 3.0),
        "b4_ls": aligned(BM(R4, target="ls")),
        "b7_f3_d": clean(R7, 3.0, disc_days=(30.0, 90.0, INF)),
        "b7_f3_cap": clean(R7, 3.0, caps=(4.0,)),
    }


R7 = (1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015)


def round_r6(per_day, extra):
    """The bank with a robust fit: states (geodesic / arithmetic), scale factor, rates, row weights."""
    BM = rb.BankModel
    ls = lambda rates=R7, **kw: aligned(BM(rates, target="ls", **kw))
    return {
        "b7_ls": ls(),
        "b7_ls_cap": ls(caps=(4.0,)),
        "b7_ls_capsel": ls(caps=(INF, 4.0)),
        "b7_ls_capr": ls(caps=(4.0,), bias_days=120.0),
        "b7_ls_cap6r": ls(caps=(6.0,), bias_days=120.0),
        "b7_f3_cap": aligned(BM(R7, target="clean", c_fit=(3.0,), caps=(4.0,))),
        "b7_f3_capr": aligned(BM(R7, target="clean", c_fit=(3.0,), caps=(4.0,), bias_days=120.0)),
        "b7_ls_p1": ls(p=1.0),
        "b7_ls_p05": ls(p=0.5),
        "b7_f3_p1": aligned(BM(R7, target="clean", c_fit=(3.0,), p=1.0)),
        "b7_ls_c12": ls(c=(12.0,)),
        "b7_ls_id": ls(identity=True),
        "b7_ls_1": ls(split=False),
        "b10_ls": ls((1.0, 0.7, 0.5, 0.35, 0.25, 0.12, 0.06, 0.03, 0.015, 0.007)),
        "b7_ls_d": ls(disc_days=(30.0, 90.0, INF)),
        "b7_ls_nostretch": aligned(BM(R7, target="ls"), stretch=False),
        "b7_ls_ra": rb.RobustAligned(BM(R7, target="ls"), c=4.0),
        "b7_ls_vg": diag_aligned(BM(R7, target="ls"), "vg"),
        "b7_ls_vol": diag_aligned(BM(R7, target="ls"), "vol"),
    }


def relative_noise_of(config: str, per_day: int) -> np.ndarray:
    """Relative measurement-noise variance of every window of a development series from its half-sample matrices
    (squared affine-invariant distance between the two halves), divided by its median over the first 200 days
    (the training rows of the first fold: nothing later enters the normalisation)."""
    from experiments.a1_common import halves
    base = C.base_name(config)
    full = C.get_series(base)
    a, b, ok = halves(base, full)
    if config.startswith("nohg@"):
        keep = [i for i, r in enumerate(full.roots) if r != "HG"]
        a, b = a[:, keep][:, :, keep], b[:, keep][:, :, keep]
    rn = rb.relative_noise(a, b)
    return rn / np.median(rn[: 200 * per_day])


def round_r7(per_day, extra):
    """Ingredients c (weights that move with the agreement of recent innovations) and e (with the precision of the
    last measurement) as interactions in the bank; least-squares fit."""
    BM = rb.BankModel
    rn = relative_noise_of(extra["config"], per_day)
    ls = lambda **kw: aligned(BM(R7, target="ls", **kw))
    return {
        "b7_ls": ls(),
        "agree0": ls(agree={"beta": 0.3, "hl": 3.0, "on": (0,)}),
        "agree02": ls(agree={"beta": 0.3, "hl": 3.0, "on": (0, 2)}),
        "agree_b1": ls(agree={"beta": 1.0, "hl": 1.0, "on": (0, 2)}),
        "agree_slow": ls(agree={"beta": 0.1, "hl": 10.0, "on": (0, 2, 4)}),
        "prec0": ls(precision={"rnoise": rn, "on": (0,)}),
        "prec01": ls(precision={"rnoise": rn, "on": (0, 1)}),
        "prec_agree": ls(precision={"rnoise": rn, "on": (0,)}, agree={"beta": 0.3, "hl": 3.0, "on": (0, 2)}),
    }


def round_r8(per_day, extra):
    """The scale factor as a matrix; the first window of the day; the power-mean states."""
    BM = rb.BankModel
    ls = lambda **kw: aligned(BM(R7, target="ls", **kw))
    return {
        "b7_ls": ls(),
        "k05": ls(kshape=(0.5,)),
        "k1": ls(kshape=(1.0,)),
        "ksel": ls(kshape=(0.0, 0.5, 1.0)),
        "k1_hl10": ls(kshape=(1.0,), kshape_hl_days=10.0),
        "k1_hl120": ls(kshape=(1.0,), kshape_hl_days=120.0),
        "k1_c6": ls(kshape=(1.0,), kshape_clean=6.0),
        "k1_c12": ls(kshape=(1.0,), kshape_clean=12.0),
        "first0": ls(first_window=(0,)),
        "first012": ls(first_window=(0, 1, 2)),
        "p05": ls(p=0.5),
        "p05_k1": ls(p=0.5, kshape=(1.0,)),
        "p05_k1_c12": ls(p=0.5, kshape=(1.0,), c=(12.0,), caps=(12.0,), kshape_clean=12.0),
    }


def round_r9(per_day, extra):
    """The matrix scale factor from clipped measurements, and combinations of what helped so far."""
    BM = rb.BankModel
    ls = lambda **kw: aligned(BM(R7, target="ls", **kw))
    AG = {"beta": 0.1, "hl": 10.0, "on": (0, 2, 4)}
    return {
        "b7_ls": ls(),
        "k1_c3": ls(kshape=(1.0,), kshape_clean=3.0),
        "k1_c4": ls(kshape=(1.0,), kshape_clean=4.0),
        "k1_c6": ls(kshape=(1.0,), kshape_clean=6.0),
        "k1_c4_hl15": ls(kshape=(1.0,), kshape_clean=4.0, kshape_hl_days=15.0),
        "k1_c4_hl100": ls(kshape=(1.0,), kshape_clean=4.0, kshape_hl_days=100.0),
        "k07_c4": ls(kshape=(0.7,), kshape_clean=4.0),
        "ksel_c4": ls(kshape=(0.0, 0.5, 1.0), kshape_clean=4.0),
        "p05_k1c4": ls(p=0.5, kshape=(1.0,), kshape_clean=4.0),
        "p05_k1c4_cap": ls(p=0.5, kshape=(1.0,), kshape_clean=4.0, caps=(4.0,)),
        "p05_k1c4_ag": ls(p=0.5, kshape=(1.0,), kshape_clean=4.0, agree=AG),
        "p05_k1c4_ag_cap": ls(p=0.5, kshape=(1.0,), kshape_clean=4.0, agree=AG, caps=(4.0,)),
        "p05_ag": ls(p=0.5, agree=AG),
        "p05_k1c4_c12": ls(p=0.5, kshape=(1.0,), kshape_clean=4.0, c=(12.0,)),
    }


def round_r10(per_day, extra):
    """The matrix scale factor by window slot (the arithmetic-geometric gap by time of day)."""
    BM = rb.BankModel
    ls = lambda **kw: aligned(BM(R7, target="ls", **kw))
    sl = lambda clean, hl, prior=10.0, theta=(1.0,), **kw: ls(kshape=theta, kshape_clean=clean, kshape_hl_days=hl, kshape_slot=True,
                                                               kshape_prior=prior, **kw)
    return {
        "b7_ls": ls(),
        "k1_c6": ls(kshape=(1.0,), kshape_clean=6.0),
        "s_raw_inf": sl(INF, INF),
        "s_raw_120": sl(INF, 120.0),
        "s_c12_inf": sl(12.0, INF),
        "s_c12_120": sl(12.0, 120.0),
        "s_c12_40": sl(12.0, 40.0),
        "s_c6_inf": sl(6.0, INF),
        "s_c6_120": sl(6.0, 120.0),
        "s_c6_40": sl(6.0, 40.0),
        "s_c4_120": sl(4.0, 120.0),
        "s_c12_120_p30": sl(12.0, 120.0, prior=30.0),
        "s_c12_120_sel": sl(12.0, 120.0, theta=(0.0, 0.5, 1.0)),
        "p05_s_c12_120": sl(12.0, 120.0, p=0.5),
    }


def round_r11(per_day, extra):
    """The slot factor from clipped or raw measurements, decided per slot by the past losses (follow the leader)."""
    BM = rb.BankModel
    ls = lambda **kw: aligned(BM(R7, target="ls", **kw))
    sl = lambda clean, hl, prior=10.0, theta=(1.0,), **kw: ls(kshape=theta, kshape_clean=clean, kshape_hl_days=hl, kshape_slot=True,
                                                               kshape_prior=prior, **kw)
    AG = {"beta": 0.1, "hl": 10, "on": (0, 2, 4)}
    return {
        "b7_ls": ls(),
        "s_c6_120": sl(6.0, 120.0),
        "s_raw_120": sl(INF, 120.0),
        "lead_6_inf": sl((6.0, INF), 120.0),
        "lead_6_12_inf": sl((6.0, 12.0, INF), 120.0),
        "lead_6_inf_hlinf": sl((6.0, INF), INF),
        "lead_6_inf_hl60": sl((6.0, INF), 60.0),
        "lead_6_inf_m": sl((6.0, INF), 120.0, kshape_margin=0.1),
        "lead_4_inf": sl((4.0, INF), 120.0),
        "lead_g": ls(kshape=(1.0,), kshape_clean=(6.0, INF)),
        "p05_lead": sl((6.0, INF), 120.0, p=0.5),
        "p05_lead_ag": sl((6.0, INF), 120.0, p=0.5, agree=AG),
        "p05_lead_ag_capsel": sl((6.0, INF), 120.0, p=0.5, agree=AG, caps=(INF, 4.0)),
        "p05_s_c6_120": sl(6.0, 120.0, p=0.5),
    }


def round_r12(per_day, extra):
    """The clip of the slot factor's measurements chosen per fold on the validation days."""
    BM = rb.BankModel
    ls = lambda **kw: aligned(BM(R7, target="ls", **kw))
    sl = lambda clean, hl, prior=10.0, theta=(1.0,), **kw: ls(kshape=theta, kshape_clean=clean, kshape_hl_days=hl, kshape_slot=True,
                                                               kshape_prior=prior, **kw)
    return {
        "s_c6_120": sl(6.0, 120.0),
        "sel_6_inf": sl([6.0, INF], 120.0),
        "sel_6_12_inf": sl([6.0, 12.0, INF], 120.0),
        "sel_6_inf_hlinf": sl([6.0, INF], INF),
        "sel_6_lead": sl([6.0, (6.0, INF)], 120.0),
        "sel_th_6_inf": sl([6.0, INF], 120.0, theta=(0.0, 1.0)),
        "p05_sel_6_inf": sl([6.0, INF], 120.0, p=0.5),
    }


def round_lad(per_day, extra):
    """The ladder of experiments.r3_rob_models: every ingredient on every development series."""
    from experiments import r3_rob_models as M
    return M.ladder(per_day)


def round_r13(per_day, extra):
    """The scalar factor's cap (after the injection experiment: an uncapped factor carries one spike for days)."""
    from experiments import r3_rob_models as M
    lead = [M.CLIP, (M.CLIP, INF)] if per_day > 1 else M.CLIP
    return {
        "slot": M.slot(p=0.5),
        "cap4": M.slot(p=0.5, caps=(4.0,)),
        "cap6": M.slot(p=0.5, caps=(6.0,)),
        "cap8": M.slot(p=0.5, caps=(8.0,)),
        "cap4r": M.slot(p=0.5, caps=(4.0,), bias_days=120.0),
        "cap6r": M.slot(p=0.5, caps=(6.0,), bias_days=120.0),
        "cap6_c12": M.slot(p=0.5, caps=(6.0,), c=(12.0,)),
        "lead_cap6": M.slot(lead, p=0.5, caps=(6.0,)),
    }


def round_cand(per_day, extra):
    """The four candidates of experiments.r3_rob_models exactly as they go to the validation names."""
    from experiments import r3_rob_models as M
    return M.candidates(per_day)


ROUNDS = {"r1": round_r1, "r2": round_r2, "r3": round_r3, "r4": round_r4, "r5": round_r5, "r6": round_r6, "r7": round_r7,
          "r8": round_r8, "r9": round_r9, "r10": round_r10, "r11": round_r11, "r12": round_r12, "r13": round_r13,
          "lad": round_lad, "cand": round_cand}


def run_config(rnd: str, config: str, n_jobs: int, n_folds: int | None, only=None) -> None:
    t0 = time.time()
    series, folds, idx = C.setup(config)
    if n_folds:
        folds = folds[:n_folds]
        idx = np.concatenate([f.test for f in folds])
    extra = {"config": config}
    names = [n for n in ROUNDS[rnd](series.per_day, extra) if only is None or n in only]
    make_fn = _Maker(rnd, extra)
    F, info = run_folds(make_fn, series.cov, series.slot, folds, names=names, chunks=[names], n_jobs=n_jobs)
    replaced = sanitize(F, series.cov, idx)
    out = C.OUT / "dev" / rnd
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"idx": idx}
    rows = []
    for n in names:
        L = C.losses(F[n][idx], series.cov[idx])
        arrays["q__" + n], arrays["f__" + n] = L["qlike"], L["frobenius"]
        rows.append((n, L["qlike"].mean(), L["frobenius"].mean()))
    tag = config.replace("@", "_")
    np.savez_compressed(out / f"{tag}.npz", **arrays)
    C.write_json(out / f"{tag}.json", {"config": config, "round": rnd, "n": series.cov.shape[1], "per_day": series.per_day, "T": len(series),
                                       "n_test": len(idx), "folds": len(folds), "replaced": replaced, "info": info,
                                       "seconds": round(time.time() - t0, 1)})
    print(f"{config} [{rnd}] {time.time() - t0:.0f}s  " + "  ".join(f"{n} {q:.4f}" for n, q, _ in rows), flush=True)


class _Maker:
    """Picklable factory of the variants of a round (the workers call it with the number of windows per day)."""

    def __init__(self, rnd, extra):
        self.rnd, self.extra = rnd, extra

    def __call__(self, per_day):
        return ROUNDS[self.rnd](per_day, self.extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    for config in args.configs:
        run_config(args.round, config, min(args.jobs, 6), args.folds, args.only)


if __name__ == "__main__":
    main()
