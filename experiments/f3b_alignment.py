"""f3b: parallel transport as the alignment of reference frames (domains).

    py -m experiments.f3b_alignment [config ...] [--jobs 8]

A domain is a set of matrices with its own centre: the window slot (time of day), the first window of the day
against the rest (the overnight gap), or a volatility regime (class of a causal level, cut-offs from the training
data). An alignment maps every domain so that the domains become comparable, a model is run on the aligned series,
and the forecast is mapped back with the map of the domain of its target. With M_j the Frechet mean of domain j
(training indices) and M the Frechet mean of all training matrices, the alignments compared are

    none    no alignment
    fr      S -> M_j^-1/2 S M_j^-1/2            whitening by the domain's own mean (naive recentring)
    frt     S -> E_j S E_j', E_j = (M M_j^-1)^1/2   parallel transport from M_j to M (Yair, Ben-Chen, Talmon 2019)
    frtw    frt followed by whitening with M (the same model for an equivariant base, coordinates where M = I)
    frtws   frtw followed by Z -> Z^(s_j), which equalises the dispersion of the domains (the stretching step of
            Riemannian Procrustes analysis, Zanini et al. 2018)
    vol     S -> D_j^-1 S D_j^-1                division by the domain's mean volatilities (Euclidean analogue)
    ar      S -> A_j^-1/2 S A_j^-1/2            whitening by the domain's arithmetic mean
    lm      logm S -> logm S - (mean log of domain j) + (mean log of all)   (log-Euclidean recentring)
    lev     S -> S exp(-(l_j - l))              the scalar level of the domain only

Base models (each with the Stein scale factor): the geodesic, log-Euclidean and Euclidean EWMA with the decay chosen
by validation Stein loss, and the step autoregression with parallel transport.
Variant names: <base>_s_<mode> slots; <base>_f_<mode> first window against the rest; <base>_r_<mode> volatility
terciles; <base>_sr_<mode> slots (frtw) and then terciles of the slot-aligned series.

Outputs in results/f3_transport/b_alignment/<config>/: scores.csv, dm.csv, by_slot.csv, equivariance.csv,
structure.csv (what is left of the time of day after each alignment, and whether the dispersions match),
rotations.csv (how far transport is from naive whitening), info.json, perobs.npz, meta.json.
Deterministic apart from the matrix G of the equivariance check (seed 0).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f1_common import transforms
from experiments.f3_common import CONFIGS, out_dir, pop_jobs, write_json
from spdcov import airm
from spdcov.airm import sym
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import test_index
from spdcov.riem_models import EWMA, Ctx, DiffAR, roots
from spdcov.riem_round2 import (METRICS, Align, Aligned, dispersion_match, dm_table, labels_first, labels_slot,
                                make_labels_regime, mean_table, per_obs_losses, run_folds, sanitize, slot_share, stein_scale)

LAGS = (1, 2, 4, 8, 16, 32, 64)
SLOT_MODES = ("none", "fr", "frt", "frtw", "frtws", "vol", "ar", "lm", "lev")
DOMAIN_MODES = ("frtw", "lm", "lev")
BASES = {
    "riem_ewma": lambda: EWMA("airm", bc=True, val="qlike"),
    "le_ewma": lambda: EWMA("le", bc=True, val="qlike"),
    "euc_ewma": lambda: EWMA("euc", bc=True, val="qlike"),
    "riem_ar": lambda: DiffAR("airm", lags=LAGS, bc=True),
}
REGIME = make_labels_regime(3)


def _aligned(base, labeler, mode, tag):
    if mode == "frtws":
        return Aligned(base, labeler, "frtw", stretch=True, tag=tag)
    return Aligned(base, labeler, mode, tag=tag)


def make(per_day: int, bases=BASES) -> dict:
    out = {}
    for b, mk in bases.items():
        if per_day > 1:
            for mode in SLOT_MODES:
                if b == "riem_ar" and mode in ("frtw", "ar"):
                    continue                              # frtw is the same model as frt for an equivariant base
                out[f"{b}_s_{mode}"] = _aligned(mk(), labels_slot, mode, "slot")
            for mode in DOMAIN_MODES:
                out[f"{b}_f_{mode}"] = _aligned(mk(), labels_first, mode, "first")
                out[f"{b}_sr_{mode}"] = Aligned(_aligned(mk(), REGIME, mode, "regime"), labels_slot, "frtw", tag="slot")
        else:
            out[f"{b}_s_none"] = _aligned(mk(), labels_slot, "none", "slot")
        for mode in DOMAIN_MODES:
            out[f"{b}_r_{mode}"] = _aligned(mk(), REGIME, mode, "regime")
    return out


def make_eq(per_day: int) -> dict:
    return make(per_day, {k: v for k, v in BASES.items() if k != "riem_ar"})


def chunks_for(names: list[str]) -> list[list[str]]:
    ar = [n for n in names if n.startswith("riem_ar")]
    return [ar[i:i + 3] for i in range(0, len(ar), 3)]


def pairs_for(names: list[str]) -> list[tuple[str, str]]:
    have = set(names)
    pairs = []
    for b in BASES:
        for mode in SLOT_MODES[1:]:
            pairs.append((f"{b}_s_{mode}", f"{b}_s_none"))
        for mode in SLOT_MODES:
            if mode not in ("frt", "frtw"):
                pairs.append((f"{b}_s_frt", f"{b}_s_{mode}"))
        pairs.append((f"{b}_s_frtw", f"{b}_s_frt"))
        for mode in DOMAIN_MODES:
            pairs += [(f"{b}_f_{mode}", f"{b}_s_none"), (f"{b}_s_frt", f"{b}_f_{mode}"), (f"{b}_r_{mode}", f"{b}_s_none"),
                      (f"{b}_sr_{mode}", f"{b}_s_frt")]
        pairs += [(f"{b}_sr_frtw", f"{b}_sr_lev"), (f"{b}_sr_frtw", f"{b}_sr_lm"), (f"{b}_r_frtw", f"{b}_r_lev"), (f"{b}_r_frtw", f"{b}_r_lm"),
                  (f"{b}_f_frtw", f"{b}_f_lev")]
    for mode in SLOT_MODES:
        pairs += [(f"riem_ewma_s_{mode}", f"euc_ewma_s_{mode}"), (f"riem_ewma_s_{mode}", f"le_ewma_s_{mode}"), (f"riem_ar_s_{mode}", f"riem_ewma_s_{mode}")]
    return [p for p in dict.fromkeys(pairs) if p[0] in have and p[1] in have]


def structure(series, folds, idx) -> tuple[list[dict], list[dict]]:
    """What each slot alignment leaves of the time of day: on the training set of the last fold (in sample) and on
    all test blocks, each aligned with the maps of its own fold (out of sample)."""
    cov, slot, day = series.cov, series.slot, series.day
    rows, rots = [], []
    last = folds[-1]
    half = day % 2
    for mode in SLOT_MODES:
        m, st = ("frtw", True) if mode == "frtws" else (mode, False)
        z_test = np.empty_like(cov[idx])
        pos = 0
        for f in folds:
            al = Align(m, cov, slot, f.train, stretch=st)
            z_test[pos:pos + len(f.test)] = al.z[f.test]
            pos += len(f.test)
        z_in = al.z[last.train]                            # the last fold's alignment
        a = slot_share(z_in, slot[last.train])
        b = slot_share(z_test, slot[idx])
        d = dispersion_match(z_in, slot[last.train], half[last.train])
        rows.append({"mode": mode, **{"in_" + k: v for k, v in a.items()}, **{"out_" + k: v for k, v in b.items()},
                     **{"disp_" + k: v for k, v in d.items()}})
    # how far the transport map is from naive whitening: frtw_j = U_j fr_j with U_j orthogonal
    al_t = Align("frtw", cov, slot, last.train)
    al_f = Align("fr", cov, slot, last.train)
    n = cov.shape[-1]
    for j in range(len(al_t.keys)):
        u = al_t.a[j] @ np.linalg.inv(al_f.a[j])
        ang = np.abs(np.angle(np.linalg.eigvals(u)))
        rots.append({"slot": int(al_t.keys[j]), "orth_error": float(np.abs(u @ u.T - np.eye(n)).max()),
                     "u_minus_i": float(np.sqrt(((u - np.eye(n)) ** 2).sum())), "u_minus_i_rel": float(np.sqrt(((u - np.eye(n)) ** 2).sum() / (2 * n))),
                     "max_angle_deg": float(np.degrees(ang.max())), "dist_slot_mean_to_mean": float(airm.dist(al_t.means[j], al_t.mean))})
    return rows, rots


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    cov, slot = series.cov, series.slot
    out = out_dir("b_alignment", config)
    names = list(make(series.per_day))
    F, info = run_folds(make, cov, slot, folds, n_jobs=n_jobs, chunks=chunks_for(names))
    t_run = time.time() - t0
    replaced = sanitize(F, cov, idx)
    po = per_obs_losses(F, cov, idx)
    rows = mean_table(po)
    for row in rows:
        nme = row["model"]
        row["stein_scale"] = float(stein_scale(F[nme][idx], cov[idx]).mean())
        row["replaced"] = replaced[nme]
        row["kappa_mean"] = float(np.mean([d["kappa"] for d in info[nme]]))
        row["h_folds"] = " ".join(str(d["h"].get("alpha", d["h"].get("p"))) for d in info[nme])
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(dm_table(po, pairs_for(names))).to_csv(out / "dm.csv", index=False)
    sl = slot[idx]
    pd.DataFrame([{"model": nme, "slot": int(j), "n": int((sl == j).sum()), **{k: float(po[nme][k][sl == j].mean()) for k in METRICS}}
                  for nme in names for j in np.unique(sl)]).to_csv(out / "by_slot.csv", index=False)
    write_json(out / "info.json", info)
    np.savez_compressed(out / "perobs.npz", names=np.array(names), idx=idx, **{k: np.stack([po[nme][k] for nme in names]) for k in METRICS})
    print(f"{config}: models {t_run:.0f}s", flush=True)

    if series.per_day > 1:
        rows, rots = structure(series, folds, idx)
        pd.DataFrame(rows).to_csv(out / "structure.csv", index=False)
        pd.DataFrame(rots).to_csv(out / "rotations.csv", index=False)
        print(f"{config}: structure {time.time() - t0:.0f}s", flush=True)

    # equivariance of the EWMA variants
    eq_names = list(make_eq(series.per_day))
    rows = []
    err = {nme: airm.dist(F[nme][idx], cov[idx]).mean() for nme in eq_names}
    tf = transforms(series)
    for gname in ("random", "units"):
        g = tf[gname]
        gi = np.linalg.inv(g)
        cg = sym(g @ cov @ g.T)
        Fg, info_g = run_folds(make_eq, cg, slot, folds, n_jobs=n_jobs)
        sanitize(Fg, cg, idx)
        for nme in eq_names:
            dd = airm.dist(F[nme][idx], sym(gi @ Fg[nme][idx] @ gi.T))
            rows.append({"config": config, "G": gname, "model": nme, "mean_dist": float(dd.mean()), "max_dist": float(dd.max()),
                         "rel": float(dd.mean() / err[nme]), "hyper_changed": int(sum(a["h"] != b["h"] for a, b in zip(info[nme], info_g[nme])))})
    pd.DataFrame(rows).to_csv(out / "equivariance.csv", index=False)
    write_json(out / "meta.json", {"config": config, "T": len(series), "n": cov.shape[1], "per_day": series.per_day, "folds": len(folds),
                                   "n_test": len(idx), "variants": names, "slot_modes": SLOT_MODES, "domain_modes": DOMAIN_MODES,
                                   "regimes": "terciles of an exponentially weighted mean (span one day, at least 5 windows) of log det / n of the matrices before the target; cut-offs from the training indices",
                                   "seconds_models": round(t_run, 1), "seconds_total": round(time.time() - t0, 1)})
    sc = {r["model"]: r for r in mean_table(po)}
    print(f"{config}: {time.time() - t0:.0f}s  qlike " + ", ".join(f"{k} {sc[k]['qlike']:.4f}" for k in names if k.startswith("riem_ewma")), flush=True)


def main(argv: list[str]) -> None:
    argv, n_jobs = pop_jobs(argv)
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
