"""r4_final: the frozen scorer of amendment A16 for the two fresh periods, checked on the development series.

    py -m experiments.r4_final --period {dev,f1,f2} --series <name> [<name> ...] [--jobs 12]
    py -m experiments.r4_final --period dev --series <names> --report-only     # tables again from the stored windows
    py -m experiments.r4_final --period dev --series <names> --check           # against the first ladder and frozen files
    py -m experiments.r4_final --period dev --freeze                           # results/r4_ladder/FROZEN.md

For every series it makes two runs: all assets of the series (`<name>`), and, as a labelled side run, the same with
copper removed before anything is fitted (`<name>_xHG`: the principal block of the realised matrices without HG).
The root set is taken from the data; pairs with a missing root are dropped. Walk-forward folds of the plan
(spdcov.data.standard_folds: 200 training days, 20-day test blocks). One worker per run and fold, at most 12.

Names: `--period dev` accepts `tick_*` and `v2_*` only, `f1` only `f1_*`, `f2` only `f2_*` (registered at run time by
importing experiments.r4_data_build, which is not imported for dev); `hold_`, `pre_`, `pre17_` are refused. A run with
`--period f1` or `f2` is refused unless the sha256 of this file and of spdcov/r4_ladder.py equal those recorded in
results/r4_ladder/FROZEN.md.

(i) Forecasts, per fold, every model fitted on the fold's training rows by its frozen code:
    har_matrix, har_arith, har_wins99, har_geocorr   spdcov.base_models.HarCore(<centre>, "qlike") (har_matrix is the
                      code of base_har_arith), no scale factor
    ewma, persistence spdcov.base_models.EwmaCore(None) through run_core (the code of base_ewma); F[t] = cov[t - 1]
    fin_riem_ar_xs    experiments.f1_final.make(per_day)["fin_riem_ar_xs"] (fit / predict)
    bank_nofactor     the filter bank of r3_rob_slot with its slot factor switched off (rung B:none of spdcov.r4_ladder)
    r3_rob_slot       experiments.r3_rob_models.final(per_day)["r3_rob_slot"], its own fit / predict (= rung B:full)
    H:scalar, H:asset, H:full, H:full_chol, H:av_fc    rungs on har_matrix (spdcov.r4_ladder)
    B:scalar, B:asset, B:full_chol, B:av_fc            rungs on the bank
    r3_avg            NOT fitted here: read from results/forecasts/<name>/r3_avg.npz when the frozen writers
                      (experiments.r3_rob_final, r3_eig_final, r3_avg_final, all by series name) have written it;
                      all-assets run only
  As in the frozen scripts a forecast that is not usable is replaced by the last matrix (riem_round2.sanitize; counted).
  Written to results/r4_final_forecasts/<period>/<run>/forecasts.npz (test rows).
(ii) Scores, per window (results/r4_final/<period>/<run>/windows.npz) and per fold (folds.csv):
    stein, frobenius
    q|<group>         mean over the directions of the group of q(u) = s/f - log(s/f) - 1, s = u'Su, f = u'Fu; directions
                      from the fold's training mean M: eigenvectors of M in correlation scale (top three, middle,
                      bottom third = the last round(n / 3)), outright contracts, the listed pairs present (minimum-
                      variance ratio of M), each asset hedged with all the others (column of M^-1); also per direction
    hedge|residual    each asset hedged with all the others by the model's own forecast, u = F^-1 e_i / (F^-1)_ii:
                      realised variance u'Su divided by the mean of S_ii over the test windows, mean over assets
    hedge|pairs       each listed pair with the model's ratio F_ij / F_jj, relative to the variance of the first leg
    hedge|minvar      realised variance of w = F^-1 1 / (1'F^-1 1) after dividing each asset by its training-mean
                      volatility
                      (also for `ref:static`, the hedge from the training mean, and `ref:oracle`, from S_t itself)
    last window of the session against the other windows (Stein)
(iii) Tables: results/r4_final/<period>/summary_<all|xHG>.md and comparisons_<all|xHG>.csv, pooled over the series
  given: fold-level relative difference, test blocks resampled jointly for the series (experiments.r3_test_score.
  pooled_by_calendar, 5000 draws, its seed); per series: ratio of means - 1 with the circular block bootstrap of
  experiments.f9_final (2000 draws, its seed). The comparisons are the list COMPARISONS below. `har_best` is the
  classical HAR with the lowest pooled Stein loss in the run itself (chosen after the fact, which favours the
  classical side); every comparison is also made against har_matrix.

Give all the series of a period in one call: the tables are pooled over the series of the call and
summary_<tag>.md / comparisons_<tag>.csv are overwritten by the next call (`--report-only` rebuilds them from the
stored windows of the series named, without fitting).

Deterministic; no random numbers outside the bootstrap seeds of the imported functions.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import base_models as bm
from spdcov import evaluate as ev
from spdcov import r4_ladder as L
from spdcov.data import ROOT, forecast_path, standard_folds, standard_series

OUT = ROOT / "results" / "r4_final"
FC = ROOT / "results" / "r4_final_forecasts"
FROZEN = ROOT / "results" / "r4_ladder" / "FROZEN.md"
FROZEN_FILES = ("spdcov/r4_ladder.py", "experiments/r4_final.py")
PREFIX = {"dev": ("tick_", "v2_"), "f1": ("f1_",), "f2": ("f2_",)}
NEVER = ("hold_", "pre_", "pre17_")
DROP = "HG"
CENTRES = ("matrix", "arith", "wins99", "geocorr")
HARS = tuple(f"har_{c}" for c in CENTRES)
RUNGS = {"H": ("scalar", "asset", "full", "full_chol", "av_fc"), "B": ("scalar", "asset", "full_chol", "av_fc")}
FILE_MODELS = ("r3_avg",)
BEST = "har_best"
MATRIX, BANK0, BANK = "har_matrix", "bank_nofactor", "r3_rob_slot"

# the comparisons (A against B); har_best is resolved in the report
COMPARISONS = ((BANK, BEST), (BANK0, BEST), (BANK, MATRIX), (BANK0, MATRIX), (BANK, BANK0), ("H:full", "H:asset"), (BANK, "B:asset"),
               ("H:full", BEST), ("H:asset", BEST), ("H:full", MATRIX), ("B:full_chol", BANK), ("fin_riem_ar_xs", BEST), (BANK, "fin_riem_ar_xs"),
               (BANK, "ewma"), ("r3_avg", BANK), ("r3_avg", BEST))
DETAIL = ((BANK, BEST), (BANK0, BEST), (BANK, MATRIX), (BANK0, MATRIX), ("H:full", "H:asset"), (BANK, "B:asset"))   # per pair and per asset
STEPS = (("H: none -> scalar", "H:scalar", MATRIX), ("H: scalar -> asset", "H:asset", "H:scalar"), ("H: asset -> full", "H:full", "H:asset"),
         ("H: none -> full", "H:full", MATRIX), ("H: full -> full_chol", "H:full_chol", "H:full"),
         ("H: asset -> av_fc (correlations)", "H:av_fc", "H:asset"), ("H: av_fc -> full (variances)", "H:full", "H:av_fc"),
         ("B: none -> scalar", "B:scalar", BANK0), ("B: scalar -> asset", "B:asset", "B:scalar"), ("B: asset -> full", BANK, "B:asset"),
         ("B: none -> full", BANK, BANK0), ("B: full -> full_chol", "B:full_chol", BANK),
         ("B: asset -> av_fc (correlations)", "B:av_fc", "B:asset"), ("B: av_fc -> full (variances)", BANK, "B:av_fc"))
HEDGE_MODELS = (BEST, MATRIX, "ewma", "persistence", BANK0, BANK, "H:asset", "H:full", "fin_riem_ar_xs", "ref:static", "ref:oracle")
Q_GROUPS = ("eig top 3", "eig middle", "eig bottom third", "eig all", "outright", "pairs", "hedged with all others")


# ---------------------------------------------------------------------------------------------- names and data

def check(period: str, name: str) -> None:
    if name.startswith(NEVER) or not name.startswith(PREFIX[period]):
        raise ValueError(f"{name}: not a series of period {period} (allowed prefixes {PREFIX[period]})")


def sha256(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def frozen_ok() -> bool:
    if not FROZEN.exists():
        return False
    text = FROZEN.read_text()
    return all(f"{sha256(p)}  {p}" in text for p in FROZEN_FILES)


def load(period: str, name: str, drop: tuple = ()):
    check(period, name)
    if period != "dev":
        import experiments.r4_data_build  # noqa: F401  (registers the periods f1, f2 with spdcov.data; nothing is run)
    s = standard_series(name)
    keep = [i for i, r in enumerate(s.roots) if r not in drop]
    if len(keep) < len(s.roots):
        s = dataclasses.replace(s, cov=np.ascontiguousarray(s.cov[:, keep][:, :, keep]), roots=[s.roots[i] for i in keep],
                                label=run_name(name, drop))
    return s


def run_name(name: str, drop: tuple = ()) -> str:
    return name + ("_x" + "".join(drop) if drop else "")


class _BaseCtx:
    """What spdcov.base_models.run_core needs of base_models.Ctx for the EWMA (no one-minute panel)."""

    def __init__(self, series, folds):
        self.series, self.folds, self.val_days, self.memo = series, folds, bm.VAL_DAYS, {}

    cov = property(lambda self: self.series.cov)
    per_day = property(lambda self: self.series.per_day)
    split = bm.Ctx.split
    empty = bm.Ctx.empty


# ---------------------------------------------------------------------------------------------- one fold

def hedges(f: np.ndarray, s: np.ndarray, m: np.ndarray, pairs: list) -> dict:
    """The hedges chosen from the forecasts f (T, n, n), realised on s; m the training mean (volatility scale of
    the minimum-variance portfolio). Realised and forecast variance of: each asset hedged with all others
    (u = F^-1 e_i / (F^-1)_ii, forecast variance 1 / (F^-1)_ii), each pair (e_i - (F_ij / F_jj) e_j), the
    minimum-variance portfolio of the volatility-scaled assets."""
    n = f.shape[-1]
    fi = np.linalg.inv(f)
    d = np.diagonal(fi, axis1=1, axis2=2)
    u = fi / d[:, None, :]
    out = {"res_real": np.einsum("tai,tab,tbi->ti", u, s, u), "res_fore": 1.0 / d}
    pr, pf = [], []
    for i, j in pairs:
        b = f[:, i, j] / f[:, j, j]
        pr.append(s[:, i, i] - 2 * b * s[:, i, j] + b * b * s[:, j, j])
        pf.append(f[:, i, i] - f[:, i, j] ** 2 / f[:, j, j])
    out["pair_real"] = np.stack(pr, 1) if pr else np.zeros((len(f), 0))
    out["pair_fore"] = np.stack(pf, 1) if pf else np.zeros((len(f), 0))
    sd = np.sqrt(np.diag(m))
    w0 = 1.0 / np.outer(sd, sd)
    ft, st = f * w0, s * w0
    x = np.linalg.solve(ft, np.ones((len(f), n, 1)))[..., 0]
    w = x / x.sum(1, keepdims=True)
    out["mv_real"] = np.einsum("ta,tab,tb->t", w, st, w)
    out["mv_fore"] = np.einsum("ta,tab,tb->t", w, ft, w)
    return out


def task(period: str, name: str, drop: tuple, i: int) -> dict:
    from experiments import f1_final
    from experiments import r3_rob_models as M
    from spdcov.riem_models import Ctx
    from spdcov.riem_round2 import sanitize
    t0 = time.time()
    s = load(period, name, drop)
    fold = standard_folds(s)[i]
    cov, slot, roots, per_day = s.cov, s.slot, list(s.roots), s.per_day
    train, test = np.asarray(fold.train), np.asarray(fold.test)
    res = L.run_fold(cov, slot, fold, M.final(per_day)[BANK], roots=roots, extras=False, sens=False, noadj=False)
    fin = res["final"]
    F = {MATRIX: fin["H:none"]}
    for c in CENTRES[1:]:
        F[f"har_{c}"] = L.har_fold(cov, slot, fold, c)[0][test]
    F["ewma"] = bm.run_core(_BaseCtx(s, [fold]), bm.EwmaCore(None), "none")[0][test]
    F["persistence"] = cov[test - 1]
    ctx = Ctx(cov, slot)
    m = f1_final.make(per_day)["fin_riem_ar_xs"]
    F["fin_riem_ar_xs"] = m.predict(ctx, m.fit(ctx, fold.train), fold.test)
    F[BANK0], F[BANK] = fin["B:none"], res["frozen"]
    for base, ks in RUNGS.items():
        for k in ks:
            F[f"{base}:{k}"] = fin[f"{base}:{k}"]
    replaced = {}
    for k in list(F):
        tmp = {k: np.full(cov.shape, np.nan)}
        tmp[k][test] = F[k]
        bad = sanitize(tmp, cov, test)[k]
        F[k] = L.sym(tmp[k][test])
        if bad:
            replaced[k] = bad
    for fm in FILE_MODELS:
        p = forecast_path(name, fm)
        if not drop and p.exists():
            with np.load(p) as z:
                F[fm] = L.sym(np.asarray(z["F"][test], float))
    for k, f in F.items():
        if not (np.isfinite(f).all() and np.linalg.eigvalsh(f)[:, 0].min() > 0):
            raise ValueError(f"{name} fold {i} {k}: a forecast is missing or not positive definite")
    c = cov[test]
    names = list(F)
    u, labels, info = res["dirs"]
    mtrain = cov[train].mean(0)
    pairs = [(a, b) for a, b in L.PAIRS if a in roots and b in roots]
    pidx = [(roots.index(a), roots.index(b)) for a, b in pairs]
    H = dict(F)
    H["ref:static"], H["ref:oracle"] = np.broadcast_to(mtrain, c.shape), c
    hed = [hedges(H[k], c, mtrain, pidx) for k in H]
    return {"fold": i, "names": names, "F": np.stack([F[k] for k in names]), "stein": np.stack([ev.loss_qlike(F[k], c) for k in names]),
            "frob": np.stack([ev.loss_frobenius(F[k], c) for k in names]), "q": np.stack([L.q_dir(F[k], c, u) for k in names]).astype(np.float32),
            "labels": labels, "hnames": list(H), "hed": {key: np.stack([h[key] for h in hed]) for key in hed[0]},
            "pairs": [f"{a}-{b}" for a, b in pairs], "pfirst": [p[0] for p in pidx], "sdiag": np.diagonal(c, axis1=1, axis2=2).copy(),
            "test": test, "eigenvalues": info["eigenvalues"], "replaced": replaced,
            "bfull_vs_frozen": float(np.abs(fin["B:full"] - res["frozen"]).max() / np.abs(res["frozen"]).max()),
            "har_coef": res["har_coef"], "sec": round(time.time() - t0, 1)}


def assemble(period: str, name: str, drop: tuple, parts: list[dict]) -> None:
    s = load(period, name, drop)
    run = run_name(name, drop)
    parts = sorted(parts, key=lambda p: p["fold"])
    names, hn = parts[0]["names"], parts[0]["hnames"]
    assert all(p["names"] == names and p["labels"] == parts[0]["labels"] for p in parts)
    test = np.concatenate([p["test"] for p in parts])
    cat = lambda key, ax=1: np.concatenate([p[key] for p in parts], ax)
    out = OUT / period / run
    out.mkdir(parents=True, exist_ok=True)
    (FC / period / run).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FC / period / run / "forecasts.npz", names=np.array(names), test=test, F=cat("F"))
    np.savez_compressed(out / "windows.npz", names=np.array(names), stein=cat("stein"), frob=cat("frob"), q=cat("q"), labels=np.array(parts[0]["labels"]),
                        hnames=np.array(hn), pairs=np.array(parts[0]["pairs"]), pfirst=np.array(parts[0]["pfirst"], dtype=int), sdiag=cat("sdiag", 0),
                        test=test, fold=np.concatenate([np.full(len(p["test"]), p["fold"]) for p in parts]), slot=s.slot[test],
                        date=np.asarray(s.dates)[s.day[test]].astype("datetime64[D]").astype(str), roots=np.array(s.roots),
                        eigenvalues=np.stack([p["eigenvalues"] for p in parts]),
                        **{k: np.concatenate([p["hed"][k] for p in parts], 1) for k in parts[0]["hed"]})
    meta = {"period": period, "series": name, "run": run, "dropped": list(drop), "roots": list(s.roots), "n": len(s.roots), "T": len(s.cov),
            "per_day": int(s.per_day), "days": int(len(s.dates)), "folds": len(parts), "n_test": int(len(test)), "models": names,
            "replaced_by_last_matrix": [p["replaced"] for p in parts], "bfull_vs_frozen_predict_max_rel": max(p["bfull_vs_frozen"] for p in parts),
            "har_coef_per_fold": [p["har_coef"] for p in parts], "seconds_per_fold": [p["sec"] for p in parts],
            "cpu_seconds": round(sum(p["sec"] for p in parts), 1), "sha256": {p: sha256(p) for p in FROZEN_FILES}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"{run}: n {len(s.roots)}, {len(parts)} folds, {len(test)} test windows, {len(names)} models, cpu {meta['cpu_seconds']} s, "
          f"replaced {sum(sum(p['replaced'].values()) for p in parts)}, B:full vs frozen predict {meta['bfull_vs_frozen_predict_max_rel']:.1e}", flush=True)


# ---------------------------------------------------------------------------------------------- report

class Run:
    """The per-window statistics of one run: X[statistic][model] -> (n_test,)."""

    def __init__(self, period: str, run: str):
        from experiments.f9_final import boot_index
        from experiments.r3_test_score import N_BOOT
        z = np.load(OUT / period / run / "windows.npz", allow_pickle=False)
        self.name, self.meta = run, json.loads((OUT / period / run / "meta.json").read_text())
        self.names = [str(x) for x in z["names"]]
        self.hnames = [str(x) for x in z["hnames"]]
        self.labels = [str(x) for x in z["labels"]]
        self.roots = [str(x) for x in z["roots"]]
        self.pairs = [str(x) for x in z["pairs"]]
        self.fold, self.slot, self.date = z["fold"], z["slot"], z["date"]
        self.per_day, self.n, self.n_test = int(self.meta["per_day"]), len(self.roots), len(self.fold)
        self.fold_ids = sorted(set(self.fold.tolist()))
        self.fold_pos = [np.flatnonzero(self.fold == j) for j in self.fold_ids]
        self.fold_dates = tuple((str(self.date[p[0]]), str(self.date[p[-1]])) for p in self.fold_pos)
        self.bi = boot_index(self.n_test, max(10, 5 * self.per_day), N_BOOT)
        self._bm = {}
        X = {"stein": dict(zip(self.names, z["stein"])), "frobenius": dict(zip(self.names, z["frob"]))}
        q, n = z["q"].astype(float), self.n
        nb = int(round(n / 3))
        eig = [self.labels.index(f"eig{k + 1}") for k in range(n)]
        self.groups = {"eig top 3": eig[:3], "eig middle": eig[3:n - nb], "eig bottom third": eig[n - nb:], "eig all": eig,
                       "outright": [i for i, lab in enumerate(self.labels) if lab.startswith("out:")],
                       "pairs": [i for i, lab in enumerate(self.labels) if lab.startswith("pair:")],
                       "hedged with all others": [i for i, lab in enumerate(self.labels) if lab.startswith("res:")]}
        self.group_text = {"eig top 3": "1-3", "eig middle": f"4-{n - nb}", "eig bottom third": f"{n - nb + 1}-{n}"}
        for g, cols in self.groups.items():
            if cols:
                X[f"q|{g}"] = {m: q[j][:, cols].mean(1) for j, m in enumerate(self.names)}
        for i, lab in enumerate(self.labels):
            X[f"q|{lab}"] = {m: q[j][:, i] for j, m in enumerate(self.names)}
        sd = z["sdiag"]
        mi = sd.mean(0)
        rr, rf, pr, pf = z["res_real"], z["res_fore"], z["pair_real"], z["pair_fore"]
        first = z["pfirst"]
        X["hedge|residual"] = {m: (rr[j] / mi).mean(1) for j, m in enumerate(self.hnames)}
        for i, r in enumerate(self.roots):
            X[f"hedge|res:{r}"] = {m: rr[j][:, i] / mi[i] for j, m in enumerate(self.hnames)}
        if len(self.pairs):
            X["hedge|pairs"] = {m: (pr[j] / mi[first]).mean(1) for j, m in enumerate(self.hnames)}
            for i, p in enumerate(self.pairs):
                X[f"hedge|pair:{p}"] = {m: pr[j][:, i] / mi[first[i]] for j, m in enumerate(self.hnames)}
        X["hedge|minvar"] = dict(zip(self.hnames, z["mv_real"]))
        self.X = X
        self.cal = {m: {"residual": float((rr[j].mean(0) / rf[j].mean(0)).mean()), "residual_per_asset": rr[j].mean(0) / rf[j].mean(0),
                        "pairs": float((pr[j].mean(0) / pf[j].mean(0)).mean()) if len(self.pairs) else np.nan,
                        "minvar": float(z["mv_real"][j].mean() / z["mv_fore"][j].mean())} for j, m in enumerate(self.hnames)}

    def alias(self, best: str) -> None:
        for d in self.X.values():
            if best in d:
                d[BEST] = d[best]
        self.cal[BEST] = self.cal[best]

    def bm(self, key: str, m: str) -> np.ndarray:
        from experiments.f9_final import boot_means
        if (key, m) not in self._bm:
            self._bm[key, m] = boot_means(self.X[key][m], self.bi)
        return self._bm[key, m]

    def rel(self, key: str, a: str, b: str) -> tuple:
        """ratio of means - 1 with its block-bootstrap interval."""
        xa, xb = self.X[key][a], self.X[key][b]
        lo, hi = np.quantile(self.bm(key, a) / self.bm(key, b) - 1.0, [0.025, 0.975])
        return float(xa.mean() / xb.mean() - 1.0), float(lo), float(hi)

    def step(self, key: str, a: str, b: str, ref: str) -> tuple:
        xa, xb, xr = self.X[key][a], self.X[key][b], self.X[key][ref]
        lo, hi = np.quantile((self.bm(key, a) - self.bm(key, b)) / self.bm(key, ref), [0.025, 0.975])
        return float((xa.mean() - xb.mean()) / xr.mean()), float(lo), float(hi)


def fold_step(a: np.ndarray, b: np.ndarray, ref: np.ndarray, fold_pos: list, rows: np.ndarray | None = None) -> np.ndarray:
    """(mean of a - mean of b over the fold) / mean of ref over the series; with `rows` (a mask) on those windows only."""
    if rows is None:
        return np.array([(a[p].mean() - b[p].mean()) / ref.mean() for p in fold_pos])
    out = []
    for p in fold_pos:
        p = p[rows[p]]
        out.append((a[p].mean() - b[p].mean()) / ref[rows].mean() if len(p) else np.nan)
    return np.array(out)


def pooled(runs: list, key: str, a: str, b: str, ref: str | None = None, rows=None) -> dict | None:
    """Pooled fold-level (A - B) / mean(ref) (ref = B when not given) over the runs that have the statistic and both
    models; test blocks resampled jointly for runs with the same blocks."""
    from experiments.r3_test_score import POOL_BOOT, pooled_by_calendar
    cal_keys, rel, cal = {}, [], []
    for s in runs:
        d = s.X.get(key, {})
        if a not in d or b not in d or (ref is not None and ref not in d):
            continue
        r = None if rows is None else rows(s)
        if r is not None and not r.any():
            continue
        rel.append(fold_step(d[a], d[b], d[b] if ref is None else d[ref], s.fold_pos, r))
        cal.append(cal_keys.setdefault(s.fold_dates, len(cal_keys)))
    return pooled_by_calendar(rel, cal, POOL_BOOT) if rel else None


def cell(m, lo=None, hi=None, d: int = 2) -> str:
    if m is None or not np.isfinite(m):
        return ""
    s = f"{100 * m:+.{d}f}"
    return s if lo is None else f"{s} [{100 * lo:+.{d}f}, {100 * hi:+.{d}f}]"


def pc(p: dict | None, d: int = 2) -> str:
    return "" if p is None else cell(p["mean"], p["lo"], p["hi"], d)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


LAST = lambda s: s.slot == s.per_day - 1
OTHER = lambda s: s.slot != s.per_day - 1


def report(period: str, runs: list, tag: str) -> dict:
    """summary_<tag>.md, comparisons_<tag>.csv and the per-fold csv of every run. Returns the pooled numbers."""
    for s in runs:
        rows = []
        for key, d in s.X.items():
            for m, x in d.items():
                for j, p in zip(s.fold_ids, s.fold_pos):
                    rows.append({"statistic": key, "model": m, "fold": j, "first_date": s.date[p[0]], "last_date": s.date[p[-1]], "n": len(p),
                                 "mean": float(x[p].mean())})
        pd.DataFrame(rows).to_csv(OUT / period / s.name / "folds.csv", index=False)
    best = min(HARS, key=lambda h: 0.0 if h == MATRIX else pooled(runs, "stein", h, MATRIX)["mean"])
    for s in runs:
        s.alias(best)
    models = [m for m in runs[0].names if all(m in s.names for s in runs)]
    intraday = any(s.per_day > 1 for s in runs)
    rec, num = [], {}

    def add(comp, stat, scope, p):
        if p is not None:
            rec.append({"comparison": comp, "statistic": stat, "scope": scope, "mean": p["mean"], "lo": p["lo"], "hi": p["hi"]})
            num[comp, stat, scope] = p["mean"]

    def tri(t):
        return {"mean": t[0], "lo": t[1], "hi": t[2]}

    n_set = sorted({s.n for s in runs})
    out = [f"# r4_final, period {period}, runs {tag}: " + ", ".join(s.name for s in runs), "",
           f"Assets per run: {', '.join(str(s.n) for s in runs)}. Test blocks per run: {', '.join(str(len(s.fold_ids)) for s in runs)}. "
           "Percent; negative = A lower (better); brackets are 95% intervals. Pooled: fold-level relative difference, test blocks resampled "
           "(5000 draws). Per series: ratio of means - 1, circular block bootstrap (2000 draws).", "",
           f"`har_best` = `{best}`: the classical HAR with the lowest pooled Stein loss in these runs (chosen after the fact).", ""]

    # 1. every model against har_matrix and against the best classical HAR
    out += ["## 1. Every model against the classical HAR (Stein; Frobenius pooled)", ""]
    rows = []
    for m in models:
        row = {"model": m, "mean Stein (mean of series)": f"{np.mean([s.X['stein'][m].mean() for s in runs]):.4f}"}
        for ref, lab in ((MATRIX, "har_matrix"), (BEST, f"har_best ({best})")):
            for key in ("stein", "frobenius"):
                p = None if m == ref or (ref == BEST and m == best) else pooled(runs, key, m, ref)
                add(f"{m} vs {lab.split(' ')[0]}", key, "pooled", p)
                row[f"{key} vs {lab} %"] = pc(p, 2 if key == "stein" else 1)
        for s in runs:
            t = None if m == best else s.rel("stein", m, BEST)
            if t is not None:
                add(f"{m} vs har_best", "stein", s.name, tri(t))
            row[f"{s.name}: Stein vs har_best %"] = "" if t is None else cell(*t)
        rows.append(row)
    out += [md(pd.DataFrame(rows)), ""]

    # 2. steps
    out += ["## 2. Steps (later rung minus earlier rung, percent of the Stein loss of har_matrix)", ""]
    rows = []
    for lab, a, b in STEPS:
        p = pooled(runs, "stein", a, b, MATRIX)
        add(lab, "stein step", "pooled", p)
        row = {"step": lab, "pooled": pc(p)}
        for s in runs:
            t = s.step("stein", a, b, MATRIX)
            add(lab, "stein step", s.name, tri(t))
            row[s.name] = cell(*t)
        rows.append(row)
    out += [md(pd.DataFrame(rows)), ""]

    # 3. the comparisons by statistic
    comps = [(a, b) for a, b in COMPARISONS if a in runs[0].X["stein"] and b in runs[0].X["stein"]]
    gt = runs[0].group_text
    glab = {g: (f"{g} (ranks {gt[g]})" if g in gt and len(n_set) == 1 else g) for g in Q_GROUPS}
    out += ["## 3. Comparisons: losses and directional loss q by group (pooled relative difference A against B, %)", ""]
    rows = []
    for a, b in comps:
        name = f"{a} vs {b}"
        row = {"A vs B": name}
        for key in ("stein", "frobenius") + tuple(f"q|{g}" for g in Q_GROUPS):
            p = pooled(runs, key, a, b)
            add(name, key, "pooled", p)
            row[glab.get(key[2:], key)] = pc(p, 1)
        rows.append(row)
    out += [md(pd.DataFrame(rows)), ""]
    out += ["## 4. Comparisons: hedges chosen by the model, and the last window of the session (pooled relative difference, %)", "",
            "Realised variance of the hedged positions (A against B); Stein loss in the last window and in the other windows.", ""]
    rows = []
    for a, b in comps:
        name = f"{a} vs {b}"
        row = {"A vs B": name}
        for key in ("hedge|residual", "hedge|pairs", "hedge|minvar"):
            p = pooled(runs, key, a, b)
            add(name, key, "pooled", p)
            row[key] = pc(p, 1)
        if intraday:
            for lab, sel in (("stein, last window", LAST), ("stein, other windows", OTHER)):
                p = pooled(runs, "stein", a, b, None, sel)
                add(name, lab, "pooled", p)
                row[lab] = pc(p, 1)
        rows.append(row)
    out += [md(pd.DataFrame(rows)), ""]

    # 5. hedges per model
    out += ["## 5. Hedges chosen by the model, per model", "",
            "Share left: mean realised variance of the hedged position / mean realised variance of the asset (first leg for pairs), mean over "
            "assets (pairs). Calibration: mean realised / mean forecast variance of the hedged position, mean over assets (pairs). Minimum-variance "
            "portfolio of the volatility-scaled assets: mean realised variance, and realised / forecast. `ref:static`: hedge from the fold's "
            "training mean; `ref:oracle`: hedge from the realised matrix itself.", ""]
    rows = []
    hm = [m for m in HEDGE_MODELS if all(m in s.X["hedge|residual"] for s in runs)]
    for m in hm:
        row = {"model": m if m != BEST else f"har_best ({best})"}
        for key, cal, lab in (("hedge|residual", "residual", "hedged with all others"), ("hedge|pairs", "pairs", "pairs"), ("hedge|minvar", "minvar", "min-variance")):
            if not all(key in s.X for s in runs):
                continue
            v = float(np.mean([s.X[key][m].mean() for s in runs]))
            row[f"{lab}: " + ("share left" if key != "hedge|minvar" else "realised variance")] = f"{v:.4f}"
            row[f"{lab}: calibration"] = f"{np.mean([s.cal[m][cal] for s in runs]):.3f}"
            p = None if m in (BEST, best) else pooled(runs, key, m, BEST)
            add(f"{m} vs har_best", key, "pooled", p)
            row[f"{lab}: vs har_best %"] = pc(p, 1)
        rows.append(row)
    out += [md(pd.DataFrame(rows)), ""]
    if len({tuple(s.roots) for s in runs}) == 1:
        out += ["Share of the asset's variance left after the hedge with all the others, per asset (mean of the series):", ""]
        rows = []
        for r in runs[0].roots:
            row = {"asset": r}
            for m in hm:
                row[m] = f"{np.mean([s.X[f'hedge|res:{r}'][m].mean() for s in runs]):.3f}"
            p = pooled(runs, f"hedge|res:{r}", BANK, BEST)
            add(f"{BANK} vs har_best", f"hedge|res:{r}", "pooled", p)
            row[f"{BANK} vs har_best %"] = pc(p, 1)
            rows.append(row)
        out += [md(pd.DataFrame(rows)), ""]
        if runs[0].pairs:
            out += ["Share of the first leg's variance left after the pair hedge, per pair:", ""]
            rows = []
            for pr in runs[0].pairs:
                row = {"pair": pr}
                for m in hm:
                    row[m] = f"{np.mean([s.X[f'hedge|pair:{pr}'][m].mean() for s in runs]):.3f}"
                p = pooled(runs, f"hedge|pair:{pr}", BANK, BEST)
                add(f"{BANK} vs har_best", f"hedge|pair:{pr}", "pooled", p)
                row[f"{BANK} vs har_best %"] = pc(p, 1)
                rows.append(row)
            out += [md(pd.DataFrame(rows)), ""]

    # 6. per direction
    if len({tuple(s.labels) for s in runs}) == 1:
        det = [(a, b) for a, b in DETAIL if a in runs[0].X["stein"] and b in runs[0].X["stein"]]
        for title, pre in (("Listed pairs (static ratio of the training mean)", "pair:"), ("Outright contracts", "out:"),
                           ("Each asset hedged with all the others (training mean)", "res:"), ("Eigenvectors of the training mean, correlation scale", "eig")):
            out += [f"## 6. Directional loss q per direction: {title} (pooled relative difference, %)", ""]
            rows = []
            for lab in [x for x in runs[0].labels if x.startswith(pre)]:
                row = {"direction": lab, "q of har_best": f"{np.mean([s.X[f'q|{lab}'][BEST].mean() for s in runs]):.4f}"}
                for a, b in det:
                    p = pooled(runs, f"q|{lab}", a, b)
                    add(f"{a} vs {b}", f"q|{lab}", "pooled", p)
                    row[f"{a} vs {b}"] = pc(p, 1)
                rows.append(row)
            out += [md(pd.DataFrame(rows)), ""]

    out += ["## Checks", "", md(pd.DataFrame([{"run": s.name, "assets": s.n, "test windows": s.n_test, "folds": len(s.fold_ids),
                                                "forecasts replaced by the last matrix": sum(sum(d.values()) for d in s.meta["replaced_by_last_matrix"]),
                                                "B:full vs frozen predict (max rel diff)": f"{s.meta['bfull_vs_frozen_predict_max_rel']:.1e}",
                                                "cpu seconds": s.meta["cpu_seconds"]} for s in runs])), ""]
    (OUT / period / f"summary_{tag}.md").write_text("\n".join(out) + "\n")
    pd.DataFrame(rec).to_csv(OUT / period / f"comparisons_{tag}.csv", index=False)
    print(f"written {OUT / period / f'summary_{tag}.md'}; har_best = {best}", flush=True)
    return num


# ---------------------------------------------------------------------------------------------- checks on development

def check_dev(names: list[str]) -> None:
    """The development runs against (a) the first ladder (results/r4_ladder/raw, 18 assets, experiments.r4_ladder_run),
    (b) the frozen forecast files of results/forecasts (18 assets), (c) the 17-asset references of round three
    (results/r3_eigframe/refs17, experiments.r3_eig_refs17). Largest absolute difference of per-window losses."""
    same = {MATRIX: ("H:none", "ref:base_har_arith"), BANK0: ("B:none",), BANK: ("B:full", "ref:r3_rob_slot")}
    same.update({f"{b}:{k}": (f"{b}:{k}",) for b, ks in RUNGS.items() for k in ks})
    files = {MATRIX: "base_har_arith", "har_wins99": "base_har_wins99", "har_geocorr": "base_har_geocorr", "ewma": "base_ewma",
             "persistence": "base_persistence", "fin_riem_ar_xs": "fin_riem_ar_xs", BANK: "r3_rob_slot"}
    refs17 = {MATRIX: "base_har_arith", "har_wins99": "base_har_wins99", "har_geocorr": "base_har_geocorr", "fin_riem_ar_xs": "fin_riem_ar_xs"}
    res = {"ladder18": {}, "files18": {}, "refs17": {}, "pooled18": {}}
    for name in names:
        L.check_name(name)
        s = Run("dev", name)
        z = np.load(ROOT / "results" / "r4_ladder" / "raw" / f"{name}.npz")
        ln = [str(x) for x in z["names"]]
        for m, others in same.items():
            for o in others:
                for key, arr in (("stein", z["stein"]), ("frobenius", z["frob"])):
                    d = float(np.abs(s.X[key][m] - arr[ln.index(o)]).max())
                    res["ladder18"][f"{name}|{m}={o}|{key}"] = d
        series = standard_series(name)
        test = np.load(OUT / "dev" / name / "windows.npz")["test"]
        for m, f in files.items():
            p = forecast_path(name, f)
            if p.exists():
                with np.load(p) as zz:
                    ff = L.sym(np.asarray(zz["F"][test], float))
                res["files18"][f"{name}|{m}={f}|stein"] = float(np.abs(s.X["stein"][m] - ev.loss_qlike(ff, series.cov[test])).max())
        p = ROOT / "results" / "r3_eigframe" / "refs17" / f"{name}.npz"
        if p.exists() and (OUT / "dev" / run_name(name, (DROP,)) / "windows.npz").exists():
            s17 = Run("dev", run_name(name, (DROP,)))
            with np.load(p) as zz:
                for m, f in refs17.items():
                    res["refs17"][f"{name}|{m}={f}|stein"] = float(np.abs(s17.X["stein"][m] - zz[f"{f}|qlike"]).max())
    runs = [Run("dev", n) for n in names]
    lp = pd.read_csv(ROOT / "results" / "r4_ladder" / "ladder_pooled.csv").set_index("rung")
    for m, others in same.items():
        o = others[0]
        if m != MATRIX and o in lp.index:
            p = pooled(runs, "stein", m, MATRIX)
            res["pooled18"][f"{m}={o}"] = max(abs(p["mean"] - lp.loc[o, "stein_vs_har"]), abs(p["lo"] - lp.loc[o, "stein_vs_har_lo"]),
                                              abs(p["hi"] - lp.loc[o, "stein_vs_har_hi"]))
    summary = {k: {"comparisons": len(v), "largest_abs_difference": max(v.values()) if v else None,
                   "where": max(v, key=v.get) if v else None} for k, v in res.items()}
    (OUT / "dev" / "check.json").write_text(json.dumps({"summary": summary, "all": res}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


def freeze() -> None:
    lines = ["# Frozen for the two fresh periods (amendment A16)", "",
             f"Recorded {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} (UTC). sha256 of the two files; `experiments/r4_final.py --period f1|f2` "
             "refuses to run when either differs.", "", "```"]
    lines += [f"{sha256(p)}  {p}" for p in FROZEN_FILES]
    lines += ["```", "", "Imported frozen project files at the same time (for the record):", "", "```"]
    lines += [f"{sha256(p)}  {p}" for p in ("spdcov/robust.py", "spdcov/base_models.py", "spdcov/riem_round2.py", "spdcov/riem_models.py", "spdcov/evaluate.py",
                                            "spdcov/airm.py", "spdcov/data.py", "experiments/r3_rob_models.py", "experiments/f1_final.py",
                                            "experiments/f9_final.py", "experiments/r3_test_score.py")]
    lines += ["```", ""]
    FROZEN.write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", required=True, choices=sorted(PREFIX))
    ap.add_argument("--series", nargs="+", default=[])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        if args.period != "dev":
            raise SystemExit("--freeze goes with --period dev")
        return freeze()
    for name in args.series:
        check(args.period, name)
    if args.period != "dev" and not frozen_ok():
        raise SystemExit(f"period {args.period}: the hashes of {FROZEN_FILES} are not those of {FROZEN}; not run")
    if args.check:
        if args.period != "dev":
            raise SystemExit("--check is for the development series")
        return check_dev(args.series)
    t0 = time.time()
    sides = {}
    for name in args.series:
        roots = list(load(args.period, name).roots)
        sides[name] = [()] + ([(DROP,)] if DROP in roots else [])
    if not args.report_only:
        tasks = [(name, drop, i) for name in args.series for drop in sides[name]
                 for i in range(len(standard_folds(load(args.period, name, drop))))]
        tasks.sort(key=lambda t: -t[2])
        res = Parallel(n_jobs=max(1, min(args.jobs, 12, len(tasks))))(delayed(task)(args.period, n, d, i) for n, d, i in tasks)
        for name in args.series:
            for drop in sides[name]:
                assemble(args.period, name, drop, [r for (n, d, _), r in zip(tasks, res) if n == name and d == drop])
        print(f"fitted and scored in {time.time() - t0:.0f} s wall", flush=True)
    report(args.period, [Run(args.period, n) for n in args.series], "all")
    x = [Run(args.period, run_name(n, (DROP,))) for n in args.series if len(sides[n]) > 1]
    if x:
        report(args.period, x, "xHG")


if __name__ == "__main__":
    main()
