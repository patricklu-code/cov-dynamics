"""r3_eig_premise: where does the persistent variation of the covariance matrix sit, relative to a frame?

    py -m experiments.r3_eig_premise [--configs <dev names>] [--jobs 6]

For every development series and every standard fold, with everything estimated on the fold's training rows or on
days before the windows that are measured (as a forecaster would have it):

  - the time of day is removed by transport of the slot Frechet means to the common Frechet mean M (training rows);
  - a base point B is the mean (of chart logs at M) of the L days before each 5-day segment of the test block,
    L in {5, 20, 60}, or M itself ("long");
  - x_t = logm(B^-1/2 Z_t B^-1/2) is the deviation of window t from the base, a tangent vector at B;
  - the inner product <x_t, x_{t+k}> is split by a frame W into level, the rest of the variance subspace of the
    frame (changes of the variances of the frame's portfolios at constant correlations) and the rest (changes of
    their correlations), by orthogonal projection in the affine-invariant metric at B (spdcov.eigframe.variance_parts).

Lags: k = 0 is the observed squared deviation (signal and measurement noise); k = 1 window, 1 day and 5 days are
cross moments of different windows, whose measurement noise is independent, so they contain only variation that
persists that long. For the bar series the two half-sample estimates of the same window (odd and even minutes) give
the noise-free squared deviation, transient variation included ("halves").

Frames: asset (W = I), lowdin (B^-1/2, the symmetric orthogonalisation of the assets: the share is that of the
diagonal of x), hedge (B^-1: every asset hedged against all others), jd (joint diagonaliser of the persistent second
moment at M, training rows), eig (eigenvectors of B), eigc (eigenvectors of the correlation matrix of B), pencil
(generalised eigenvectors of (B, M)), random (a random orthogonal frame in coordinates whitened at B; expectation
of level + variance: 2 / (n + 1)). At base M also `pca`: the span of the level and the n - 1 leading
principal directions of the persistent second moment (training rows), an n-dimensional subspace without the frame
structure, as an upper reference.

Output: results/r3_eigframe/premise/{<config>.json, TABLES.md}. Seed 20261128 (random frames, bootstrap).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import r3_eig_common as rc
from spdcov import airm, eigframe as ef
from spdcov.airm import logm, sym

OUT = rc.OUT / "premise"
SEED = 20261128
BASES = (5, 20, 60, None)
SEG_DAYS = 5
FRAMES = ("asset", "lowdin", "hedge", "jd", "eig", "eigc", "pencil", "random", "pca")
PARTS = ("total", "level", "variance", "rest")


def half_series(name: str, series):
    """Odd-minute and even-minute realized matrices of every window (bar series only), each rescaled to the window."""
    if not name.startswith("v2_"):
        return None
    from spdcov import diagnostics as dg
    from spdcov.data import panel_for
    panel = panel_for(name).select(list(series.roots))
    r = dg.window_returns(panel.ret, int(series.window))
    a, b = dg.split_half(r, "oddeven", shrink=series.shrink)
    n = a.shape[-1]
    a, b = a.reshape(-1, n, n), b.reshape(-1, n, n)
    if len(a) != len(series.cov):
        raise ValueError("half-sample series does not line up")
    return a, b


def roots_of(b: np.ndarray):
    w, q = np.linalg.eigh(b)
    return (q * np.sqrt(w)) @ q.T, (q / np.sqrt(w)) @ q.T


def measure(name: str) -> dict:
    data = rc.Data(name)
    cov, slot, day, K, n = data.cov, data.slot, data.day, data.per_day, data.cov.shape[-1]
    T, n_days = len(cov), int(day.max()) + 1
    lags = {"0": 0, "1w": 1, "1d": K, "5d": 5 * K}
    maxlag = max(lags.values())
    halves = half_series(name, data.series)
    rng = np.random.default_rng(SEED)
    acc: dict = {}

    def add(key, values, days):
        if key not in acc:
            acc[key] = np.zeros(n_days)
        np.add.at(acc[key], days, values)

    jd_train = []
    for fold in data.folds:
        end = min(T, int(fold.test.max()) + 1 + maxlag)
        prep = ef.Prep(cov, slot, day, fold.train, "frt", end)
        m_root, m_ir = prep.mean_roots
        rows = prep.rows
        pa = rows[np.isin(rows + 1, rows)]
        v_jd = ef.jd_frame(prep.logs, pa, pa + 1)
        w_jd = m_ir @ v_jd
        # training-sample diagonal share of the persistent moment in the jd frame, and of a random frame
        xj = np.einsum("ai,tab,bj->tij", v_jd, prep.logs[pa], v_jd)
        yj = np.einsum("ai,tab,bj->tij", v_jd, prep.logs[pa + 1], v_jd)
        jd_train.append(float(np.einsum("tii,tii->", xj, yj) / np.einsum("tij,tij->", xj, yj)))
        # principal subspace of the persistent moment: level direction plus the n - 1 leading directions
        g = ef.persistent_moment(prep.logs, pa, pa + 1)
        e_lev = airm.vech(np.eye(n)) / np.sqrt(n)
        proj = np.eye(len(g)) - np.outer(e_lev, e_lev)
        lam, vec = np.linalg.eigh(proj @ g @ proj)
        e_pca = np.column_stack([e_lev, vec[:, np.argsort(-lam)[: n - 1]]])
        if halves is not None:
            za = sym(prep.a[prep.slot] @ halves[0][:end] @ np.swapaxes(prep.a[prep.slot], -1, -2))
            zb = sym(prep.a[prep.slot] @ halves[1][:end] @ np.swapaxes(prep.a[prep.slot], -1, -2))
        d_first, d_last = int(day[fold.test[0]]), int(day[fold.test[-1]])
        for d0 in range(d_first, d_last + 1, SEG_DAYS):
            a, b = prep.day_range(d0, min(d0 + SEG_DAYS, d_last + 1))
            if b <= a:
                continue
            hi = min(end, b + maxlag)
            for L in BASES:
                if L is None:
                    base = prep.mean_fr
                else:
                    i0, i1 = prep.day_range(d0 - L, d0)
                    base = prep.slow_mean(i0, i1, "logw")
                root, iroot = roots_of(base)
                x = logm(sym(iroot @ prep.z[a:hi] @ iroot))
                frames = {"asset": np.eye(n), "lowdin": iroot, "hedge": ef.frame_matrix("hedge", base),
                          "jd": w_jd, "eig": np.linalg.eigh(base)[1], "eigc": ef.frame_matrix("eigc", base),
                          "random": iroot @ np.linalg.qr(rng.standard_normal((n, n)))[0]}
                if L is not None:
                    frames["pencil"] = ef.frame_matrix("pencil", base, m_ir)
                t = np.arange(a, b)
                pairs = {}
                for lab, lag in lags.items():
                    ok = t + lag < hi
                    pairs[lab] = (x[t[ok] - a], x[t[ok] + lag - a], day[t[ok]])
                if halves is not None:
                    xa = logm(sym(iroot @ za[a:b] @ iroot))
                    xb = logm(sym(iroot @ zb[a:b] @ iroot))
                    pairs["halves"] = (xa, xb, day[t])
                for lab, (u, v, dd) in pairs.items():
                    for fr, w in frames.items():
                        parts = ef.variance_parts(u, v, w, root, iroot)
                        for p in PARTS:
                            add((str(L), fr, lab, p), parts[p], dd)
                    if L is None:
                        cu, cv = airm.vech(u) @ e_pca, airm.vech(v) @ e_pca
                        tot = np.einsum("tab,tab->t", u, v)
                        lev = cu[:, 0] * cv[:, 0]
                        subs = (cu * cv).sum(1)
                        for p, val in zip(PARTS, (tot, lev, subs - lev, tot - subs)):
                            add((str(L), "pca", lab, p), val, dd)

    # shares with a day-block bootstrap (blocks of 10 days over the test days)
    test_days = np.unique(day[data.idx])
    brng = np.random.default_rng(SEED + 1)
    nb = int(np.ceil(len(test_days) / 10))
    starts = brng.integers(0, len(test_days), (1000, nb))
    bidx = ((starts[:, :, None] + np.arange(10)[None, None]) % len(test_days)).reshape(1000, -1)[:, : len(test_days)]
    rows = []
    for (L, fr, lab, p), v in acc.items():
        if p != "total":
            continue
        tot = v[test_days]
        row = {"config": name, "base": L, "frame": fr, "lag": lab, "mean_total": float(tot.sum() / len(data.idx))}
        for q in ("level", "variance", "rest"):
            part = acc[(L, fr, lab, q)][test_days]
            row[q] = float(part.sum() / tot.sum())
        sub_ = (acc[(L, fr, lab, "level")] + acc[(L, fr, lab, "variance")])[test_days]
        bs = sub_[bidx].sum(1) / tot[bidx].sum(1)
        row["in_frame"] = float(sub_.sum() / tot.sum())
        row["in_frame_lo"], row["in_frame_hi"] = (float(q) for q in np.quantile(bs, [0.025, 0.975]))
        rows.append(row)
    out = {"config": name, "n": n, "per_day": K, "random_expectation": 2.0 / (n + 1), "rows": rows,
           "jd_train_diag_share": float(np.mean(jd_train)), "seed": SEED, "n_test_days": int(len(test_days))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    return out


def write_tables(configs: list[str]) -> None:
    res = {c: json.loads((OUT / f"{c}.json").read_text()) for c in configs if (OUT / f"{c}.json").exists()}
    L = ["# Premise: share of the variation that lies in the variance subspace of a frame", "",
         "Written by experiments/r3_eig_premise.py. `in frame` = level + variances of the frame's portfolios, as a share of the inner "
         "product <x_t, x_{t+k}> of deviations from the base point (95% interval: block bootstrap over test days). Lag 0 is the observed "
         "squared deviation (with measurement noise); `halves` the noise-free squared deviation (bar series); 1w, 1d, 5d the part "
         "that persists one window, one day, five days. Base: mean of the L days before the segment, or the long-run mean M. "
         "A direction drawn at random has 2/(n+1): 10.5% for 18 assets, 28.6% for six.", ""]
    for lab in ("1w", "1d", "5d", "halves", "0"):
        L += [f"## Lag {lab}: in-frame share (level share in parentheses)", ""]
        for base in ("5", "20", "60", "None"):
            L += [f"Base: {'long-run mean' if base == 'None' else base + ' days'}", "",
                  "| config | mean <x, x'> | " + " | ".join(FRAMES) + " |", "|---|---|" + "---|" * len(FRAMES)]
            for c, r in res.items():
                rows = {x["frame"]: x for x in r["rows"] if x["base"] == base and x["lag"] == lab}
                if not rows:
                    continue
                cells = []
                for fr in FRAMES:
                    x = rows.get(fr)
                    cells.append("" if x is None else f"{100 * x['in_frame']:.0f}% [{100 * x['in_frame_lo']:.0f}, {100 * x['in_frame_hi']:.0f}] ({100 * x['level']:.0f}%)")
                L.append(f"| {c} | {rows['asset']['mean_total']:.2f} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["## Training-sample diagonal share of the persistent moment in the jd frame (mean over folds)", "",
          "| config | share | random expectation |", "|---|---|---|"]
    for c, r in res.items():
        L.append(f"| {c} | {100 * r['jd_train_diag_share']:.0f}% | {100 * r['random_expectation']:.1f}% |")
    (OUT / "TABLES.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=rc.DEV)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    for c in args.configs:
        rc.check_name(c)
    from joblib import Parallel, delayed
    Parallel(n_jobs=min(args.jobs, 6))(delayed(measure)(c) for c in args.configs)
    write_tables(rc.DEV)
    print((OUT / "TABLES.md").read_text())


if __name__ == "__main__":
    main()
