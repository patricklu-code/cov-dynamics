"""Every estimator on the real data, for each window length, with 18 assets and with the six-asset panel.

    python -m experiments.t03_estimators            # compute and store the matrices, then the metrics
    python -m experiments.t03_estimators --metrics  # metrics only, from the stored matrices
    python -m experiments.t03_estimators --windows 95 --tag _w95   # the window of the first pass (two per day)

Estimators
    bar_1m           one-minute bar returns of the panel (the first pass of the project), for reference
    cal_mid_<s>s     mid-quotes, previous tick, <s>-second returns, averaged over the one-second grid offsets
    cal_trade_60s    the same on last trade prices at 60 seconds
    rt_rc            refresh-time trades, plain realized covariance
    rt_rk            refresh-time trades, Parzen realized kernel, bandwidth rule of the module
    rt_rk_x2         the same with twice the bandwidth
    rt_pa            refresh-time trades, pre-averaging with K = ceil(0.5 sqrt(m)), no bias correction (positive semidefinite)
Stored in data/ticks/est/<panel>_w<window>.npz with the two half-sample versions of each (name_a, name_b).

Metrics per (panel, window, estimator), written to results/t_ticks/estimators.csv
    conditioning     share of numerically singular matrices (correlation condition number above 1e8 or a zero
                     variance), quantiles of the correlation condition number, and the smallest weight on the
                     diagonal in {0, .01, .02, .05, .1, .2} that brings every matrix below 1e3
    consecutive      squared affine-invariant distance between consecutive windows (inside a day; between days
                     for the 280-minute window)
    split sample     squared distance between the two half-sample estimates of the same window; the same between
                     half-sample estimates of consecutive windows (averaged over the four pairings)
    noise share      (a) split / f / consecutive, f = split-sample distance over the distance between two
                     independent full estimates of the same matrix in the calibrated simulation;
                     (b) 1 - (cross - split) / consecutive, which needs no simulation but assumes that squared
                     distances of signal and noise add
    next window      how well the matrix of window t predicts an independent proxy of window t+1 (five-minute
                     subsampled mid-quote covariance): Gaussian likelihood loss tr(F^-1 C) + log det F, squared
                     Frobenius distance of the correlation matrices, and of the covariances in units of each
                     asset's average variance. Bias and noise of an estimator both raise these; the change of the
                     true covariance from t to t+1 is common to all estimators.
All distances and the likelihood loss use the matrices shrunk by 0.05 toward the diagonal unless stated (`_s0`).
Cross-estimator distances for the same window are written to results/t_ticks/cross_estimator.json.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from experiments import t_common as tc
from spdcov import airm, rk
from spdcov.data import SIX
from spdcov.rcov import realized_cov, shrink_to_diagonal, to_corr

EST_DIR = tc.TICKS / "est"
CORE = ["bar_1m", "cal_mid_10s", "cal_mid_30s", "cal_mid_60s", "rt_rc", "rt_rk", "rt_rk_x2"]
SHRINK = 0.05
SIM_NAME = {"rt_rk": "rt_rk_rule", "rt_rk_x2": "rt_rk_rule_x2", "rt_pa": "rt_pa_theta0.5"}


def bar_halves(ret: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    days, minutes, n = ret.shape
    k = minutes // window
    r = ret[:, : k * window].reshape(days, k, window, n)
    h = window // 2
    ra, rb = r[:, :, 0:2 * h:2], r[:, :, 1:2 * h:2]
    return (window / h) * np.einsum("dkti,dktj->dkij", ra, ra), (window / h) * np.einsum("dkti,dktj->dkij", rb, rb)


def compute(panel: str, roots: list[str], window: int) -> dict:
    idx = tc.cols(roots)
    out = {}
    z = np.load(tc.PANEL)
    ret = z["ret"][:, :, idx]
    out["bar_1m"] = realized_cov(ret, window)
    out["bar_1m_a"], out["bar_1m_b"] = bar_halves(ret, window)
    tgrid = np.asarray(tc.trade_grid_cached()[:, :, idx])
    out["cal_trade_60s"] = rk.calendar_cov(tgrid, window, 60)
    out["cal_trade_60s_a"], out["cal_trade_60s_b"] = rk.calendar_halves(tgrid, window, 60)
    if tc.quotes_available():
        qgrid = np.asarray(tc.quote_grid_cached()[:, :, idx])
        for s in tc.CAL_INTERVALS:
            out[f"cal_mid_{s}s"] = rk.calendar_cov(qgrid, window, s)
            out[f"cal_mid_{s}s_a"], out[f"cal_mid_{s}s_b"] = rk.calendar_halves(qgrid, window, s)
        out["proxy_mid_300s"] = rk.calendar_cov(qgrid, window, 300)
        del qgrid
    out["proxy_trade_300s"] = rk.calendar_cov(tgrid, window, 300)
    del tgrid
    ticks = rk.load_ticks(roots)
    st = tc.noise_stats_cached()
    om, iv = st["omega2"][:, idx], st["iv"][:, idx]
    e = rk.refresh_estimates(ticks, window, which=("rc", "rk"), omega2=om, iv=iv, halves=True, n_jobs=tc.N_JOBS)
    for name in ("rc", "rk"):
        for suffix in ("", "_a", "_b"):
            out[f"rt_{name}{suffix}"] = e[name + suffix]
    out["n_refresh"], out["h_rk"] = e["n_refresh"], e["h"]
    e = rk.refresh_estimates(ticks, window, which=("rk",), omega2=om, iv=iv, h_scale=2.0, halves=True, n_jobs=tc.N_JOBS)
    for suffix in ("", "_a", "_b"):
        out[f"rt_rk_x2{suffix}"] = e["rk" + suffix]
    e = rk.refresh_estimates(ticks, window, which=("pa",), theta=0.5, halves=True, n_jobs=tc.N_JOBS)
    for suffix in ("", "_a", "_b"):
        out[f"rt_pa{suffix}"] = e["pa" + suffix]
    return out


def names_in(z) -> list[str]:
    skip = ("n_refresh", "h_rk")
    return [k for k in z.files if not k.endswith(("_a", "_b")) and not k.startswith("proxy") and k not in skip]


def consecutive_pairs(days_ok: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (day, slot) -> next window: inside a day when k > 1, else the next kept day."""
    if k > 1:
        d = np.repeat(np.flatnonzero(days_ok), k - 1)
        s = np.tile(np.arange(k - 1), int(days_ok.sum()))
        return (d, s), (d, s + 1)
    d = np.flatnonzero(days_ok[:-1] & days_ok[1:])
    zero = np.zeros(len(d), int)
    return (d, zero), (d + 1, zero)


def usable(c: np.ndarray) -> np.ndarray:
    """Matrices on which the affine-invariant distance can be computed."""
    return rk.corr_condition(c) < 1e8


def d2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared affine-invariant distance, NaN where either matrix is not usable."""
    ok = usable(a) & usable(b)
    out = np.full(a.shape[:-2], np.nan)
    if ok.any():
        out[ok] = airm.dist(a[ok], b[ok]) ** 2
    return out


def metrics(panel: str, window: int, sim: pd.DataFrame) -> tuple[list[dict], dict]:
    z = np.load(EST_DIR / f"{panel}_w{window}.npz")
    rows = []
    names = names_in(z)
    proxy = z["proxy_mid_300s"] if "proxy_mid_300s" in z.files else z["proxy_trade_300s"]
    proxy_ok = np.isfinite(proxy).all((1, 2, 3))
    scale = np.diagonal(np.nanmean(proxy, axis=(0, 1)))            # average variance of each asset per window
    shrunk = {}
    for name in names:
        c = z[name]
        days, k, n, _ = c.shape
        ok = np.isfinite(c).all((1, 2, 3))
        row = {"panel": panel, "window": window, "estimator": name, "days": int(ok.sum()), "matrices": int(ok.sum() * k)}
        cond = rk.conditioning(c[ok])
        row.update({key: cond[key] for key in ("share_singular", "cond_median", "cond_p99", "cond_max")})
        row["needed_shrink"] = rk.needed_shrink(c[ok])
        if name.startswith("rt_"):
            row["refresh_per_window"] = float(z["n_refresh"].mean())
            row["refresh_min"] = int(z["n_refresh"].min())
            if name.startswith("rt_rk"):
                row["h_mean"] = float(np.nanmean(z["h_rk"])) * (2.0 if name.endswith("x2") else 1.0)
        i0, i1 = consecutive_pairs(ok, k)
        a, b = z[name + "_a"], z[name + "_b"]
        for s in (SHRINK, 0.0):
            tag = f"_s{s:g}"
            cs = shrink_to_diagonal(c, s) if s else c
            if s == 0.0 and not usable(cs[ok]).all():
                continue
            if s:
                shrunk[name] = (cs, ok)
            con = d2(cs[i0], cs[i1])
            row["consec_used" + tag] = float(np.isfinite(con).mean())
            row["consec_d2" + tag] = float(np.nanmean(con))
            row["consec_d_median" + tag] = float(np.sqrt(np.nanmedian(con)))
            ha, hb = (shrink_to_diagonal(a, s), shrink_to_diagonal(b, s)) if s else (a, b)
            split = d2(ha[ok], hb[ok])
            row["split_used" + tag] = float(np.isfinite(split).mean())
            if row["split_used" + tag] < 0.9:
                continue
            row["split_d2" + tag] = float(np.nanmean(split))
            row["split_d_median" + tag] = float(np.sqrt(np.nanmedian(split)))
            cross = 0.25 * (d2(ha[i0], hb[i1]) + d2(hb[i0], ha[i1]) + d2(ha[i0], ha[i1]) + d2(hb[i0], hb[i1]))
            row["cross_half_d2" + tag] = float(np.nanmean(cross))
            row["split_over_consec" + tag] = row["split_d2" + tag] / row["consec_d2" + tag]
            row["noise_share_half" + tag] = row["split_d2" + tag] / row["cross_half_d2" + tag]
            row["noise_share_additive" + tag] = 1.0 - (row["cross_half_d2" + tag] - row["split_d2" + tag]) / row["consec_d2" + tag]
            f = sim[(sim.panel == panel) & (sim.window == window) & (sim.estimator == SIM_NAME.get(name, name))]
            col = "split_over_indep" + tag
            if len(f) and col in f and np.isfinite(f[col].iloc[0]):
                row["sim_factor" + tag] = float(f[col].iloc[0])
                row["noise_share_sim" + tag] = row["split_d2" + tag] / row["sim_factor" + tag] / row["consec_d2" + tag]
        # window t as a forecast of the proxy of window t + 1
        both = ok & proxy_ok
        j0, j1 = consecutive_pairs(both, k)
        f_, c_ = shrink_to_diagonal(c, SHRINK)[j0], proxy[j1]
        pd_ok = usable(f_)
        row["next_qlike"] = float((np.trace(np.linalg.solve(f_[pd_ok], c_[pd_ok]), axis1=-1, axis2=-2) + np.linalg.slogdet(f_[pd_ok])[1]).mean())
        row["next_qlike_used"] = float(pd_ok.mean())
        fs = c[j0] / np.sqrt(np.outer(scale, scale))
        ps = c_ / np.sqrt(np.outer(scale, scale))
        row["next_frob_std"] = float(((fs - ps) ** 2).sum((-1, -2)).mean())
        vf, vp = np.diagonal(c[j0], axis1=-2, axis2=-1), np.diagonal(c_, axis1=-2, axis2=-1)
        good = (vf > 0).all(-1) & (vp > 0).all(-1)
        row["next_corr_frob"] = float(((to_corr(c[j0][good]) - to_corr(c_[good])) ** 2).sum((-1, -2)).mean())
        row["next_pairs"] = int(good.sum())
        rows.append(row)

    # distance between estimators for the same window, against the distance between consecutive windows
    core = [nm for nm in CORE if nm in shrunk]
    cross = {"panel": panel, "window": window, "estimators": core, "shrink": SHRINK,
             "median_between": np.full((len(core), len(core)), np.nan), "median_consecutive": []}
    all_ok = np.all([shrunk[nm][1] for nm in core], axis=0)
    for i, a in enumerate(core):
        ca = shrunk[a][0]
        i0, i1 = consecutive_pairs(all_ok, ca.shape[1])
        cross["median_consecutive"].append(float(np.sqrt(np.nanmedian(d2(ca[i0], ca[i1])))))
        for j, b in enumerate(core):
            if j > i:
                d = float(np.sqrt(np.nanmedian(d2(ca[all_ok], shrunk[b][0][all_ok]))))
                cross["median_between"][i, j] = cross["median_between"][j, i] = d
    cross["days"] = int(all_ok.sum())
    return rows, cross


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", action="store_true")
    ap.add_argument("--windows", nargs="+", type=int, default=list(tc.WINDOWS))
    ap.add_argument("--tag", default="", help="suffix of the output tables, for windows outside the standard list")
    args = ap.parse_args()
    t0 = time.time()
    EST_DIR.mkdir(parents=True, exist_ok=True)
    panels = {"n18": tc.roots_all(), "six": SIX}
    if not args.metrics:
        for panel, roots in panels.items():
            for w in args.windows:
                out = compute(panel, roots, w)
                np.savez(EST_DIR / f"{panel}_w{w}.npz", **out)
                print(f"computed {panel} window {w}: {len(out)} arrays, refresh points per window "
                      f"{out['n_refresh'].mean():.0f} (min {out['n_refresh'].min()}), kernel H {np.nanmean(out['h_rk']):.2f}, "
                      f"{time.time() - t0:.0f} s", flush=True)
    sim = pd.read_csv(tc.OUT / "sim_estimators.csv")
    rows, cross = [], []
    for panel in panels:
        for w in args.windows:
            r, c = metrics(panel, w, sim)
            rows += r
            cross.append(c)
            print(f"metrics {panel} window {w}: {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(tc.OUT / f"estimators{args.tag}.csv", index=False)
    tc.save_json(f"cross_estimator{args.tag}.json", cross)
    with pd.option_context("display.width", 280, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        for col in ("share_singular", "cond_median", "cond_max", "needed_shrink", "consec_d2_s0.05", "split_d2_s0.05", "noise_share_sim_s0.05",
                    "noise_share_additive_s0.05", "noise_share_half_s0.05", "noise_share_sim_s0", "next_qlike", "next_corr_frob", "next_frob_std"):
            if col in df:
                print(col)
                print(df.pivot_table(index="estimator", columns=["panel", "window"], values=col, sort=False).to_string())
    for c in cross:
        print(c["panel"], c["window"], "consecutive:", dict(zip(c["estimators"], np.round(c["median_consecutive"], 2))))
        print(pd.DataFrame(c["median_between"], index=c["estimators"], columns=c["estimators"]).round(2).to_string())
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
