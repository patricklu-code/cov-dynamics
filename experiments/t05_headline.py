"""Headline numbers of the early check, one-minute bars against the tick-based series, on the same days.

    python -m experiments.t05_headline

For each configuration (panel, window, shrinkage) and each source (one-minute bars of the v2 panel, the
recommended tick estimator of that window, the realized kernel; zero variances floored as in t04_series): number of matrices, conditioning, correlation between affine-invariant and
Euclidean pairwise distances and between affine-invariant and log-Euclidean pairwise distances (Pearson and
Spearman, on at most MAX_POINTS matrices drawn with seed 0, the same draw for every source), the same for the
correlation matrices, the median distance between random pairs, consecutive windows and the same window on the
next day, and the share of the squared distance between consecutive windows that is measurement noise (from
results/t_ticks/estimators.csv: simulation-calibrated and additive versions).

It also writes next_window_paired.csv: the next-window likelihood loss of every estimator minus that of the
recommended one, averaged per day, with the standard error over days, for two proxies.

The first pass quoted a 95-minute window on a 285-minute session (0.43 Pearson, 0.62 Spearman, 0.997 with the
log-Euclidean distance); the 95-minute rows here use the first 190 minutes of the 280-minute session.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments import t_common as tc
from experiments.t03_estimators import EST_DIR
from experiments.t03_estimators import consecutive_pairs, usable
from experiments.t04_series import fix_zero_variance, main_for
from spdcov import airm, rk
from spdcov.data import SIX
from spdcov.rcov import realized_cov, shrink_to_diagonal, to_corr

MAX_POINTS = 1500
CONFIGS = [("daily", "n18", 280, 0.0), ("half", "n18", 140, 0.0), ("w95", "n18", 95, 0.0), ("w70", "n18", 70, 0.05),
           ("w35", "n18", 35, 0.05), ("w15", "n18", 15, 0.05), ("six35", "six", 35, 0.05), ("six15", "six", 15, 0.05)]
PAIRED = ["bar_1m", "cal_trade_60s", "cal_mid_5s", "cal_mid_10s", "cal_mid_15s", "cal_mid_30s", "cal_mid_60s", "rt_rc", "rt_rk", "rt_rk_x2", "rt_pa"]


def sources(window: int) -> list[str]:
    return ["bar_1m", main_for(window), "rt_rk"]


def paired(panel: str, window: int) -> list[dict]:
    """Next-window likelihood loss of every estimator minus that of the recommended one, per day, with the
    standard error over days, against the mid-quote proxy and against the trade proxy (five-minute subsampled)."""
    z = np.load(EST_DIR / f"{panel}_w{window}.npz")
    days, k = z["bar_1m"].shape[:2]
    i0, i1 = consecutive_pairs(np.ones(days, bool), k)
    rows = []
    for proxy in ("proxy_mid_300s", "proxy_trade_300s"):
        loss = {}
        for name in PAIRED:
            f = shrink_to_diagonal(z[name], 0.05)[i0]
            c = z[proxy][i1]
            ok = usable(f)
            q = np.full(len(f), np.nan)
            q[ok] = np.trace(np.linalg.solve(f[ok], c[ok]), axis1=-1, axis2=-2) + np.linalg.slogdet(f[ok])[1]
            loss[name] = q
        ok = np.all([np.isfinite(v) for v in loss.values()], axis=0)
        base = loss[main_for(window)]
        for name in PAIRED:
            d = pd.Series((loss[name] - base)[ok]).groupby(i0[0][ok]).mean()
            rows.append({"panel": panel, "window": window, "proxy": proxy, "estimator": name, "reference": main_for(window),
                         "pairs_used": int(ok.sum()), "share_used": float(ok.mean()), "days": len(d), "loss": float(loss[name][ok].mean()),
                         "loss_minus_reference": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d)))})
    return rows


def euclid(x: np.ndarray) -> np.ndarray:
    f = x.reshape(len(x), -1)
    return np.sqrt(np.maximum((f ** 2).sum(1)[:, None] + (f ** 2).sum(1)[None] - 2 * f @ f.T, 0))


def matrices(source: str, panel: str, roots: list[str], window: int) -> np.ndarray:
    path = EST_DIR / f"{panel}_w{window}.npz"
    if path.exists():
        return np.load(path)[source]
    idx = tc.cols(roots)
    if source == "bar_1m":
        return realized_cov(np.load(tc.PANEL)["ret"][:, :, idx], window)
    if source.startswith("cal_mid_"):
        return rk.calendar_cov(np.asarray(tc.quote_grid_cached()[:, :, idx]), window, int(source.split("_")[2][:-1]))
    st = tc.noise_stats_cached()
    return rk.refresh_estimates(rk.load_ticks(roots), window, which=("rk",), omega2=st["omega2"][:, idx], iv=st["iv"][:, idx],
                                n_jobs=tc.N_JOBS)["rk"]


def summarize(c: np.ndarray, shrink: float, pick: np.ndarray) -> dict:
    days, k, n, _ = c.shape
    cond = rk.conditioning(c)
    out = {"matrices": days * k, "share_singular_raw": cond["share_singular"], "cond_median_raw": cond["cond_median"]}
    if shrink:
        c = shrink_to_diagonal(c, shrink)
    x = c.reshape(-1, n, n)
    good = rk.corr_condition(x) < 1e8
    out["share_usable"] = float(good.mean())
    xs = x[pick][good[pick]]
    iu = np.triu_indices(len(xs), 1)
    d_air = airm.pairwise_dist(xs, n_jobs=tc.N_JOBS)[iu]
    d_le = airm.log_euclid_dist(xs)[iu]
    d_euc = euclid(xs)[iu]
    cs = to_corr(xs)
    d_air_c = airm.pairwise_dist(cs, n_jobs=tc.N_JOBS)[iu]
    d_euc_c = euclid(cs)[iu]
    rng = np.random.default_rng(1)
    sub = rng.choice(len(d_air), min(len(d_air), 300_000), replace=False)
    out.update({"points": len(xs),
                "pearson_airm_euclid": float(np.corrcoef(d_air, d_euc)[0, 1]), "spearman_airm_euclid": float(spearmanr(d_air[sub], d_euc[sub])[0]),
                "pearson_airm_logeuclid": float(np.corrcoef(d_air, d_le)[0, 1]), "spearman_airm_logeuclid": float(spearmanr(d_air[sub], d_le[sub])[0]),
                "median_logeuclid_over_airm": float(np.median(d_le / d_air)),
                "corr_pearson_airm_euclid": float(np.corrcoef(d_air_c, d_euc_c)[0, 1]),
                "corr_spearman_airm_euclid": float(spearmanr(d_air_c[sub], d_euc_c[sub])[0]),
                "median_airm_random_pair": float(np.median(d_air))})
    ok = good.reshape(days, k)
    if k > 1:
        m = ok[:, :-1] & ok[:, 1:]
        out["median_airm_next_window"] = float(np.median(airm.dist(c[:, :-1][m], c[:, 1:][m])))
    m = ok[:-1] & ok[1:]
    out["median_airm_next_day_same_time"] = float(np.median(airm.dist(c[:-1][m], c[1:][m])))
    return out


def main() -> None:
    t0 = time.time()
    est = pd.concat([pd.read_csv(f) for f in sorted(tc.OUT.glob("estimators*.csv"))], ignore_index=True)
    pr = pd.DataFrame([r for panel in ("n18", "six") for w in tc.WINDOWS for r in paired(panel, w)])
    pr.to_csv(tc.OUT / "next_window_paired.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.2f}".format):
        for col in ("loss_minus_reference", "se"):
            print("next-window likelihood loss,", col, "(reference: the recommended estimator of each window)")
            print(pr.pivot_table(index=["proxy", "estimator"], columns=["panel", "window"], values=col, sort=False).to_string())
    panels = {"n18": tc.roots_all(), "six": SIX}
    rows = []
    for label, panel, window, shrink in CONFIGS:
        k = 280 // window
        total = len(np.load(tc.PANEL)["dates"]) * k
        pick = np.sort(np.random.default_rng(0).choice(total, min(total, MAX_POINTS), replace=False))
        for source in sources(window):
            c = fix_zero_variance(matrices(source, panel, panels[panel], window))[0]
            row = {"config": label, "panel": panel, "window": window, "shrink": shrink, "source": source, **summarize(c, shrink, pick)}
            e = est[(est.panel == panel) & (est.window == window) & (est.estimator == source)]
            tag = f"_s{shrink:g}"
            for key in ("noise_share_sim", "noise_share_additive", "noise_share_half", "split_d2", "consec_d2"):
                if len(e) and key + tag in e and np.isfinite(e[key + tag].iloc[0]):
                    row[key] = float(e[key + tag].iloc[0])
            rows.append(row)
            print(f"{label} {source}: {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(tc.OUT / "headline.csv", index=False)
    show = ["config", "source", "matrices", "share_usable", "cond_median_raw", "pearson_airm_euclid", "spearman_airm_euclid", "pearson_airm_logeuclid",
            "spearman_airm_logeuclid", "corr_pearson_airm_euclid", "median_airm_random_pair", "median_airm_next_window", "noise_share_sim",
            "noise_share_additive"]
    with pd.option_context("display.width", 280, "display.float_format", "{:.3f}".format):
        print(df[[c for c in show if c in df]].to_string(index=False))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
