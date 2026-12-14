"""r3_hor_measure: measurement before any model (amendment A11, work item 1). Development names only.

    py -m experiments.r3_hor_measure [--configs tick_daily v2_daily tick_daily@six]

Coordinates of a matrix M: `level` log det(M) / n; `logvar` the n log variances; `corr` Fisher-z of the off-diagonal
correlations; `all` the matrix logarithm (vech, off-diagonals times sqrt 2: the log-Euclidean chart).
Half-sample estimates A_t, B_t of every day (experiments.a1_common.halves: odd and even returns) have independent
measurement noise, so a product of a quantity from A with the same quantity from B has the expectation of the squared
true quantity. The nonlinear bias of a coordinate of a half-sample matrix is the same in both halves and on all days
and drops out of differences and of deviations from the mean.

(a) Noise share of the h-day mean matrix Mbar_t^h = mean(S_{t+1..t+h}), two denominators:
      change      1 - <g(A_t^h) - g(A_{t+h}^h), g(B_t^h) - g(B_{t+h}^h)> / |g(M_t^h) - g(M_{t+h}^h)|^2     (consecutive,
                  non-overlapping h-day means, every start day t; h = 1 is the report's "share of a step that is noise")
      deviation   1 - <g(A_t^h) - mean_A, g(B_t^h) - mean_B> / |g(M_t^h) - mean_M|^2     (around the long-run mean)
    95% intervals: circular block bootstrap over start days, blocks of max(4h, 20) days.
(b) Pooled AR at horizon h, out of sample on the standard folds (origins and training origins of spdcov.horizon).
    x = corr or logvar coordinates. Target y_t = x(Y_t^h). Current smoothed value s_t = x(arithmetic EWMA of the
    matrices up to t, half-life from HL). Forecasts, with mu_y, mu_s the means over the fold's training origins:
      lrm   mu_y                             (long-run mean)
      cur   mu_y + (s_t - mu_s)              (current smoothed value; half-life with the lowest training error)
      ar    mu_y + phi (s_t - mu_s)          (phi by pooled least squares on the training origins; half-life likewise)
    Raw mean squared error against y, and the noise-free one, mean of (f - y_A)(f - y_B) with y_A, y_B the targets from
    the half samples (the expectation of the squared error against the true value). Share explained = 1 - mse / mse of
    lrm. Intervals: block bootstrap over test origins, blocks of max(2h, 10).
    Reversion coefficient: phi of the full sample at the half-life chosen most often, with a block bootstrap; the
    daily AR(1) coefficient rho that gives this phi for an h-day mean, phi = rho (1 - rho^h) / (h (1 - rho)), and its
    half-life log(0.5) / log(rho).
(c) Persistence by lag k = 1..60: C(k) / C(0), C(k) = mean over pairs and days of the product of the deviation (from
    the full-sample mean) at t from one half and at t + k from the other half (both pairings). C(0) is the variance of
    the true daily value, so this is the autocorrelation of the true daily coordinate; the raw autocorrelation of the
    delivered series is next to it. Intervals: block bootstrap over days, blocks of 40.

Outputs in results/r3_horizon/measure/: noise.csv, ar.csv, ar_folds.csv, persistence.csv, MEASURE.md,
persistence.png. Seed 0.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.a1_common import halves
from spdcov import airm
from spdcov import horizon as hz
from spdcov.data import SIX, standard_folds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "r3_horizon" / "measure"
DEV = ("tick_daily", "v2_daily", "tick_daily@six")
SEED, N_BOOT = 0, 2000
KMAX = 60


def check_dev(name: str) -> None:
    base, _ = hz.split_six(name)
    if not (base.startswith("v2_") or base.startswith("tick_")):
        raise SystemExit(f"{name}: the measurement runs on development names only")


def load(name: str):
    check_dev(name)
    s = hz.daily_series(name)
    base, six = hz.split_six(name)
    a, b, ok = halves(base)
    if six:
        from spdcov.data import standard_series
        roots = standard_series(base).roots
        a, b = hz.sub_assets(a, roots, SIX), hz.sub_assets(b, roots, SIX)
    return s, a, b, ok


def coords(m: np.ndarray) -> dict[str, np.ndarray]:
    n = m.shape[-1]
    i, j = np.triu_indices(n, 1)
    r = np.clip(hz.corr_of(m)[..., i, j], -0.999999, 0.999999)
    return {"level": (np.linalg.slogdet(m)[1] / n)[..., None], "logvar": np.log(np.einsum("...ii->...i", m)),
            "corr": np.arctanh(r), "all": airm.vech(airm.logm(m))}


PARTS = ("all", "level", "logvar", "corr")


def boot_ratio(num: np.ndarray, den: np.ndarray, block: int, fn=lambda a, b: 1.0 - a / b) -> tuple[float, float, float]:
    """fn(sum num, sum den) with a 95% circular block-bootstrap interval over the first axis."""
    bi = hz.boot_index(len(num), block, N_BOOT, SEED)
    vals = fn(num[bi].sum(1), den[bi].sum(1))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(fn(num.sum(), den.sum())), float(lo), float(hi)


# ---------------------------------------------------------------------------------------------- (a)

def block_means(x: np.ndarray, h: int) -> np.ndarray:
    """Means of x[t .. t+h-1] for every start t (T - h + 1 of them)."""
    return hz.trailing_means(x, (h,))[0][h - 1:]


def noise_rows(name: str, s, a, b) -> list[dict]:
    rows = []
    for h in hz.HORIZONS:
        cm, ca, cb = (coords(block_means(x, h)) for x in (s.cov, a, b))
        for part in PARTS:
            gm, ga, gb = cm[part], ca[part], cb[part]
            tot = ((gm[h:] - gm[:-h]) ** 2).sum(-1)
            sig = ((ga[h:] - ga[:-h]) * (gb[h:] - gb[:-h])).sum(-1)
            v, lo, hi = boot_ratio(sig, tot, max(4 * h, 20))
            dm, da, db = gm - gm.mean(0), ga - ga.mean(0), gb - gb.mean(0)
            tot2, sig2 = (dm ** 2).sum(-1), (da * db).sum(-1)
            v2, lo2, hi2 = boot_ratio(sig2, tot2, max(4 * h, 20))
            half = ((ga - gb) ** 2).sum(-1).mean() / 4.0      # noise variance of the mean of the halves (bars: the series itself)
            rows.append({"config": name, "h": h, "part": part, "noise_share_change": v, "change_lo": lo, "change_hi": hi,
                         "noise_share_deviation": v2, "deviation_lo": lo2, "deviation_hi": hi2,
                         "mean_sq_change": float(tot.mean()), "mean_sq_deviation": float(tot2.mean()),
                         "noise_var_from_halves": float(half), "n_starts": int(len(tot))})
    return rows


# ---------------------------------------------------------------------------------------------- (b)

def implied_rho(phi: float, h: int) -> float:
    """rho in (0, 1) with rho (1 - rho^h) / (h (1 - rho)) = phi; 1 if phi >= 1, 0 if phi <= 0."""
    if not np.isfinite(phi) or phi >= 1:
        return 1.0
    if phi <= 0:
        return 0.0
    f = lambda r: r * (1 - r ** h) / (h * (1 - r)) - phi
    from scipy.optimize import brentq
    return float(brentq(f, 1e-9, 1 - 1e-9))


def half_life(rho: float) -> float:
    return float("inf") if rho >= 1 else (0.0 if rho <= 0 else float(np.log(0.5) / np.log(rho)))


def ar_rows(name: str, s, a, b, folds) -> tuple[list[dict], list[dict]]:
    t_n = len(s.cov)
    e = hz.ewm_paths(s.cov, hz.HL)
    rows, fold_rows = [], []
    for part in ("corr", "logvar"):
        sm = np.stack([coords(e[g])[part] for g in range(len(hz.HL))])            # (G, T, P)
        for h in hz.HORIZONS:
            y, ya, yb = (coords(np.where(np.isfinite(t), t, np.eye(t.shape[-1])))[part] for t in
                         (hz.targets(s.cov, h), hz.targets(a, h), hz.targets(b, h)))
            idx_all, f_all = [], {k: [] for k in ("lrm", "cur", "ar")}
            for k, fo in enumerate(hz.fold_origins(folds, t_n, h)):
                tr, te = fo["train"], fo["test"]
                mu_y, mu_s = y[tr].mean(0), sm[:, tr].mean(1)                    # (P,), (G, P)
                ds, dy = sm[:, tr] - mu_s[:, None], y[tr] - mu_y
                sxx, sxy = (ds * ds).sum((1, 2)), (ds * dy).sum((1, 2))
                phi = sxy / sxx
                mse_cur = ((ds - dy) ** 2).mean((1, 2))
                mse_ar = ((phi[:, None, None] * ds - dy) ** 2).mean((1, 2))
                g_cur, g_ar = int(np.argmin(mse_cur)), int(np.argmin(mse_ar))
                fold_rows.append({"config": name, "part": part, "h": h, "fold": k, "phi": float(phi[g_ar]), "half_life_ar": hz.HL[g_ar],
                                  "half_life_cur": hz.HL[g_cur], "n_train": int(len(tr)), "n_test": int(len(te))})
                if not len(te):
                    continue
                idx_all.append(te)
                f_all["lrm"].append(np.broadcast_to(mu_y, (len(te),) + mu_y.shape))
                f_all["cur"].append(mu_y + sm[g_cur, te] - mu_s[g_cur])
                f_all["ar"].append(mu_y + phi[g_ar] * (sm[g_ar, te] - mu_s[g_ar]))
            idx = np.concatenate(idx_all)
            f = {k: np.concatenate(v) for k, v in f_all.items()}
            raw = {k: ((v - y[idx]) ** 2).sum(-1) for k, v in f.items()}
            sig = {k: ((v - ya[idx]) * (v - yb[idx])).sum(-1) for k, v in f.items()}
            fr = pd.DataFrame([r for r in fold_rows if r["part"] == part and r["h"] == h and r["config"] == name])
            # full-sample reversion coefficient at the half-life chosen most often, block bootstrap over origins
            g_star = hz.HL.index(float(fr["half_life_ar"].mode().iloc[0]))
            o = np.arange(hz.BURN, t_n - h)
            ds, dy = sm[g_star, o] - sm[g_star, o].mean(0), y[o] - y[o].mean(0)
            phi_full, phi_lo, phi_hi = boot_ratio((ds * dy).sum(-1), (ds * ds).sum(-1), hz.block_of(h), lambda p, q: p / q)
            row = {"config": name, "part": part, "h": h, "n_origins": int(len(idx)), "n_nonoverlap": int(len(idx[::h])),
                   "phi_folds_mean": float(fr["phi"].mean()), "phi_folds_min": float(fr["phi"].min()), "phi_folds_max": float(fr["phi"].max()),
                   "half_life_smoother_mode": hz.HL[g_star], "phi_full": phi_full, "phi_full_lo": phi_lo, "phi_full_hi": phi_hi,
                   "rho_daily": implied_rho(phi_full, h), "reversion_half_life_days": half_life(implied_rho(phi_full, h)),
                   "reversion_half_life_lo": half_life(implied_rho(phi_lo, h)), "reversion_half_life_hi": half_life(implied_rho(phi_hi, h)),
                   "mse_raw_lrm": float(raw["lrm"].mean()), "mse_true_lrm": float(sig["lrm"].mean()),
                   "noise_share_of_lrm_error": float(1 - sig["lrm"].mean() / raw["lrm"].mean())}
            blk = hz.block_of(h)
            for k in ("cur", "ar"):
                for tag, d in (("raw", raw), ("true", sig)):
                    v, lo, hi = boot_ratio(d[k], d["lrm"], blk)
                    row.update({f"share_{tag}_{k}": v, f"share_{tag}_{k}_lo": lo, f"share_{tag}_{k}_hi": hi})
                    v, lo, hi = boot_ratio(d[k][::h], d["lrm"][::h], 2)
                    row[f"share_{tag}_{k}_nonoverlap"] = v
            v, lo, hi = boot_ratio(sig["ar"], sig["cur"], blk)        # ar against the current smoothed value, noise-free
            row.update({"ar_vs_cur_true": -v, "ar_vs_cur_true_lo": -hi, "ar_vs_cur_true_hi": -lo})
            v, lo, hi = boot_ratio(raw["ar"], raw["cur"], blk)
            row.update({"ar_vs_cur_raw": -v, "ar_vs_cur_raw_lo": -hi, "ar_vs_cur_raw_hi": -lo})
            rows.append(row)
    return rows, fold_rows


# ---------------------------------------------------------------------------------------------- (c)

def persistence_rows(name: str, s, a, b) -> list[dict]:
    rows = []
    cm, ca, cb = coords(s.cov), coords(a), coords(b)
    t_n = len(s.cov)
    bi = hz.boot_index(t_n, 40, 500, SEED)
    for part in ("corr", "logvar", "level"):
        dm, da, db = cm[part] - cm[part].mean(0), ca[part] - ca[part].mean(0), cb[part] - cb[part].mean(0)
        c0 = (da * db).sum(-1)                                              # per day, noise-free variance
        r0 = (dm * dm).sum(-1)
        for k in range(1, KMAX + 1):
            ck = np.zeros(t_n)
            ck[: t_n - k] = 0.5 * ((da[:-k] * db[k:]).sum(-1) + (db[:-k] * da[k:]).sum(-1))
            rk = np.zeros(t_n)
            rk[: t_n - k] = (dm[:-k] * dm[k:]).sum(-1)
            scale = t_n / (t_n - k)
            true = scale * ck.sum() / c0.sum()
            boot = scale * ck[bi].sum(1) / c0[bi].sum(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append({"config": name, "part": part, "lag": k, "acf_true": float(true), "lo": float(lo), "hi": float(hi),
                         "acf_raw": float(scale * rk.sum() / r0.sum()), "noise_share_daily_deviation": float(1 - c0.sum() / r0.sum())})
    return rows


def fit_decay(lags: np.ndarray, acf: np.ndarray) -> tuple[float, float]:
    """a, tau of acf ~ a exp(-lag / tau) by least squares on the logs (positive values only)."""
    ok = acf > 0
    if ok.sum() < 5:
        return float("nan"), float("nan")
    slope, icpt = np.polyfit(lags[ok], np.log(acf[ok]), 1)
    return float(np.exp(icpt)), float(-1.0 / slope) if slope < 0 else float("inf")


def figure(pers: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(pers["config"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colors = {n: c for n, c in zip(names, ("tab:blue", "tab:orange", "tab:green", "tab:red"))}
    for ax, part, title in zip(axes, ("corr", "logvar"), ("Correlations (Fisher-z, pooled over pairs)", "Log variances (pooled over assets)")):
        for n in names:
            d = pers[(pers["config"] == n) & (pers["part"] == part)]
            ax.plot(d["lag"], d["acf_true"], color=colors[n], label=f"{n}: true value (half A at t, half B at t+k)")
            ax.fill_between(d["lag"], d["lo"], d["hi"], color=colors[n], alpha=0.15, lw=0)
            ax.plot(d["lag"], d["acf_raw"], color=colors[n], ls=":", label=f"{n}: delivered series (with noise)")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xlabel("lag k (trading days)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("autocorrelation of the deviation from the long-run mean")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_md(noise: pd.DataFrame, ar: pd.DataFrame, pers: pd.DataFrame, path: Path) -> None:
    f = lambda x: "inf" if not np.isfinite(x) else f"{x:.2f}"
    L = ["# Measurement by horizon (development names; experiments/r3_hor_measure.py)", "",
         "## (a) Noise share of the h-day mean matrix", "",
         "`change`: of the squared change between consecutive non-overlapping h-day means; `deviation`: of the squared deviation of an "
         "h-day mean from the long-run mean. 95% block-bootstrap intervals.", "",
         "| series | part | h | noise share of change | noise share of deviation | mean squared change |", "|---|---|---|---|---|---|"]
    for r in noise.itertuples():
        L.append(f"| {r.config} | {r.part} | {r.h} | {r.noise_share_change:.3f} [{r.change_lo:.3f}, {r.change_hi:.3f}] | "
                 f"{r.noise_share_deviation:.3f} [{r.deviation_lo:.3f}, {r.deviation_hi:.3f}] | {r.mean_sq_change:.4g} |")
    L += ["", "## (b) Pooled AR at horizon h, out of sample", "",
          "Share of the mean squared error of the long-run-mean forecast removed by `cur` (current smoothed value) and `ar` (fitted shrink "
          "phi toward the long-run mean). `true`: against the noise-free target (product of the two half-sample errors); `raw`: against "
          "the measured target. `ar vs cur`: relative reduction of the noise-free error of `cur` by `ar`.", "",
          "| series | part | h | origins (non-overlapping) | phi, folds mean [min, max] | smoother half-life | share true: cur | share true: ar | "
          "share raw: cur | share raw: ar | ar vs cur, true | noise share of lrm error |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ar.itertuples():
        L.append(f"| {r.config} | {r.part} | {r.h} | {r.n_origins} ({r.n_nonoverlap}) | {r.phi_folds_mean:.2f} [{r.phi_folds_min:.2f}, {r.phi_folds_max:.2f}] | "
                 f"{r.half_life_smoother_mode:g} | {r.share_true_cur:.3f} [{r.share_true_cur_lo:.3f}, {r.share_true_cur_hi:.3f}] | "
                 f"{r.share_true_ar:.3f} [{r.share_true_ar_lo:.3f}, {r.share_true_ar_hi:.3f}] | {r.share_raw_cur:.3f} | {r.share_raw_ar:.3f} | "
                 f"{r.ar_vs_cur_true:+.3f} [{r.ar_vs_cur_true_lo:+.3f}, {r.ar_vs_cur_true_hi:+.3f}] | {r.noise_share_of_lrm_error:.3f} |")
    L += ["", "Reversion coefficient of the full development sample (block bootstrap), and the daily AR(1) reading:", "",
          "| series | part | h | phi [95%] | implied daily rho | reversion half-life, days [95%] |", "|---|---|---|---|---|---|"]
    for r in ar.itertuples():
        L.append(f"| {r.config} | {r.part} | {r.h} | {r.phi_full:.3f} [{r.phi_full_lo:.3f}, {r.phi_full_hi:.3f}] | {r.rho_daily:.4f} | "
                 f"{f(r.reversion_half_life_days)} [{f(r.reversion_half_life_lo)}, {f(r.reversion_half_life_hi)}] |")
    L += ["", "## (c) Persistence by lag", "",
          "Autocorrelation of the true daily deviation from the full-sample mean (half A at t against half B at t + k, divided by the "
          "same product at lag 0), pooled; in brackets the 95% interval; `raw` is the autocorrelation of the delivered series.", "",
          "| series | part | noise share of the daily deviation | " + " | ".join(f"k={k}" for k in (1, 2, 5, 10, 20, 40, 60)) + " | fit a exp(-k/tau), k = 1..60 |",
          "|---|---|---|" + "---|" * 8]
    for (n, part), d in pers.groupby(["config", "part"], sort=False):
        d = d.set_index("lag")
        a, tau = fit_decay(d.index.values.astype(float), d["acf_true"].values)
        cells = [f"{d.loc[k, 'acf_true']:.2f} [{d.loc[k, 'lo']:.2f}, {d.loc[k, 'hi']:.2f}] (raw {d.loc[k, 'acf_raw']:.2f})" for k in (1, 2, 5, 10, 20, 40, 60)]
        L.append(f"| {n} | {part} | {d['noise_share_daily_deviation'].iloc[0]:.3f} | " + " | ".join(cells) + f" | a = {a:.2f}, tau = {f(tau)} days |")
    L += ["", "![persistence by lag](persistence.png)", ""]
    path.write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(DEV))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    noise, ar, arf, pers, info = [], [], [], [], {}
    for name in args.configs:
        s, a, b, ok = load(name)
        folds = standard_folds(s)
        info[name] = {"days": int(len(s.cov)), "assets": int(s.cov.shape[-1]), "first": str(s.dates[0]), "last": str(s.dates[-1]),
                      "halves_ok_days": int(ok.sum()), "folds": len(folds)}
        noise += noise_rows(name, s, a, b)
        r, fr = ar_rows(name, s, a, b, folds)
        ar += r
        arf += fr
        pers += persistence_rows(name, s, a, b)
        print(f"{name}: done after {time.time() - t0:.0f} s", flush=True)
    noise, ar, arf, pers = (pd.DataFrame(x) for x in (noise, ar, arf, pers))
    noise.to_csv(OUT / "noise.csv", index=False)
    ar.to_csv(OUT / "ar.csv", index=False)
    arf.to_csv(OUT / "ar_folds.csv", index=False)
    pers.to_csv(OUT / "persistence.csv", index=False)
    (OUT / "info.json").write_text(json.dumps({"series": info, "seed": SEED, "n_boot": N_BOOT, "half_lives": list(hz.HL)}, indent=1))
    figure(pers, OUT / "persistence.png")
    write_md(noise, ar, pers, OUT / "MEASURE.md")
    print(f"written to {OUT} after {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
