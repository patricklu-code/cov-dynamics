"""Question 1: how much of the distance between realized covariance matrices is measurement noise?

A realized covariance from m returns is a noisy measurement. This experiment compares the distances between
consecutive windows, the same slot on the next day and random pairs with what two measurements of an
unchanged covariance would give, in three ways:

    gaussian    two independent Gaussian sample covariances of the same matrix (for the affine-invariant
                distance without shrinkage the answer depends only on n and m)
    split-half  the one-minute returns of a window are split into two halves (alternate minutes, or at
                random); the two half-sample covariances have the same true covariance by construction.
                The signal is the mean squared distance between halves of different windows minus the mean
                squared distance between halves of the same window; the noise share of the full-window
                distance is 1 - signal / observed ("additive").
    effective   the split-half noise is converted to an effective number of Gaussian returns per window
                and the Gaussian null is read at that number ("effective").

The estimators are first run on synthetic returns whose true covariances are known.

    OMP_NUM_THREADS=1 python -m experiments.g01_noise_floor
"""
from __future__ import annotations

import numpy as np

from experiments.g00_common import FAMILY, JOBS, family_panel, SEED, STANDARD, Report, dump, load_config, outdir, pair_sets, plt, savefig
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import SIX, cov_series, load_panel
from spdcov.rcov import shrink_to_diagonal

REPS = 4000        # pairs in each Gaussian null
CURVE_REPS = 1500  # pairs per point of the null curve
N_BOOT = 2000
PAIR_TYPES = ["consecutive", "intraday", "overnight", "next_day_same_slot", "random"]


def curve_at(m: float, ms: np.ndarray, curve: np.ndarray) -> float:
    return float(np.exp(np.interp(np.log(m), np.log(ms), np.log(curve))))


def null_grid(n: int, m: int, shrink: float) -> np.ndarray:
    lo = max(8 if shrink else n + 2, m // 6)
    return np.unique(np.round(np.geomspace(lo, 2 * m, 12)).astype(int))


def estimate(x, r, shrink, pairs, day, n_days, sigma, rng, block=10, modes=("oddeven", "random")) -> dict:
    """Noise shares of the mean squared distance over each pair set.

    x (T, n, n) matrices built from the returns r (T, m, n) with the given shrinkage; pairs name -> (i, j);
    day (T,) block label for the bootstrap; sigma the matrix used for the Gaussian null.
    """
    t_len, m, n = r.shape
    h = m // 2
    null = dg.gaussian_null(m, REPS, rng, sigma=sigma, shrink=shrink, extra=True)
    ms = null_grid(n, m, shrink)
    curve = dg.null_curve(ms, CURVE_REPS, rng, sigma=sigma, shrink=shrink)
    out = {"n": n, "m": m, "matrices": t_len, "first_order_null_d2": dg.first_order_noise_d2(n, m),
           "gaussian_null": {k: float(v.mean()) for k, v in null.items()},
           "gaussian_null_median_dist": float(np.median(np.sqrt(null["airm"]))),
           "gaussian_null_half_d2": curve_at(h, ms, curve), "null_curve": {"m": ms, "d2": curve},
           "observed": {}, "split_half": {}}
    obs = {}
    for name, (i, j) in pairs.items():
        parts = dg.d2_parts(x[i], x[j])
        parts["logeuclid"] = dg.le_d2(x[i], x[j])
        parts["euclid_rel"] = dg.euclid_rel_d2(x[i], x[j])
        obs[name] = parts
        boot = dg.day_block_bootstrap({"obs": (parts["airm"], day[i])}, n_days,
                                      lambda mu: {"share": null["airm"].mean() / mu["obs"]}, block, N_BOOT)
        out["observed"][name] = {"pairs": len(i), "mean_d2": {k: float(v.mean()) for k, v in parts.items()},
                                 "median_dist": float(np.median(np.sqrt(parts["airm"]))),
                                 "gaussian_share": boot["share"],
                                 "gaussian_share_logeuclid": float(null["logeuclid"].mean() / parts["logeuclid"].mean()),
                                 "gaussian_share_euclid_rel": float(null["euclid_rel"].mean() / parts["euclid_rel"].mean())}
    for mode in modes:
        a, b = dg.split_half(r, mode, rng, shrink)
        ok = dg.spd_mask(a) & dg.spd_mask(b)
        noise = dg.d2_parts(a[ok], b[ok])
        res = {"windows_dropped_singular_half": int((~ok).sum()), "noise_half_d2": float(noise["airm"].mean()),
               "noise_half_level_d2": float(noise["level"].mean()),
               "inflation_over_gaussian_half": float(noise["airm"].mean() / out["gaussian_null_half_d2"]), "pairs": {}}
        for name, (i, j) in pairs.items():
            keep = ok[i] & ok[j]
            cross = dg.split_half_cross(a, b, i[keep], j[keep])

            def stat(mu):
                signal = mu["cross"] - mu["noise"]
                eff_half = dg.effective_returns(mu["noise"], ms, curve)
                eff_full = min(eff_half * m / h, float(ms[-1]))
                return {"signal_d2": signal, "share_additive": 1 - signal / mu["obs"],
                        "share_at_half_resolution": mu["noise"] / mu["cross"],
                        "efficiency": eff_half / h, "share_effective": curve_at(eff_full, ms, curve) / mu["obs"]}

            res["pairs"][name] = dg.day_block_bootstrap(
                {"obs": (obs[name]["airm"], day[i]), "cross": (cross["airm"], day[i[keep]]), "noise": (noise["airm"], day[ok])},
                n_days, stat, block, N_BOOT)
        out["split_half"][mode] = res
    return out, obs, null


def synthetic_check(rep: Report, rng: np.random.Generator, matched: dict) -> dict:
    """Run the estimators on returns with known true covariances, matched to each configuration:
    same n, m and shrinkage, base matrix = the configuration's Frechet mean, true step with the level and
    shape sizes estimated from the data. Truth: 1 - (true squared distance) / (observed squared distance)."""
    rep("\n== Synthetic check: estimated against true noise share of the squared consecutive distance ==")
    rep("pairs of windows with a known true step; 'heavy' = Student t (4 df) returns with an AR(1) volatility path "
        "inside the window (log-volatility sd 0.3)")
    out, rows = {}, []
    pairs_n = 1500
    for name, info in matched.items():
        n, m, shrink, base = info["n"], info["m"], info["shrink"], info["mean"]
        d = n * (n + 1) // 2
        root = airm.sqrtm(base)
        for scale in (0.5, 1.0, 2.0):
            lev2, shp2 = scale * info["signal_level"], scale * info["signal_shape"]
            g = dg.goe(n, pairs_n, rng)
            g -= np.trace(g, axis1=-2, axis2=-1)[:, None, None] * np.eye(n) / n
            g *= np.sqrt(shp2 / (d - 1))
            g += (np.sqrt(lev2 / n) * rng.standard_normal(pairs_n))[:, None, None] * np.eye(n)
            sig = np.empty((2 * pairs_n, n, n))
            sig[0::2] = base
            sig[1::2] = airm.sym(root @ airm.expm(g) @ root)
            truth = shrink_to_diagonal(sig, shrink) if shrink else sig
            true_d2 = float((airm.dist(truth[0::2], truth[1::2]) ** 2).mean())
            for label, df, vov in (("gaussian", None, 0.0), ("heavy", 4.0, 0.3)):
                r = dg.synthetic_returns(sig, m, rng, df, vov)
                x = np.einsum("tmi,tmj->tij", r, r)
                x = shrink_to_diagonal(x, shrink) if shrink else x
                i = np.arange(0, 2 * pairs_n, 2)
                est, _, _ = estimate(x, r, shrink, {"consecutive": (i, i + 1)}, np.arange(2 * pairs_n) // 2, pairs_n,
                                     base, rng, block=1, modes=("oddeven", "random"))
                o = est["observed"]["consecutive"]
                true_share = 1 - true_d2 / o["mean_d2"]["airm"]
                oe, rd = est["split_half"]["oddeven"]["pairs"]["consecutive"], est["split_half"]["random"]["pairs"]["consecutive"]
                row = {"config": name, "returns": label, "signal_scale": scale, "true_signal_d2": true_d2,
                       "observed_d2": o["mean_d2"]["airm"], "true_share": true_share,
                       "gaussian": o["gaussian_share"]["value"], "oddeven_additive": oe["share_additive"]["value"],
                       "random_additive": rd["share_additive"]["value"], "oddeven_effective": oe["share_effective"]["value"],
                       "random_effective": rd["share_effective"]["value"],
                       "inflation_over_gaussian_half": est["split_half"]["oddeven"]["inflation_over_gaussian_half"]}
                out[f"{name}/{label}/x{scale:g}"] = row
                rows.append([name, label, f"{scale:g}", row["true_signal_d2"], row["observed_d2"], true_share, row["gaussian"],
                             row["oddeven_additive"], row["random_additive"], row["oddeven_effective"], row["random_effective"]])
    rep.table(["config", "returns", "signal x", "true d2", "obs d2", "true share", "gaussian", "odd/even add.",
               "random add.", "odd/even eff.", "random eff."], rows)
    err = lambda key, lab: float(np.mean([abs(v[key] - v["true_share"]) for v in out.values() if v["returns"] == lab]))
    rep("mean absolute error of the share, Gaussian returns: " + ", ".join(
        f"{k} {err(k, 'gaussian'):.3f}" for k in ("gaussian", "oddeven_additive", "random_additive", "oddeven_effective", "random_effective")))
    rep("mean absolute error of the share, heavy returns:    " + ", ".join(
        f"{k} {err(k, 'heavy'):.3f}" for k in ("gaussian", "oddeven_additive", "random_additive", "oddeven_effective", "random_effective")))
    out["mean_abs_error"] = {lab: {k: err(k, lab) for k in ("gaussian", "oddeven_additive", "random_additive",
                                                             "oddeven_effective", "random_effective")} for lab in ("gaussian", "heavy")}
    return out


def window_grid(rep: Report, rng: np.random.Generator, panel) -> list[dict]:
    """Observed distances against the Gaussian null and the split-half estimate over window lengths."""
    rep("\n== Grid of window lengths (one-minute returns) ==")
    rows, table = [], []
    grids = [("18 assets", None, [280, 140, 93, 70, 56, 46, 40, 35, 28]), ("six assets", SIX, [140, 70, 46, 35, 28, 20, 14])]
    for label, roots, windows in grids:
        p = panel if roots is None else panel.select(roots)
        for window in windows:
            for shrink in (0.0, 0.05):
                try:
                    s = cov_series(p, window, 1, shrink)
                except ValueError:
                    continue
                n = len(s.roots)
                pairs = pair_sets(s, rng, 8000)
                r = dg.window_returns(p.ret, window).reshape(len(s), window, n)
                mean = airm.frechet_mean(s.cov)
                null = dg.gaussian_null(window, 1500, rng, sigma=mean, shrink=shrink)["airm"].mean()
                a, b = dg.split_half(r, "oddeven", None, shrink)
                ok = dg.spd_mask(a) & dg.spd_mask(b)
                noise = (airm.dist(a[ok], b[ok]) ** 2).mean()
                row = {"panel": label, "n": n, "window": window, "shrink": shrink, "matrices": len(s), "gaussian_null_d2": float(null),
                       "first_order_null_d2": dg.first_order_noise_d2(n, window), "halves_dropped": int((~ok).sum())}
                for name, (i, j) in pairs.items():
                    d2 = airm.dist(s.cov[i], s.cov[j]) ** 2
                    keep = ok[i] & ok[j]
                    cross = dg.split_half_cross(a, b, i[keep], j[keep], lambda u, v: {"airm": airm.dist(u, v) ** 2})["airm"].mean()
                    row[name] = {"mean_d2": float(d2.mean()), "median_dist": float(np.median(np.sqrt(d2))),
                                 "gaussian_share": float(null / d2.mean()), "oddeven_additive_share": float(1 - (cross - noise) / d2.mean())}
                rows.append(row)
                g = lambda k, f: row[k][f] if k in row else float("nan")
                table.append([label, str(window), f"{shrink:g}", str(len(s)), null, g("intraday", "mean_d2"), g("overnight", "mean_d2"),
                              g("next_day_same_slot", "mean_d2"), g("random", "mean_d2"), g("consecutive", "gaussian_share"),
                              g("consecutive", "oddeven_additive_share"), g("next_day_same_slot", "oddeven_additive_share"),
                              g("random", "oddeven_additive_share")])
    rep.table(["panel", "window", "shrink", "T", "null d2", "intraday d2", "overnight d2", "next-day d2", "random d2",
               "cons. share (gauss)", "cons. share (odd/even)", "next-day share", "random share"], table)
    return rows


def figures(folder, results, obs_all, null_all, grid, synth) -> None:
    # 1. distributions of distances against the Gaussian null
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    for ax, name in zip(axes, STANDARD):
        obs, null = obs_all[name], null_all[name]
        hi = np.quantile(np.sqrt(obs["random"]["airm"]), 0.995)
        bins = np.linspace(0, hi, 60)
        ax.hist(np.sqrt(null["airm"]), bins, density=True, color="0.6", alpha=0.8, label="Gaussian null (same covariance)")
        for key, color, lab in (("consecutive", "C0", "consecutive windows"), ("next_day_same_slot", "C1", "same slot, next day"),
                                ("random", "C3", "random pairs")):
            ax.hist(np.sqrt(obs[key]["airm"]), bins, density=True, histtype="step", color=color, lw=1.3, label=lab)
        ax.set_title(f"{name} (n={results[name]['n']}, m={results[name]['m']})")
        ax.set_xlabel("affine-invariant distance")
    axes[0].set_ylabel("density")
    axes[0].legend(fontsize=6.5)
    savefig(fig, folder / "fig_distance_distributions.png")

    # 2. noise share of the squared consecutive distance, by estimator
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
    est = [("Gaussian null", lambda r, p: r["observed"][p]["gaussian_share"], "0.5"),
           ("split-half odd/even, additive", lambda r, p: r["split_half"]["oddeven"]["pairs"][p]["share_additive"], "C0"),
           ("split-half random, additive", lambda r, p: r["split_half"]["random"]["pairs"][p]["share_additive"], "C9"),
           ("split-half odd/even, effective returns", lambda r, p: r["split_half"]["oddeven"]["pairs"][p]["share_effective"], "C1")]
    for ax, pt in zip(axes, ("consecutive", "next_day_same_slot", "random")):
        for k, (lab, get, color) in enumerate(est):
            vals = [get(results[c], pt) for c in STANDARD]
            xs = np.arange(len(STANDARD)) + (k - 1.5) * 0.2
            ax.bar(xs, [v["value"] for v in vals], 0.2, color=color, label=lab)
            ax.errorbar(xs, [v["value"] for v in vals], yerr=[[v["value"] - v["lo"] for v in vals], [v["hi"] - v["value"] for v in vals]],
                        fmt="none", ecolor="k", lw=0.8, capsize=2)
        ax.set_xticks(range(len(STANDARD)), STANDARD)
        ax.set_title({"consecutive": "consecutive windows", "next_day_same_slot": "same slot, next day", "random": "random pairs"}[pt])
    axes[0].set_ylabel("share of mean squared distance that is noise")
    axes[0].legend(fontsize=6.5)
    savefig(fig, folder / "fig_noise_share.png")

    # 3. window grid
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, label in zip(axes, ("18 assets", "six assets")):
        for shrink, ls in ((0.0, "-"), (0.05, "--")):
            rows = [r for r in grid if r["panel"] == label and r["shrink"] == shrink]
            if not rows:
                continue
            w = [r["window"] for r in rows]
            ax.plot(w, [np.sqrt(r["gaussian_null_d2"]) for r in rows], ls, color="0.4", marker="o", ms=3,
                    label=f"Gaussian null, shrink {shrink:g}")
            for key, color, lab in (("intraday", "C0", "next window, same day"), ("next_day_same_slot", "C1", "same slot, next day"),
                                    ("random", "C3", "random pairs")):
                pts = [(r["window"], np.sqrt(r[key]["mean_d2"])) for r in rows if key in r]
                if pts:
                    ax.plot(*zip(*pts), ls, color=color, marker="o", ms=3, label=f"{lab}, shrink {shrink:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("window length (one-minute returns)")
        ax.set_ylabel("root mean squared distance")
        ax.set_title(label)
        ax.legend(fontsize=6, ncol=2)
    savefig(fig, folder / "fig_window_grid.png")

    # 4. synthetic check
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    keys = [("gaussian", "Gaussian null", "0.5", "s"), ("oddeven_additive", "odd/even additive", "C0", "o"),
            ("random_additive", "random additive", "C9", "v"), ("oddeven_effective", "odd/even effective", "C1", "^")]
    for ax, lab in zip(axes, ("gaussian", "heavy")):
        rows = [v for k, v in synth.items() if k != "mean_abs_error" and v["returns"] == lab]
        for key, name, color, marker in keys:
            ax.scatter([v["true_share"] for v in rows], [v[key] for v in rows], s=18, color=color, marker=marker, label=name)
        ax.plot([0, 1], [0, 1], color="k", lw=0.7)
        ax.set_xlabel("true noise share")
        ax.set_title("Gaussian returns" if lab == "gaussian" else "heavy-tailed, heteroskedastic returns")
    axes[0].set_ylabel("estimated noise share")
    axes[0].legend(fontsize=7)
    savefig(fig, folder / "fig_synthetic_check.png")


def main() -> None:
    folder = outdir("g01_noise_floor")
    rep = Report(folder)
    rng = np.random.default_rng(SEED)
    panel = family_panel()
    rep(f"g01 noise floor. panel {panel.ret.shape[0]} days, {panel.dates[0]} to {panel.dates[-1]}; seed {SEED}; "
        f"{REPS} null pairs; block bootstrap over days (blocks of 10, {N_BOOT} draws)")
    results, obs_all, null_all, matched = {}, {}, {}, {}
    for name in STANDARD:
        s, wr, _ = load_config(name, panel)
        n, m = len(s.roots), s.window
        mean = airm.frechet_mean(s.cov)
        res, obs, null = estimate(s.cov, wr.reshape(len(s), m, n), s.shrink, pair_sets(s, rng), s.day, len(s.dates), mean, rng)
        res["shrink"] = s.shrink
        results[name], obs_all[name], null_all[name] = res, obs, null
        rep(f"\n== {name}: n={n}, m={m}, shrink={s.shrink:g}, {len(s)} matrices ==")
        g = res["gaussian_null"]
        rep(f"Gaussian null (two measurements of one covariance): mean d2 {g['airm']:.3f} (first order 2n(n+1)/m = "
            f"{res['first_order_null_d2']:.3f}), median distance {res['gaussian_null_median_dist']:.3f}; level part {g['level']:.4f}; "
            f"log-Euclidean d2 {g['logeuclid']:.3f}; relative Euclidean d2 {g['euclid_rel']:.4f}")
        for mode in ("oddeven", "random"):
            sh = res["split_half"][mode]
            rep(f"split-half {mode}: mean d2 between the two halves of a window {sh['noise_half_d2']:.3f} = "
                f"{sh['inflation_over_gaussian_half']:.2f} x Gaussian null at m/2 ({res['gaussian_null_half_d2']:.3f}); "
                f"{sh['windows_dropped_singular_half']} windows dropped (singular half)")
        rows = []
        for pt in PAIR_TYPES:
            if pt not in res["observed"]:
                continue
            o = res["observed"][pt]
            ci = lambda v: f"{v['value']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
            oe, rd = res["split_half"]["oddeven"]["pairs"][pt], res["split_half"]["random"]["pairs"][pt]
            rows.append([pt, str(o["pairs"]), f"{o['mean_d2']['airm']:.2f}", f"{o['median_dist']:.2f}", ci(o["gaussian_share"]),
                         ci(oe["share_additive"]), ci(rd["share_additive"]), ci(oe["share_effective"]), f"{oe['signal_d2']['value']:.2f}",
                         f"{oe['efficiency']['value']:.2f}", f"{o['gaussian_share_logeuclid']:.2f}", f"{o['gaussian_share_euclid_rel']:.2f}"])
        rep.table(["pairs", "count", "mean d2", "median d", "noise share: gaussian", "odd/even additive", "random additive",
                   "odd/even effective", "signal d2", "efficiency", "LE gaussian share", "Euclid gaussian share"], rows)
        so = res["split_half"]["oddeven"]
        a, b = dg.split_half(wr.reshape(len(s), m, n), "oddeven", None, s.shrink)
        ok = dg.spd_mask(a) & dg.spd_mask(b)
        i = np.arange(len(s) - 1)
        keep = ok[i] & ok[i + 1]
        cross = dg.split_half_cross(a, b, i[keep], i[keep] + 1)
        noise = dg.d2_parts(a[ok], b[ok])
        matched[name] = {"n": n, "m": m, "shrink": s.shrink, "mean": mean,
                         "signal_level": max(float(cross["level"].mean() - noise["level"].mean()), 1e-3),
                         "signal_shape": max(float(cross["shape"].mean() - noise["shape"].mean()), 1e-3)}
    synth = synthetic_check(rep, rng, matched)
    grid = window_grid(rep, rng, panel)
    dump(folder / "numbers.json", {"standard": results, "synthetic_check": synth, "window_grid": grid,
                                   "matched_signal": {k: {kk: vv for kk, vv in v.items() if kk != "mean"} for k, v in matched.items()}})
    figures(folder, results, obs_all, null_all, grid, synth)
    rep.save()


if __name__ == "__main__":
    main()
