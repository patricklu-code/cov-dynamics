"""Question 1, second part: the bias of the matrix log and of the Frechet mean under measurement noise.

For W = (1/m) sum x x' with Gaussian x of covariance Sigma, E log(Sigma^(-1/2) W Sigma^(-1/2)) = c(n, m) I with
c(n, m) = (1/n) sum_i psi((m - i + 1) / 2) + log(2 / m) < 0, so the Frechet mean of noisy measurements of one
matrix is exp(c) Sigma: too small by a known scalar, right in shape. This experiment checks that statement by
simulation, measures what the log-Euclidean and arithmetic means do, repeats it for a moving true covariance,
looks for the same effect in the data with split halves, and tests the scalar correction.

    OMP_NUM_THREADS=1 python -m experiments.g01b_noise_bias
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from experiments.g00_common import FAMILY, JOBS, family_panel, SEED, STANDARD, Report, dump, load_config, outdir, plt, savefig
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import load_panel
from spdcov.rcov import shrink_to_diagonal

DRAWS = 3000


def level_shape(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(log det a - log det b) / n and the shape distance between a and b."""
    n = a.shape[-1]
    return float((dg.logdet(a) - dg.logdet(b)) / n), float(np.sqrt(dg.level_shape_d2(a, b)[1]))


def three_means(w: np.ndarray) -> dict[str, np.ndarray]:
    return {"frechet": airm.frechet_mean(w), "log_euclidean": airm.expm(airm.logm(w).mean(0)), "arithmetic": w.mean(0)}


def fixed_sigma(rep, rng, name, n, m, shrink, sigma) -> dict:
    truth = shrink_to_diagonal(sigma, shrink) if shrink else sigma
    w = dg.sample_cov(m, DRAWS, rng, sigma, shrink=shrink)
    c_formula = dg.wishart_log_bias(n, m)
    c_sim = float((dg.logdet(w).mean() - dg.logdet(truth)) / n)
    out = {"c_formula_no_shrink": c_formula, "c_simulated": c_sim, "c_simulated_se": float(dg.logdet(w).std() / n / np.sqrt(DRAWS)),
           "shape_sampling_floor": float(np.sqrt((n * (n + 1) / 2 - 1) / (m * DRAWS))),
           "mean_d2_to_truth": float((airm.dist(w, truth) ** 2).mean())}
    ev_true = np.log(np.linalg.eigvalsh(truth))
    ev = np.log(np.linalg.eigvalsh(w)).mean(0)
    out["log_eigenvalue_bias"] = ev - ev_true
    for key, mat in three_means(w).items():
        lev, shp = level_shape(mat, truth)
        out[key] = {"level_bias": lev, "shape_distance": shp}
    corrected = np.exp(-c_sim) * three_means(w)["frechet"]
    out["frechet_corrected_distance"] = float(airm.dist(corrected, truth))
    rep(f"{name}: n={n} m={m} shrink={shrink:g}: c formula {c_formula:.4f} (no shrink), simulated {c_sim:.4f} +- {out['c_simulated_se']:.4f}; "
        f"log-eigenvalue bias of one matrix: smallest {out['log_eigenvalue_bias'][0]:+.3f}, largest {out['log_eigenvalue_bias'][-1]:+.3f}; "
        f"E d2(W, truth) = {out['mean_d2_to_truth']:.2f}")
    rep.table(["  mean of " + str(DRAWS), "level bias per dimension", "shape distance to truth"],
              [["  " + k, out[k]["level_bias"], out[k]["shape_distance"]] for k in ("frechet", "log_euclidean", "arithmetic")], "{:+.4f}")
    rep(f"  sampling floor of the shape distance {out['shape_sampling_floor']:.4f}; Frechet mean times exp(-c): distance to truth "
        f"{out['frechet_corrected_distance']:.4f}")
    return out


def moving_sigma(rep, rng, name, n, m, shrink, base, level_var, shape_var) -> dict:
    """True covariances scattered around base (tangent Gaussian with the given level and shape variances),
    one noisy measurement of each. How far is the Frechet mean of the measurements from that of the truths?"""
    d = n * (n + 1) // 2
    g = dg.goe(n, DRAWS, rng)
    g -= np.trace(g, axis1=-2, axis2=-1)[:, None, None] * np.eye(n) / n
    g *= np.sqrt(shape_var / (d - 1))
    g += (np.sqrt(level_var / n) * rng.standard_normal(DRAWS))[:, None, None] * np.eye(n)
    root = airm.sqrtm(base)
    sig = airm.sym(root @ airm.expm(g) @ root)
    r = dg.synthetic_returns(sig, m, rng)
    w = np.einsum("tmi,tmj->tij", r, r)
    if shrink:
        w, sig = shrink_to_diagonal(w, shrink), shrink_to_diagonal(sig, shrink)
    out = {"true_dispersion": float((airm.dist(airm.frechet_mean(sig), sig) ** 2).mean()),
           "observed_dispersion": float((airm.dist(airm.frechet_mean(w), w) ** 2).mean())}
    tm, nm = three_means(sig), three_means(w)
    rows = []
    for key in tm:
        lev, shp = level_shape(nm[key], tm[key])
        out[key] = {"level_bias": lev, "shape_distance": shp}
        rows.append(["  " + key, lev, shp])
    rep(f"{name}: true covariances with Frechet variance {out['true_dispersion']:.2f} around their mean; measured ones {out['observed_dispersion']:.2f}. "
        f"Mean of the measurements against the same mean of the truths:")
    rep.table(["  mean", "level bias per dimension", "shape distance"], rows, "{:+.4f}")
    return out


def data_halves(rep, name, s, wr, sim_c) -> dict:
    """Frechet mean of half-sample matrices against the Frechet mean of the full-sample matrices of the same
    windows. Under Gaussian noise the two differ by the scalar exp(c(n, m/2) - c(n, m))."""
    n, m = len(s.roots), s.window
    h = m // 2
    a, b = dg.split_half(wr.reshape(len(s), m, n), "oddeven", None, s.shrink)
    ok = dg.spd_mask(a) & dg.spd_mask(b)
    full, ma, mb = airm.frechet_mean(s.cov[ok]), airm.frechet_mean(a[ok]), airm.frechet_mean(b[ok])
    lev_a, shp_a = level_shape(ma, full)
    lev_b, shp_b = level_shape(mb, full)
    lev_ab, shp_ab = level_shape(ma, mb)
    gap = 0.5 * (lev_a + lev_b)
    out = {"level_gap_half_minus_full": gap, "gaussian_prediction": sim_c[h] - sim_c[m],
           "shape_distance_half_to_full": 0.5 * (shp_a + shp_b), "shape_distance_between_halves": shp_ab,
           "level_gap_between_halves": lev_ab}
    if not s.shrink:
        # effective fraction f of Gaussian returns: c(n, f h) - c(n, f m) = observed gap
        fn = lambda f: dg.wishart_log_bias(n, f * h) - dg.wishart_log_bias(n, f * m) - gap
        lo = (n + 0.5) / h
        out["efficiency_from_level_gap"] = float(brentq(fn, lo, 3.0)) if fn(lo) * fn(3.0) < 0 else float("nan")
        f = out["efficiency_from_level_gap"]
        out["c_full_window_effective"] = dg.wishart_log_bias(n, f * m) if np.isfinite(f) else float("nan")
    arith = s.cov.mean(0)
    lev, shp = level_shape(airm.frechet_mean(s.cov), arith)
    out["frechet_vs_arithmetic_all"] = {"level": lev, "shape_distance": shp}
    k = 20
    blocks = len(s) // k
    gaps = []
    for q in range(blocks):
        xs = s.cov[q * k:(q + 1) * k]
        gaps.append(level_shape(airm.frechet_mean(xs), xs.mean(0)))
    gaps = np.array(gaps)
    out["frechet_vs_arithmetic_blocks_of_20"] = {"level_mean": float(gaps[:, 0].mean()), "level_median": float(np.median(gaps[:, 0])),
                                                 "shape_distance_mean": float(gaps[:, 1].mean())}
    rep(f"{name}: level gap (half-sample mean minus full-sample mean) {gap:+.4f} per dimension; Gaussian prediction "
        f"{out['gaussian_prediction']:+.4f}; shape distance half-to-full {out['shape_distance_half_to_full']:.3f} "
        f"(between the two half means, which share truth and noise level: {shp_ab:.3f})"
        + (f"; implied efficiency {out['efficiency_from_level_gap']:.2f}, c at the full window {out['c_full_window_effective']:+.4f}"
           if not s.shrink else ""))
    rep(f"  Frechet mean against arithmetic mean of the series: level {lev:+.3f} per dimension, shape distance {shp:.3f}; "
        f"in blocks of 20 consecutive matrices: level {gaps[:, 0].mean():+.3f} (median {np.median(gaps[:, 0]):+.3f}), "
        f"shape distance {gaps[:, 1].mean():.3f}")
    return out


def rolling_mean_losses(rep, name, s, k: int = 20, train_days: int = 200) -> dict:
    """What the level gap costs. The mean of the last k matrices, taken three ways, scored against the next
    realized matrix on the days after the first `train_days`: arithmetic mean, Frechet mean, and the Frechet mean
    times one scalar exp(g), g = the average level gap between the two means over the first `train_days` days
    (no information from the scored days). A descriptive check of the bias, not a forecasting entry."""
    from spdcov import evaluate as ev

    x, n = s.cov, len(s.roots)
    t0 = k
    arith = np.stack([x[t - k:t].mean(0) for t in range(t0, len(x))])
    frech = np.stack([airm.frechet_mean(x[t - k:t]) for t in range(t0, len(x))])
    target, day = x[t0:], s.day[t0:]
    gap = (dg.logdet(arith) - dg.logdet(frech)) / n
    g = float(gap[day < train_days].mean())
    test = day >= train_days
    cands = {"arithmetic": arith, "frechet": frech, "frechet_rescaled": np.exp(g) * frech, "arithmetic_scaled_down": np.exp(-g) * arith}
    out = {"k": k, "level_gap_train": g, "level_gap_test": float(gap[test].mean()), "test_matrices": int(test.sum()), "losses": {}}
    per = {}
    for key, f in cands.items():
        per[key] = {ln: fn(f[test], target[test]) for ln, fn in ev.LOSSES.items()}
        out["losses"][key] = {ln: float(v.mean()) for ln, v in per[key].items()}
    out["dm_frechet_vs_arithmetic"] = {ln: ev.diebold_mariano(per["frechet"][ln], per["arithmetic"][ln]) for ln in ev.LOSSES}
    out["dm_rescaled_vs_arithmetic"] = {ln: ev.diebold_mariano(per["frechet_rescaled"][ln], per["arithmetic"][ln]) for ln in ev.LOSSES}
    out["dm_frechet_vs_arithmetic_scaled_down"] = {ln: ev.diebold_mariano(per["frechet"][ln], per["arithmetic_scaled_down"][ln]) for ln in ev.LOSSES}
    rep(f"{name}: mean of the last {k} matrices against the next one, {out['test_matrices']} matrices after day {train_days}; level gap arithmetic - Frechet "
        f"{g:+.3f} per dimension on the first {train_days} days ({out['level_gap_test']:+.3f} after)")
    rows = [["  " + key, *[out["losses"][key][ln] for ln in ("frobenius", "qlike", "airm", "logeuclid")]] for key in cands]
    rep.table(["  mean", "Frobenius", "QLIKE", "AIRM d2", "log-Euclidean d2"], rows, "{:.4g}")
    dm = out["dm_frechet_vs_arithmetic"]
    dr = out["dm_rescaled_vs_arithmetic"]
    rep("  Diebold-Mariano, Frechet minus arithmetic: " + ", ".join(f"{ln} t={dm[ln]['stat']:+.1f} (p={dm[ln]['p']:.3f})" for ln in dm)
        + " | rescaled Frechet minus arithmetic: " + ", ".join(f"{ln} t={dr[ln]['stat']:+.1f} (p={dr[ln]['p']:.3f})" for ln in dr))
    ds = out["dm_frechet_vs_arithmetic_scaled_down"]
    rep("  Frechet minus arithmetic scaled down by the same scalar: " + ", ".join(f"{ln} t={ds[ln]['stat']:+.1f} (p={ds[ln]['p']:.3f})" for ln in ds))
    return out


def shrink_sweep(rep, rng, sigma, m) -> list[dict]:
    """Shrinkage toward the diagonal trades noise for a shape bias. Truth is the unshrunk sigma."""
    n = sigma.shape[0]
    rows, table = [], []
    raw = dg.sample_cov(m, DRAWS, rng, sigma)
    raw2 = dg.sample_cov(m, DRAWS, rng, sigma)
    for alpha in (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5):
        w, w2 = shrink_to_diagonal(raw, alpha), shrink_to_diagonal(raw2, alpha)
        fm = airm.frechet_mean(w)
        lev, shp = level_shape(fm, sigma)
        row = {"alpha": alpha, "noise_d2_between_two_measurements": float((airm.dist(w, w2) ** 2).mean()),
               "mean_d2_to_truth": float((airm.dist(w, sigma) ** 2).mean()), "frechet_level_bias": lev, "frechet_shape_distance": shp,
               "d2_shrunk_truth_to_truth": float(airm.dist(shrink_to_diagonal(sigma, alpha), sigma) ** 2)}
        rows.append(row)
        table.append([f"{alpha:g}", row["noise_d2_between_two_measurements"], row["mean_d2_to_truth"], row["d2_shrunk_truth_to_truth"], lev, shp])
    rep.table(["shrink", "d2 between two measurements", "E d2(measurement, truth)", "d2(shrunk truth, truth)",
               "Frechet mean level bias", "Frechet mean shape distance"], table)
    return rows


def main() -> None:
    folder = outdir("g01b_noise_bias")
    rep = Report(folder)
    rng = np.random.default_rng(SEED + 1)
    panel = family_panel()
    rep(f"g01b bias of the log and of the Frechet mean under measurement noise; seed {SEED + 1}; {DRAWS} draws per case")
    out = {"fixed_sigma": {}, "moving_sigma": {}, "data_halves": {}}
    loaded = {name: load_config(name, panel) for name in STANDARD}
    means = {name: airm.frechet_mean(loaded[name][0].cov) for name in STANDARD}

    rep("\n== c(n, m): expected log-determinant bias per dimension of a Gaussian sample covariance ==")
    rows = [[f"n={n}", *[dg.wishart_log_bias(n, m) for m in (280, 140, 70, 35)]] for n in (6, 18)]
    rep.table(["", "m=280", "m=140", "m=70", "m=35"], rows, "{:+.4f}")
    out["c_table"] = {f"n{n}_m{m}": dg.wishart_log_bias(n, m) for n in (6, 18) for m in (280, 140, 70, 35)}

    rep("\n== One fixed covariance (the configuration's Frechet mean), Gaussian returns ==")
    for name in STANDARD:
        s = loaded[name][0]
        out["fixed_sigma"][name] = fixed_sigma(rep, rng, name, len(s.roots), s.window, s.shrink, means[name])
    rep("\n== The same without shrinkage for the two configurations that use it (exact statement: scalar bias only) ==")
    for name in ("w70", "six35"):
        s = loaded[name][0]
        out["fixed_sigma"][name + "_no_shrink"] = fixed_sigma(rep, rng, name, len(s.roots), s.window, 0.0, means[name])

    rep("\n== A moving true covariance (synthetic), one noisy measurement each ==")
    for name in STANDARD:
        s = loaded[name][0]
        n, m = len(s.roots), s.window
        disp = dg.d2_parts(np.broadcast_to(means[name], s.cov.shape), s.cov)
        noise = dg.gaussian_null(m, 1000, rng, sigma=means[name], shrink=s.shrink)
        lvl = max(float(disp["level"].mean() - noise["level"].mean() / 2), 0.01)
        shp = max(float(disp["shape"].mean() - noise["shape"].mean() / 2), 0.01)
        out["moving_sigma"][name] = moving_sigma(rep, rng, name, n, m, s.shrink, means[name], lvl, shp)

    rep("\n== The data: Frechet mean of odd/even half-sample matrices against the full-sample matrices ==")
    for name in STANDARD:
        s, wr, _ = loaded[name]
        n, m = len(s.roots), s.window
        sim_c = {}
        truth = shrink_to_diagonal(means[name], s.shrink) if s.shrink else means[name]
        for mm in (m // 2, m):
            w = dg.sample_cov(mm, DRAWS, rng, means[name], shrink=s.shrink)
            sim_c[mm] = float((dg.logdet(w).mean() - dg.logdet(truth)) / n)
        out["data_halves"][name] = data_halves(rep, name, s, wr, sim_c)

    rep("\n== What the level gap between geometric and arithmetic averaging costs (rolling mean of 20 matrices) ==")
    out["rolling_mean_losses"] = {name: rolling_mean_losses(rep, name, loaded[name][0]) for name in STANDARD}

    rep("\n== Shrinkage toward the diagonal, n=18, m=70, truth = Frechet mean of the daily configuration ==")
    out["shrink_sweep"] = shrink_sweep(rep, rng, means["daily"], 70)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for name in STANDARD:
        b = out["fixed_sigma"][name]["log_eigenvalue_bias"]
        axes[0].plot(np.arange(1, len(b) + 1) / len(b), b, marker="o", ms=3, label=f"{name} (c = {out['fixed_sigma'][name]['c_simulated']:+.3f})")
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_xlabel("eigenvalue rank / n (smallest to largest)")
    axes[0].set_ylabel("E log eigenvalue (measured) - log eigenvalue (true)")
    axes[0].set_title("Bias of the log-eigenvalues of one realized matrix")
    axes[0].legend(fontsize=7)
    ms = np.arange(20, 300)
    for n, color in ((18, "C0"), (6, "C1")):
        axes[1].plot(ms, [np.exp(dg.wishart_log_bias(n, m)) - 1 for m in ms], color=color, label=f"n = {n}")
    for name in STANDARD:
        s = loaded[name][0]
        axes[1].scatter([s.window], [np.exp(out["fixed_sigma"][name]["frechet"]["level_bias"]) - 1], color="k", s=14, zorder=3)
        axes[1].annotate(name, (s.window, np.exp(out["fixed_sigma"][name]["frechet"]["level_bias"]) - 1), fontsize=7,
                         xytext=(4, -9), textcoords="offset points")
    axes[1].set_xlabel("returns per window m")
    axes[1].set_ylabel("exp(c(n, m)) - 1")
    axes[1].set_title("Scale bias of the Frechet mean of noisy matrices\n(curves: formula; dots: simulated, with shrinkage)")
    axes[1].legend(fontsize=7)
    savefig(fig, folder / "fig_log_bias.png")

    dump(folder / "numbers.json", out)
    rep.save()


if __name__ == "__main__":
    main()
