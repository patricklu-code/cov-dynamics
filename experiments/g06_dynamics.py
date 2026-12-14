"""Question 6: distributional facts for the forecasters.

    distance from the Frechet mean (and its level and shape parts): autocorrelation at lags 1..20
    tangent steps V_t = Log_{S_t}(S_{t+1}) in a common frame: autocorrelation at lags 1..20, in three frames
        (parallel transport along the path of the data, as in the proposal's forecaster; parallel transport
        to the Frechet mean; differences in the flat chart at the Frechet mean), for the series as it is and
        after removing the time-of-day means, and separately for the level and for the shape
    references: pure measurement noise around a fixed matrix gives -1/2 at lag one and zero after; a random
        walk observed with noise gives -N / (S + 2N) at lag one (S step variance, N noise variance)
    what a linear predictor with scalar coefficients on past steps can explain (Yule-Walker on the trace
        autocovariances; in-sample, descriptive)
    variogram: mean squared distance between matrices k days apart at the same slot, against the measurement
        noise floor and the level of random pairs

    OMP_NUM_THREADS=1 python -m experiments.g06_dynamics
"""
from __future__ import annotations

import numpy as np

from experiments.g00_common import FAMILY, JOBS, family_panel, SEED, STANDARD, Report, dump, load_config, noise_d2_full, outdir, plt, savefig
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.data import load_panel

LAGS = 20
DAY_LAGS = [1, 2, 3, 5, 10, 20, 40, 60, 120]


def acf(v: np.ndarray, max_lag: int) -> np.ndarray:
    v = v - v.mean()
    den = (v * v).sum()
    return np.array([(v[:-k] * v[k:]).sum() / den for k in range(1, max_lag + 1)])


def yule_walker(rho: np.ndarray, p: int) -> tuple[np.ndarray, float]:
    """Coefficients a_1..a_p of the best linear predictor sum_k a_k U_{t-k} and its R^2, from rho(1..p)."""
    r = np.concatenate([[1.0], rho[:p]])
    mat = np.array([[r[abs(i - j)] for j in range(p)] for i in range(p)])
    a = np.linalg.solve(mat, r[1:])
    return a, float(a @ r[1:])


def ma1_theta(rho1: float) -> float:
    """theta of the MA(1) U_t = e_t - theta e_{t-1} with lag-one autocorrelation rho1 in (-1/2, 0]."""
    if rho1 >= 0:
        return 0.0
    r = min(-rho1, 0.4999)
    return float((1 - np.sqrt(1 - 4 * r * r)) / (2 * r))


def remove_slot_means(x: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """x -> G_s x G_s' with G_s = M^(1/2) M_s^(-1/2): every slot's Frechet mean is moved to the grand mean."""
    an = dg.frechet_anova(x, slot)
    g = airm.sqrtm(an["mean"]) @ airm.invsqrtm(an["means"])
    gx = g[slot]
    return airm.sym(gx @ x @ np.swapaxes(gx, -1, -2))


def step_summary(x: np.ndarray, mean: np.ndarray) -> dict:
    n = x.shape[-1]
    chart, moved = dg.steps_chart(x, mean), dg.steps_transported(x, mean)
    level_dir = airm.vech(np.eye(n)) / np.sqrt(n)
    lev = moved @ level_dir
    shape = moved - np.outer(lev, level_dir)
    tp = dg.tangent_pca(x, mean)
    top = moved @ tp["vectors"][:5].T
    rest = moved - top @ tp["vectors"][:5]
    out = {"path_transport": dg.path_transport_autocorr(x, LAGS), "transport_to_mean": dg.trace_autocorr(moved, LAGS),
           "chart_at_mean": dg.trace_autocorr(chart, LAGS), "level": acf(lev, LAGS), "shape": dg.trace_autocorr(shape, LAGS),
           "top5_components": dg.trace_autocorr(top, LAGS), "other_components": dg.trace_autocorr(rest, LAGS),
           "step_variance": float((moved ** 2).sum(1).mean()), "step_variance_level": float((lev ** 2).mean()),
           "step_variance_top5": float((top ** 2).sum(1).mean())}
    rho = out["path_transport"]
    out["yule_walker"] = {}
    for p in (1, 2, 5, 10, 20):
        a, r2 = yule_walker(rho, p)
        out["yule_walker"][p] = {"r2": r2, "coefficients": a}
    theta = ma1_theta(rho[0])
    out["ma1"] = {"theta": theta, "ewma_weight_on_newest": 1 - theta, "r2": theta ** 2 / (1 + theta ** 2), "noise_share_if_random_walk": float(-2 * rho[0])}
    return out


def decomposition(x: np.ndarray, day: np.ndarray, n_days: int, noise_d2: float) -> dict:
    """Split the mean squared step V into measurement noise N (split-half), a persistent part V (1 + 2 rho(1))
    (what is left of the step variance in the long run when the step autocorrelation stops after lag one) and
    the rest, a transient part of the true covariance that is gone by the next window.
    Model: S_t = slow_t + transient_t + noise_t in the tangent space, slow increments uncorrelated."""
    om = dg.whitened_steps(x)
    rot = dg.transport_rotation(x[:-2], x[1:-1])
    moved = rot @ om[:-1] @ np.swapaxes(rot, -1, -2)
    num, den = (moved * om[1:]).sum((-1, -2)), (om ** 2).sum((-1, -2))

    def stat(mu):
        rho = mu["num"] / mu["den"]
        pers = 1 + 2 * rho
        return {"rho1": rho, "squared_step": mu["den"], "noise_share": noise_d2 / mu["den"], "persistent_share": pers,
                "transient_share": 1 - pers - noise_d2 / mu["den"]}

    return dg.day_block_bootstrap({"num": (num, day[:-2]), "den": (den, day[:-1])}, n_days, stat, 10, 2000)


def analyse(name: str, rep: Report, rng, panel) -> dict:
    s, wr, _ = load_config(name, panel)
    x, t_len, n, m, k = s.cov, len(s), len(s.roots), s.window, s.per_day
    mean = airm.frechet_mean(x)
    rep(f"\n== {name}: n={n}, m={m}, shrink={s.shrink:g}, {t_len} matrices, {k} per day ==")
    out = {"n": n, "m": m, "per_day": k}

    parts = dg.d2_parts(np.broadcast_to(mean, x.shape), x)
    level = (dg.logdet(x) - dg.logdet(mean)) / np.sqrt(n)
    out["distance_from_mean"] = {"distance": acf(np.sqrt(parts["airm"]), LAGS), "level_signed": acf(level, LAGS),
                                 "shape_distance": acf(np.sqrt(parts["shape"]), LAGS)}
    d = out["distance_from_mean"]
    rep("autocorrelation of the distance from the Frechet mean, lags 1, 2, 5, 10, 20: " + ", ".join(f"{d['distance'][q - 1]:.2f}" for q in (1, 2, 5, 10, 20))
        + " | signed level (log det): " + ", ".join(f"{d['level_signed'][q - 1]:.2f}" for q in (1, 2, 5, 10, 20))
        + " | shape distance: " + ", ".join(f"{d['shape_distance'][q - 1]:.2f}" for q in (1, 2, 5, 10, 20)))

    out["steps"] = step_summary(x, mean)
    if k > 1:
        adj = remove_slot_means(x, s.slot)
        out["steps_slot_means_removed"] = step_summary(adj, airm.frechet_mean(adj))
    # references
    null = dg.sample_cov(m, 3000, rng, mean, shrink=s.shrink)
    out["pure_noise_reference"] = dg.path_transport_autocorr(null, LAGS)
    noise = noise_d2_full(s, wr, rng)
    out["noise_d2"] = noise

    out["decomposition"] = decomposition(adj if k > 1 else x, s.day, len(s.dates), noise["airm"])
    out["decomposition_series"] = "slot means removed" if k > 1 else "series as it is"
    dc = out["decomposition"]
    ci = lambda v: f"{100 * v['value']:.0f}% [{100 * v['lo']:.0f}, {100 * v['hi']:.0f}]"
    rep(f"mean squared step ({out['decomposition_series']}) {dc['squared_step']['value']:.2f} = measurement noise {ci(dc['noise_share'])} + transient true "
        f"variation {ci(dc['transient_share'])} + persistent change {ci(dc['persistent_share'])}; lag-one autocorrelation "
        f"{dc['rho1']['value']:.3f} [{dc['rho1']['lo']:.3f}, {dc['rho1']['hi']:.3f}] (pure noise reference {out['pure_noise_reference'][0]:.3f})")
    # the log is nonlinear, so pure noise gives a little less than -1/2; measured against that reference instead
    cal = float(1 - dc["rho1"]["value"] / out["pure_noise_reference"][0])
    out["persistent_share_against_noise_reference"] = cal
    out["transient_share_against_noise_reference"] = float(1 - cal - dc["noise_share"]["value"])
    rep(f"  against the pure-noise reference instead of -1/2: persistent {100 * cal:.0f}%, transient {100 * out['transient_share_against_noise_reference']:.0f}% "
        f"(the synthetic cases below show 1 + 2 rho(1) reads 4 to 8 points low)")

    for key, label in (("steps", "series as it is"), ("steps_slot_means_removed", "slot means removed")):
        if key not in out:
            continue
        st = out[key]
        rep(f"steps, {label}: mean squared step {st['step_variance']:.2f} (level {st['step_variance_level']:.2f}); split-half noise in it {noise['airm']:.2f} "
            f"({100 * noise['airm'] / st['step_variance']:.0f}%)")
        rows = [[lab, *[st[f][q - 1] for q in (1, 2, 3, 4, 5, 10, 20)]] for lab, f in (
            ("transport along the path", "path_transport"), ("transport to the mean", "transport_to_mean"), ("chart at the mean", "chart_at_mean"),
            ("level only", "level"), ("shape only", "shape"), ("first five components", "top5_components"), ("other components", "other_components"))]
        if key == "steps":
            rows.append(["pure noise reference", *[out["pure_noise_reference"][q - 1] for q in (1, 2, 3, 4, 5, 10, 20)]])
        rep.table(["autocorrelation at lag", "1", "2", "3", "4", "5", "10", "20"], rows)
        ma, yw = st["ma1"], st["yule_walker"]
        rep(f"  lag-one autocorrelation {st['path_transport'][0]:.3f}: if the true covariance were a random walk, {100 * ma['noise_share_if_random_walk']:.0f}% of the "
            f"squared step would be noise; MA(1) theta {ma['theta']:.2f}, i.e. exponential smoothing with weight {ma['ewma_weight_on_newest']:.2f} on the newest matrix; "
            f"share of the step variance a linear predictor on past steps explains (in sample): 1 lag {yw[1]['r2']:.3f}, 2 lags {yw[2]['r2']:.3f}, "
            f"5 lags {yw[5]['r2']:.3f}, 10 lags {yw[10]['r2']:.3f}, 20 lags {yw[20]['r2']:.3f} (MA(1) limit {ma['r2']:.3f})")
        rep("  coefficients on the last five steps (5-lag fit): " + ", ".join(f"{v:+.3f}" for v in yw[5]["coefficients"])
            + f" | geometric reference -theta^k: " + ", ".join(f"{-ma['theta'] ** q:+.3f}" for q in range(1, 6)))

    # variogram at the same slot, in days
    rand_i, rand_j = rng.integers(0, t_len, 20000), rng.integers(0, t_len, 20000)
    keep = rand_i != rand_j
    random_d2 = dg.d2_parts(x[rand_i[keep]], x[rand_j[keep]])
    vg = {"lag_days": [], "d2": [], "level": [], "signal_d2": [], "signal_fraction_of_random_pairs": []}
    sig_random = float(random_d2["airm"].mean() - noise["airm"])
    for lag in DAY_LAGS:
        if lag * k >= t_len - 50:
            continue
        i = np.arange(t_len - lag * k)
        p = dg.d2_parts(x[i], x[i + lag * k])
        vg["lag_days"].append(lag)
        vg["d2"].append(float(p["airm"].mean()))
        vg["level"].append(float(p["level"].mean()))
        vg["signal_d2"].append(float(p["airm"].mean() - noise["airm"]))
        vg["signal_fraction_of_random_pairs"].append(float((p["airm"].mean() - noise["airm"]) / sig_random))
    vg["random_pairs_d2"], vg["noise_d2"] = float(random_d2["airm"].mean()), noise["airm"]
    out["variogram"] = vg
    rep("variogram (same slot, k days apart): " + ", ".join(f"{lag}d {v:.2f}" for lag, v in zip(vg["lag_days"], vg["d2"]))
        + f"; random pairs {vg['random_pairs_d2']:.2f}; measurement noise in each {noise['airm']:.2f}")
    rep("  net of noise, as a fraction of the random-pair level: " + ", ".join(f"{lag}d {v:.2f}" for lag, v in zip(vg["lag_days"], vg["signal_fraction_of_random_pairs"])))
    return out


def synthetic_reference(rep: Report, rng) -> dict:
    """Known cases at n = 18, m = 140: pure noise, and a geodesic random walk observed with noise."""
    rep("\n== Synthetic references (n = 18, m = 140, Gaussian returns) ==")
    n, m, t_len = 18, 140, 3000
    d = n * (n + 1) // 2
    base = dg.random_spd(n, rng, 300.0)
    out = {}
    pure = dg.sample_cov(m, t_len, rng, base)
    out["pure_noise"] = dg.path_transport_autocorr(pure, 5)
    rep("pure noise around a fixed matrix: autocorrelation of the steps at lags 1-5: " + ", ".join(f"{v:+.3f}" for v in out["pure_noise"]))
    walks, length = 60, 50  # many short walks: a long geodesic random walk drifts too far to be handled numerically
    for step2, transient in ((2.0, 0.0), (8.0, 0.0), (2.0, 2.0), (1.0, 4.0)):
        # slow part: a geodesic random walk with squared step step2; transient part: an independent geodesic
        # displacement of each period's matrix from the slow matrix, squared length `transient`
        rhos, obs, true = [], [], []
        for _ in range(walks):
            g = np.sqrt(step2 / d) * dg.goe(n, length, rng)
            slow = np.empty((length, n, n))
            cur = base
            for t in range(length):
                r = airm.sqrtm(cur)
                cur = airm.sym(r @ airm.expm(g[t]) @ r)
                slow[t] = cur
            r = airm.sqrtm(slow)
            x = airm.sym(r @ airm.expm(np.sqrt(transient / d) * dg.goe(n, length, rng)) @ r) if transient else slow
            ret = dg.synthetic_returns(x, m, rng)
            noisy = np.einsum("tmi,tmj->tij", ret, ret)
            rhos.append(dg.path_transport_autocorr(noisy, 5))
            obs.append((airm.dist(noisy[:-1], noisy[1:]) ** 2).mean())
            true.append((airm.dist(x[:-1], x[1:]) ** 2).mean())
        rho, obs, true = np.mean(rhos, 0), float(np.mean(obs)), float(np.mean(true))
        out[f"slow_{step2:g}_transient_{transient:g}"] = {"autocorr": rho, "true_squared_step": true, "observed_squared_step": obs,
                                                         "true_noise_share": 1 - true / obs, "persistent_share_true": step2 / obs,
                                                         "persistent_share_estimated": float(1 + 2 * rho[0])}
        rep(f"slow walk (squared step {step2:g}) + transient (squared length {transient:g}) + noise: lags 1-5 " + ", ".join(f"{v:+.3f}" for v in rho)
            + f"; observed squared step {obs:.2f}, true {true:.2f} (noise share {1 - true / obs:.3f}); persistent share of the observed "
              f"squared step: true {step2 / obs:.3f}, estimated 1 + 2 rho(1) = {1 + 2 * rho[0]:.3f}")
    return out


def figures(folder, results) -> None:
    lags = np.arange(1, LAGS + 1)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for ax, name in zip(axes, STANDARD):
        r = results[name]
        ax.plot(lags, r["steps"]["path_transport"], marker="o", ms=3, color="C0", label="steps, transport along the path")
        ax.plot(lags, r["steps"]["chart_at_mean"], marker="x", ms=3, color="C1", lw=0.8, label="steps, chart at the Frechet mean")
        if "steps_slot_means_removed" in r:
            ax.plot(lags, r["steps_slot_means_removed"]["path_transport"], marker="s", ms=3, color="C2", label="slot means removed")
        ax.plot(lags, r["pure_noise_reference"], color="0.5", ls="--", label="pure measurement noise")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("lag (matrices)")
        ax.set_title(f"{name}: lag one {r['steps']['path_transport'][0]:.2f}")
    axes[0].set_ylabel("autocorrelation of the tangent steps")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(folder / "fig_step_autocorrelation.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
    for name in STANDARD:
        r = results[name]
        axes[0].plot(lags, r["distance_from_mean"]["distance"], marker="o", ms=3, label=name)
        axes[1].plot(lags, r["distance_from_mean"]["level_signed"], marker="o", ms=3, label=name)
        v = r["variogram"]
        # without bar returns (tick families) there is no noise estimate: the observed squared distance is shown
        frac = v["signal_fraction_of_random_pairs"] if np.isfinite(v["signal_fraction_of_random_pairs"]).all() else np.asarray(v["d2"]) / v["random_pairs_d2"]
        axes[2].plot(v["lag_days"], frac, marker="o", ms=3, label=name)
    axes[0].set_title("distance from the Frechet mean")
    axes[1].set_title("level: log det (signed)")
    for ax in axes[:2]:
        ax.set_xlabel("lag (matrices)")
        ax.set_ylabel("autocorrelation")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.legend(fontsize=7)
    axes[2].axhline(1, color="k", lw=0.6)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("lag (days, same slot)")
    axes[2].set_ylabel("squared distance net of noise / random pairs")
    axes[2].set_title("variogram of the signal")
    axes[2].legend(fontsize=7)
    savefig(fig, folder / "fig_persistence.png")


def main() -> None:
    folder = outdir("g06_dynamics")
    rep = Report(folder)
    rng = np.random.default_rng(SEED + 6)
    panel = family_panel()
    rep(f"g06 dynamics; seed {SEED + 6}; lags 1..{LAGS}")
    results = {name: analyse(name, rep, rng, panel) for name in STANDARD}
    synth = synthetic_reference(rep, rng)
    dump(folder / "numbers.json", {"standard": results, "synthetic": synth})
    figures(folder, results)
    rep.save()


if __name__ == "__main__":
    main()
