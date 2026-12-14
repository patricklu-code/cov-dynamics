"""Round 2, item 4: how a fitted code ages, and whether moving its base point repairs it.

    py -m experiments.a14_nonstationarity --configs daily w70 six35 tick_w70 tick_six15 tick_w15 --jobs 2
    py -m experiments.a14_nonstationarity --summarise

A model is fitted once at every walk-forward origin o (the training days of fold o): the Frechet mean
M_old, tangent PCA (d = 2, 3, 8) and the autoencoder of round 1 (d = 2, 8; seeds 0, 1, 2), all in the
whitened coordinates at M_old. It is then used, unchanged, on every later 20-day block b >= o. The
"age" of the model is b - o blocks (0 = the block right after fitting, the usual walk-forward test).

Options for a block (the four of the brief; the second comes in two flavours because "used as they
are" can be read in two ways, and they differ):
  none       no update: coordinates at M_old.
  reuse_N    recentring only, model coordinates reused: the matrix is whitened by the new mean M_new and
             the model is applied to those coordinates as if they were its own. (This is what refitting
             only the chart does. It is an isometry of the tangent spaces, but not the parallel one.)
  ambient_N  recentring only, directions kept as the same symmetric matrices at the new point: no
             transport of any kind. For tangent PCA, "ambient_span" is the orthogonal projection onto
             the span of those matrices in the metric at M_new (the best use of the old directions).
  transport_N  recentring + parallel transport of the directions (for the network: of its input and
             output frame) from M_old to M_new: congruence by E = (M_new M_old^-1)^(1/2).
  refit      the model of origin b itself (age 0, option none): mean and model refitted on all days
             before the block.
M_new is the Frechet mean of the N days before the day of the matrix (N = 20, 60: recomputed every day;
N = 200: every 5 days); it never uses the day itself or later days.

All errors are squared AIRM distances between the matrix and its reconstruction (the distance does not
depend on the frame). Geometry of the move is recorded per block: d(M_old, M_new), its level part,
and the angle of the rotation that separates "reuse" from "transport".
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from experiments import a1_common as c1

OUT = c1.OUT
PARTS = OUT / "a14_parts"
CONFIGS = ("daily", "w70", "six35", "tick_w70", "tick_six15", "tick_w15")
PCA_DIMS = (2, 3, 8)
NET_DIMS = (2, 8)
WINDOWS = {20: 1, 60: 1, 200: 5}   # trailing days -> recomputed every k days


def trailing(config: str) -> dict:
    """Trailing Frechet means of the series for every window length (cached per config on disk)."""
    from spdcov import autoencoder as ae
    from spdcov.data import standard_series
    path = OUT / "a14_cache" / f"{config}_means.npz"
    if path.exists():
        z = np.load(path)
        return {n: (z[f"m{n}"], z[f"ok{n}"]) for n in WINDOWS}
    s = standard_series(config)
    out = {n: ae.trailing_means(s.cov, s.day, n, min_days=min(n, 20), every=k) for n, k in WINDOWS.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"m{n}": v[0] for n, v in out.items()}, **{f"ok{n}": v[1] for n, v in out.items()})
    return out


def run_task(config: str, origin: int, seeds=(0, 1, 2)) -> None:
    import torch
    torch.set_num_threads(1)
    from spdcov import airm
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    clock = c1.Clock(f"{config} origin {origin}")
    series = standard_series(config)
    folds = standard_folds(series)
    cov, day = series.cov, series.day
    n = cov.shape[-1]
    tr = folds[origin].train
    means = trailing(config)
    chart = ae.Chart.fit(cov[tr])
    m_old = chart.mean[0]
    x_tr = chart.to_x(cov[tr])
    models = {("tpca", d, -1): ae.TangentPCA.fit(x_tr, d) for d in PCA_DIMS}
    for d in NET_DIMS:
        for seed in seeds:
            models[("ae", d, seed)] = ae.fit_autoencoder(x_tr, None, ae.AESpec(latent=d), seed)[0]
    clock("models fitted")
    rows, geo = [], []
    base = {"config": config, "origin": origin}
    for b in range(origin, len(folds)):
        te = folds[b].test
        c_te, d_te = cov[te], day[te]
        x_old = chart.to_x(c_te)

        def add(option, window, name, d, seed, x_in, x_hat):
            a2 = airm.dist(airm.expm(airm.unvech(x_in)), airm.expm(airm.unvech(x_hat))) ** 2
            rows.append(dict(base, block=b, age=b - origin, option=option, window=window, model=name, d=d, seed=seed,
                             airm2=float(a2.mean()), tangent2=float(((x_in - x_hat) ** 2).sum(1).mean())))

        for (name, d, seed), m in models.items():
            add("none", 0, name, d, seed, x_old, m.decode(m.encode(x_old)))
        rows.append(dict(base, block=b, age=b - origin, option="none", window=0, model="mean", d=0, seed=-1,
                         airm2=float((x_old ** 2).sum(1).mean()), tangent2=float((x_old ** 2).sum(1).mean())))
        for win, (mean_by_day, ok) in means.items():
            days = np.unique(d_te)
            assert ok[days].all()
            x_new = np.empty_like(x_old)
            frames = {mode: np.empty((len(te), n, n)) for mode in ("reuse", "ambient", "transport")}
            g = []
            for dd in days:
                rows_d = d_te == dd
                m_new = mean_by_day[dd]
                ir = airm.invsqrtm(m_new)
                x_new[rows_d] = airm.vech(airm.logm(airm.sym(ir @ c_te[rows_d] @ ir)))
                for mode in frames:
                    frames[mode][rows_d] = ae.frame_matrix(m_old, m_new, mode)
                dist2 = float(airm.dist(m_old, m_new) ** 2)
                lev = (np.linalg.slogdet(m_new)[1] - np.linalg.slogdet(m_old)[1]) / n
                o = frames["transport"][rows_d][0]
                cos = np.clip((np.trace(o) - 0) / n, -1, 1)
                g.append((dist2, n * lev ** 2, float(((o - np.eye(n)) ** 2).sum()), float(cos)))
            g = np.asarray(g)
            geo.append(dict(base, block=b, age=b - origin, window=win, move2=float(g[:, 0].mean()), move2_level=float(g[:, 1].mean()),
                            rotation_frob2=float(g[:, 2].mean()), rotation_mean_cos=float(g[:, 3].mean())))
            rows.append(dict(base, block=b, age=b - origin, option="recentred", window=win, model="mean", d=0, seed=-1,
                             airm2=float((x_new ** 2).sum(1).mean()), tangent2=float((x_new ** 2).sum(1).mean())))
            for mode, a in frames.items():
                ainv = np.linalg.inv(a)
                x_model = airm.vech(airm.sym(a @ airm.unvech(x_new) @ np.swapaxes(a, -1, -2)))
                for (name, d, seed), m in models.items():
                    y = m.decode(m.encode(x_model))
                    x_hat = airm.vech(airm.sym(ainv @ airm.unvech(y) @ np.swapaxes(ainv, -1, -2)))
                    add(mode, win, name, d, seed, x_new, x_hat)
                    if mode == "ambient" and name == "tpca":
                        # orthogonal projection onto the span of the old directions in the metric at the new point (per day: A differs)
                        x_hat = np.empty_like(x_new)
                        for dd in days:
                            rows_d = d_te == dd
                            x_hat[rows_d] = ae.span_project(x_new[rows_d], m.comp, a[rows_d][0])
                        add("ambient_span", win, name, d, seed, x_new, x_hat)
    c1.write_part(PARTS, (config, origin), {"rows": rows, "geo": geo, "seconds": clock.seconds})
    print(f"done {config} origin {origin} in {clock.seconds} s", flush=True)


# ----------------------------------------------------------------------------- tables and figures

OPTIONS = ("none", "reuse", "ambient", "ambient_span", "transport", "refit")
LABELS = {"none": "no update", "reuse": "recentre, coordinates reused", "ambient": "recentre, same matrices (no transport)",
          "ambient_span": "recentre, span of the same matrices", "transport": "recentre + parallel transport", "refit": "full refit"}
COLORS = {"none": "tab:red", "reuse": "tab:orange", "ambient": "tab:brown", "ambient_span": "tab:olive", "transport": "tab:blue", "refit": "black"}


def summarise() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(c1.load_parts(PARTS, "rows"))
    geo = pd.DataFrame(c1.load_parts(PARTS, "geo"))
    configs = [c for c in CONFIGS if c in set(df.config)]
    df = df.groupby(["config", "origin", "block", "age", "option", "window", "model", "d"], as_index=False)[["airm2", "tangent2"]].mean()  # seeds averaged
    # the refit option for (origin, block) is the model of origin = block, not updated
    ref = df[(df.age == 0) & (df.option == "none")].drop(columns=["origin", "age", "option", "window"]).rename(columns={"airm2": "refit", "tangent2": "refit_t"})
    df = df.merge(ref, on=["config", "block", "model", "d"], how="left")
    df.to_csv(OUT / "a14_rows.csv", index=False)
    geo.to_csv(OUT / "a14_geometry.csv", index=False)

    def wide(q: pd.DataFrame, win: int) -> pd.DataFrame:
        """One row per (origin, block): the error of every option, for trailing window `win`."""
        parts = {"none": q[q.option == "none"].set_index(["origin", "block"]).airm2, "refit": q[q.option == "none"].set_index(["origin", "block"]).refit}
        for o in ("reuse", "ambient", "ambient_span", "transport"):
            s = q[(q.option == o) & (q.window == win)].set_index(["origin", "block"]).airm2
            if len(s):
                parts[o] = s
        w = pd.DataFrame(parts).reset_index()
        w["age"] = w.block - w.origin
        return w

    def block_mean_se(w: pd.DataFrame, col) -> tuple[float, float]:
        """Mean over (origin, block) pairs; standard error from block averages (pairs sharing a block are not independent)."""
        v = w.groupby("block")[col].mean() if isinstance(col, str) else col.groupby(w.block).mean()
        return float(w[col].mean() if isinstance(col, str) else col.mean()), float(v.sem())

    out, by_age, rot = [], [], []
    for cfg in configs:
        for (model, d), q in df[(df.config == cfg) & (df.model != "mean")].groupby(["model", "d"]):
            for win in WINDOWS:
                w = wide(q, win)
                for label, sel in (("age 0", w.age == 0), ("age 1-3", w.age.between(1, 3)), ("age 4-8", w.age.between(4, 8)), ("age 9+", w.age >= 9), ("age >= 1", w.age >= 1)):
                    ws = w[sel]
                    if ws.empty:
                        continue
                    rec = {"config": cfg, "model": model, "d": d, "window": win, "ages": label, "pairs": len(ws), "blocks": ws.block.nunique()}
                    for o in OPTIONS:
                        if o in ws:
                            rec[o], rec[o + "_se"] = block_mean_se(ws, o)
                    for a, b in (("transport", "reuse"), ("transport", "ambient"), ("transport", "ambient_span"), ("transport", "none"), ("transport", "refit"), ("reuse", "none")):
                        if a in ws and b in ws:
                            m, se = block_mean_se(ws, ws[a] - ws[b])
                            rec[f"{a}_minus_{b}"], rec[f"{a}_minus_{b}_se"] = m, se
                            rec[f"{a}_lower_than_{b}_share"] = float((ws[a] < ws[b]).mean())
                    out.append(rec)
                # does parallel transport help more where the rotation that separates it from "reuse" is larger?
                wg = w[w.age >= 1].merge(geo[(geo.config == cfg) & (geo.window == win)][["origin", "block", "rotation_frob2", "move2", "move2_level"]], on=["origin", "block"])
                wg["angle_deg"] = np.degrees(np.sqrt(wg.rotation_frob2 / 2))
                diff = wg.transport - wg.reuse
                top = wg.angle_deg >= wg.angle_deg.quantile(0.75)
                rot.append(dict(config=cfg, model=model, d=d, window=win, pairs=len(wg), angle_deg_mean=wg.angle_deg.mean(), angle_deg_p75=wg.angle_deg.quantile(0.75),
                                angle_deg_max=wg.angle_deg.max(), corr_diff_angle=float(np.corrcoef(diff, wg.angle_deg)[0, 1]),
                                diff_top_quartile=float(diff[top].mean()), diff_top_quartile_se=float(diff[top].groupby(wg.block[top]).mean().sem()),
                                diff_rest=float(diff[~top].mean()), rel_diff_top_quartile=float((diff[top] / wg.reuse[top]).mean())))
                g = w.groupby("age")[[o for o in OPTIONS if o in w]].mean().reset_index()
                g.insert(0, "window", win)
                g.insert(0, "d", d)
                g.insert(0, "model", model)
                g.insert(0, "config", cfg)
                by_age.append(g)
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / "a14_summary.csv", index=False)
    by_age = pd.concat(by_age)
    by_age.to_csv(OUT / "a14_by_age.csv", index=False)
    rot = pd.DataFrame(rot)
    rot.to_csv(OUT / "a14_transport_vs_rotation.csv", index=False)
    gsum = geo[geo.age >= 1].groupby(["config", "window"])[["move2", "move2_level", "rotation_frob2", "rotation_mean_cos"]].mean().reset_index()
    gsum["level_share_of_move"] = gsum.move2_level / gsum.move2
    gsum["rotation_angle_deg"] = np.degrees(np.sqrt(gsum.rotation_frob2 / 2))  # ||O - I||_F^2 = 2 sum (1 - cos) ~ sum of squared plane angles
    gsum.to_csv(OUT / "a14_geometry_summary.csv", index=False)

    # figure: error by age for the options, tangent PCA d = 8 (top) and the network d = 8 (bottom), trailing 60 days
    for win in (20, 60):
        fig, axes = plt.subplots(2, len(configs), figsize=(3.9 * len(configs), 6.6), squeeze=False)
        for j, cfg in enumerate(configs):
            for i, (model, lab) in enumerate((("tpca", "tangent PCA"), ("ae", "autoencoder"))):
                ax = axes[i, j]
                q = by_age[(by_age.config == cfg) & (by_age.model == model) & (by_age.d == 8) & (by_age.window == win)]
                for o in OPTIONS:
                    if o in q and q[o].notna().any():
                        ax.plot(q.age * 20, q[o], color=COLORS[o], lw=1.4, marker="o", ms=2.5, label=LABELS[o])
                ax.set_title(f"{cfg}: {lab}, d = 8", fontsize=9)
                ax.set_xlabel("trading days between fitting and the start of the block")
                if j == 0:
                    ax.set_ylabel("reconstruction error (squared AIRM distance)")
                if i == 0 and j == 0:
                    ax.legend(fontsize=6)
        fig.suptitle(f"A model fitted once and used on later 20-day blocks; base point moved to the mean of the previous {win} days", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / f"a14_error_by_age_n{win}.png", dpi=150)
        plt.close(fig)

    show = ["config", "model", "d", "window", "ages", "pairs", "none", "reuse", "ambient", "ambient_span", "transport", "refit", "transport_minus_reuse", "transport_minus_reuse_se",
            "transport_minus_ambient", "transport_minus_ambient_se"]
    with pd.option_context("display.width", 280, "display.max_rows", 400, "display.float_format", "{:.3f}".format):
        print(summ[(summ.d == 8) & summ.ages.isin(["age 0", "age >= 1"])][[c for c in show if c in summ]].to_string(index=False))
        print(gsum.to_string(index=False))
        print(rot[(rot.d == 8) & (rot.window == 20)].to_string(index=False))
        ba = by_age[(by_age.d == 8) & (by_age.window == 20) & by_age.age.isin([0, 1, 2, 4, 8, 12])]
        print(ba.pivot_table(index=["config", "model"], columns="age", values="none").to_string())
        print(ba.pivot_table(index=["config", "model"], columns="age", values="reuse").to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--origins", nargs="+", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarise:
        return summarise()
    from spdcov.data import standard_folds, standard_series
    tasks = []
    for cfg in args.configs:
        trailing(cfg)   # cache before the pool starts
        print(f"trailing means of {cfg} ready", flush=True)
        n = len(standard_folds(standard_series(cfg)))
        tasks += [(cfg, o) for o in (args.origins if args.origins is not None else range(n))]
    c1.run_tasks(run_task, tasks, args.jobs, PARTS, args.force)
    summarise()


if __name__ == "__main__":
    main()
