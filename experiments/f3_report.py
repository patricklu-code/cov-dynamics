"""f3: tables and figures from the outputs of f3a-f3e (nothing is fitted here).

    py -m experiments.f3_report

Writes results/f3_transport/TABLES.md and fig_a_ablation.png, fig_a_rotation.png, fig_b_alignment.png,
fig_c_holonomy.png, fig_d_analog.png, fig_e_carry.png.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.f3_common import CONFIGS, OUT

LOSSES = ("frobenius", "qlike", "airm", "gmv_var")
CLASSES = ("0-50%", "50-80%", "80-95%", "95-100%")


def md(df: pd.DataFrame, fmt: str = "{:.4g}") -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else fmt.format(v)
        return str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def read(part: str, config: str, name: str):
    p = OUT / part / config / name
    if not p.exists():
        return None
    return json.loads(p.read_text()) if name.endswith(".json") else pd.read_csv(p)


def dm_stat(dm: pd.DataFrame, a: str, b: str, loss: str) -> float:
    r = dm[(dm.a == a) & (dm.b == b) & (dm.loss == loss)]
    if len(r):
        return float(r.stat.iloc[0])
    r = dm[(dm.a == b) & (dm.b == a) & (dm.loss == loss)]
    return -float(r.stat.iloc[0]) if len(r) else np.nan


# ------------------------------------------------------------------------------------------------ (a)

A_KINDS = [("riem_ar", "direct transport"), ("riem_ar_sw", "stepwise transport"), ("riem_ar_nt", "no transport"),
           ("riem_ar_amb", "ambient"), ("le_ar", "log-Euclidean chart")]
A_FORMS = [("", "validated p"), ("_p8", "p = 8"), ("_p64", "p = 64"), ("_bc_dx", "aligned, scale factor")]


def part_a(out: list[str]) -> None:
    out.append("## (a) Transport inside the step autoregression\n")
    data = {c: read("a_ablation", c, "scores.csv") for c in CONFIGS}
    data = {c: d.set_index("model") for c, d in data.items() if d is not None}
    if not data:
        return
    for form, text in A_FORMS:
        rows = []
        for k, label in A_KINDS:
            row = {"variant": label}
            for c, s in data.items():
                row[c] = s.loc[k + form, "qlike"]
                row[c + " rel"] = s.loc[k + form, "qlike"] / s.loc["riem_ar" + form, "qlike"] - 1
            rows.append(row)
        out.append(f"Stein loss, form: {text} (rel = relative to direct transport)\n\n" + md(pd.DataFrame(rows)) + "\n")
    rows = []
    for c in data:
        dm = read("a_ablation", c, "dm.csv")
        for form, text in A_FORMS:
            for k, label in A_KINDS[1:]:
                rows.append({"config": c, "form": text, "direct vs": label, **{l: dm_stat(dm, "riem_ar" + form, k + form, l) for l in LOSSES}})
    out.append("Diebold-Mariano statistics, direct transport against each alternative (negative: direct transport has the lower loss)\n\n" + md(pd.DataFrame(rows), "{:.2f}") + "\n")
    rows = []
    for c in data:
        b = read("a_ablation", c, "bins.csv")
        m = b[b.kind == "mean"].set_index(["class", "a"])
        d = b[(b.kind == "dm") & (b.loss == "qlike")].set_index(["class", "a", "b"])
        for form in ("", "_bc_dx"):
            for cl in CLASSES:
                base = m.loc[(cl, "riem_ar" + form), "qlike"]
                rows.append({"config": c, "form": dict(A_FORMS)[form], "class": cl, "n": int(m.loc[(cl, "riem_ar" + form), "n"]),
                             "direct": base, "none rel": m.loc[(cl, "riem_ar_nt" + form), "qlike"] / base - 1,
                             "t none": d.loc[(cl, "riem_ar" + form, "riem_ar_nt" + form), "stat"],
                             "chart rel": m.loc[(cl, "le_ar" + form), "qlike"] / base - 1,
                             "t chart": d.loc[(cl, "riem_ar" + form, "le_ar" + form), "stat"],
                             "stepwise rel": m.loc[(cl, "riem_ar_sw" + form), "qlike"] / base - 1,
                             "t stepwise": d.loc[(cl, "riem_ar" + form, "riem_ar_sw" + form), "stat"]})
    out.append("Stein loss by the distance of the last matrix from the training Frechet mean (classes of that distance; rel = relative to direct transport; "
               "t = Diebold-Mariano statistic of direct transport against the alternative inside the class)\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c in data:
        r = read("a_ablation", c, "rotation.csv")
        r = r[r["class"] == "all"]
        for lag in (1, 2, 4, 8, 16, 32, 64):
            x = r[r.lag == lag].iloc[0]
            rows.append({"config": c, "lag": lag, "|Q - I| / sqrt(2n)": x.q_minus_i_rel, "largest angle (deg)": x.max_angle_deg,
                         "relative change of the step": x.step_change_rel, "distance of base points": x.dist_base_points})
    out.append("Size of the transport rotation Q between base points `lag` windows apart\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c in data:
        r = read("a_ablation", c, "rotation.csv")
        for lag in (1, 8, 64):
            x = r[r.lag == lag].set_index("class")
            rows.append({"config": c, "lag": lag, **{cl: x.loc[cl, "step_change_rel"] for cl in CLASSES}})
    out.append("Relative change of a step by the rotation, by class of the distance from the training mean\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c in data:
        d = read("a_ablation", c, "divergence.csv")
        d = d[d["class"] == "all"]
        for form in ("", "_bc_dx"):
            x = d[d.a == "riem_ar" + form].set_index("b")
            rows.append({"config": c, "form": dict(A_FORMS)[form], **{label: x.loc[k + form, "rel"] for k, label in A_KINDS[1:]}})
    out.append("Distance between the forecasts of direct transport and of each alternative, relative to the forecast error of direct transport\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c in data:
        e = read("a_ablation", c, "equivariance.csv")
        for g in ("random", "units"):
            x = e[e.G == g].set_index("model")
            rows.append({"config": c, "G": g, **{label: x.loc[k + "_p8", "rel"] for k, label in A_KINDS}})
    out.append("Equivariance (p = 8): distance between the forecast for S and the forecast for G S G' mapped back, relative to the forecast error\n\n" + md(pd.DataFrame(rows), "{:.2g}") + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    width = 0.2
    cols = {"riem_ar_sw": "tab:cyan", "riem_ar_nt": "tab:red", "le_ar": "tab:green"}
    for ax, (form, text) in zip(axes, (("", "plain form (validated p)"), ("_bc_dx", "time of day aligned, scale factor"))):
        for i, (k, label) in enumerate([x for x in A_KINDS if x[0] in cols]):
            vals = [100 * (s.loc[k + form, "qlike"] / s.loc["riem_ar" + form, "qlike"] - 1) for s in data.values()]
            ax.bar(np.arange(len(data)) + (i - 1) * width, vals, width, color=cols[k], label=label)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(len(data)), list(data))
        ax.set_ylabel("Stein loss relative to direct transport (%)")
        ax.set_title(text, fontsize=11)
        amb = ", ".join(f"{c} +{100 * (s.loc['riem_ar_amb' + form, 'qlike'] / s.loc['riem_ar' + form, 'qlike'] - 1):.0f}%" for c, s in data.items())
        ax.set_ylim(top=1.18 * ax.get_ylim()[1])
        ax.text(0.02, 0.97, "ambient identification (not drawn): " + amb, transform=ax.transAxes, fontsize=7.5, va="top")
    axes[0].legend(fontsize=9, loc="center left")
    fig.suptitle("Step autoregression: how the past steps are brought to the last matrix", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_a_ablation.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c in data:
        r = read("a_ablation", c, "rotation.csv")
        r = r[r["class"] == "all"]
        axes[0].plot(r.lag, r.max_angle_deg, marker="o", ms=3, label=c)
        axes[1].plot(r.lag, r.step_change_rel, marker="o", ms=3, label=c)
    for ax, yl in zip(axes, ("largest rotation angle of Q (degrees)", "relative change of a step by Q")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("lag between the base points (windows)")
        ax.set_ylabel(yl)
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=9)
    fig.suptitle("Size of the transport rotation as a function of the lag", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_a_rotation.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ (b)

B_MODES = [("s_none", "no alignment"), ("s_lev", "slot level only"), ("s_vol", "arithmetic volatilities (Euclidean analogue)"),
           ("s_ar", "whitening by arithmetic slot means"), ("s_lm", "subtract slot means of logs"), ("s_fr", "whitening by Frechet slot means"),
           ("s_frt", "transport to the common mean"), ("s_frtws", "transport, dispersions equalised"),
           ("f_frtw", "first window against the rest, transport"), ("r_frtw", "volatility terciles, transport"),
           ("sr_frtw", "slots then volatility terciles, transport")]
B_BASES = ("riem_ewma", "le_ewma", "euc_ewma", "riem_ar")


def part_b(out: list[str]) -> None:
    out.append("## (b) Transport as alignment of domains\n")
    data = {c: read("b_alignment", c, "scores.csv") for c in CONFIGS}
    data = {c: d.set_index("model") for c, d in data.items() if d is not None}
    if not data:
        return
    for loss in ("qlike", "frobenius", "airm"):
        for base in B_BASES:
            rows = []
            for k, label in B_MODES:
                row = {"alignment": label}
                for c, s in data.items():
                    name = f"{base}_{k}"
                    if name not in s.index and k == "s_frt":
                        name = f"{base}_s_frtw"
                    row[c] = s.loc[name, loss] if name in s.index else np.nan
                rows.append(row)
            if loss == "qlike" or base == "riem_ewma":
                out.append(f"{loss} ({'Stein loss' if loss == 'qlike' else loss}), base model {base}\n\n" + md(pd.DataFrame(rows)) + "\n")
    rows = []
    for c in data:
        dm = read("b_alignment", c, "dm.csv")
        for base in ("riem_ewma", "riem_ar"):
            ref = f"{base}_s_frt"
            for k, label in B_MODES:
                if k == "s_frt" or f"{base}_{k}" not in data[c].index:
                    continue
                st = {l: dm_stat(dm, ref, f"{base}_{k}", l) for l in LOSSES}
                if not np.isnan(st["qlike"]):
                    rows.append({"config": c, "base": base, "transport vs": label, **st})
    out.append("Diebold-Mariano statistics, transport to the common mean against each alternative (negative: transport has the lower loss)\n\n" + md(pd.DataFrame(rows), "{:.2f}") + "\n")
    rows = []
    for c in data:
        s = read("b_alignment", c, "structure.csv")
        if s is None:
            continue
        for _, x in s.iterrows():
            rows.append({"config": c, "alignment": x["mode"], "slot share, training": x.in_explained, "slot share, test": x.out_explained,
                         "slot share of level, test": x.out_explained_level, "largest / smallest within-slot variance, test": x.out_within_ratio,
                         "dispersion match (cosine)": x.disp_cos_mean})
    out.append("What is left of the time of day (first fold): share of the Frechet variance explained by the slot on the training indices and on all later "
               "indices, the same for the level, the ratio of the largest to the smallest within-slot Frechet variance, and the cosine between the "
               "tangent covariance matrices of different slots\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c in data:
        r = read("b_alignment", c, "rotations.csv")
        if r is None:
            continue
        rows.append({"config": c, "slots": len(r), "|U - I| / sqrt(2n), mean": r.u_minus_i_rel.mean(), "max": r.u_minus_i_rel.max(),
                     "largest angle (deg), max": r.max_angle_deg.max(), "distance slot mean to common mean, mean": r.dist_slot_mean_to_mean.mean(),
                     "max ": r.dist_slot_mean_to_mean.max()})
    out.append("The rotation U_j by which transport to the common mean differs from whitening by the slot mean (first fold)\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c in data:
        e = read("b_alignment", c, "equivariance.csv")
        if e is None:
            continue
        e = e[e.G == "random"]
        for base in ("riem_ewma", "le_ewma", "euc_ewma"):
            row = {"config": c, "base": base}
            for k in ("s_none", "s_fr", "s_frt", "s_frtw", "s_lm", "s_vol", "s_ar", "s_lev", "r_frtw", "r_lm"):
                x = e[e.model == f"{base}_{k}"]
                row[k] = float(x.rel.iloc[0]) if len(x) else np.nan
            rows.append(row)
    out.append("Equivariance under a generic G: distance between the forecast for S and the forecast for G S G' mapped back, relative to the forecast error\n\n"
               + md(pd.DataFrame(rows), "{:.2g}") + "\n")

    cfgs = [c for c in data if "riem_ewma_s_frt" in data[c].index]
    show = [("s_none", "none"), ("s_lev", "level"), ("s_vol", "arith. vol"), ("s_ar", "arith. mean"), ("s_lm", "log means"), ("s_fr", "Frechet whitening"),
            ("s_frt", "transport"), ("s_frtws", "transport + stretch"), ("sr_frtw", "+ vol. terciles")]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(4.6 * len(cfgs), 4.4), squeeze=False)
    for ax, c in zip(axes[0], cfgs):
        s = data[c]
        for i, (base, col) in enumerate((("riem_ewma", "tab:blue"), ("euc_ewma", "tab:orange"), ("riem_ar", "tab:purple"))):
            ref = s.loc[f"{base}_s_frt", "qlike"]
            vals = [100 * (s.loc[f"{base}_{k}", "qlike"] / ref - 1) if f"{base}_{k}" in s.index else np.nan for k, _ in show]
            ax.barh(np.arange(len(show)) + (i - 1) * 0.27, vals, 0.27, color=col, label={"riem_ewma": "geodesic EWMA", "euc_ewma": "arithmetic EWMA", "riem_ar": "step autoregression"}[base])
        ax.set_yticks(np.arange(len(show)), [l for _, l in show], fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("Stein loss relative to transport (%)")
        ax.set_title(c, fontsize=11)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Alignment of the window slots: Stein loss by method", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_b_alignment.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ (c)

def part_c(out: list[str]) -> None:
    out.append("## (c) Holonomy\n")
    S = {c: read("c_holonomy", c, "summary.json") for c in CONFIGS}
    S = {c: s for c, s in S.items() if s is not None}
    if not S:
        return
    rows, nul = [], {}
    for c, s in S.items():
        n = read("c_holonomy", c, "nulls.csv")
        g = n.groupby(["null", "dist"], sort=False)[["theta", "cycle", "loop8", "d1"]].mean()
        nul[c] = g
        row = {"config": c, "triangle angle, data": s["data"]["theta"], "step length, data": s["data"]["d1"]}
        for (nm, dist), x in g.iterrows():
            row[f"{nm} {dist}"] = x.theta
        row.update({"corr with commutator": s["small_triangle"]["corr_theta_comm"], "angle / small-triangle law": s["small_triangle"]["ratio_median"]})
        rows.append(row)
    out.append("Mean holonomy angle of the triangle of three consecutive windows: data against simulated measurement noise around a constant or smooth "
               "true path (N0 = constant per slot, N1 = leave-one-out smooth path, N1w = wider smoothing; Gaussian or t5 returns)\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c, s in S.items():
        sh = s["split_half"]
        rows.append({"config": c, "triangles": sh["triangles"], "cosine of the two generators": sh["generator_cosine_mean"], "corr of the angle": sh["corr_theta"],
                     "corr of the angle net of step lengths": sh["corr_theta_net_of_steps"], "corr of the step length": sh["corr_d1"],
                     "corr of the normalised commutator": sh["corr_ncomm"]})
    out.append("Split-half reliability: the same triangle computed from two disjoint halves of the returns of every window\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c in S:
        r = read("c_holonomy", c, "reorder.csv")
        for _, x in r.iterrows():
            rows.append({"config": c, "loop": x.loop, "steps": int(x.L), "loops": int(x.loops), "angle, actual order": x.theta_actual, "angle, shuffled order": x.theta_reordered,
                         "ratio": x.ratio, "share of loops below their shuffles": x.share_actual_below_reordered})
    out.append("Reordering null: the same steps applied in a random order (data: the loops of the observed series; the simulated-noise rows follow the same computation)\n\n"
               + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    for c, s in S.items():
        for target, v in s["predict"].items():
            rows.append({"config": c, "target": target, "R2 all regressors": v["all"]["r2"], "R2 without the angle": v["without_theta"]["r2"],
                         "t of the angle": v["all"]["t"].get("theta", np.nan), "R2 angle only": v["theta_only"]["r2"], "R2 step length only": v["step_only"]["r2"]})
    out.append("Does the angle of the last triangle predict anything about the next window (regressions with HAC standard errors; the other regressors are the last "
               "step length, the level and the normalised commutator)\n\n" + md(pd.DataFrame(rows), "{:.4f}") + "\n")
    rows = []
    for c in S:
        sc = read("c_holonomy", c, "scores.csv").set_index("model")
        dm = read("c_holonomy", c, "dm.csv")
        row = {"config": c}
        for m in sc.index:
            row[m] = sc.loc[m, "qlike"]
        for m in ("le_cew_hol", "le_cew_step", "le_cew_ncomm", "le_cew_coin"):
            row["t " + m.split("_")[-1]] = dm_stat(dm, m, "le_cew_none", "qlike")
        rows.append(row)
    out.append("Smoother whose weight switches between two values on a lagged indicator (angle above its training median, step length, normalised commutator, "
               "a coin): Stein loss and Diebold-Mariano statistic against the plain smoother\n\n" + md(pd.DataFrame(rows)) + "\n")
    rows = []
    for c, s in S.items():
        d = s["days"]
        rows.append({"config": c, "largest daily angle": ", ".join(f"{x['date']} ({x['theta']:.2f})" for x in d["top_theta"][:3]),
                     "largest closed daily cycle": ", ".join(f"{x['date']} ({x['cycle']:.2f})" for x in d["top_cycle"][:3]),
                     "rank corr with level": d["spearman_theta_level"], "rank corr with step length": d["spearman_theta_d1"],
                     "autocorr lag 1": d["autocorr_theta_lag1"]})
    out.append("Daily series of the mean triangle angle\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    cfg = list(S)
    x = np.arange(len(cfg))
    ax = axes[0]
    ax.bar(x - 0.32, [S[c]["data"]["theta"] for c in cfg], 0.16, color="k", label="data")
    kinds = [(("N0_constant_per_slot", "gauss"), "tab:blue", "noise around a constant, Gaussian"), (("N0_constant_per_slot", "t5"), "tab:cyan", "noise around a constant, t5"),
             (("N1_smooth_2", "gauss"), "tab:orange", "noise around a smooth path, Gaussian"), (("N1_smooth_2", "t5"), "tab:red", "noise around a smooth path, t5")]
    for i, (key, col, lab) in enumerate(kinds):
        vals = [float(nul[c].loc[key, "theta"]) if key in nul[c].index else np.nan for c in cfg]
        ax.bar(x - 0.16 + 0.16 * i, vals, 0.16, color=col, label=lab)
    ax.set_xticks(x, cfg)
    ax.set_ylabel("mean holonomy angle of a triangle (radians)")
    ax.set_ylim(top=1.5 * ax.get_ylim()[1])
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.set_title("Data against simulated measurement noise", fontsize=11)
    ax = axes[1]
    vals = [S[c]["split_half"]["generator_cosine_mean"] for c in cfg]
    v2 = [S[c]["split_half"]["corr_theta"] for c in cfg]
    v3 = [S[c]["split_half"]["corr_theta_net_of_steps"] for c in cfg]
    ax.bar(x - 0.25, vals, 0.25, color="tab:red", label="direction of the rotation (cosine)")
    ax.bar(x, v2, 0.25, color="0.5", label="size of the angle (correlation)")
    ax.bar(x + 0.25, v3, 0.25, color="tab:blue", label="size, net of the step lengths")
    ax.set_xticks(x, cfg)
    ax.set_ylim(0, 1)
    ax.set_ylabel("agreement between two halves of the returns")
    ax.legend(fontsize=8)
    ax.set_title("Split-half reliability", fontsize=11)
    ax = axes[2]
    c = "w70" if "w70" in S else cfg[0]
    d = read("c_holonomy", c, "days.csv")
    t = pd.to_datetime(d.date)
    ax.plot(t, d.theta, color="k", lw=0.8, label="mean triangle angle of the day")
    ax.plot(t, d.d1 / d.d1.mean() * d.theta.mean(), color="tab:orange", lw=0.8, alpha=0.8, label="mean step length (rescaled)")
    ax.set_ylabel("radians")
    ax.legend(fontsize=8)
    ax.set_title(f"Daily series ({c})", fontsize=11)
    ax.tick_params(axis="x", labelrotation=30)
    fig.suptitle("Holonomy of the realized covariance path", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_c_holonomy.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ (d)

D_ROWS = [("an_last_pt", "base last matrix, transport"), ("an_last_nt", "base last matrix, no transport"), ("an_last_le", "base last matrix, log chart"),
          ("an_ew_pt", "base smoothed level, transport"), ("an_ew_nt", "base smoothed level, no transport"), ("an_ew_le", "base smoothed level, log chart"),
          ("an_ew_pt_g1", "base smoothed level, transport, one day excluded"),
          ("an_last_pt_raw", "no alignment: last matrix, transport"), ("an_last_nt_raw", "no alignment: last matrix, no transport"),
          ("an_last_le_raw", "no alignment: last matrix, log chart"), ("an_ew_pt_raw", "no alignment: smoothed level, transport"),
          ("an_ew_nt_raw", "no alignment: smoothed level, no transport"), ("an_ew_le_raw", "no alignment: smoothed level, log chart"),
          ("ew_ref", "the smoother alone (same weights)"), ("ew_ref_raw", "no alignment: the smoother alone"), ("le_ewma", "EWMA of logs, full grid"),
          ("riem_ar", "step autoregression with transport"), ("persistence", "last matrix")]


def part_d(out: list[str]) -> None:
    out.append("## (d) Analog forecasting with transported steps\n")
    data = {c: read("d_analog", c, "scores.csv") for c in CONFIGS}
    data = {c: d.set_index("model") for c, d in data.items() if d is not None}
    if not data:
        out.append("not run\n")
        return
    for loss in ("qlike", "frobenius"):
        rows = [{"variant": label, **{c: s.loc[k, loss] if k in s.index else np.nan for c, s in data.items()}} for k, label in D_ROWS]
        out.append(f"{'Stein loss' if loss == 'qlike' else 'Frobenius loss'}\n\n" + md(pd.DataFrame(rows)) + "\n")
    rows = []
    for k, label in D_ROWS[:13]:
        row = {"variant": label}
        for c, s in data.items():
            if k in s.index:
                row[c + " c"] = s.loc[k, "c"]
                row[c + " R2"] = s.loc[k, "r2"]
                row[c + " rotation"] = s.loc[k, "rot_rel"]
        rows.append(row)
    out.append("Fitted weight c of the analog step, its R2 on the training rows, and the mean size |Q - I| / sqrt(2n) of the rotation between a neighbour's "
               "base point and the target's\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")
    rows = []
    pairs = [("an_last_pt", "an_last_nt"), ("an_last_pt", "an_last_le"), ("an_ew_pt", "an_ew_nt"), ("an_ew_pt", "an_ew_le"), ("an_last_pt_raw", "an_last_nt_raw"),
             ("an_last_pt_raw", "an_last_le_raw"), ("an_ew_pt_raw", "an_ew_nt_raw"), ("an_ew_pt_raw", "an_ew_le_raw"), ("an_ew_pt", "ew_ref"), ("an_ew_pt", "le_ewma"),
             ("an_ew_pt_g1", "ew_ref"), ("an_ew_pt_raw", "ew_ref_raw"), ("an_last_pt", "persistence"), ("an_last_pt", "riem_ar"), ("an_ew_pt", "riem_ar")]
    for c in data:
        dm = read("d_analog", c, "dm.csv")
        for a, b in pairs:
            rows.append({"config": c, "a": a, "b": b, **{l: dm_stat(dm, a, b, l) for l in LOSSES}})
    out.append("Diebold-Mariano statistics (negative: a has the lower loss)\n\n" + md(pd.DataFrame(rows), "{:.2f}") + "\n")
    rows = []
    for c in data:
        e = read("d_analog", c, "equivariance.csv")
        if e is None:
            continue
        for g in ("random", "units"):
            x = e[e.G == g].set_index("model")
            rows.append({"config": c, "G": g, **{m: x.loc[m, "rel"] for m in x.index}})
    if rows:
        out.append("Equivariance (k = 30, weight 0.18, exact neighbours, no alignment): distance between the forecast for S and the forecast for G S G' mapped back, "
                   "relative to the forecast error\n\n" + md(pd.DataFrame(rows), "{:.2g}") + "\n")
    rows = []
    for c in data:
        e = read("d_analog", c, "preselect.csv")
        if e is not None:
            rows.append({"config": c, **{m: r for m, r in zip(e.model, e.rel)}})
    if rows:
        out.append("Effect of preselecting 300 candidates by the distance of matrix logs: distance to the forecast with exact neighbours, relative to the forecast error\n\n"
                   + md(pd.DataFrame(rows), "{:.2g}") + "\n")

    cfg = list(data)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (pre, suf, title) in zip(axes, (("an_last", "", "base point = last matrix"), ("an_ew", "", "base point = smoothed level"))):
        for i, (tag, col, lab) in enumerate((("pt", "tab:blue", "transport"), ("nt", "tab:red", "no transport"), ("le", "tab:green", "log-Euclidean chart"))):
            for j, (sfx, hatch) in enumerate((("", None), ("_raw", "//"))):
                vals = [100 * (data[c].loc[f"{pre}_{tag}{sfx}", "qlike"] / data[c].loc["riem_ar", "qlike"] - 1) for c in cfg]
                ax.bar(np.arange(len(cfg)) + (i * 2 + j - 2.5) * 0.14, vals, 0.14, color=col, hatch=hatch, alpha=1.0 if j == 0 else 0.55,
                       label=lab + (" (no time-of-day alignment)" if j else ""))
        ref = [100 * (data[c].loc["ew_ref", "qlike"] / data[c].loc["riem_ar", "qlike"] - 1) for c in cfg]
        ax.plot(np.arange(len(cfg)), ref, "k_", ms=22, mew=2, label="smoother alone")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(len(cfg)), cfg)
        ax.set_ylabel("Stein loss relative to the step autoregression (%)")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylim(top=1.5 * axes[0].get_ylim()[1])
    axes[0].legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.suptitle("Analog forecasts: steps of the nearest earlier base points, brought to the current one", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_d_analog.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ (e)

E_VARS = [("refit", "refitted on the block's window"), ("carry_pt", "block-0 model, basis transported"), ("carry_none", "block-0 model, basis not moved"),
          ("carry_gains", "block-0 gains, basis refitted"), ("frozen", "block-0 model and base point"), ("scalar", "refitted, one gain (no basis)")]


def part_e(out: list[str]) -> None:
    out.append("## (e) Carrying a fitted tangent-space model to a new base point\n")
    data = {c: read("e_carry", c, "scores.csv") for c in CONFIGS}
    data = {c: d.set_index("model") for c, d in data.items() if d is not None}
    if not data:
        out.append("not run\n")
        return
    rows = [{"variant": label, **{c: s.loc[k, "qlike"] for c, s in data.items()}} for k, label in E_VARS]
    out.append("Stein loss, rolling 200-day windows, blocks 1 to the last\n\n" + md(pd.DataFrame(rows)) + "\n")
    rows = []
    for c in data:
        dm = read("e_carry", c, "dm.csv")
        for a, b in (("carry_pt", "carry_none"), ("carry_pt", "refit"), ("carry_none", "refit"), ("frozen", "refit"), ("carry_gains", "refit"), ("scalar", "refit"),
                     ("carry_pt", "scalar")):
            rows.append({"config": c, "a": a, "b": b, **{l: dm_stat(dm, a, b, l) for l in LOSSES}})
    out.append("Diebold-Mariano statistics (negative: a has the lower loss)\n\n" + md(pd.DataFrame(rows), "{:.2f}") + "\n")
    rows = []
    folds = {}
    for c in data:
        f = read("e_carry", c, "folds.csv")
        folds[c] = f
        last = f.iloc[-1]
        rows.append({"config": c, "distance M_0 to M_f, mean": f.dist_base_points.mean(), "last block": last.dist_base_points,
                     "level shift, last block": last.level_shift, "|Q - I| / sqrt(2n), mean": f.q_minus_i_rel.mean(), "max": f.q_minus_i_rel.max(),
                     "largest angle (deg), max": f.max_angle_deg.max(), "relative change of the basis, mean": f.basis_change_rel.mean(),
                     "top-5 overlap with refit: transported": f.overlap5_pt.mean(), "not moved": f.overlap5_none.mean(),
                     "top-20: transported": f.overlap20_pt.mean(), "not moved ": f.overlap20_none.mean(),
                     "top-1: transported": f.overlap1_pt.mean(), "not moved  ": f.overlap1_none.mean()})
    out.append("Base points and principal subspaces: distance between the Frechet mean of block 0's window and of block f's, the transport rotation between them, "
               "and the overlap of the carried principal subspace with the refitted one (1 = identical)\n\n" + md(pd.DataFrame(rows), "{:.3f}") + "\n")

    cfg = list(data)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    cols = {"carry_pt": "tab:blue", "carry_none": "tab:red", "carry_gains": "tab:olive", "frozen": "0.4", "scalar": "tab:orange"}
    for i, (k, label) in enumerate(E_VARS[1:]):
        vals = [100 * (data[c].loc[k, "qlike"] / data[c].loc["refit", "qlike"] - 1) for c in cfg]
        ax.bar(np.arange(len(cfg)) + (i - 2) * 0.16, vals, 0.16, color=cols[k], label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(cfg)), cfg)
    ax.set_ylabel("Stein loss relative to refitting (%)")
    ax.legend(fontsize=8)
    ax.set_title("Forecast accuracy", fontsize=11)
    ax = axes[1]
    for c in cfg:
        f = folds[c]
        ax.plot(f.fold, f.overlap5_pt, marker="o", ms=3, label=f"{c}, transported")
        ax.plot(f.fold, f.overlap5_none, marker="x", ms=4, ls=":", color=ax.lines[-1].get_color(), label=f"{c}, not moved")
    ax.set_xlabel("test block (rolling 200-day window)")
    ax.set_ylabel("overlap of carried and refitted\ntop-5 principal subspaces")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Principal directions", fontsize=11)
    fig.suptitle("Carrying the fitted filter from the first window's Frechet mean to a later one", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e_carry.png", dpi=150)
    plt.close(fig)


def main() -> None:
    out = ["# f3: tables\n", "Written by experiments/f3_report.py from the result files of f3a-f3e. Stein loss = `qlike` column of the scores.\n"]
    for part in (part_a, part_b, part_c, part_d, part_e):
        part(out)
    (OUT / "TABLES.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
