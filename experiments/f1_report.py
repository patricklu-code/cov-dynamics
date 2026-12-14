"""f1: tables and figures from the outputs of f1_run and f1_equivariance.

    py -m experiments.f1_report

Reads results/f1_riemannian/<config>/ and writes results/f1_riemannian/TABLES.md, summary.csv and the figures
fig_losses.png, fig_coefficients.png, fig_lags.png, fig_per_fold.png, fig_time_of_day.png, fig_equivariance.png.
Nothing is fitted here.
"""
from __future__ import annotations

import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.f1_common import CONFIGS, OUT
from spdcov.evaluate import diebold_mariano
from spdcov.riem_run import LAGS, MODE_TEXT

COL = {"riem": "tab:blue", "le": "tab:green", "euc": "tab:orange", "ref": "0.35"}
LAB = {"riem": "affine-invariant", "le": "log-Euclidean", "euc": "Euclidean"}
FAMS = ("riem", "le", "euc")
PMAX = max(LAGS)


# ------------------------------------------------------------------------------------------------ loading

def load(config):
    d = OUT / config
    if not (d / "scores.csv").exists():
        return None
    r = {"config": config, "scores": pd.read_csv(d / "scores.csv").set_index("model"), "dm": pd.read_csv(d / "dm.csv"),
         "pf": pd.read_csv(d / "per_fold.csv"), "info": json.loads((d / "info.json").read_text()),
         "meta": json.loads((d / "meta.json").read_text())}
    r["eq"] = pd.read_csv(d / "equivariance.csv") if (d / "equivariance.csv").exists() else None
    r["dmi"] = r["dm"].set_index(["a", "b", "loss"])
    return r


def dm(r, a, b, loss):
    """(stat, p, mean_diff) of the test a vs b; looks the pair up in either order, and computes it from the
    per-observation losses when the pair was not in the list of f1_run."""
    if (a, b, loss) in r["dmi"].index:
        row = r["dmi"].loc[(a, b, loss)]
        return float(row["stat"]), float(row["p"]), float(row["mean_diff"])
    if (b, a, loss) in r["dmi"].index:
        row = r["dmi"].loc[(b, a, loss)]
        return -float(row["stat"]), float(row["p"]), -float(row["mean_diff"])
    if "perobs" not in r:
        z = np.load(OUT / r["config"] / "perobs.npz")
        r["perobs"] = (list(z["names"]), {k: z[k] for k in ("frobenius", "qlike", "airm", "logeuclid", "gmv_var")})
    names, losses = r["perobs"]
    if a not in names or b not in names:
        return np.nan, np.nan, np.nan
    d = diebold_mariano(losses[loss][names.index(a)], losses[loss][names.index(b)])
    return d["stat"], d["p"], d["mean_diff"]


def tstar(r, a, b, loss):
    if a == b:
        return ""
    t, p, _ = dm(r, a, b, loss)
    if not np.isfinite(t):
        return ""
    return f"{t:+.2f}" + ("**" if p < 0.01 else "*" if p < 0.05 else "")


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def g(x, nd=3):
    return "" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


# ------------------------------------------------------------------------------------------------ tables

def groups(per_day):
    gs = [
        ("references (inline)", ["ref_persistence", "ref_ewma"]),
        ("step autoregressions (the central comparison)", ["riem_ar", "le_ar", "euc_ar", "riem_ar_sw"]),
        ("richer coefficients", ["riem_ar_tf", "le_ar_tf", "euc_ar_tf"] + (["riem_ar_slot", "le_ar_slot", "euc_ar_slot"] if per_day > 1 else [])),
        ("level smoothers", ["riem_ewma", "le_ewma", "riem_har", "le_har", "euc_har", "riem_ms", "riem_msl"]),
        ("with the scale factor kappa", ["riem_ar_bc", "le_ar_bc", "euc_ar_bc", "riem_ewma_bc", "le_ewma_bc", "euc_ewma_bc",
                                         "riem_har_bc", "le_har_bc", "euc_har_bc", "riem_ms_bc"]),
    ]
    if per_day > 1:
        gs += [
            ("time of day removed (dt; dv for Euclidean volatility scaling)", ["riem_ar_dt", "le_ar_dt", "euc_ar_dt", "riem_ewma_dt", "le_ewma_dt",
                                                                             "euc_ewma_dt", "euc_ewma_dv", "riem_har_dt", "le_har_dt", "euc_har_dt", "euc_har_dv", "riem_ms_dt"]),
            ("time of day removed and kappa", ["riem_ar_bc_dt", "le_ar_bc_dt", "euc_ar_bc_dt", "riem_ewma_bc_dt", "le_ewma_bc_dt", "euc_ewma_bc_dt",
                                               "euc_ewma_bc_dv", "riem_har_bc_dt", "le_har_bc_dt", "euc_har_bc_dv", "riem_ms_bc_dt"]),
        ]
    return gs


def main_table(r):
    s = r["scores"]
    ref = s.loc["ref_ewma"]
    head = ["model", "Frob / EWMA", "QLIKE", "AIRM^2", "LogEuc^2", "GMV var / EWMA", "t Frob vs P", "t Frob vs E", "t QLIKE vs P",
            "t QLIKE vs E", "t GMV vs E", "tr(F^-1 S)/n", "logdet bias"]
    rows = []
    for title, names in groups(r["meta"]["per_day"]):
        rows.append([f"*{title}*"] + [""] * (len(head) - 1))
        for n in names:
            if n not in s.index:
                continue
            x = s.loc[n]
            rows.append([f"`{n}`", g(x.frobenius / ref.frobenius), g(x.qlike), g(x.airm), g(x.logeuclid), g(x.gmv_var / ref.gmv_var, 4),
                         tstar(r, n, "ref_persistence", "frobenius"), tstar(r, n, "ref_ewma", "frobenius"),
                         tstar(r, n, "ref_persistence", "qlike"), tstar(r, n, "ref_ewma", "qlike"), tstar(r, n, "ref_ewma", "gmv_var"),
                         g(x.stein_scale), g(x.logdet_bias)])
    return md(head, rows)


def trio_table(r):
    """Pairwise Diebold-Mariano tests between the three geometries for the same model."""
    per_day = r["meta"]["per_day"]
    stems = ["ar", "ar_tf", "ar_bc", "ewma", "ewma_bc", "har", "har_bc"]
    if per_day > 1:
        stems += ["ar_slot", "ar_dt", "ar_bc_dt", "ewma_dt", "ewma_bc_dt", "har_dt", "har_bc_dt"]
    head = ["model", "pair (a vs b)", "Frobenius", "QLIKE", "AIRM^2", "LogEuc^2", "GMV var"]
    rows = []
    for stem in stems:
        for a, b in (("riem", "le"), ("riem", "euc"), ("le", "euc")):
            na, nb = f"{a}_{stem}", f"{b}_{stem}"
            if na not in r["scores"].index or nb not in r["scores"].index:
                continue
            cells = []
            for loss in ("frobenius", "qlike", "airm", "logeuclid", "gmv_var"):
                t, p, _ = dm(r, na, nb, loss)
                cells.append(f"{t:+.2f} ({p:.3f})")
            rows.append([f"`{stem}`", f"{a} vs {b}"] + cells)
    return md(head, rows)


def lag_table(r):
    s, info = r["scores"], r["info"]
    ref = s.loc["ref_ewma"]
    head = ["p"] + [f"{LAB[f]}: {m}" for f in FAMS for m in ("Frob/E", "QLIKE", "AIRM^2")]
    rows = []
    for p in LAGS:
        row = [str(p)]
        for f in FAMS:
            x = s.loc[f"{f}_ar_p{p}"]
            row += [g(x.frobenius / ref.frobenius), g(x.qlike), g(x.airm)]
        rows.append(row)
    row = ["validated"]
    for f in FAMS:
        x = s.loc[f"{f}_ar"]
        row += [g(x.frobenius / ref.frobenius), g(x.qlike), g(x.airm)]
    rows.append(row)
    txt = md(head, rows)
    txt += "\nChosen on the validation block (count of folds): "
    parts = []
    for f in FAMS:
        for suffix in ("ar", "ar_vq"):
            n = f"{f}_{suffix}"
            cp = Counter(d["h"]["p"] for d in info[n])
            cr = Counter(d["h"]["ridge"] for d in info[n])
            parts.append(f"`{n}` p " + ", ".join(f"{k}: {v}" for k, v in sorted(cp.items())) + "; ridge " + ", ".join(f"{k:g}: {v}" for k, v in sorted(cr.items())))
    return txt + "; ".join(parts) + ".\n"


def coef_mean(info, name, key="a", k=8):
    """Mean over folds of the first k coefficients (a missing lag counts as zero, which is what the model uses)."""
    out = np.zeros((len(info[name]), k))
    for i, d in enumerate(info[name]):
        a = np.asarray(d[key], float)[:k]
        out[i, : len(a)] = a
    return out.mean(0), out.std(0)


def coef_table(r):
    info, per_day = r["info"], r["meta"]["per_day"]
    k = 8
    head = ["model"] + [f"a_{i}" for i in range(k)]
    rows = []
    for f in FAMS:
        m, sd = coef_mean(info, f"{f}_ar_p8", "a", k)
        rows.append([f"`{f}_ar_p8`"] + [f"{a:+.3f}" for a in m])
        rows.append(["  sd over folds"] + [f"{a:.3f}" for a in sd])
    for f in FAMS:
        m, _ = coef_mean(info, f"{f}_ar_p{PMAX}", "a", k)
        rows.append([f"`{f}_ar_p{PMAX}` (first 8 of {PMAX})"] + [f"{a:+.3f}" for a in m])
    for f in FAMS:
        for key, lab in (("a_tr", "trace part"), ("a_tf", "trace-free part")):
            m, _ = coef_mean(info, f"{f}_ar_tf", key, k)
            rows.append([f"`{f}_ar_tf` {lab}"] + [f"{a:+.3f}" for a in m])
    txt = md(head, rows)
    if per_day > 1:
        head = ["model, lag 0 coefficient by target slot"] + [f"slot {j}" for j in range(per_day)]
        rows = []
        for f in FAMS:
            a0 = np.mean([np.asarray(d["a"])[:, 0] for d in info[f"{f}_ar_slot"]], 0)
            rows.append([f"`{f}_ar_slot`"] + [f"{a:+.3f}" for a in a0])
        txt += "\n" + md(head, rows)
    return txt


def smoother_table(r):
    info, meta = r["info"], r["meta"]
    lines = []
    for n in ("ref_ewma", "euc_ewma_vq", "riem_ewma", "riem_ewma_vq", "riem_ewma_bc", "le_ewma", "le_ewma_bc", "riem_ewma_dt", "riem_ewma_bc_dt", "euc_ewma_dt", "euc_ewma_dv"):
        if n in info:
            c = Counter(d["h"]["alpha"] for d in info[n])
            lines.append(f"- `{n}` alpha (folds): " + ", ".join(f"{k:g}: {v}" for k, v in sorted(c.items())))
    for n in ("riem_har", "le_har", "euc_har", "riem_har_dt", "le_har_dt", "euc_har_dv", "riem_ms", "riem_ms_dt", "riem_msl"):
        if n not in info:
            continue
        key = "horizons" if "har" in n else "spans"
        c = Counter(tuple(d["h"][key]) for d in info[n])
        top = c.most_common(1)[0][0]
        coefs = np.mean([d["a"] for d in info[n] if tuple(d["h"][key]) == top], 0)
        lines.append(f"- `{n}` {key} (folds): " + ", ".join(f"{k}: {v}" for k, v in c.most_common()) +
                     f"; mean coefficients for {top}: " + ", ".join(f"{a:+.3f}" for a in coefs) + f" (sum {coefs.sum():.3f})")
    kap = []
    for n in ("riem_ar_bc", "le_ar_bc", "euc_ar_bc", "riem_ewma_bc", "le_ewma_bc", "euc_ewma_bc", "riem_har_bc", "le_har_bc", "euc_har_bc", "riem_ms_bc",
              "riem_ar_bc_dt", "riem_ewma_bc_dt", "riem_har_bc_dt", "le_har_bc_dt", "euc_ewma_bc_dt", "euc_ewma_bc_dv"):
        if n in info:
            k = np.array([d["kappa"] for d in info[n]])
            kap.append([f"`{n}`", g(k.mean()), g(k.min()), g(k.max())])
    txt = "\n".join(lines) + "\n\n"
    txt += f"Scale factor kappa fitted on the training indices (mean, min, max over folds). For Gaussian returns the Frechet mean of realized matrices with " \
           f"{meta['window']} returns and n = {meta['n']} sits at exp({meta['wishart_log_bias']:.3f}) times the truth, so removing the log-space bias alone would " \
           f"need kappa = {meta['wishart_kappa']:.3f}.\n\n"
    return txt + md(["model", "mean", "min", "max"], kap)


def tod_table(r, loss):
    s = r["scores"]
    ref = s.loc["ref_ewma"]
    modes = ["", "ds", "dt", "dx", "dw", "dv", "da", "dl"]
    bases = [b for b in ("riem_ar", "riem_ar_bc", "riem_ewma", "riem_ewma_bc", "riem_har", "riem_har_bc", "riem_ms", "riem_ms_bc", "le_ar", "le_ar_bc", "le_ewma",
                         "le_ewma_bc", "le_har", "le_har_bc", "euc_ar", "euc_ar_bc", "euc_ewma", "euc_ewma_bc", "euc_har", "euc_har_bc") if b in s.index]
    rows = []
    for b in bases:
        row = [f"`{b}`"]
        for m in modes:
            n = f"{b}_{m}" if m else b
            if n not in s.index:
                row.append("")
                continue
            v = s.loc[n, loss] / (ref[loss] if loss == "frobenius" else 1.0)
            row.append(g(v) + (f" ({tstar(r, n, b, loss)})" if m else ""))
        rows.append(row)
    return md(["model", "none"] + modes[1:], rows)


def fold_table(r, loss="qlike"):
    pf = r["pf"]
    names = ["ref_persistence", "ref_ewma", "riem_ar", "le_ar", "euc_ar", "riem_ewma", "riem_har", "riem_ar_bc", "euc_ewma_bc"]
    if r["meta"]["per_day"] > 1:
        names += ["riem_ar_dt", "riem_ar_bc_dt", "riem_har_bc_dt", "le_har_bc_dt", "euc_ewma_bc_dt"]
    t = pf[pf.model.isin(names)].pivot(index="fold", columns="model", values=loss)[names]
    first = pf[pf.model == "ref_ewma"].set_index("fold")
    scale = t["ref_ewma"] if loss == "frobenius" else 1.0
    rows = [[f"{i} ({first.loc[i, 'first_day']}, {first.loc[i, 'n']})"] + [g(v) for v in (t.loc[i] / (scale.loc[i] if loss == "frobenius" else 1.0))] for i in t.index]
    wins = ["folds better than ref_ewma"] + [str(int((t[n] < t["ref_ewma"]).sum())) + f"/{len(t)}" if n != "ref_ewma" else "" for n in names]
    return md(["fold (first day, points)"] + [f"`{n}`" for n in names], rows + [wins])


def clip_table(r):
    info = r["info"]
    rows = []
    for n, folds in info.items():
        if folds and folds[0] and "not_pd" in folds[0]:
            tot = sum(d["n"] for d in folds)
            bad, clip = sum(d["not_pd"] for d in folds), sum(d["clipped"] for d in folds)
            if clip:
                rows.append([f"`{n}`", str(tot), f"{bad} ({100 * bad / tot:.1f}%)", f"{clip} ({100 * clip / tot:.1f}%)"])
    if not rows:
        return "No Euclidean forecast needed the projection.\n"
    return md(["model", "test forecasts", "not positive definite", "below the floor (clipped)"], rows)


EQ_MODELS = ["riem_ar", "riem_ar_sw", "riem_ar_tf", "riem_ar_slot", "riem_ar_bc", "riem_ewma", "riem_har", "riem_ms", "riem_msl", "riem_ar_ds", "riem_ewma_ds",
             "riem_har_ds", "riem_ar_dt", "riem_ewma_dt", "riem_har_dt", "le_ewma_fix", "le_ewma", "le_ar", "le_har", "le_har_dl", "euc_ewma_fix", "euc_ewma",
             "euc_ewma_vq", "euc_ewma_bc", "euc_ar", "euc_ar_vq", "euc_har", "euc_ewma_dv", "euc_har_dv", "euc_ewma_dt", "euc_ewma_ds",
             "euc_ewma_dx", "euc_ar_dx", "euc_har_dx", "le_ewma_dx", "le_ar_dx", "le_har_dx"]


def eq_table(r):
    eq = r["eq"]
    gs = list(dict.fromkeys(eq.G))
    head = ["model"] + [f"{x}: rel" for x in gs] + [f"{x}: QLIKE change" for x in gs] + ["folds with changed hyperparameters (max over G)"]
    rows = []
    t = eq.set_index(["model", "G"])
    for n in EQ_MODELS:
        if (n, gs[0]) not in t.index:
            continue
        rows.append([f"`{n}`"] + [f"{t.loc[(n, x), 'rel']:.1e}" for x in gs] + [f"{t.loc[(n, x), 'qlike_g'] - t.loc[(n, x), 'qlike']:+.4f}" for x in gs] +
                    [f"{int(max(t.loc[(n, x), 'hyper_changed'] for x in gs))}/{int(t.loc[(n, gs[0]), 'folds'])}"])
    txt = md(head, rows)
    # classes: the largest relative change over every variant of the class
    eq = eq.assign(cls=np.where(eq["mode"].isna() | (eq["mode"] == ""), eq.family, eq.family + "_" + eq["mode"].fillna("")))
    c = eq.groupby(["cls", "G"]).rel.max().unstack()[gs]
    cnt = eq[eq.G == gs[0]].groupby("cls").size()
    txt += "\nLargest relative change over all variants of a class (family and time-of-day mode; number of variants in brackets):\n\n"
    txt += md(["class"] + gs, [[f"{k} [{cnt[k]}]"] + [f"{v:.1e}" for v in row] for k, row in c.iterrows()])
    cond = eq.groupby("G").cond_G.first()
    txt += "\nCondition numbers of G: " + ", ".join(f"{x} {cond[x]:.1f}" for x in gs) + ".\n"
    return txt


COMPACT = ["ref_persistence", "ref_ewma", "riem_ar", "le_ar", "euc_ar", "riem_ewma", "riem_har", "le_har", "euc_har", "riem_ms", "riem_ar_bc", "le_ar_bc",
           "euc_ar_bc", "euc_ewma_bc", "riem_ar_dt", "le_ar_dt", "euc_ar_dt", "riem_ewma_dt", "euc_ewma_dt", "euc_ewma_dv", "riem_har_dt", "euc_har_dv",
           "riem_ar_bc_dt", "le_ar_bc_dt", "euc_ar_bc_dt", "riem_ewma_bc_dt", "euc_ewma_bc_dt", "riem_har_bc_dt", "le_har_bc_dt", "euc_har_bc_dv", "riem_ms_bc_dt"]

IDEAS = [
    ("affine-invariant vs Euclidean step autoregression", "riem_ar", "euc_ar"),
    ("affine-invariant vs log-Euclidean step autoregression", "riem_ar", "le_ar"),
    ("log-Euclidean vs Euclidean step autoregression", "le_ar", "euc_ar"),
    ("transport step by step vs along the direct geodesic", "riem_ar_sw", "riem_ar"),
    ("separate trace / trace-free coefficients", "riem_ar_tf", "riem_ar"),
    ("coefficients per window slot", "riem_ar_slot", "riem_ar"),
    ("geodesic EWMA vs step autoregression", "riem_ewma", "riem_ar"),
    ("tangent-space HAR vs step autoregression", "riem_har", "riem_ar"),
    ("intrinsic HAR vs step autoregression", "riem_ms", "riem_ar"),
    ("intrinsic HAR vs tangent-space HAR", "riem_ms", "riem_har"),
    ("tangent-space HAR vs Euclidean HAR", "riem_har", "euc_har"),
    ("geodesic EWMA vs Euclidean EWMA", "riem_ewma", "euc_ewma"),
    ("scale factor kappa, step autoregression", "riem_ar_bc", "riem_ar"),
    ("scale factor kappa, geodesic EWMA", "riem_ewma_bc", "riem_ewma"),
    ("scale factor kappa, Euclidean EWMA", "euc_ewma_bc", "euc_ewma"),
    ("geodesic EWMA vs Euclidean EWMA, both with kappa", "riem_ewma_bc", "euc_ewma_bc"),
    ("time of day (dt), step autoregression", "riem_ar_dt", "riem_ar"),
    ("time of day (dt), geodesic EWMA", "riem_ewma_dt", "riem_ewma"),
    ("time of day (dt), tangent-space HAR", "riem_har_dt", "riem_har"),
    ("time of day (dt), Euclidean EWMA", "euc_ewma_dt", "euc_ewma"),
    ("time of day (dv, volatilities), Euclidean EWMA", "euc_ewma_dv", "euc_ewma"),
    ("Euclidean EWMA: Frechet (dt) vs volatility (dv) normalisation", "euc_ewma_dt", "euc_ewma_dv"),
    ("after dt: geodesic EWMA vs step autoregression", "riem_ewma_dt", "riem_ar_dt"),
    ("after dt: tangent-space HAR vs step autoregression", "riem_har_dt", "riem_ar_dt"),
    ("after dt and kappa: affine-invariant vs Euclidean step autoregression", "riem_ar_bc_dt", "euc_ar_bc_dt"),
    ("after dt and kappa: geodesic vs Euclidean EWMA", "riem_ewma_bc_dt", "euc_ewma_bc_dt"),
    ("after dt and kappa: affine-invariant autoregression vs Euclidean EWMA", "riem_ar_bc_dt", "euc_ewma_bc_dt"),
    ("after dt and kappa: tangent-space HAR vs Euclidean EWMA", "riem_har_bc_dt", "euc_ewma_bc_dt"),
]


def compact_table(rs):
    head = ["model"] + [f"{r['config']}: {m}" for r in rs for m in ("QLIKE", "Frob/E", "AIRM^2", "GMV/E")]
    rows = []
    for n in COMPACT:
        row = [f"`{n}`"]
        for r in rs:
            s = r["scores"]
            if n in s.index:
                row += [g(s.loc[n, "qlike"]), g(s.loc[n, "frobenius"] / s.loc["ref_ewma", "frobenius"]), g(s.loc[n, "airm"]),
                        g(s.loc[n, "gmv_var"] / s.loc["ref_ewma", "gmv_var"])]
            else:
                row += ["", "", "", ""]
        rows.append(row)
    return md(head, rows)


def ideas_table(rs):
    head = ["comparison (a vs b)", "a", "b"] + [f"{r['config']}: {m}" for r in rs for m in ("QLIKE", "Frob", "AIRM^2", "GMV")]
    rows = []
    for text, a, b in IDEAS:
        row = [text, f"`{a}`", f"`{b}`"]
        for r in rs:
            row += [tstar(r, a, b, loss) for loss in ("qlike", "frobenius", "airm", "gmv_var")]
        rows.append(row)
    return md(head, rows)


# ------------------------------------------------------------------------------------------------ figures

def fig_losses(rs):
    fig, axes = plt.subplots(2, len(rs), figsize=(5.2 * len(rs), 18), squeeze=False)
    for j, r in enumerate(rs):
        s = r["scores"]
        names = [n for _, ns in groups(r["meta"]["per_day"]) for n in ns if n in s.index]
        for i, (loss, lab) in enumerate((("qlike", "QLIKE"), ("airm", "squared AIRM distance"))):
            ax = axes[i, j]
            v = s.loc[names, loss] / s.loc["ref_ewma", loss]
            y = np.arange(len(names))[::-1]
            ax.scatter(np.minimum(v, 1.6), y, c=[COL[s.loc[n, "family"]] for n in names], s=28, zorder=3)
            for yy, vv in zip(y, v):
                if vv > 1.6:
                    ax.annotate(f"{vv:.1f}", (1.6, yy), textcoords="offset points", xytext=(4, -3), fontsize=6)
            ax.axvline(1.0, color="0.5", lw=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(names, fontsize=7.5)
            ax.set_xlim(0.55, 1.7)
            ax.set_ylim(-1, len(names))
            ax.grid(alpha=0.3)
            ax.set_xlabel(f"{lab} / Euclidean EWMA")
            ax.set_title(f"{r['config']} ({r['meta']['n_test']} test points)", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COL[f], label=LAB.get(f, "reference")) for f in ("riem", "le", "euc", "ref")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / "fig_losses.png", dpi=150)
    plt.close(fig)


def fig_coefficients(rs):
    fig, axes = plt.subplots(2, len(rs), figsize=(4.4 * len(rs), 7), squeeze=False)
    for j, r in enumerate(rs):
        info = r["info"]
        for f in FAMS:
            a = np.array([d["a"] for d in info[f"{f}_ar_p{PMAX}"]])
            k = np.arange(a.shape[1])
            axes[0, j].plot(k, a.mean(0), color=COL[f], label=LAB[f], lw=1.4)
            axes[0, j].fill_between(k, a.min(0), a.max(0), color=COL[f], alpha=0.15)
            m = a.mean(0)
            w = np.concatenate([[1 + m[0]], m[1:] - m[:-1], [-m[-1]]])   # weight on the level j windows back
            axes[1, j].plot(np.arange(1, len(w) + 1), w, color=COL[f], lw=1.4, marker="o", ms=2.5)
        al = Counter(d["h"]["alpha"] for d in info["ref_ewma"]).most_common(1)[0][0]
        lag = np.arange(1, PMAX + 2)
        axes[1, j].plot(lag, al * (1 - al) ** (lag - 1), color="0.3", ls="--", lw=1, label=f"EWMA weights, alpha = {al:g}")
        if r["meta"]["per_day"] > 1:
            for x in range(r["meta"]["per_day"], PMAX + 1, r["meta"]["per_day"]):
                axes[1, j].axvline(x, color="0.8", lw=0.6, zorder=0)
        axes[0, j].axhline(0, color="0.5", lw=0.6)
        axes[1, j].axhline(0, color="0.5", lw=0.6)
        axes[0, j].set_title(f"{r['config']}: coefficients a_k, p = {PMAX}", fontsize=10)
        axes[1, j].set_xscale("log", base=2)
        axes[0, j].set_xlabel("lag k of the step (0 = most recent)")
        axes[1, j].set_title("implied weight on the level j windows back", fontsize=10)
        axes[1, j].set_xlabel("j (grey lines: same slot on earlier days)" if r["meta"]["per_day"] > 1 else "j")
        axes[1, j].legend(fontsize=7, frameon=False)
    axes[0, 0].legend(fontsize=7, frameon=False)
    axes[0, 0].set_ylabel("mean over folds (band: range)")
    axes[1, 0].set_ylabel("weight")
    fig.tight_layout()
    fig.savefig(OUT / "fig_coefficients.png", dpi=150)
    plt.close(fig)


def fig_lags(rs):
    fig, axes = plt.subplots(2, len(rs), figsize=(4.2 * len(rs), 6.5), squeeze=False)
    for j, r in enumerate(rs):
        s = r["scores"]
        for i, (loss, lab) in enumerate((("qlike", "Stein loss (QLIKE)"), ("airm", "squared affine-invariant distance"))):
            ax = axes[i, j]
            for f in FAMS:
                ax.plot(LAGS, [s.loc[f"{f}_ar_p{p}", loss] for p in LAGS], color=COL[f], marker="o", ms=4, label=LAB[f])
            ax.axhline(s.loc["ref_ewma", loss], color="0.3", ls="--", lw=1, label="Euclidean EWMA")
            ax.axhline(s.loc["ref_persistence", loss], color="0.3", ls=":", lw=1, label="persistence")
            ax.set_xscale("log", base=2)
            ax.set_xticks(LAGS)
            ax.set_xticklabels(LAGS)
            ax.set_xlabel("number of lags p")
            ax.set_ylabel(lab)
            ax.set_title(r["config"], fontsize=10)
            top = max(s.loc[f"{f}_ar_p1", loss] for f in ("riem", "le"))
            ax.set_ylim(top=min(ax.get_ylim()[1], 1.6 * top))
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_lags.png", dpi=150)
    plt.close(fig)


def fig_per_fold(rs):
    fig, axes = plt.subplots(1, len(rs), figsize=(4.4 * len(rs), 3.8), squeeze=False)
    for j, r in enumerate(rs):
        pf = r["pf"]
        base = pf[pf.model == "ref_ewma"].set_index("fold").qlike
        names = ["riem_ar", "le_ar", "euc_ar"] + (["riem_ar_bc_dt", "euc_ewma_bc_dt"] if r["meta"]["per_day"] > 1 else ["riem_ar_bc", "euc_ewma_bc"])
        for n, ls in zip(names, ["-", "-", "-", "--", "--"]):
            v = pf[pf.model == n].set_index("fold").qlike
            fam = r["scores"].loc[n, "family"]
            axes[0, j].plot(v.index, v / base, color=COL[fam], ls=ls, marker="o", ms=3, lw=1.2, label=n)
        axes[0, j].axhline(1, color="0.5", lw=0.8)
        axes[0, j].set_title(r["config"], fontsize=10)
        axes[0, j].set_xlabel("fold (20 test days each; the last is shorter)")
        axes[0, j].legend(fontsize=6.5, frameon=False)
    axes[0, 0].set_ylabel("QLIKE relative to the Euclidean EWMA")
    fig.tight_layout()
    fig.savefig(OUT / "fig_per_fold.png", dpi=150)
    plt.close(fig)


def fig_time_of_day(rs):
    rs = [r for r in rs if r["meta"]["per_day"] > 1]
    if not rs:
        return
    fig, axes = plt.subplots(1, len(rs), figsize=(4.8 * len(rs), 4.2), squeeze=False)
    bases = ["riem_ar", "riem_ewma", "riem_har", "le_ar", "le_ewma", "le_har", "euc_ar", "euc_ewma", "euc_har"]
    modes = [("", "none", "0.6"), ("dt", "slot Frechet mean (equivariant)", "tab:blue"), ("ds", "slot Frechet mean (to identity)", "tab:cyan"),
             ("dx", "slot Frechet mean (equivariant, whitened)", "tab:olive"), ("dl", "slot log mean", "tab:green"), ("dv", "slot volatilities", "tab:orange"), ("da", "slot arithmetic mean", "tab:red"),
             ("dw", "overall whitening only", "tab:purple")]
    for j, r in enumerate(rs):
        s = r["scores"]
        ax = axes[0, j]
        for m, lab, col in modes:
            xs = [i for i, b in enumerate(bases) if (f"{b}_{m}" if m else b) in s.index]
            ys = [s.loc[f"{bases[i]}_{m}" if m else bases[i], "qlike"] for i in xs]
            ax.scatter(xs, ys, color=col, s=30, label=lab, zorder=3, marker="s" if m == "" else "o")
        ax.set_xticks(range(len(bases)))
        ax.set_xticklabels(bases, rotation=60, ha="right", fontsize=7)
        ax.set_ylim(top=1.25 * s.loc["ref_ewma", "qlike"])
        ax.axhline(s.loc["ref_ewma", "qlike"], color="0.3", ls="--", lw=0.8)
        ax.set_title(f"{r['config']}: {r['meta']['per_day']} windows per day", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("Stein loss (QLIKE); dashed: Euclidean EWMA")
    axes[0, -1].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_time_of_day.png", dpi=150)
    plt.close(fig)


def fig_equivariance(rs):
    rs = [r for r in rs if r["eq"] is not None]
    if not rs:
        return
    fig, axes = plt.subplots(1, len(rs), figsize=(4.6 * len(rs), 7.5), squeeze=False, sharey=True)
    mk = {"random": "o", "rotate": "s", "sumdiff": "^", "units": "D"}
    for j, r in enumerate(rs):
        eq = r["eq"].set_index(["model", "G"])
        names = [n for n in EQ_MODELS if (n, "random") in eq.index or n.endswith("_slot")]
        y = {n: i for i, n in enumerate(names[::-1])}
        ax = axes[0, j]
        for gname, marker in mk.items():
            pts = [(max(eq.loc[(n, gname), "rel"], 1e-16), y[n]) for n in names if (n, gname) in eq.index]
            ax.scatter(*zip(*pts), marker=marker, s=22, label=gname, alpha=0.8)
        ax.set_xscale("log")
        ax.set_xlim(1e-16, 10)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names[::-1], fontsize=7)
        ax.grid(alpha=0.3)
        ax.set_title(r["config"], fontsize=10)
        ax.set_xlabel("distance between the two forecasts / forecast error")
    axes[0, 0].legend(title="transformation G", fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_equivariance.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main

SUMMARY_MODELS = ["ref_persistence", "ref_ewma", "riem_ar", "le_ar", "euc_ar", "riem_ar_sw", "riem_ewma", "le_ewma", "riem_har", "le_har", "euc_har", "riem_ms",
                  "riem_ar_bc", "le_ar_bc", "euc_ar_bc", "riem_ewma_bc", "euc_ewma_bc", "riem_har_bc", "le_har_bc", "riem_ms_bc",
                  "riem_ar_dt", "le_ar_dt", "euc_ar_dt", "riem_ewma_dt", "euc_ewma_dt", "euc_ewma_dv", "riem_har_dt", "euc_har_dv",
                  "riem_ar_bc_dt", "le_ar_bc_dt", "euc_ar_bc_dt", "riem_ewma_bc_dt", "euc_ewma_bc_dt", "riem_har_bc_dt", "le_har_bc_dt", "riem_ms_bc_dt"]


def main():
    rs = [r for r in (load(c) for c in CONFIGS) if r is not None]
    out = ["# f1: tables (generated by experiments/f1_report.py; do not edit)\n",
           "Losses are means over the test points of the standard folds. `Frob / EWMA` and `GMV var / EWMA` are ratios to the inline Euclidean EWMA "
           "(`ref_ewma`); `t ... vs P` / `vs E` are Diebold-Mariano statistics against `ref_persistence` / `ref_ewma` (negative: the model has the lower "
           "loss; `*` p < 0.05, `**` p < 0.01, two-sided, Newey-West with floor(T^(1/3)) lags). `tr(F^-1 S)/n` is the mean Stein scale on the test points "
           "(one for a forecast with the right overall scale), `logdet bias` the mean of (log det F - log det S)/n.\n",
           "Name suffixes: `_tf` separate coefficients for trace and trace-free parts, `_slot` coefficients per window slot, `_sw` stepwise transport, "
           "`_bc` scale factor kappa, `_vq` hyperparameters chosen by validation QLIKE instead of the model's own distance, `_p<k>` fixed number of lags; "
           "time of day: " + "; ".join(f"`_{k}` {v}" for k, v in MODE_TEXT.items() if k) + ".\n"]
    out.append("\n## All configurations\n")
    out.append("### Selected models\n\n`Frob/E` and `GMV/E` are ratios to `ref_ewma`.\n\n" + compact_table(rs))
    out.append("### Which ideas helped: Diebold-Mariano t of a against b (negative: a is better)\n\n" + ideas_table(rs))
    summ = []
    for r in rs:
        m = r["meta"]
        out.append(f"\n## {r['config']}\n")
        out.append(f"{m['n']} assets, window {m['window']} minutes, {m['per_day']} per day, shrink {m['shrink']}; {m['T']} matrices on {m['days']} days "
                   f"({m['first_date']} to {m['last_date']}); {m['folds']} folds, {m['n_test']} test points from {m['first_test_date']}; "
                   f"{m['n_variants']} variants run in {m['seconds_models']:.0f} s.\n")
        out.append("### Losses\n\n" + main_table(r))
        out.append("### The three geometries, same model: Diebold-Mariano statistic (p)\n\nNegative: the first of the pair has the lower loss.\n\n" + trio_table(r))
        out.append("### Number of lags (fixed p, no ridge; test losses)\n\n" + lag_table(r))
        out.append("### Fitted coefficients (mean over folds)\n\n" + coef_table(r))
        out.append("### Level smoothers: chosen hyperparameters and coefficients\n\n" + smoother_table(r))
        if m["per_day"] > 1:
            out.append("### Time of day: QLIKE by normalisation (Diebold-Mariano t against the same model without it)\n\n" + tod_table(r, "qlike"))
            out.append("### Time of day: Frobenius / EWMA by normalisation\n\n" + tod_table(r, "frobenius"))
        out.append("### QLIKE per fold\n\n" + fold_table(r, "qlike"))
        out.append("### Frobenius per fold, relative to ref_ewma in the same fold\n\n" + fold_table(r, "frobenius"))
        out.append("### Euclidean forecasts outside the cone\n\n" + clip_table(r))
        if r["eq"] is not None:
            out.append("### Equivariance under S -> G S G'\n\n`rel` = mean affine-invariant distance between the forecasts of the original and of the transformed "
                       "series (mapped back), divided by the mean distance between forecast and realized matrix.\n\n" + eq_table(r))
        s = r["scores"]
        for n in SUMMARY_MODELS:
            if n in s.index:
                x = s.loc[n]
                summ.append({"config": r["config"], "model": n, "frob_over_ewma": x.frobenius / s.loc["ref_ewma", "frobenius"], "qlike": x.qlike, "airm2": x.airm,
                             "logeuclid2": x.logeuclid, "gmv_over_ewma": x.gmv_var / s.loc["ref_ewma", "gmv_var"],
                             "t_qlike_vs_ewma": dm(r, n, "ref_ewma", "qlike")[0], "p_qlike_vs_ewma": dm(r, n, "ref_ewma", "qlike")[1],
                             "t_frob_vs_ewma": dm(r, n, "ref_ewma", "frobenius")[0], "p_frob_vs_ewma": dm(r, n, "ref_ewma", "frobenius")[1],
                             "t_qlike_vs_persistence": dm(r, n, "ref_persistence", "qlike")[0], "t_gmv_vs_ewma": dm(r, n, "ref_ewma", "gmv_var")[0]})
    (OUT / "TABLES.md").write_text("\n".join(out))
    pd.DataFrame(summ).to_csv(OUT / "summary.csv", index=False)
    fig_losses(rs)
    fig_coefficients(rs)
    fig_lags(rs)
    fig_per_fold(rs)
    fig_time_of_day(rs)
    fig_equivariance(rs)
    print(f"wrote {OUT / 'TABLES.md'} ({len(rs)} configurations)")


if __name__ == "__main__":
    main()
