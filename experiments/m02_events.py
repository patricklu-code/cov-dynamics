"""Find the days that stand out in the data, before any event is named.

For every day of the `daily` configuration: the level (log det / n), the distance to the Frechet mean of all
days (with and without the level), the step from the previous day in AIRM units (with and without the level),
and for every asset the log ratio of its realized variance to its median and its session return. The days
that lead each ranking are written to events.csv together with the assets that moved; the names given to
them in experiments/m_common.py::EVENTS were attributed afterwards.

    py -m experiments.m02_events
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments import m_common as mc
from spdcov import airm
from spdcov import embed as em
from spdcov.data import load_panel

TOP = 15


def main() -> None:
    out = mc.out_dir("m02_events")
    plt = mc.setup_matplotlib()
    data = mc.load("daily")
    panel = load_panel()
    x, roots, n = data.x, data.series.roots, data.n
    lev = data.desc["level"]
    u = em.unit_det(x)
    m, mu = airm.frechet_mean(x), airm.frechet_mean(u)
    step = np.r_[np.nan, airm.dist(x[:-1], x[1:])]
    step_shape = np.r_[np.nan, airm.dist(u[:-1], u[1:])]
    var = np.diagonal(x, axis1=1, axis2=2)
    lr = np.log(var / np.median(var, axis=0))          # log variance ratio to the asset's median day
    ret = panel.ret.sum(1)                              # session log return per asset
    df = pd.DataFrame({
        "date": data.date.astype(str), "weekday": data.weekday, "level": lev,
        "level_z": (lev - np.median(lev)) / lev.std(),
        "dist_to_mean": airm.dist(m, x), "shape_dist_to_mean": airm.dist(mu, u),
        "step": step, "step_shape": step_shape, "step_level": np.r_[np.nan, np.abs(np.diff(lev))] * np.sqrt(n),
        "avg_corr": data.desc["avg_corr"], "eig1_share": data.desc["eig1_share"],
    })
    for i, r in enumerate(roots):
        df[f"lvr_{r}"] = lr[:, i]
        df[f"ret_{r}"] = ret[:, i]
    df.to_csv(out / "days.csv", index=False, float_format="%.5g")

    def movers(i: int) -> str:
        top = np.argsort(-np.abs(lr[i]))[:3]
        return "; ".join(f"{roots[j]} var x{np.exp(lr[i, j]):.1f} ret {100 * ret[i, j]:+.1f}%" for j in top)

    rows = []
    for key, label in [("level", "highest level"), ("dist_to_mean", "farthest from the Frechet mean"),
                       ("shape_dist_to_mean", "farthest from the mean, level removed"), ("step", "largest step from the previous day"),
                       ("step_shape", "largest step, level removed")]:
        order = np.argsort(-np.nan_to_num(df[key].to_numpy(), nan=-np.inf))[:TOP]
        for rank, i in enumerate(order):
            rows.append({"ranking": label, "rank": rank + 1, "date": df.date[i], "value": df[key][i], "level": lev[i],
                         "movers": movers(i), "named": mc.EVENTS.get(df.date[i], ("", False))[0]})
    ev = pd.DataFrame(rows)
    ev.to_csv(out / "events.csv", index=False, float_format="%.4g")
    counts = ev.groupby("date").size().sort_values(ascending=False)
    print(ev.to_string(index=False, max_colwidth=90))
    print("\ndays in several rankings:\n", counts[counts > 1].to_string())

    # the largest single-asset variance days (which asset, how many times its median)
    flat = np.argsort(-lr.ravel())[:25]
    single = pd.DataFrame({"date": df.date.to_numpy()[flat // n], "asset": [roots[j] for j in flat % n],
                           "var_ratio": np.exp(lr.ravel()[flat]), "ret_pct": 100 * ret.ravel()[flat]})
    single.to_csv(out / "single_asset_days.csv", index=False, float_format="%.4g")
    print("\nlargest single-asset variance ratios:\n", single.to_string(index=False))

    # weekday pattern of single-asset variance (scheduled releases inside the session)
    wk = pd.DataFrame(lr, columns=roots).groupby(data.weekday).mean().T
    wk.columns = ["Mon", "Tue", "Wed", "Thu", "Fri"][: wk.shape[1]]
    wk.to_csv(out / "weekday_log_variance_ratio.csv", float_format="%.3f")
    print("\nmean log variance ratio by weekday:\n", wk.round(2).to_string())

    fig, axes = plt.subplots(4, 1, figsize=(9, 7.5), sharex=True)
    dates = data.date.astype("datetime64[D]").astype(object)
    series = [(lev, "level (log det / n)"), (df.dist_to_mean, "distance to Frechet mean"),
              (df.shape_dist_to_mean, "same, level removed"), (df.step, "step from previous day (AIRM)")]
    for ax, (v, label) in zip(axes, series):
        ax.plot(dates, v, lw=0.7, color="black")
        ax.set_ylabel(label)
        for day, (name, sure) in mc.EVENTS.items():
            d = np.datetime64(day).astype(object)
            if dates[0] <= d <= dates[-1]:
                ax.axvline(d, color="tab:red" if sure else "tab:gray", lw=0.6, alpha=0.7)
    ymax = axes[0].get_ylim()[1]
    for day, (name, sure) in mc.EVENTS.items():
        axes[0].annotate(name + ("" if sure else " (?)"), (np.datetime64(day).astype(object), ymax), rotation=60, fontsize=5.5,
                         ha="left", va="bottom", annotation_clip=False)
    fig.savefig(out / "daily_series_with_events.png")
    plt.close(fig)
    mc.save_json(out / "summary.json", {"n_days": len(df), "first": df.date.iloc[0], "last": df.date.iloc[-1],
                                         "median_step": float(np.nanmedian(step)), "median_step_shape": float(np.nanmedian(step_shape)),
                                         "events_named": mc.EVENTS})


if __name__ == "__main__":
    main()
