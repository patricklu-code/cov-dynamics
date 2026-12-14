"""r3_rob_triggers: where the spectral clip fires, on which asset, and whether cutting was right afterwards.

    py -m experiments.r3_rob_triggers --configs tick_w35 v2_half ...

A description of the development series, not a forecast evaluation: the time of day is aligned once with the maps
fitted on the first 200 days (the training rows of the first fold) and the reference filter (level gain 0.5,
shape gain 0.15, no clip) is run over the whole series from the identity. For every window t after the first 22
days:

    up_t        largest deviation of the whitened log-innovation eigenvalues from their median, in running scales
                (the statistic the clip looks at; under Wishart noise it stays below about 3, see the null table)
    asset       the asset with the largest ratio of realized to forecast variance in the window (original
                coordinates, forecast = the state mapped back times the scale factor), and that ratio
    persistence log(q' W_{t+k} q) / log(q' W_t q) for k = 1, 2, 3 with q the top eigenvector of the whitened
                measurement at t and W_{t+k} the later measurements whitened by the SAME state Sigma_t: 1 if the
                excess variance in that direction is still there k windows later, 0 if it was a one-window event
    gain        mean Stein loss over the next 5 windows of the filter clipped at c minus the unclipped filter (both
                with the same gains and their own online scale factor, half-life 20 days): negative = cutting was right

Outputs in results/r3_robust/triggers/: <config>.csv (every window with up >= 3), <config>.json (buckets, the
largest events, the known copper windows 2025-07-08 and 2025-07-30), TABLE.md.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from experiments import r3_rob_common as C
from spdcov import robust as rb
from spdcov.riem_models import Ctx
from spdcov.riem_round2 import Aligned, make_labels_slot

OUT = C.OUT / "triggers"
REF = {"aL": 0.5, "aS": 0.15}
BUCKETS = [(3.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, np.inf)]
CLIPS = (4.0, 6.0, 10.0)
COPPER = ("2025-07-08", "2025-07-30")


def run_config(config: str) -> dict:
    series, folds, idx = C.setup(config)
    cov, per_day = series.cov, series.per_day
    T, n = cov.shape[:2]
    ctx = Ctx(cov, series.slot)
    wrap = Aligned(None, make_labels_slot(20), "frtw", stretch=True, tag="slot_min")
    tf = wrap._tf(ctx, folds[0].train)
    z = tf.z
    par = {"aL": [REF["aL"]], "aS": [REF["aS"]]}
    r = rb.spectral_filter(z, par, p=0.0, psi="clip", init=np.eye(n), scale_hl=10.0 * per_day, states=True)
    ell, s, sig = r["ell"][0], r["s"][0], r["sigma"]
    e = ell - np.median(ell, 1, keepdims=True)
    up, down = e.max(1) / s, -e.min(1) / s
    kappa = rb.online_mean(np.exp(ell).mean(1), 20.0 * per_day)
    loss0 = rb.stein_from_ell(ell, kappa)
    # forecast in the original coordinates and per-asset variance ratios
    F = tf.inverse(sig, np.arange(T)) * kappa[:, None, None]
    ratio = np.einsum("tii->ti", cov) / np.einsum("tii->ti", F)
    top = ratio.argmax(1)
    second = np.sort(ratio, 1)[:, -2]
    # persistence of the top direction
    w, q = np.linalg.eigh(sig)
    iroot = (q / np.sqrt(w)[:, None, :]) @ np.swapaxes(q, 1, 2)
    Wt = iroot @ z @ iroot
    lam, Q = np.linalg.eigh(0.5 * (Wt + np.swapaxes(Wt, 1, 2)))
    qtop = Q[:, :, -1]
    pers = np.full((T, 3), np.nan)
    for k in (1, 2, 3):
        later = iroot[:-k] @ z[k:] @ iroot[:-k]
        val = np.einsum("ta,tab,tb->t", qtop[:-k], later, qtop[:-k])
        pers[:-k, k - 1] = np.log(val) / np.log(lam[:-k, -1])
    # loss after the event, clipped against unclipped
    gain = {}
    for c in CLIPS:
        rc = rb.spectral_filter(z, {**par, "c": [c]}, p=0.0, psi="clip", init=np.eye(n), scale_hl=10.0 * per_day)
        lc = rb.stein_from_ell(rc["ell"][0], rb.online_mean(np.exp(rc["ell"][0]).mean(1), 20.0 * per_day))
        d = lc - loss0
        cs = np.concatenate([[0.0], np.cumsum(d)])
        after = np.full(T, np.nan)
        after[: T - 5] = (cs[6: T + 1] - cs[1: T - 4]) / 5.0
        gain[c] = {"after": after, "hit": rc["nclip"][0] > 0, "all": d}
    burn = 22 * per_day
    t = np.arange(T)
    dates = np.asarray(series.dates)[series.day].astype(str)
    keep = (t >= burn) & (up >= 3.0)
    frame = pd.DataFrame({"t": t[keep], "date": dates[keep], "slot": series.slot[keep], "up": up[keep].round(2), "down": down[keep].round(2),
                          "asset": [series.roots[i] for i in top[keep]], "ratio": ratio[t[keep], top[keep]].round(2),
                          "second_ratio": second[keep].round(2), "pers1": pers[keep, 0].round(3), "pers2": pers[keep, 1].round(3),
                          "pers3": pers[keep, 2].round(3), **{f"after_c{int(c)}": gain[c]["after"][keep].round(4) for c in CLIPS},
                          "in_test": np.isin(t[keep], idx)})
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{config}.csv", index=False)
    live = t >= burn
    null = rb.wishart_null(n, max(int(round(series.window * 1.0)), n + 2), reps=4000, seed=0)
    buckets = []
    for lo, hi in BUCKETS:
        m = live & (up >= lo) & (up < hi)
        row = {"bucket": f"{lo:g}-{hi:g}", "windows": int(m.sum()), "share": float(m.sum() / live.sum()),
               "pers1_median": float(np.nanmedian(pers[m, 0])) if m.any() else None,
               "pers3_median": float(np.nanmedian(pers[m, 2])) if m.any() else None,
               "pers1_share_above_half": float(np.nanmean(pers[m, 0] > 0.5)) if m.any() else None,
               "single_asset_share": float(np.mean(ratio[t[m], top[m]] > 4 * second[m])) if m.any() else None}
        for c in CLIPS:
            row[f"after_c{int(c)}_mean"] = float(np.nanmean(gain[c]["after"][m])) if m.any() else None
        buckets.append(row)
    overall = {f"c{int(c)}": {"windows_clipped": int(gain[c]["hit"][live].sum()), "share": float(gain[c]["hit"][live].mean()),
                              "loss_change_all_windows": float(gain[c]["all"][live].mean()), "loss_unclipped": float(loss0[live].mean()),
                              "loss_change_test_windows": float(gain[c]["all"][idx].mean())} for c in CLIPS}
    copper = frame[frame.date.isin(COPPER)].sort_values("up", ascending=False).head(6).to_dict("records")
    largest = frame.sort_values("up", ascending=False).head(25).to_dict("records")
    out = {"config": config, "n": n, "per_day": per_day, "T": T, "windows_scored": int(live.sum()), "scale_median": float(np.median(s[live])),
           "up_quantiles": {str(p): float(np.quantile(up[live], p)) for p in (0.5, 0.9, 0.99, 0.999)},
           "null_up_quantiles": {str(k): v for k, v in null["up_q"].items()}, "null_m": null["m"],
           "exceed": {str(c): float((up[live] > c).mean()) for c in (3, 4, 6, 8, 10)}, "null_exceed": {str(k): v for k, v in null["p_up"].items()},
           "buckets": buckets, "overall": overall, "copper": copper, "largest": largest}
    C.write_json(OUT / f"{config}.json", out)
    return out


def table(res: list[dict]) -> str:
    L = ["## Size of the largest whitened log-innovation eigenvalue (in running scales) against the Wishart null", "",
         "| series | n | scale | median | 99% | 99.9% | null 99.9% | share > 4 | null > 4 | share > 6 | share > 10 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['config']} | {r['n']} | {r['scale_median']:.2f} | {r['up_quantiles']['0.5']:.2f} | {r['up_quantiles']['0.99']:.2f} | "
                 f"{r['up_quantiles']['0.999']:.2f} | {r['null_up_quantiles']['0.999']:.2f} | {100 * r['exceed']['4']:.2f}% | "
                 f"{100 * r['null_exceed']['4.0']:.2f}% | {100 * r['exceed']['6']:.2f}% | {100 * r['exceed']['10']:.2f}% |")
    L += ["", "## What happens after a large eigenvalue, by its size", "",
          "persistence: log excess in the same direction k windows later / log excess now (same state); single asset: the largest "
          "variance ratio is more than 4 times the second; after: mean Stein loss over the next 5 windows, clipped at c minus unclipped "
          "(negative = cutting was right)", "",
          "| series | size | windows | persistence k=1 (median) | k=3 | share with k=1 > 0.5 | single asset | after c=4 | after c=6 | after c=10 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, d=2: "" if x is None else f"{x:+.{d}f}" if d == 3 else f"{x:.{d}f}"
    for r in res:
        for b in r["buckets"]:
            L.append(f"| {r['config']} | {b['bucket']} | {b['windows']} | {f(b['pers1_median'])} | {f(b['pers3_median'])} | {f(b['pers1_share_above_half'])} | "
                     f"{f(b['single_asset_share'])} | {f(b['after_c4_mean'], 3)} | {f(b['after_c6_mean'], 3)} | {f(b['after_c10_mean'], 3)} |")
    L += ["", "## Clipped reference filter against the unclipped one (same gains), all scored windows", "",
          "| series | loss unclipped | c=4: windows cut | loss change | c=6: windows cut | loss change | c=10: windows cut | loss change |", "|---|---|---|---|---|---|---|---|"]
    for r in res:
        o = r["overall"]
        L.append(f"| {r['config']} | {o['c4']['loss_unclipped']:.4f} | " + " | ".join(
            f"{o[k]['windows_clipped']} ({100 * o[k]['share']:.1f}%) | {o[k]['loss_change_all_windows']:+.4f}" for k in ("c4", "c6", "c10")) + " |")
    L += ["", "## The copper windows (2025-07-08, 2025-07-30) and the largest events", "",
          "| series | date | slot | size | asset | variance ratio | second ratio | persistence k=1 | k=3 | after c=6 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        seen = set()
        for ev in r["copper"][:3] + r["largest"][:8]:
            if ev["t"] in seen:
                continue
            seen.add(ev["t"])
            L.append(f"| {r['config']} | {ev['date']} | {ev['slot']} | {ev['up']:.1f} | {ev['asset']} | {ev['ratio']:.1f} | {ev['second_ratio']:.1f} | "
                     f"{ev['pers1']:.2f} | {ev['pers3']:.2f} | {ev['after_c6']:+.3f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    args = ap.parse_args()
    res = [run_config(c) for c in args.configs]
    text = table(res)
    (OUT / "TABLE.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
