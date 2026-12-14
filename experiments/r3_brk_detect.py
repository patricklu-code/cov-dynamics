"""r3_brk_detect: a feasible detector against the fixed filter (A5, part 5).

    py -m experiments.r3_brk_detect [--configs <dev names>] [--jobs 6] [--skip-inject] [--tables-only]

The fixed filter is the level / shape geodesic filter of the robust idea (`ls` of experiments.r3_rob_dev: gains
aL, aS and the half-life of the Stein scale factor chosen on the training rows of each fold, on the series aligned
by time of day). The detector variants are the same filter with the same fitted settings; the only change is what
happens when a CUSUM of the filter's own innovations (level up, level down, shape norm) passes its threshold
(spdcov.breaks.detector_filter, DetectorModel). The list was fixed before the first run; all twelve are reported.

    calibration of "no change"
        P   the pivotal distribution: level and shape norm of a Wishart measurement of the state with the
            effective number of returns of the series (results/r3_breaks/events/<config>.json, m_used)
        T   mean and standard deviation of the fixed filter's level and shape norm on the training rows
        R   the running rank of the statistic within its last 60 values at the same time of day
    threshold: false alarms of one stream every 1000 trading days under independent normal scores (as in the
        event definition); `_250`: every 250 trading days
    action
        gain      both gains x 3 (capped at 0.98) for 2 trading days from the alarm
        level     the level gain x 3 for 2 trading days, on level alarms only
        restart   the state is replaced by the mean of the measurements of the CUSUM run that raised the alarm,
                  then the running-mean gains 1 / (j0 + j) until they fall to the fitted gains
        half      the same, half way along the geodesic

    variants: gain_P, gain_T, gain_R, restart_P, restart_T, restart_R, half_T, half_R, level_T, level_R,
              gain_R_250, restart_R_250

Scored by Stein loss on the test rows of the 15 folds against the fixed filter: ratio of mean losses with a
block-bootstrap interval, Diebold-Mariano (experiments.r3_rob_common.compare), folds won, series won.

Detection delay: (a) on the data, the rows between the start of the CUSUM run and its alarm; (b) with a break put
into the data at a known row: from 12 rows of the test span on (the open of test days 12, 34, ..., 254), every later
measurement S is replaced by C S C' with C fixed: `level2` (S doubled), `april` (C = M1^1/2 M0^-1/2 with M0, M1 the
mean daily matrices of the 20 trading days before and from 2025-04-03: the largest dated break, as large and of
the same form), `april_corr` (its correlation part only). The filter of fold 0 (alignment and settings from the
200 training days before the test span) is run on the changed series; reported: rows and minutes from the break
to the first alarm, the share detected within 5 days, the loss of the fixed filter after the break relative to
before, and the loss of the detector variants relative to the fixed filter in the 5 and 20 days after the break
(Stein loss in the aligned frame). Alarms in the same spans of the unchanged series give the false-alarm rate.

Outputs: results/r3_breaks/detect/<config>.npz (per-window losses), <config>.json, inject_<config>.json, DETECT.md.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from experiments import r3_brk_common as C
from experiments.r3_rob_common import boot_index, compare, fold_rel, pooled
from experiments.r3_rob_dev import LS, FM, aligned
from spdcov import breaks as bk
from spdcov import evaluate as ev
from spdcov import robust as rb
from spdcov.riem_models import Ctx
from spdcov.riem_round2 import run_folds, sanitize

OUT = C.OUT / "detect"
MULT, HOLD_DAYS = 3.0, 2
VARIANTS = ("gain_P", "gain_T", "gain_R", "restart_P", "restart_T", "restart_R", "half_T", "half_R", "level_T", "level_R", "gain_R_250", "restart_R_250")
INJECT_FILTERS = ("fixed", "gain_R", "restart_R", "gain_T", "restart_T")
INJECT_DAYS = tuple(range(12, 255, 22))


def det_spec(name: str, per_day: int) -> dict:
    parts = name.split("_")
    action, calib = parts[0], parts[1]
    arl = int(parts[2]) if len(parts) > 2 else C.EVENT["arl_days"]
    d = {"calib": calib, "k": C.EVENT["k"], "h": bk.cusum_h(arl * per_day, C.EVENT["k"]), "win": C.EVENT["win_days"], "min": C.EVENT["min_days"]}
    if action in ("gain", "level"):
        d.update(action=action, mult=MULT, hold=HOLD_DAYS * per_day)
        if action == "level":
            d["streams"] = ("level_up", "level_down")
    else:
        d.update(action="restart", rho=1.0 if action == "restart" else 0.5)
    return d


class Make:
    def __init__(self, m_eff: float):
        self.m_eff = m_eff

    def __call__(self, per_day: int) -> dict:
        out = {"fixed": aligned(bk.DetectorModel(FM(grid=LS), None, tag="fixed"))}
        for v in VARIANTS:
            out[v] = aligned(bk.DetectorModel(FM(grid=LS), det_spec(v, per_day), self.m_eff, tag=v))
        return out


def m_eff_of(config: str) -> float:
    return float(json.loads(C.events_path(config).read_text())["m_used"])


def run_config(config: str, jobs: int) -> None:
    t0 = time.time()
    data = C.Data(config)
    F, info = run_folds(Make(m_eff_of(config)), data.cov, data.slot, data.folds, n_jobs=jobs)
    bad = sanitize(F, data.cov, data.idx)
    c = data.cov[data.idx]
    q = {k: ev.loss_qlike(f[data.idx], c) for k, f in F.items()}
    np.savez_compressed(OUT / f"{config}.npz", idx=data.idx, **{"q__" + k: v for k, v in q.items()})
    bi = boot_index(len(data.idx), data.block)
    res = {"config": config, "per_day": data.per_day, "window_minutes": data.window, "n_test": len(data.idx), "h": {v: det_spec(v, data.per_day)["h"] for v in VARIANTS},
           "sanitized": bad, "loss": {k: float(v.mean()) for k, v in q.items()}, "vs_fixed": {}, "fold_rel": {}, "alarms": {}, "seconds": None}
    # the fixed filter against the stored `ls` of the robust idea (the same model run by its owner)
    p = C.R3_ROB / C.ROB_ROUND / f"{config}.npz"
    if p.exists():
        with np.load(p) as z:
            if "q__ls" in z.files and np.array_equal(z["idx"], data.idx):
                res["fixed_vs_stored_ls_max_rel_diff"] = float(np.abs(q["fixed"] / z["q__ls"] - 1).max())
    for v in VARIANTS:
        res["vs_fixed"][v] = compare(q[v], q["fixed"], bi, data.fold_pos)
        res["fold_rel"][v] = fold_rel(q[v], q["fixed"], data.fold_pos)
        al = [a for d in info[v] for a in d["alarms"]]
        delays = np.array([t - o + 1 for t, _, o in al], float)
        res["alarms"][v] = {"n": len(al), "by_stream": {s: int(sum(n == s for _, n, _ in al)) for s in bk.STREAMS},
                            "delay_windows_median": float(np.median(delays)) if len(al) else None,
                            "delay_windows_q": np.quantile(delays, [0.25, 0.75]).tolist() if len(al) else None,
                            "boost_share": float(np.mean([d["boost_share"] for d in info[v]])),
                            "dates": [str(data.dates[t]) for t, _, _ in al][:400]}
    res["members"] = [info["fixed"][i]["member"] for i in range(len(data.folds))]
    res["seconds"] = round(time.time() - t0, 1)
    C.write_json(OUT / f"{config}.json", res)
    best = min(VARIANTS, key=lambda v: res["vs_fixed"][v]["rel"])
    print(f"{config}: {res['seconds']}s  fixed {res['loss']['fixed']:.4f} (stored ls diff {res.get('fixed_vs_stored_ls_max_rel_diff')})  best {best} "
          f"{100 * res['vs_fixed'][best]['rel']:+.2f}%  " + " ".join(f"{v} {100 * res['vs_fixed'][v]['rel']:+.2f}%" for v in VARIANTS), flush=True)


# ---------------------------------------------------------------------------------------------- a break put into the data

def sqrtm_pair(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, q = np.linalg.eigh(m)
    return (q * np.sqrt(w)) @ q.T, (q / np.sqrt(w)) @ q.T


def april_maps(data: C.Data) -> dict:
    """The congruences of the injected breaks and their sizes."""
    d = len(data.day_dates)
    daily = data.cov.reshape(d, data.per_day, data.n, data.n).mean(1)
    b = data.day_index(C.KNOWN_BREAKS[0])
    m0, m1 = daily[b - 20:b].mean(0), daily[b:b + 20].mean(0)
    r1, _ = sqrtm_pair(m1)
    _, ir0 = sqrtm_pair(m0)
    d0 = np.sqrt(np.diag(m0))
    c0, c1 = m0 / np.outer(d0, d0), m1 / np.outer(np.sqrt(np.diag(m1)), np.sqrt(np.diag(m1)))
    cr1, _ = sqrtm_pair(c1)
    _, icr0 = sqrtm_pair(c0)
    maps = {"level2": np.sqrt(2.0) * np.eye(data.n), "april": r1 @ ir0, "april_corr": (d0[:, None] * (cr1 @ icr0)) / d0[None, :]}

    def size(k):                                              # level and correlation distance of a 20-day mean against the 20 days before
        a, bb = daily[k - 20:k].mean(0), daily[k:k + 20].mean(0)
        p = bk.surprise_parts(a[None], bb[None])
        return float(p["level"][0]), float(p["corr"][0]), float(p["var"][0])
    sizes = np.array([size(k) for k in range(20, d - 20)])
    lev, cor, var = size(b)
    info = {"april_level": lev, "april_corr": cor, "april_var": var,
            "april_level_pct": float((np.abs(sizes[:, 0]) < abs(lev)).mean()), "april_corr_pct": float((sizes[:, 1] < cor).mean()),
            "april_var_pct": float((sizes[:, 2] < var).mean()),
            "median_abs_level": float(np.median(np.abs(sizes[:, 0]))), "median_corr": float(np.median(sizes[:, 1])), "median_var": float(np.median(sizes[:, 2]))}
    for i, name in enumerate(C.KNOWN_BREAKS[1:], 1):
        l2, c2, v2 = size(data.day_index(name))
        info[f"break{i}"] = {"date": name, "level": l2, "corr": c2, "var": v2, "level_pct": float((np.abs(sizes[:, 0]) < abs(l2)).mean()),
                             "corr_pct": float((sizes[:, 1] < c2).mean()), "var_pct": float((sizes[:, 2] < v2).mean())}
    return maps, info


def inject_config(config: str) -> None:
    t0 = time.time()
    data = C.Data(config)
    p = data.per_day
    ctx = Ctx(data.cov, data.slot)
    train = data.folds[0].train
    wrap = aligned(FM(grid=LS))
    tf = wrap._tf(ctx, train)
    par = wrap.base.fit(tf.ctx, train)
    aL, aS, hl = par["member"]["aL"], par["member"]["aS"], par["hl"]
    burn = min(wrap.base.burn_days * p, (int(train[-1]) + 1) // 3)
    fixed_train = bk.detector_filter(tf.z[: int(train[-1]) + 1], aL, aS, None)
    ref_T = (float(fixed_train["level"][burn:].mean()), float(fixed_train["level"][burn:].std()),
             float(fixed_train["shape"][burn:].mean()), float(fixed_train["shape"][burn:].std()))

    def spec(name):
        if name == "fixed":
            return None
        d = det_spec(name, p)
        d.update(calib="ref", ref=ref_T) if d["calib"] == "T" else d.update(calib="rank")
        return d

    def forward(cov_rows, rows):                               # the alignment of fold 0 applied to changed rows
        a = tf.a[tf.pos[rows]]
        z = a @ cov_rows @ np.swapaxes(a, -1, -2)
        z = 0.5 * (z + np.swapaxes(z, -1, -2))
        if tf.power is not None:
            w, q = np.linalg.eigh(z)
            z = (q * (w ** tf.power[tf.pos[rows]][:, None])[:, None, :]) @ np.swapaxes(q, -1, -2)
            z = 0.5 * (z + np.swapaxes(z, -1, -2))
        return z

    assert np.allclose(forward(data.cov[:50], np.arange(50)), tf.z[:50], rtol=1e-8, atol=1e-12)

    def run(z, name):
        r = bk.detector_filter(z, aL, aS, spec(name), slot=data.slot[: len(z)])
        kappa = rb.online_mean(np.exp(r["ell"]).mean(-1), hl * p)
        return rb.stein_from_ell(r["ell"], kappa), np.array([t for t, _, _ in r["alarms"]], int)

    maps, info = april_maps(data)
    p0 = int(data.idx[0])
    span5, span20 = C.POST_DAYS * p, C.STUDY_DAYS * p
    base = {name: run(tf.z, name) for name in INJECT_FILTERS}                # the unchanged series
    out = {"config": config, "per_day": p, "window_minutes": data.window, "member": par["member"], "kappa_half_life_days": hl, "sizes": info,
           "h": {n: det_spec(n, p)["h"] for n in INJECT_FILTERS if n != "fixed"}, "kinds": {}, "false_alarm_5d": {}}
    rows_s = [p0 + d * p for d in INJECT_DAYS]
    for name in INJECT_FILTERS[1:]:
        al = base[name][1]
        out["false_alarm_5d"][name] = float(np.mean([((al >= s) & (al < s + span5)).any() for s in rows_s]))
    lf0 = base["fixed"][0]                                         # the fixed filter at the same rows without a break
    out["fixed_no_break"] = {k: float(np.mean([lf0[s + a * p: s + b * p].mean() / lf0[s - span20:s].mean() - 1 for s in rows_s]))
                             for k, (a, b) in {"d0": (0, 1), "d1-4": (1, 5), "d5-19": (5, 20)}.items()}
    for kind, cmat in maps.items():
        rec = {name: {"delay": [], "loss5": [], "loss20": []} for name in INJECT_FILTERS}
        fixed_rel = {"d0": [], "d1-4": [], "d5-19": []}
        for s in rows_s:
            end = min(s + span20, data.T)
            rows = np.arange(s, end)
            z = tf.z[:end].copy()
            z[s:end] = forward(cmat @ data.cov[s:end] @ cmat.T, rows)
            lf, _ = run(z, "fixed")
            pre = lf[s - span20:s].mean()
            for k, (a, b) in {"d0": (0, 1), "d1-4": (1, 5), "d5-19": (5, 20)}.items():
                fixed_rel[k].append(float(lf[s + a * p: s + b * p].mean() / pre - 1))
            rec["fixed"]["loss5"].append(float(lf[s:s + span5].sum()))
            rec["fixed"]["loss20"].append(float(lf[s:end].sum()))
            for name in INJECT_FILTERS[1:]:
                lv, al = run(z, name)
                first = al[al >= s]
                rec[name]["delay"].append(int(first[0] - s + 1) if len(first) else None)
                rec[name]["loss5"].append(float(lv[s:s + span5].sum()))
                rec[name]["loss20"].append(float(lv[s:end].sum()))
        res = {"fixed_after_break": {k: float(np.mean(v)) for k, v in fixed_rel.items()}}
        for name in INJECT_FILTERS[1:]:
            dl = [d for d in rec[name]["delay"] if d is not None]
            res[name] = {"detected_20d": len(dl) / len(rows_s), "detected_5d": float(np.mean([d is not None and d <= span5 for d in rec[name]["delay"]])),
                         "detected_1d": float(np.mean([d is not None and d <= p for d in rec[name]["delay"]])),
                         "delay_windows_median": float(np.median(dl)) if dl else None, "delay_minutes_median": float(np.median(dl) * data.window) if dl else None,
                         "delay_windows_max": int(max(dl)) if dl else None,
                         "loss5_vs_fixed": float(np.sum(rec[name]["loss5"]) / np.sum(rec["fixed"]["loss5"]) - 1),
                         "loss20_vs_fixed": float(np.sum(rec[name]["loss20"]) / np.sum(rec["fixed"]["loss20"]) - 1)}
        out["kinds"][kind] = res
    out["seconds"] = round(time.time() - t0, 1)
    C.write_json(OUT / f"inject_{config}.json", out)
    k = out["kinds"]["april"]
    print(f"inject {config}: {out['seconds']}s  april: fixed d0 {100 * k['fixed_after_break']['d0']:+.0f}% d1-4 {100 * k['fixed_after_break']['d1-4']:+.0f}%  "
          f"gain_R delay {k['gain_R']['delay_windows_median']} loss5 {100 * k['gain_R']['loss5_vs_fixed']:+.1f}%  "
          f"restart_T delay {k['restart_T']['delay_windows_median']} loss5 {100 * k['restart_T']['loss5_vs_fixed']:+.1f}%", flush=True)


# ---------------------------------------------------------------------------------------------- tables

def write_tables() -> None:
    res = [json.loads((OUT / f"{c}.json").read_text()) for c in C.DEV if (OUT / f"{c}.json").exists()]
    inj = [json.loads((OUT / f"inject_{c}.json").read_text()) for c in C.DEV if (OUT / f"inject_{c}.json").exists()]
    f = lambda x, d=2: "" if x is None else f"{100 * x:+.{d}f}%"  # noqa: E731
    L = ["# A feasible detector against the fixed filter (A5, part 5)", "", "Written by experiments/r3_brk_detect.py; definitions in its docstring. "
         "Stein loss on the test span 2025-08-27 to 2026-10-30, 15 folds. Negative = the detector variant has the lower loss.", ""]
    if res:
        L += ["## 1. Loss relative to the fixed filter, all twelve variants", "", "| series | fixed loss | " + " | ".join(VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
        for r in res:
            L.append(f"| {r['config']} | {r['loss']['fixed']:.4f} | " + " | ".join(f(r["vs_fixed"][v]["rel"]) for v in VARIANTS) + " |")
        L.append("| mean | | " + " | ".join(f(float(np.mean([r["vs_fixed"][v]["rel"] for r in res]))) for v in VARIANTS) + " |")
        L.append(f"| series won (of {len(res)}) | | " + " | ".join(str(sum(r["vs_fixed"][v]["rel"] < 0 for r in res)) for v in VARIANTS) + " |")
        L.append("| DM p < 0.05: better / worse | | " + " | ".join(
            f"{sum(r['vs_fixed'][v]['p'] < 0.05 and r['vs_fixed'][v]['dm'] < 0 for r in res)} / {sum(r['vs_fixed'][v]['p'] < 0.05 and r['vs_fixed'][v]['dm'] > 0 for r in res)}"
            for v in VARIANTS) + " |")
        pl = {v: pooled(np.array([r["fold_rel"][v] for r in res])) for v in VARIANTS}
        L.append("| pooled over series and folds [95%] | | " + " | ".join(f"{f(pl[v]['mean'])} [{f(pl[v]['lo'])}, {f(pl[v]['hi'])}]" for v in VARIANTS) + " |")
        L += ["", "The fixed filter reproduces the stored `ls` of the robust idea: largest relative difference of a per-window loss " +
              ", ".join(f"{r['config']} {r.get('fixed_vs_stored_ls_max_rel_diff', float('nan')):.1e}" for r in res) + ".", ""]
        L += ["## 2. By fold and Diebold-Mariano", "", "Cells: folds won of 15; DM statistic (p); 95% block-bootstrap interval of the relative loss.", "",
              "| series | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        for r in res:
            L.append(f"| {r['config']} | " + " | ".join(f"{r['vs_fixed'][v]['wins']}/{r['vs_fixed'][v]['folds']}; {r['vs_fixed'][v]['dm']:+.2f} ({r['vs_fixed'][v]['p']:.3f}); "
                                                         f"[{f(r['vs_fixed'][v]['lo'])}, {f(r['vs_fixed'][v]['hi'])}]" for v in VARIANTS) + " |")
        L += ["", "## 3. Alarms in the test span and the delay from the start of the CUSUM run to the alarm", "",
              "Cells: alarms (level up / level down / shape); median delay in windows = minutes of trading; share of the test rows whose update used changed gains.", "",
              "| series | window (min) | " + " | ".join(VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
        for r in res:
            cells = []
            for v in VARIANTS:
                a = r["alarms"][v]
                dly = "" if a["delay_windows_median"] is None else f"{a['delay_windows_median']:g} w = {a['delay_windows_median'] * r['window_minutes']:.0f} min"
                cells.append(f"{a['n']} ({a['by_stream']['level_up']} / {a['by_stream']['level_down']} / {a['by_stream']['shape']}); {dly}; {100 * a['boost_share']:.1f}%")
            L.append(f"| {r['config']} | {r['window_minutes']:g} | " + " | ".join(cells) + " |")
        L.append("")
    if inj:
        L += ["## 4. A break of known time put into the data (fold 0 filter, 12 times per series)", "",
              "Size of the dated breaks: level (log) and correlation distance of the mean daily matrix of the 20 days from the date against the 20 days before; "
              "in brackets the share of all other dates with a smaller value. Fitted gains of the fold 0 filter (level, shape): " +
              ", ".join(f"{r['config']} {r['member']['aL']:g}, {r['member']['aS']:g}" for r in inj) + ".", "",
              "| series | 2025-04-03 level | correlation | 2025-10-02 level | correlation | 2026-03-06 level | correlation | median of all dates: abs level | correlation |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in inj:
            s = r["sizes"]
            L.append(f"| {r['config']} | {s['april_level']:+.2f} ({100 * s['april_level_pct']:.0f}%) | {s['april_corr']:.2f} ({100 * s['april_corr_pct']:.0f}%) | "
                     f"{s['break1']['level']:+.2f} ({100 * s['break1']['level_pct']:.0f}%) | {s['break1']['corr']:.2f} ({100 * s['break1']['corr_pct']:.0f}%) | "
                     f"{s['break2']['level']:+.2f} ({100 * s['break2']['level_pct']:.0f}%) | {s['break2']['corr']:.2f} ({100 * s['break2']['corr_pct']:.0f}%) | "
                     f"{s['median_abs_level']:.2f} | {s['median_corr']:.2f} |")
        for kind, label in (("april", "the 2025-04-03 break again (level, variances and correlations)"), ("april_corr", "its correlation part only"), ("level2", "the level doubled")):
            L += ["", f"### injected: {label}", "", "| series | window (min) | fixed filter after the break: d0 / d1-4 / d5-19 vs the 20 days before (the same rows without a break) | " +
                  " | ".join(f"{n}: delay (windows = minutes), detected in 1 d / 5 d, loss 5 d / 20 d vs fixed" for n in INJECT_FILTERS[1:]) + " | false alarms in 5 d (gain_R / gain_T) |",
                  "|---|---|---|" + "---|" * len(INJECT_FILTERS[1:]) + "---|"]
            for r in inj:
                k = r["kinds"][kind]
                cells = []
                for n in INJECT_FILTERS[1:]:
                    x = k[n]
                    dly = "none" if x["delay_windows_median"] is None else f"{x['delay_windows_median']:g} = {x['delay_minutes_median']:.0f} min"
                    cells.append(f"{dly}; {100 * x['detected_1d']:.0f}% / {100 * x['detected_5d']:.0f}%; {f(x['loss5_vs_fixed'], 1)} / {f(x['loss20_vs_fixed'], 1)}")
                fa = r["false_alarm_5d"]
                nb = r["fixed_no_break"]
                L.append(f"| {r['config']} | {r['window_minutes']:g} | {f(k['fixed_after_break']['d0'], 0)} / {f(k['fixed_after_break']['d1-4'], 0)} / {f(k['fixed_after_break']['d5-19'], 0)} "
                         f"({f(nb['d0'], 0)} / {f(nb['d1-4'], 0)} / {f(nb['d5-19'], 0)}) | " +
                         " | ".join(cells) + f" | {100 * fa['gain_R']:.0f}% / {100 * fa['gain_T']:.0f}% |")
    (OUT / "DETECT.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'DETECT.md'}")


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=C.DEV)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--skip-inject", action="store_true")
    ap.add_argument("--skip-folds", action="store_true")
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    for c in args.configs:
        C.check_name(c)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = min(args.jobs, 6)
    if not args.tables_only:
        if not args.skip_folds:
            for c in args.configs:
                run_config(c, jobs)
        if not args.skip_inject:
            Parallel(n_jobs=jobs)(delayed(inject_config)(c) for c in args.configs)
    write_tables()


if __name__ == "__main__":
    main()
