"""r3_brk_study: the loss of every stored model around the events (A5, part 3).

    py -m experiments.r3_brk_study [--configs <dev names>] [--refresh]

Reads the per-window Stein losses of the stored models (the old lists from results/forecasts, the round-three
development variants; experiments.r3_brk_common.all_losses) and the events of results/r3_breaks/events (the
definition was fixed before this script was first run: results/r3_breaks/EVENT_DEFINITION.md).

Event sets: A = events of fin_riem_ar_xs (running calibration), B = events of base_ewma, C = the open of the two
known break dates inside the test span (found with hindsight). Types: level_up, level_down, var, corr, and `any`
(episodes: events of all types whose onsets are fewer than 5 trading days apart, dated at the first onset).

For an event with onset s (a position in the test rows) and a model with per-window loss q:

    baseline      mean of q over the 20 trading days before s (windows s - 20 p .. s - 1, p = windows per day);
                  events with fewer than 5 days of test rows before them are left out
    day d         windows s + d p .. s + (d + 1) p - 1, d = -20 .. 19 (d = 0 starts at the onset)
    spans         d0 (day 0), d1-4, d5-19; `after alarm`: the 5 p windows after the alarm window (none of them
                  was used to define the event; the windows between onset and alarm were)
    relative      mean of q over the span / baseline - 1

Per series the relative values are averaged over its events; tables give the mean over the series (all, and by
sampling class). Recovery: the first day d >= 0 from which the three-day mean of the pooled relative profile is at
most +5%. Best model in a span: lowest mean loss over all windows of the span of all events of the series.

Post-event share: the windows of the first 5 days after the onsets of the episodes (`any`); share of the windows,
share of the model's total test loss in them, and the excess share: sum over those windows of (q - baseline of
their episode) / total test loss (the loss a model would save if it never did worse after an event than before).

Outputs in results/r3_breaks/study/: study.json, STUDY.md, profile_<set>.png, losses of the models in
results/r3_breaks/losses/.
"""
from __future__ import annotations

import argparse

import numpy as np

from experiments import r3_brk_common as C

OUT = C.OUT / "study"
TYPES = ("any", "level_up", "level_down", "var", "corr")
SPANS = {"d0": (0, 1), "d1-4": (1, 5), "d5-19": (5, 20)}
SETS = {"A": "events of fin_riem_ar_xs (running calibration)", "B": "events of base_ewma (running calibration)",
        "C": "known break dates 2025-10-02 and 2026-03-06 (hindsight)"}
MIN_BASE_DAYS = 5
RECOVER_TOL = 0.05
FORCED = ("rob:ls", "rob:mem", "rob:switch")
MAIN = ("base_ewma", "base_har_arith", "base_har_wins99", "base_dcc_wins99", "fin_riem_ar_xs", "fin_le_kf_xs")


def event_sets(data: C.Data) -> dict:
    """{set: {type: [(onset, alarm), ...]}} in positions of the test rows (onsets before the test are dropped)."""
    out = {}
    gap = C.EVENT["merge_days"] * data.per_day
    for name, ref in (("A", "fin_riem_ar_xs"), ("B", "base_ewma")):
        evs = [e for e in C.load_events(data.name, ref, "R") if e["onset"] >= 0]
        d = {t: [(e["onset"], e["alarm"]) for e in evs if e["type"] == t] for t in TYPES[1:]}
        d["any"] = [(e["onset"], e["alarm"]) for e in C.episodes(evs, gap)]
        out[name] = d
    p0 = int(data.idx[0])
    known = []
    for b in C.KNOWN_BREAKS:
        row = int(np.searchsorted(data.day, data.day_index(b)))
        if row - p0 >= 0 and row < data.idx[-1]:
            known.append((row - p0, row - p0))
    out["C"] = {"any": known}
    return out


def choose_models(losses: dict) -> dict:
    """Per idea of round three: the two variants stored for every series with the lowest mean (over the series) of
    loss / loss of fin_riem_ar_xs; plus the fixed robust variants named in FORCED. Chosen on the whole test span,
    which is hindsight; the study describes these models, it does not select among them."""
    picked = {}
    for idea in ("eig", "rob", "stein"):
        common = None
        for c, d in losses.items():
            names = {m for m in d if m.startswith(idea + ":")}
            common = names if common is None else common & names
        score = {m: float(np.mean([losses[c][m].mean() / losses[c]["fin_riem_ar_xs"].mean() for c in losses])) for m in (common or ())}
        picked[idea] = sorted(score, key=score.get)[:2]
        picked[idea + "_scores"] = {m: score[m] for m in picked[idea]}
        picked[idea + "_candidates"] = len(score)
    picked["forced"] = [m for m in FORCED if all(m in d for d in losses.values())]
    return picked


def profile(q: np.ndarray, events: list, p: int) -> dict | None:
    """Mean over the events of the relative loss by day (-20 .. 19), by window (-20 .. 20), by span."""
    n = len(q)
    days, wins, spans, n_ev = [], [], {k: [] for k in list(SPANS) + ["after_alarm"]}, 0
    sums = {k: [0.0, 0] for k in list(SPANS) + ["after_alarm"]}
    for s, a in events:
        lo = max(s - C.STUDY_DAYS * p, 0)
        if s - lo < MIN_BASE_DAYS * p:
            continue
        base = q[lo:s].mean()
        n_ev += 1
        d = np.full(2 * C.STUDY_DAYS, np.nan)
        for j, off in enumerate(range(-C.STUDY_DAYS, C.STUDY_DAYS)):
            x = q[max(s + off * p, 0): max(min(s + (off + 1) * p, n), 0)]
            if len(x):
                d[j] = x.mean() / base - 1.0
        days.append(d)
        w = np.full(41, np.nan)
        for j, off in enumerate(range(-20, 21)):
            if 0 <= s + off < n:
                w[j] = q[s + off] / base - 1.0
        wins.append(w)
        for k, (d0, d1) in SPANS.items():
            x = q[min(s + d0 * p, n): min(s + d1 * p, n)]
            if len(x):
                spans[k].append(x.mean() / base - 1.0)
                sums[k][0] += x.sum()
                sums[k][1] += len(x)
        x = q[min(a + 1, n): min(a + 1 + C.POST_DAYS * p, n)]
        if len(x):
            spans["after_alarm"].append(x.mean() / base - 1.0)
            sums["after_alarm"][0] += x.sum()
            sums["after_alarm"][1] += len(x)
    if not n_ev:
        return None
    return {"n_events": n_ev, "days": np.nanmean(np.array(days), 0), "windows": np.nanmean(np.array(wins), 0),
            "spans": {k: float(np.mean(v)) if v else np.nan for k, v in spans.items()},
            "span_mean_loss": {k: (v[0] / v[1] if v[1] else np.nan) for k, v in sums.items()}}


def post_share(q: np.ndarray, episodes: list, p: int, days: int) -> dict:
    n = len(q)
    mask = np.zeros(n, bool)
    excess = 0.0
    for s, _ in episodes:
        hi = min(s + days * p, n)
        lo = max(s - C.STUDY_DAYS * p, 0)
        base = q[lo:s].mean() if s - lo >= MIN_BASE_DAYS * p else q.mean()
        new = np.zeros(n, bool)
        new[s:hi] = True
        new &= ~mask
        excess += float((q[new] - base).sum())
        mask |= new
    return {"window_share": float(mask.mean()), "loss_share": float(q[mask].sum() / q.sum()), "excess_share": float(excess / q.sum()),
            "episodes": len(episodes)}


def run_config(config: str, refresh: bool) -> dict:
    data = C.Data(config)
    losses = C.all_losses(data, refresh)
    return {"config": config, "per_day": data.per_day, "n_test": len(data.idx), "losses": losses, "sets": event_sets(data), "group": C.group_of(config)}


def recovery(day_profile: np.ndarray) -> int | None:
    """First d >= 0 from which the mean of days d, d + 1, d + 2 is at most RECOVER_TOL above the baseline."""
    x = day_profile[C.STUDY_DAYS:]
    for d in range(len(x) - 2):
        if np.nanmean(x[d: d + 3]) <= RECOVER_TOL:
            return d
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=C.DEV)
    ap.add_argument("--refresh", action="store_true", help="recompute the cached per-window losses")
    args = ap.parse_args()
    for c in args.configs:
        C.check_name(c)
    runs = [run_config(c, args.refresh) for c in args.configs]
    losses = {r["config"]: r["losses"] for r in runs}
    picked = choose_models(losses)
    r3 = picked["eig"] + picked["rob"] + picked["stein"] + [m for m in picked["forced"] if m not in picked["rob"]]
    old = sorted({m for d in losses.values() for m in d if ":" not in m})
    models = old + r3
    everywhere = [m for m in models if all(m in d for d in losses.values())]

    prof = {}                                                 # set -> type -> model -> config -> profile
    for sname in SETS:
        prof[sname] = {}
        for t in TYPES:
            prof[sname][t] = {}
            for m in models:
                prof[sname][t][m] = {}
                for r in runs:
                    if m in r["losses"] and r["sets"][sname].get(t):
                        pr = profile(r["losses"][m], r["sets"][sname][t], r["per_day"])
                        if pr is not None:
                            prof[sname][t][m][r["config"]] = pr

    def pooled(sname, t, m, key, configs=None):
        """Mean over the series of the per-series value (key: a span name, 'days' or 'windows')."""
        d = prof[sname][t][m]
        vals = [(d[c]["spans"][key] if key in d[c]["spans"] else d[c][key]) for c in d if configs is None or c in configs]
        if not vals:
            return None
        return np.nanmean(np.array(vals, float), 0)

    share = {s: {r["config"]: {m: {str(dd): post_share(r["losses"][m], r["sets"][s]["any"], r["per_day"], dd) for dd in (C.POST_DAYS, C.STUDY_DAYS)}
                               for m in models if m in r["losses"]} for r in runs} for s in SETS}
    best_overall = {r["config"]: min((m for m in r["losses"] if m in models), key=lambda m: r["losses"][m].mean()) for r in runs}

    # ---- best model by span
    best = {}
    for sname in SETS:
        best[sname] = {}
        for span in list(SPANS) + ["after_alarm", "whole test"]:
            wins, ratio = {m: 0 for m in everywhere}, {m: [] for m in everywhere}
            n_series = 0
            for r in runs:
                c = r["config"]
                if span == "whole test":
                    val = {m: float(r["losses"][m].mean()) for m in everywhere}
                else:
                    if c not in prof[sname]["any"][everywhere[0]]:
                        continue
                    val = {m: prof[sname]["any"][m][c]["span_mean_loss"][span] for m in everywhere}
                if not np.isfinite(list(val.values())).all():
                    continue
                n_series += 1
                lo = min(val.values())
                wins[min(val, key=val.get)] += 1
                for m in everywhere:
                    ratio[m].append(val[m] / lo - 1.0)
            best[sname][span] = {"series": n_series, "wins": wins, "mean_excess_over_best": {m: float(np.mean(v)) if v else None for m, v in ratio.items()}}

    out = {"picked": picked, "models": models, "models_on_all_series": everywhere, "best_overall": best_overall, "share": share, "best": best,
           "events_per_series": {s: {r["config"]: {t: len(v) for t, v in r["sets"][s].items()} for r in runs} for s in SETS},
           "profiles": {s: {t: {m: {c: {"n_events": p["n_events"], "spans": p["spans"], "days": p["days"], "windows": p["windows"]}
                                    for c, p in d.items()} for m, d in dm.items()} for t, dm in dt.items()} for s, dt in prof.items()}}
    C.write_json(OUT / "study.json", out)

    # ---- tables
    f = lambda x: "" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}%"  # noqa: E731
    L = ["# Loss around the events (A5, part 3)", "", "Written by experiments/r3_brk_study.py; definitions in its docstring. Stein loss, test span "
         "2025-08-27 to 2026-10-30. Event sets: " + "; ".join(f"{k} = {v}" for k, v in SETS.items()) + ".", "",
         "Round-three variants included (the two per idea with the lowest mean loss relative to `fin_riem_ar_xs` among those stored for all "
         "eleven series, chosen on the whole test span; `rob:ls`, `rob:mem`, `rob:switch` always): " + ", ".join(f"`{m}`" for m in r3) + ".", "",
         "## 1. Episodes per series", "", "| series | " + " | ".join(f"{s}: episodes (lev+ / lev- / var / corr)" for s in ("A", "B")) + " | C |", "|---|---|---|---|"]
    for r in runs:
        cells = []
        for s in ("A", "B"):
            e = r["sets"][s]
            cells.append(f"{len(e['any'])} ({len(e['level_up'])} / {len(e['level_down'])} / {len(e['var'])} / {len(e['corr'])})")
        L.append(f"| {r['config']} | " + " | ".join(cells) + f" | {len(r['sets']['C']['any'])} |")
    L += ["", "## 2. Share of the test loss in the 5 trading days after the onsets", "",
          "`windows`: share of the test windows in those spans; `loss`: share of the model's total loss in them; `excess`: (loss in them "
          "minus the pre-event level of the same model) / total loss. Models: the best stored model of the series (lowest loss on the "
          "whole test span), `fin_riem_ar_xs`, `base_har_wins99`, `base_ewma`.", ""]
    for s in SETS:
        L += [f"### set {s}: {SETS[s]}", "", "| series | episodes | windows | best model | loss | excess | fin_riem_ar_xs loss | excess | base_har_wins99 loss | excess | "
              "base_ewma loss | excess |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        acc = {m: [] for m in ("best", "fin_riem_ar_xs", "base_har_wins99", "base_ewma")}
        wsh = []
        for r in runs:
            c = r["config"]
            sh = share[s][c]
            b = best_overall[c]
            x = sh[b][str(C.POST_DAYS)]
            cells = [str(x["episodes"]), f"{100 * x['window_share']:.1f}%", b, f"{100 * x['loss_share']:.1f}%", f(x["excess_share"])]
            acc["best"].append((x["loss_share"], x["excess_share"]))
            wsh.append(x["window_share"])
            for m in ("fin_riem_ar_xs", "base_har_wins99", "base_ewma"):
                y = sh[m][str(C.POST_DAYS)]
                cells += [f"{100 * y['loss_share']:.1f}%", f(y["excess_share"])]
                acc[m].append((y["loss_share"], y["excess_share"]))
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append(f"| mean | | {100 * np.mean(wsh):.1f}% | | " + " | ".join(f"{100 * np.mean([a for a, _ in acc[m]]):.1f}% | {f(np.mean([b for _, b in acc[m]]))}"
                                                                     for m in ("best", "fin_riem_ar_xs", "base_har_wins99", "base_ewma")) + " |")
        L.append("")
        L += [f"The same with 20 days after each onset (set {s}): mean over the series of windows / loss / excess for the best model: "
              f"{100 * np.mean([share[s][r['config']][best_overall[r['config']]][str(C.STUDY_DAYS)]['window_share'] for r in runs]):.1f}% / "
              f"{100 * np.mean([share[s][r['config']][best_overall[r['config']]][str(C.STUDY_DAYS)]['loss_share'] for r in runs]):.1f}% / "
              f"{f(np.mean([share[s][r['config']][best_overall[r['config']]][str(C.STUDY_DAYS)]['excess_share'] for r in runs]))}.", ""]
    L += ["## 3. Loss after the events relative to the model's own level in the 20 days before", "",
          "Mean over the series (of the mean over the events of a series). `rec`: recovery day of the pooled profile (first day from "
          "which the three-day mean is at most +5%; `-` = not within 17 days).", ""]
    for s in SETS:
        for t in (TYPES if s != "C" else ("any",)):
            n_ev = [sum(p["n_events"] for p in prof[s][t][m].values()) for m in ("fin_riem_ar_xs",)]
            L += [f"### set {s}, type {t} ({n_ev[0]} events with a baseline, {len(prof[s][t]['fin_riem_ar_xs'])} series)", "",
                  "| model | series | d0 | d1-4 | d5-19 | 5 days after the alarm | rec |", "|---|---|---|---|---|---|---|"]
            for m in models:
                if not prof[s][t][m]:
                    continue
                dp = pooled(s, t, m, "days")
                rec = recovery(dp)
                L.append(f"| {m} | {len(prof[s][t][m])} | " + " | ".join(f(float(pooled(s, t, m, k))) for k in ("d0", "d1-4", "d5-19", "after_alarm")) +
                         f" | {'-' if rec is None else rec} |")
            L.append("")
    L += ["## 4. The same by sampling class (type `any`; main models)", ""]
    for s in SETS:
        L += [f"### set {s}", "", "| class | model | series | d0 | d1-4 | d5-19 | 5 days after the alarm |", "|---|---|---|---|---|---|---|"]
        for g in C.GROUPS:
            cfgs = [r["config"] for r in runs if r["group"] == g]
            for m in [x for x in MAIN + tuple(r3) if x in models]:
                vals = [pooled(s, "any", m, k, cfgs) for k in ("d0", "d1-4", "d5-19", "after_alarm")]
                if vals[0] is None:
                    continue
                L.append(f"| {g} | {m} | {sum(c in prof[s]['any'][m] for c in cfgs)} | " + " | ".join(f(float(v)) for v in vals) + " |")
        L.append("")
    L += ["## 5. Which model is best after an event", "",
          "Models stored for all eleven series. `wins`: series in which the model has the lowest mean loss over the windows of the span "
          "(all episodes of set A or B; the two dates of set C); `gap`: mean over the series of its loss / the lowest loss of the span - 1.", ""]
    for s in SETS:
        spans = list(SPANS) + ["after_alarm", "whole test"]
        L += [f"### set {s}", "", "| model | " + " | ".join(f"{k}: wins, gap" for k in spans) + " |", "|---|" + "---|" * len(spans)]
        for m in sorted(everywhere, key=lambda m: best[s]["whole test"]["mean_excess_over_best"][m]):
            L.append(f"| {m} | " + " | ".join(f"{best[s][k]['wins'][m]}/{best[s][k]['series']}, {f(best[s][k]['mean_excess_over_best'][m])}" for k in spans) + " |")
        L.append("")
    L += ["## 6. Relative loss by window after the onset (set A, type any; mean over the series of each class)", "",
          "| class | model | " + " | ".join(f"w{w:+d}" for w in (-2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 16, 20)) + " |", "|---|---|" + "---|" * 12]
    for g in C.GROUPS:
        cfgs = [r["config"] for r in runs if r["group"] == g]
        for m in ("fin_riem_ar_xs", "base_har_wins99", "base_ewma", "rob:mem", "rob:switch"):
            if m not in models:
                continue
            w = pooled("A", "any", m, "windows", cfgs)
            if w is None:
                continue
            L.append(f"| {g} | {m} | " + " | ".join(f(float(w[20 + k])) for k in (-2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 16, 20)) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STUDY.md").write_text("\n".join(L) + "\n")

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [m for m in ("base_ewma", "base_har_arith", "base_har_wins99", "fin_riem_ar_xs", "fin_le_kf_xs", "rob:mem", "rob:switch") + tuple(picked["eig"][:1]) if m in models]
    for s in SETS:
        types = TYPES if s != "C" else ("any",)
        fig, axes = plt.subplots(1, len(types), figsize=(4.2 * len(types), 3.6), squeeze=False, sharey=True)
        for ax, t in zip(axes[0], types):
            for m in show:
                dp = pooled(s, t, m, "days")
                if dp is not None:
                    ax.plot(np.arange(-C.STUDY_DAYS, C.STUDY_DAYS), 100 * dp, label=m, lw=1.2)
            ax.axvline(0, color="k", lw=0.6)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title(f"set {s}, {t}", fontsize=9)
            ax.set_xlabel("trading days from the onset")
        axes[0][0].set_ylabel("Stein loss relative to the 20 days before (%)")
        axes[0][-1].legend(fontsize=6, loc="upper right")
        fig.tight_layout()
        fig.savefig(OUT / f"profile_{s}.png", dpi=150)
        plt.close(fig)
    print("\n".join(L[:60]))
    print(f"wrote {OUT / 'STUDY.md'}")


if __name__ == "__main__":
    main()
