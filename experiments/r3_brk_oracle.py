"""r3_brk_oracle: how much a forecaster that knows the time of every event could gain (A5, part 4).

    py -m experiments.r3_brk_oracle [--configs <dev names>] [--jobs 6]

The oracle (spdcov.breaks.oracle_losses) is told the onset of every event. From the row after the onset it blends
the reference forecast with the mean of the measurements made since the onset (whitened by the reference), with
weight j / (j + c) after j measurements; after `H` trading days it is the reference again. Kinds: the arithmetic
mean, the log (Frechet) mean, the level only. c in {0, 0.5, 1, 2, 4, 8, 16, 32, 64, inf}; c = inf is the reference.
The kind and c are chosen afterwards to minimise the loss in the post-event rows: once per series (`series`), and
once per event (`event`, the extreme best case). 30 settings per reference, all computed, the best reported.

    references   fin_riem_ar_xs, base_har_wins99, base_ewma, and `bestF`: the stored forecast with the lowest
                 test loss of the series (old lists and the Stein idea; the eigen-frame and robust ideas store
                 losses only, so the oracle cannot be applied to them)
    event sets   A (events of fin_riem_ar_xs), B (events of base_ewma), C (the two known dates), episodes of all
                 types (experiments.r3_brk_study.event_sets)
    H            5 trading days (the post-event windows of the definition) and 20
    placebo      the same oracle and the same choice afterwards at as many random rows as the series has episodes
                 in set A and in set B (50 draws, seed 0, at least H days apart): what the choice of c finds when the
                 times carry no information

Reported: the oracle against its reference and against the best stored model (lowest loss on the whole test span,
any idea), inside the post-event rows and over the whole test span.
Outputs: results/r3_breaks/oracle/<config>.json, ORACLE.md.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from experiments import r3_brk_common as C
from experiments.r3_brk_study import SETS, event_sets
from spdcov import breaks as bk

OUT = C.OUT / "oracle"
REFS = ("fin_riem_ar_xs", "base_har_wins99", "base_ewma")
HS = (5, 20)
PLACEBO_DRAWS = 50


def best_forecast(data: C.Data, losses: dict) -> str:
    """The stored forecast (a file with the matrices) with the lowest test loss."""
    cands = [m for m in losses if ":" not in m or m.startswith("stein:")]
    for m in sorted(cands, key=lambda m: losses[m].mean()):
        if load(data, m) is not None:
            return m
    raise RuntimeError("no stored forecast")


def load(data: C.Data, model: str):
    if model.startswith("stein:"):
        return C.load_forecast(data.name, model[6:], data.idx, C.R3_STEIN)
    return C.load_forecast(data.name, model, data.idx)


def summarize(runs: dict, total_ref: float) -> dict:
    """runs: kind -> oracle_losses output (same onsets). Best setting per series and per event."""
    any_run = next(iter(runs.values()))
    mask, ep = any_run["mask"], any_run["episode"]
    ref_in = float(any_run["ref"][mask].sum())
    table = {k: r["loss"][:, mask].sum(1) for k, r in runs.items()}                 # kind -> (C,)
    kind = min(table, key=lambda k: table[k].min())
    ci = int(np.argmin(table[kind]))
    series_in = float(table[kind][ci])
    n_ep = int(ep.max()) + 1 if mask.any() else 0
    event_in = 0.0
    for e in range(n_ep):
        rows = ep == e
        event_in += min(float(r["loss"][:, rows].sum(1).min()) for r in runs.values())
    by_kind = {k: {"c": float(bk.ORACLE_CS[int(np.argmin(v))]), "gain_inside": float(1 - v.min() / ref_in) if ref_in else 0.0} for k, v in table.items()}
    return {"episodes": n_ep, "window_share": float(mask.mean()), "ref_inside": ref_in, "ref_total": total_ref,
            "series": {"kind": kind, "c": float(bk.ORACLE_CS[ci]), "inside": series_in, "gain_inside": float(1 - series_in / ref_in) if ref_in else 0.0,
                       "gain_total": float((ref_in - series_in) / total_ref)},
            "event": {"inside": event_in, "gain_inside": float(1 - event_in / ref_in) if ref_in else 0.0, "gain_total": float((ref_in - event_in) / total_ref)},
            "by_kind": by_kind, "c0_arith_gain_inside": float(1 - table["arith"][0] / ref_in) if ref_in else 0.0}


def run_config(config: str) -> dict:
    t0 = time.time()
    data = C.Data(config)
    losses = C.all_losses(data)
    sets = event_sets(data)
    s = data.cov[data.idx]
    p = data.per_day
    best_any = min(losses, key=lambda m: losses[m].mean())
    refs = list(REFS) + [best_forecast(data, losses)]
    res = {"config": config, "per_day": p, "n_test": len(data.idx), "best_model": best_any, "best_forecast": refs[-1], "refs": {}, "placebo": {}}
    rng = np.random.default_rng(C.SEED)
    for ri, ref in enumerate(refs):
        f = load(data, ref)
        name = "bestF" if ri == len(REFS) else ref
        out = {"model": ref, "sets": {}}
        for sname in SETS:
            onsets = [o for o, _ in sets[sname]["any"]]
            for H in HS:
                runs = {k: bk.oracle_losses(f, s, onsets, H * p, kind=k) for k in bk.ORACLE_KINDS}
                mask = runs["arith"]["mask"]
                ref_loss = runs["arith"]["ref"]
                assert np.allclose(ref_loss, losses[ref], rtol=1e-6, atol=1e-8), (config, ref, float(np.abs(ref_loss - losses[ref]).max()))
                sm = summarize(runs, float(ref_loss.sum()))
                # against the best stored model (any idea) on the same rows and on the whole span
                bi = float(losses[best_any][mask].sum())
                bt = float(losses[best_any].sum())
                for key in ("series", "event"):
                    sm[key]["vs_best_inside"] = float(sm[key]["inside"] / bi - 1) if bi else 0.0
                    sm[key]["vs_best_total"] = float((sm["ref_total"] - sm["ref_inside"] + sm[key]["inside"]) / bt - 1)
                sm["ref_vs_best_inside"] = float(sm["ref_inside"] / bi - 1) if bi else 0.0
                sm["ref_vs_best_total"] = float(sm["ref_total"] / bt - 1)
                out["sets"][f"{sname}|{H}"] = sm
        res["refs"][name] = out
        if name == "fin_riem_ar_xs":                                 # placebo: random onsets
            for sname in ("A", "B"):
                k = len(sets[sname]["any"])
                H = C.POST_DAYS * p
                gi, gt, ge = [], [], []
                for _ in range(PLACEBO_DRAWS):
                    on = []
                    for _try in range(10000):
                        if len(on) == k:
                            break
                        o = int(rng.integers(0, len(s) - H))
                        if all(abs(o - x) >= H for x in on):
                            on.append(o)
                    runs = {kk: bk.oracle_losses(f, s, on, H, kind=kk) for kk in bk.ORACLE_KINDS}
                    sm = summarize(runs, float(runs["arith"]["ref"].sum()))
                    gi.append(sm["series"]["gain_inside"])
                    gt.append(sm["series"]["gain_total"])
                    ge.append(sm["event"]["gain_inside"])
                res["placebo"][sname] = {"episodes": k, "series_gain_inside": float(np.mean(gi)), "series_gain_inside_q": np.quantile(gi, [0.05, 0.95]).tolist(),
                                         "series_gain_total": float(np.mean(gt)), "event_gain_inside": float(np.mean(ge))}
    res["seconds"] = round(time.time() - t0, 1)
    C.write_json(OUT / f"{config}.json", res)
    a = res["refs"]["fin_riem_ar_xs"]["sets"]["A|5"]
    print(f"{config}: {res['seconds']}s  A|5 fin_riem_ar_xs: inside {100 * a['series']['gain_inside']:.1f}% total {100 * a['series']['gain_total']:.2f}% "
          f"(placebo inside {100 * res['placebo']['A']['series_gain_inside']:.1f}%)", flush=True)
    return res


def write_tables(res: list[dict]) -> None:
    f = lambda x, d=1: f"{100 * x:+.{d}f}%"  # noqa: E731
    L = ["# The oracle that knows the time of every event (A5, part 4)", "", "Written by experiments/r3_brk_oracle.py; definitions in its docstring. "
         "`gain inside`: 1 - oracle loss / reference loss in the post-event rows; `gain overall`: the same saving over the loss of the whole "
         "test span. `series`: kind and c chosen once per series afterwards; `event`: chosen per event afterwards. Positive = the oracle is "
         "better than its reference.", ""]
    for sname in SETS:
        for H in HS:
            key = f"{sname}|{H}"
            L += [f"## Set {sname} ({SETS[sname]}), oracle active for {H} trading days", ""]
            for ref in ("fin_riem_ar_xs", "bestF", "base_har_wins99", "base_ewma"):
                L += [f"### reference {ref}", "", "| series | reference model | episodes | rows | kind, c | gain inside (series) | gain overall (series) | "
                      "gain inside (event) | gain overall (event) | level only: gain inside | c = 0, arith: gain inside |", "|---|---|---|---|---|---|---|---|---|---|---|"]
                acc = []
                for r in res:
                    x = r["refs"][ref]["sets"][key]
                    L.append(f"| {r['config']} | {r['refs'][ref]['model']} | {x['episodes']} | {100 * x['window_share']:.1f}% | {x['series']['kind']}, {x['series']['c']:g} | "
                             f"{f(x['series']['gain_inside'])} | {f(x['series']['gain_total'], 2)} | {f(x['event']['gain_inside'])} | {f(x['event']['gain_total'], 2)} | "
                             f"{f(x['by_kind']['level']['gain_inside'])} | {f(x['c0_arith_gain_inside'])} |")
                    acc.append([x["window_share"], x["series"]["gain_inside"], x["series"]["gain_total"], x["event"]["gain_inside"], x["event"]["gain_total"],
                                x["by_kind"]["level"]["gain_inside"], x["c0_arith_gain_inside"]])
                a = np.mean(acc, 0)
                L += [f"| mean | | | {100 * a[0]:.1f}% | | {f(a[1])} | {f(a[2], 2)} | {f(a[3])} | {f(a[4], 2)} | {f(a[5])} | {f(a[6])} |", ""]
    L += ["## The oracle against the best stored model", "", "Loss of the oracle (kind and c per series) relative to the best stored model of the series "
          "(lowest loss on the whole test span, any idea), inside the post-event rows and over the whole span; `ref`: the reference without the "
          "oracle on the same rows. Negative = better than the best stored model.", ""]
    for sname in SETS:
        key = f"{sname}|{C.POST_DAYS}"
        L += [f"### set {sname}, {C.POST_DAYS} days", "", "| series | best stored model | fin_riem_ar_xs inside: ref | oracle | whole span: ref | oracle | "
              "bestF model | inside: ref | oracle | whole span: ref | oracle |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        acc = []
        for r in res:
            a, b = r["refs"]["fin_riem_ar_xs"]["sets"][key], r["refs"]["bestF"]["sets"][key]
            row = [a["ref_vs_best_inside"], a["series"]["vs_best_inside"], a["ref_vs_best_total"], a["series"]["vs_best_total"],
                   b["ref_vs_best_inside"], b["series"]["vs_best_inside"], b["ref_vs_best_total"], b["series"]["vs_best_total"]]
            acc.append(row)
            L.append(f"| {r['config']} | {r['best_model']} | " + " | ".join(f(v, 2) for v in row[:4]) + f" | {r['best_forecast']} | " + " | ".join(f(v, 2) for v in row[4:]) + " |")
        a = np.mean(acc, 0)
        L += ["| mean | | " + " | ".join(f(v, 2) for v in a[:4]) + " | | " + " | ".join(f(v, 2) for v in a[4:]) + " |", ""]
    L += ["## Placebo: the same oracle at random times (reference fin_riem_ar_xs, 5 days, 50 draws)", "",
          "| series | episodes as set A | gain inside (series) [5%, 95%] | gain overall | gain inside (event) | episodes as set B | gain inside (series) [5%, 95%] | "
          "gain overall | gain inside (event) |", "|---|---|---|---|---|---|---|---|---|"]
    acc = []
    for r in res:
        cells, row = [], []
        for sname in ("A", "B"):
            x = r["placebo"][sname]
            cells += [str(x["episodes"]), f"{f(x['series_gain_inside'])} [{f(x['series_gain_inside_q'][0])}, {f(x['series_gain_inside_q'][1])}]",
                      f(x["series_gain_total"], 2), f(x["event_gain_inside"])]
            row += [x["series_gain_inside"], x["series_gain_total"], x["event_gain_inside"]]
        acc.append(row)
        L.append(f"| {r['config']} | " + " | ".join(cells) + " |")
    a = np.mean(acc, 0)
    L.append(f"| mean | | {f(a[0])} | {f(a[1], 2)} | {f(a[2])} | | {f(a[3])} | {f(a[4], 2)} | {f(a[5])} |")
    (OUT / "ORACLE.md").write_text("\n".join(L) + "\n")


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=C.DEV)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    for c in args.configs:
        C.check_name(c)
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.tables_only:
        Parallel(n_jobs=min(args.jobs, 6))(delayed(run_config)(c) for c in args.configs)
    res = [json.loads((OUT / f"{c}.json").read_text()) for c in C.DEV if (OUT / f"{c}.json").exists()]
    write_tables(res)
    print(f"wrote {OUT / 'ORACLE.md'}")


if __name__ == "__main__":
    main()
