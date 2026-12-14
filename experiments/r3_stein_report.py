"""Tables for the Stein-fit idea from saved forecasts (development names, or the holdout names after the one
validation run): the mean Stein loss of every model, each variant against each reference with the 95% block-bootstrap
interval of the ratio, the Diebold-Mariano statistic, folds won, and the pooled fold-level difference (defined as in
experiments/r3_test_score.py; see pooled_safe).

    py -m experiments.r3_stein_report --set dev|hold [--variants a b ...] [--against ref ...] [--tag name] [--loss qlike]

Writes results/r3_stein/report_<tag>.md and .json. Reads forecasts only; it never fits anything.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import r3_stein_common as c

ALL_REFS = ("fin_riem_ar", "fin_le_ar", "fin_riem_ar_xs", "base_har_arith", "base_har_wins99", "base_har_geocorr", "base_ewma")


def pooled_safe(scores, a, b, loss):
    """Pooled fold-level relative difference as in experiments/r3_test_score.py and r3_avg_dev.py: per series and fold
    (mean loss of A in the fold - mean loss of B in the fold) / mean loss of B over the series
    (r3_rob_common.fold_rel); mean over folds, then over series; 95% percentile interval from 5000 resamples of the
    folds, jointly for the series that share a fold calendar (r3_test_score.pooled_by_calendar, seed 0)."""
    from experiments.r3_rob_common import fold_rel
    from experiments.r3_test_score import pooled_by_calendar
    use = [sc for sc in scores if a in sc["per"] and b in sc["per"]]
    if not use:
        return None
    rel = [fold_rel(sc["per"][a][loss], sc["per"][b][loss], sc["fold_pos"]) for sc in use]
    keys = {}
    cal = [keys.setdefault(tuple((str(sc["dates"][p[0]]), str(sc["dates"][p[-1]])) for p in sc["fold_pos"]), len(keys)) for sc in use]
    out = pooled_by_calendar(rel, cal)
    wins = sum(sc["per"][a][loss].mean() < sc["per"][b][loss].mean() for sc in use)
    ratio = [np.array([sc["per"][a][loss][p].mean() < sc["per"][b][loss][p].mean() for p in sc["fold_pos"]]) for sc in use]
    return {"mean_rel": out["mean"], "lo": out["lo"], "hi": out["hi"], "series_better": int(wins), "n_series": len(use),
            "folds_better": int(sum(x.sum() for x in ratio)), "n_folds": int(sum(len(x) for x in ratio)), "calendars": len(keys)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("dev", "hold"), default="dev")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--against", nargs="*", default=["fin_riem_ar", "fin_riem_ar_xs", "base_har_arith", "base_har_wins99", "base_har_geocorr"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--loss", default="qlike")
    ap.add_argument("--drop-dates", nargs="*", default=[], help="leave the test windows of these days (YYYY-MM-DD) out of the scores")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    configs = args.configs or list(c.DEV if args.set == "dev" else c.HOLD)
    for config in configs:
        c.guard(config)
    tag = args.tag or args.set
    scores = [c.score_config(config, args.variants, ALL_REFS, drop_dates=tuple(args.drop_dates)) for config in configs]
    models = [m for m in dict.fromkeys(list(ALL_REFS) + (args.variants or sorted({m for sc in scores for m in sc["per"]})))
              if any(m in sc["per"] for sc in scores)]
    lines, js = [], {"loss": args.loss, "configs": configs, "drop_dates": list(args.drop_dates), "mean": {}, "compare": {}, "pooled": {}}
    if args.drop_dates:
        lines.append(f"Test windows of {', '.join(args.drop_dates)} left out of every score below.\n")
    lines.append(f"## Mean {'Stein' if args.loss == 'qlike' else args.loss} loss ({tag})\n")
    lines.append("| model | " + " | ".join(configs) + " |")
    lines.append("|---|" + "---|" * len(configs))
    for m in models:
        vals = [sc["per"][m][args.loss].mean() if m in sc["per"] else np.nan for sc in scores]
        js["mean"][m] = [float(v) for v in vals]
        lines.append(f"| {m} | " + " | ".join("" if np.isnan(v) else f"{v:.4g}" for v in vals) + " |")
    for b in args.against:
        lines.append(f"\n## Against {b}: loss ratio - 1 in %, 95% block-bootstrap interval, Diebold-Mariano t, folds won ({tag})\n")
        lines.append("| model | " + " | ".join(configs) + " | pooled over folds | series better |")
        lines.append("|---|" + "---|" * (len(configs) + 2))
        for m in models:
            if m == b:
                continue
            cells = []
            for sc in scores:
                if m in sc["per"] and b in sc["per"]:
                    r = c.compare(sc, m, b, args.loss)
                    js["compare"][f"{m}|{b}|{sc['config']}"] = r
                    cells.append(f"{c.fmt(r)} t={r['dm']:+.1f} {r['folds']}/{r['n_folds']}")
                else:
                    cells.append("")
            p = pooled_safe(scores, m, b, args.loss)
            js["pooled"][f"{m}|{b}"] = p
            lines.append(f"| {m} | " + " | ".join(cells) + (f" | {100 * p['mean_rel']:+.1f}% [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}] "
                         f"({p['folds_better']}/{p['n_folds']} folds) | {p['series_better']}/{p['n_series']} |" if p else " | | |"))
    text = "\n".join(lines) + "\n"
    c.OUT.mkdir(parents=True, exist_ok=True)
    (c.OUT / f"report_{tag}.md").write_text(text)
    (c.OUT / f"report_{tag}.json").write_text(json.dumps(js, indent=1))
    if not args.quiet:
        print(text)
    else:
        show(js, args.against)


def show(js: dict, against) -> None:
    """A compact view: mean losses by configuration and the pooled comparisons."""
    print(" " * 20 + " ".join(f"{x[-9:]:>9s}" for x in js["configs"]))
    for m, v in js["mean"].items():
        print(f"{m:20s}" + " ".join(f"{x:9.4f}" for x in v))
    for b in against:
        print("--- pooled against", b)
        for k, p in js["pooled"].items():
            m, bb = k.split("|")
            if bb == b and p:
                print(f"{m:20s} {100 * p['mean_rel']:+6.1f}% [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}] folds {p['folds_better']}/{p['n_folds']} "
                      f"series {p['series_better']}/{p['n_series']}")


if __name__ == "__main__":
    main()
