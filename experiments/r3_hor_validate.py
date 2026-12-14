"""r3_hor_validate: the one validation run of amendment A11 (longer horizons).

    py -m experiments.r3_hor_validate --rule            writes results/r3_horizon/validation/RULE.md (once, before the run)
    py -m experiments.r3_hor_validate --run [--jobs 8]  the run: forecasts, scores, the rule applied (once)

Validation names only (`hold_tick_daily`, `hold_daily`, `hold_tick_daily@six`; 2022-24). Four candidates, the
benchmarks and the two trivial references are written and scored with experiments/r3_hor_score.py. `--run` is refused
without RULE.md and refused when RUN.json exists (the marker is written before anything is loaded).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from experiments import r3_hor_final as fin
from experiments import r3_hor_score as sc
from spdcov import horizon as hz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "r3_horizon" / "validation"
NAMES = ("hold_tick_daily", "hold_daily", "hold_tick_daily@six")
CANDIDATES = ("bank", "rev_le_tr", "faj", "faj_rev")
FAMILY = {"bank": "bank", "rev_le_tr": "reversion", "faj": "frame", "faj_rev": "frame"}
TIE = 0.005

RULE = f"""# Selection rule for the validation run of amendment A11 (written before the run)

Development (tick_daily, v2_daily, tick_daily@six; 25 variants, results/r3_horizon/dev/scores_run2) is closed.

**Run.** One run on {', '.join(NAMES)} (2022-24), horizons 1, 5 and 20 days, of four candidates,

- `bank`       seven geodesic filter speeds combined for the h-day target (best pooled Stein loss on development at
               every horizon: -10.1%, -11.2%, -15.5% against `ewma` at 1, 5, 20 days),
- `rev_le_tr`  the log-Euclidean smoothed matrix shrunk toward the long-run mean logarithm with a fitted weight and a
               scale factor, half-life chosen on all training origins (-8.4%, -8.7%, -15.2%),
- `faj`        the frame model's form: pooled HAR variances in the asset frame and in the joint-diagonaliser frame,
               correlations from the smoothed mean, averaged (-10.1%, -9.6%, -3.0%),
- `faj_rev`    the same with the smoothed matrix shrunk toward the long-run mean on a geodesic, weight fitted
               (-10.0%, -8.6%, -0.2%),

and of the benchmarks ({', '.join(hz.BENCHMARKS)}) and trivial references ({', '.join(hz.TRIVIAL)}), which are not
candidates. Code: spdcov/horizon.py as it stands; nothing is refitted or changed after the scores are seen. A crash
may be repaired and the same models rerun; that would be reported.

**Score of a candidate.** S = the mean over the three horizons of its pooled relative Stein loss against `ewma`
(the column `mean` of pooled.csv for loss `stein`, B = `ewma`: fold-level, averaged over the three validation
series). Lower is better.

**Final models (at most two, the same model at every horizon).**
1. `r3_hor_a` = the candidate with the lowest S. If `faj` and `faj_rev` are within {100 * TIE:.1f} percentage points of
   one another in S, `faj_rev` is dropped before this step (the simpler form is kept).
2. `r3_hor_b` = the candidate with the lowest S among those of another family than `r3_hor_a` (families: bank;
   reversion = rev_le_tr; frame = faj, faj_rev), if its S is below zero. Otherwise there is one final model.

**Readings fixed in advance (reported whatever they show).**
- The prediction written beforehand on correlations: for every model, the pooled correlation part against `ewma` at 5 and 20
  days (bound: no model better than -2% at 5 days, -3% at 20 days), and against `ewma_tr`.
- Reversion: `faj_rev` against `faj`, `rev_le_tr` against `ewma_le_tr`, `rev_ar` against `ewma` (same smoother, with
  and without shrinkage toward the long-run mean), for the Stein loss and its two parts.
- Intrinsic against classical: `ewma_le` and `ewma_fr` against `ewma_k` (same scale factor, three means), `bank`
  against `har`, `drd_log` against `drd_tr`.
- The benchmarks and all four candidates are reported, selected or not.
"""


def apply_rule(pooled: pd.DataFrame) -> dict:
    p = pooled[(pooled["loss"] == "stein") & (pooled["B"] == "ewma") & pooled["A"].isin(CANDIDATES)]
    by_h = {m: {int(r.h): float(r["mean"]) for _, r in p[p["A"] == m].iterrows()} for m in CANDIDATES}
    s = {m: sum(v.values()) / len(v) for m, v in by_h.items()}
    pool = list(CANDIDATES)
    dropped = None
    if abs(s["faj"] - s["faj_rev"]) < TIE:
        pool.remove("faj_rev")
        dropped = "faj_rev"
    a = min(pool, key=lambda m: s[m])
    rest = [m for m in pool if FAMILY[m] != FAMILY[a]]
    b = min(rest, key=lambda m: s[m]) if rest else None
    if b is not None and not s[b] < 0:
        b = None
    return {"S": s, "by_horizon": by_h, "dropped_by_tie": dropped, "r3_hor_a": a, "r3_hor_b": b}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rule, marker = OUT / "RULE.md", OUT / "RUN.json"
    if args.rule:
        if rule.exists():
            raise SystemExit("RULE.md exists")
        rule.write_text(RULE + f"\nWritten {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}.\n")
        print(f"written {rule}")
        return
    if not args.run:
        raise SystemExit("--rule or --run")
    if not rule.exists():
        raise SystemExit("write the rule first (--rule)")
    if marker.exists():
        raise SystemExit("the validation run has been made (RUN.json exists)")
    marker.write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "names": NAMES, "candidates": CANDIDATES}, indent=1))
    t0 = time.time()
    models = {m: m for m in hz.TRIVIAL + hz.BENCHMARKS + CANDIDATES}
    res = fin.write_forecasts(list(NAMES), list(hz.HORIZONS), models, OUT / "forecasts", args.jobs)
    (OUT / "timing.json").write_text(json.dumps(res, indent=1))
    out = sc.run(list(NAMES), OUT / "scores", OUT / "forecasts")
    sel = apply_rule(out["pooled"])
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    L = ["# Validation: the rule applied (experiments/r3_hor_validate.py)", "",
         "Pooled relative Stein loss against `ewma` (fold-level, three validation series), by horizon, and the score S:", "",
         "| candidate | 1 day | 5 days | 20 days | S |", "|---|---|---|---|---|"]
    L += [f"| {m} | {sc.pct(sel['by_horizon'][m][1])} | {sc.pct(sel['by_horizon'][m][5])} | {sc.pct(sel['by_horizon'][m][20])} | {sc.pct(sel['S'][m], 2)} |" for m in CANDIDATES]
    L += ["", f"Dropped by the tie rule: {sel['dropped_by_tie'] or 'none'}.", f"`r3_hor_a` = `{sel['r3_hor_a']}`; `r3_hor_b` = " + (f"`{sel['r3_hor_b']}`" if sel["r3_hor_b"] else "none") + ".", ""]
    (OUT / "SELECTION.md").write_text("\n".join(L))
    marker.write_text(json.dumps({**json.loads(marker.read_text()), "finished": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "seconds": round(time.time() - t0)}, indent=1))
    print(f"validation run done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
