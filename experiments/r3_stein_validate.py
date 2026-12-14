"""The one validation run of the Stein-fit idea (round three, idea 4) on the holdout names `hold_*`, `hold_tick_*`.

    py -m experiments.r3_stein_validate [--jobs 8]

It writes the selection rule to results/r3_stein/validation_rule.md before any holdout name is loaded, runs each
candidate once on the eleven names (forecasts in results/r3_stein/forecasts/<name>/) and writes
results/r3_stein/validation_done.json. It refuses to run a second time. The tables come from
`py -m experiments.r3_stein_report --set hold --tag hold`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import time

from experiments import r3_stein_common as c

CANDIDATES = ("staw99_frame_slot", "hyw99_frame_slot_v", "xs_hyw99_frame_slot_v")
ORDER = ("hold_daily", "hold_tick_daily", "hold_six35", "hold_tick_six35", "hold_half", "hold_tick_half", "hold_tick_six15", "hold_w70",
         "hold_tick_w70", "hold_tick_w35", "hold_tick_w15")

RULE = """# Selection rule of idea 4 (written before the validation run; {when} UTC)

Candidates, three of the four allowed, each run once on the eleven validation names by experiments/r3_stein_validate.py:

- P1 `staw99_frame_slot` (plain): lag coefficients fitted by Stein loss, anchored at the least-squares solution, with the
  per-slot scalar and frame intercepts, on targets winsorised at the 99% quantile.
- P2 `hyw99_frame_slot_v` (plain): lag coefficients by least squares; per-slot scalar and frame intercepts fitted by Stein
  loss on targets winsorised at the 99% quantile; the ridge of the frame intercept chosen on the validation block of each fold.
- A1 `xs_hyw99_frame_slot_v` (aligned): P2 run on the series aligned by transport with equalised dispersions.

Rule.

1. Plain final: the candidate of P1, P2 with the lower pooled fold-level Stein loss relative to `fin_riem_ar` on the eleven
   validation names (fold_rel and pooled of experiments/r3_rob_common.py). If the two pooled figures differ by less than
   0.5 percentage points: P1, because its lag coefficients are fitted by Stein loss, which is the idea; P2 keeps them at
   least squares.
2. Aligned final: A1, fixed from development (it is the better of the two aligned candidates of development stage 2f,
   `xs_hyw99_frame_slot_v` and `xs_hyw99_frame_slot`, against `fin_riem_ar_xs`). The validation run reports it; it is kept
   whatever the outcome, and the outcome is reported.
3. Nothing is re-tuned after this run and no other model is run on the validation names.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    assert set(ORDER) == set(c.HOLD)
    done = c.OUT / "validation_done.json"
    rule = c.OUT / "validation_rule.md"
    if done.exists() or rule.exists():
        raise SystemExit("the validation run was already started or made; it is run once")
    c.OUT.mkdir(parents=True, exist_ok=True)
    rule.write_text(RULE.format(when=datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M")))
    t0 = time.time()
    log = []
    for config in ORDER:
        t1 = time.time()
        c.run_config(config, list(CANDIDATES), args.jobs)
        log.append({"config": config, "seconds": round(time.time() - t1, 1)})
        print(f"{config} done in {time.time() - t1:.0f}s", flush=True)
    done.write_text(json.dumps({"candidates": CANDIDATES, "configs": ORDER, "runs": log, "seconds_total": round(time.time() - t0, 1),
                                "finished_utc": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M")}, indent=1))
    print("validation run complete", flush=True)


if __name__ == "__main__":
    main()
