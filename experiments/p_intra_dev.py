"""Development run of the intraday resizing study (A15): 2024-26 only, 70-minute (primary) and 35-minute windows.

    python -m experiments.p_intra_dev

Writes results/p_trend/intraday/dev/w70, w35 (the files of spdcov.trend_intraday.write_period) and
results/p_trend/intraday/dev/SUMMARY.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from spdcov import trend_intraday as ti

OUT = Path(__file__).resolve().parents[1] / "results" / "p_trend" / "intraday" / "dev"


def main() -> None:
    t0 = time.time()
    L = ["# A15 development run: 2024-26 only (`tick_w70` primary, `tick_w35` secondary)", "",
         "Book: A14 rule B with `base_har_arith` on ticks. Definitions: `results/p_trend/DESIGN_NOTES.md`, section A15. Differences are arm minus",
         "reference with the 95% interval of the paired block bootstrap (20 kept test days, 5000 resamples, seed 0). One period only: these figures",
         "are for checking the code, not for conclusions.", ""]
    for win in (70, 35):
        run = ti.run_period("dev", win)
        tab = ti.write_period(OUT / f"w{win}", run)
        c = tab["info"]["checks"]
        L += [f"## {win}-minute windows (`{run['name']}`, {run['K']} a day, {len(run['kept_dates'])} test days, {len(run['dates'])} weekdays)", "",
              "Checks:", "",
              f"- Window returns summed over the day against the A14 session return, all kept days and assets: largest difference {c['window_returns_vs_A14_session_max_abs_diff']:.2e} (tolerance 1e-9).",
              f"- Arm `none` against the stored A14 rule B `base_har_arith` series (tolerance 1e-10): " + ", ".join(f"{k} {v:.2e}" for k, v in c["none_vs_A14"].items() if k != "dates_equal")
              + f"; same dates and day groups: {c['none_vs_A14']['dates_equal']}. Weights against the stored A14 weights: {c['weights_vs_A14_max_abs_diff']:.1e}.",
              f"- `base_persistence` file against the realised matrix of the previous row (row alignment): largest difference {c['persistence_file_equals_previous_window_max_abs_diff']:.2e}.",
              f"- Windows with m set to 1 because the ratio was not defined: {json.dumps(c['m_default_count'])}.",
              f"- Mean share of each window in the session variance of the book's direction: {', '.join(f'{x:.3f}' for x in tab['info']['share_mean_by_window'])}.", ""]
        L += ti.table_head() + ti.table_md(tab["meas"], tab["pair"]) + [""]
        m = {a: x["m"] for a, x in run["arms"].items()}
        L += ["Mean multiplier by window:", "", "| arm | " + " | ".join(f"window {k + 1}" for k in range(run["K"])) + " |", "|" + "---|" * (run["K"] + 1)]
        L += [f"| {a} | " + " | ".join(f"{v:.2f}" for v in x.mean(0)) + " |" for a, x in m.items()] + [""]
        raw = {a: x["raw"] for a, x in run["arms"].items() if a != "none"}
        L += ["Unclipped multiplier: " + "; ".join(f"`{a}` min {np.nanmin(x):.2f}, median {np.nanmedian(x):.2f}, max {np.nanmax(x):.2f}" for a, x in raw.items()) + ".", ""]
        print(f"w{win} done {time.time() - t0:.0f}s", flush=True)
    (OUT / "SUMMARY.md").write_text("\n".join(L))
    print(f"written {OUT / 'SUMMARY.md'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
