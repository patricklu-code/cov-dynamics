"""Check that the forecasts written by experiments/r3_stein_final.py to results/forecasts/<name>/ reproduce the
development forecasts of the two selected variants in results/r3_stein/forecasts/<name>/ (development names only).
Writes results/r3_stein/final/reproduction.md.

    py -m experiments.r3_stein_verify
"""
from __future__ import annotations

import numpy as np

from experiments import r3_stein_common as c
from spdcov.data import forecast_path, standard_folds, standard_series
from spdcov.evaluate import loss_qlike

PAIRS = (("r3_stein_plain", "staw99_frame_slot"), ("r3_stein_aligned", "xs_hyw99_frame_slot_v"))


def main() -> None:
    lines = ["| series | model | development variant | Stein loss, frozen | Stein loss, development | largest relative difference of forecasts |",
             "|---|---|---|---|---|---|"]
    worst = 0.0
    for config in c.DEV:
        c.guard(config)
        series = standard_series(config)
        test = np.concatenate([f.test for f in standard_folds(series)])
        for final, dev in PAIRS:
            a = np.load(forecast_path(config, final))["F"][test]
            b = np.load(c.FDIR / config / f"{dev}.npz")["F"][test]
            scale = np.abs(b).max(axis=(1, 2), keepdims=True)
            d = float((np.abs(a - b) / scale).max())
            worst = max(worst, d)
            la, lb = loss_qlike(a, series.cov[test]).mean(), loss_qlike(b, series.cov[test]).mean()
            lines.append(f"| {config} | `{final}` | `{dev}` | {la:.6f} | {lb:.6f} | {d:.1e} |")
    lines.append("")
    lines.append(f"Largest relative difference over all series, models and test windows: {worst:.1e}.")
    out = c.OUT / "final" / "reproduction.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
