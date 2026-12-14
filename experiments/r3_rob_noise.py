"""r3_rob_noise: the noise distribution of the clip statistic, by simulation and from the half-sample estimates.

    py -m experiments.r3_rob_noise --configs tick_w35 tick_half tick_daily tick_six35 tick_w15 v2_half

The spectral clip looks at up_t = (largest whitened log-innovation eigenvalue - median) / running scale. If the
measurement is the covariance of m Gaussian returns, the distribution of the whitened measurement does not depend
on the true covariance (it is pivotal), so its noise quantiles can be tabulated once per (n, m). For every series:

    m nominal    the number of one-minute returns in a window
    m effective  from the half-sample matrices of the first 200 days: the m for which two independent simulated
                 measurements of m / 2 returns each are as far apart (median squared affine-invariant distance) as
                 the two halves of the data; the first-order formula 4 n (n + 1) / d2 is printed next to it
    null         quantiles of up for one measurement against the truth, own rms as the scale, at both m (the
                 statistic of robust.clip_stat; robust.wishart_null)
    filter null  the statistic as the filter computes it (against its own state, running scale), on a simulated
                 series with a constant covariance and Wishart noise of m effective returns, reference gains
                 (0.5, 0.15), 4000 windows, seed 0
    data         the same statistic on the series (from results/r3_robust/triggers/<config>.json)

Output: results/r3_robust/noise/{TABLE.md, noise.json}. Seeds fixed (0).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import r3_rob_common as C
from spdcov import robust as rb

OUT = C.OUT / "noise"


def matched_m(n: int, d2_median: float, seed: int = 0) -> int:
    """Smallest even m for which the median d2 between two simulated half-sample measurements (m / 2 returns each)
    is not above the data's."""
    lo, hi = n + 2, 4000
    while hi - lo > 1:
        mid = (lo + hi) // 2
        rng = np.random.default_rng(seed)
        a = rb.simulate_measurements(np.broadcast_to(np.eye(n), (600, n, n)), mid, rng)
        b = rb.simulate_measurements(np.broadcast_to(np.eye(n), (600, n, n)), mid, rng)
        d2 = np.median((rb.whitened_logeig(a, b) ** 2).sum(-1))
        lo, hi = (mid, hi) if d2 > d2_median else (lo, mid)
    return 2 * hi


def run_config(config: str) -> dict:
    from experiments.a1_common import halves
    series, folds, idx = C.setup(config)
    n, per_day = series.cov.shape[1], series.per_day
    a, b, ok = halves(config, series)
    first = np.arange(len(a)) < 200 * per_day
    d2 = (rb.whitened_logeig(a, b) ** 2).sum(-1)[first & ok]
    m_nom = max(int(round(series.window)), n + 2)
    m_eff = matched_m(n, float(np.median(d2)))
    nulls = {k: rb.wishart_null(n, m, reps=4000, seed=0) for k, m in (("nominal", m_nom), ("effective", m_eff))}
    rng = np.random.default_rng(0)
    z = rb.simulate_measurements(np.broadcast_to(np.eye(n), (4000, n, n)), m_eff, rng)
    r = rb.spectral_filter(z, {"aL": [0.5], "aS": [0.15]}, p=0.0, psi="clip", init=np.eye(n), scale_hl=10.0 * per_day)
    ell, s = r["ell"][0][500:], r["s"][0][500:]
    up = (ell - np.median(ell, 1, keepdims=True)).max(1) / s
    out = {"config": config, "n": n, "m_nominal": m_nom, "m_effective": m_eff, "shrink": series.shrink,
           "m_first_order": float(rb.effective_m(np.median(d2), n)), "d2_halves_median": float(np.median(d2)),
           "windows_used": int(len(d2)),
           "null": {k: {"up_q": v["up_q"], "p_up": v["p_up"], "rms": v["rms_median"]} for k, v in nulls.items()},
           "filter_null": {"up_q": {q: float(np.quantile(up, q)) for q in (0.5, 0.99, 0.999)},
                           "p_up": {c: float((up > c).mean()) for c in (3.0, 4.0, 6.0)}, "scale_median": float(np.median(s))}}
    p = C.OUT / "triggers" / f"{config}.json"
    if p.exists():
        t = json.loads(p.read_text())
        out["data"] = {"up_q": t["up_quantiles"], "exceed": t["exceed"], "scale_median": t["scale_median"]}
    return out


def table(res: list[dict]) -> str:
    L = ["## Noise calibration of the clip statistic", "",
         "up = (largest whitened log-eigenvalue - median) / scale. `null`: one measurement of m Gaussian returns against the truth "
         "(own rms as scale). `filter null`: the filter's statistic on simulated Wishart noise at m effective. `data`: the series.", "",
         "| series | n | m nominal | m effective (first-order formula) | null 99.9% at m nominal | at m effective | filter null: scale | 99% | 99.9% | "
         "share > 4 | data: scale | 99% | 99.9% | share > 4 | share > 6 |", "|---|" + "---|" * 14]
    for r in res:
        d = r.get("data")
        g = lambda dd, k: dd[k] if k in dd else dd[str(k)]
        cells = [r["config"], str(r["n"]), str(r["m_nominal"]), f"{r['m_effective']} ({r['m_first_order']:.0f})",
                 f"{g(r['null']['nominal']['up_q'], 0.999):.2f}", f"{g(r['null']['effective']['up_q'], 0.999):.2f}",
                 f"{r['filter_null']['scale_median']:.2f}", f"{g(r['filter_null']['up_q'], 0.99):.2f}", f"{g(r['filter_null']['up_q'], 0.999):.2f}",
                 f"{100 * g(r['filter_null']['p_up'], 4.0):.2f}%"]
        cells += ["", "", "", "", ""] if d is None else [f"{d['scale_median']:.2f}", f"{d['up_q']['0.99']:.2f}", f"{d['up_q']['0.999']:.2f}",
                                                       f"{100 * d['exceed']['4']:.2f}%", f"{100 * d['exceed']['6']:.2f}%"]
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    args = ap.parse_args()
    res = [run_config(c) for c in args.configs]
    OUT.mkdir(parents=True, exist_ok=True)
    C.write_json(OUT / "noise.json", res)
    text = table(res)
    (OUT / "TABLE.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
