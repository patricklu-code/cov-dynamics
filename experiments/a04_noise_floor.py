"""How much of the dispersion of the realized matrices is sampling noise?

For each configuration: draw independent Gaussian returns with a fixed covariance (the Frechet mean
of the realized matrices, per minute), build realized matrices exactly as the data pipeline does
(same number of returns, same shrinkage) and measure their mean squared AIRM distance to their own
Frechet mean. This is the dispersion one would see if the true covariance never changed, and it
is the reconstruction error of an oracle that outputs the true covariance for every window. A
reconstruction error below it means the latent code carries sampling noise. Real returns are not
Gaussian or independent (heavy tails, many zero returns), so the true floor is higher.

    py -m experiments.a04_noise_floor
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "a_autoencoder"


def main() -> None:
    from spdcov import airm
    from spdcov.data import CONFIGS, standard_series
    from spdcov.rcov import shrink_to_diagonal

    rng = np.random.default_rng(0)
    out = {}
    for name, cfg in CONFIGS.items():
        series = standard_series(name)
        mean = airm.frechet_mean(series.cov)
        observed = float((airm.dist(mean, series.cov) ** 2).mean())
        t, n = cfg["window"], series.cov.shape[-1]
        chol = np.linalg.cholesky(mean / t)
        r = rng.standard_normal((2000, t, n)) @ chol.T
        sim = np.einsum("bti,btj->bij", r, r)
        if cfg["shrink"]:
            sim = shrink_to_diagonal(sim, cfg["shrink"])
        noise = float((airm.dist(airm.frechet_mean(sim), sim) ** 2).mean())
        out[name] = {"assets": n, "returns_per_window": t, "shrink": cfg["shrink"], "matrices": len(series),
                     "observed_dispersion_airm2": observed, "gaussian_sampling_noise_airm2": noise, "noise_share": noise / observed}
        print(name, json.dumps(out[name]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "a04_noise_floor.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
