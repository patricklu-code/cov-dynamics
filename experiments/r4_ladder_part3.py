"""r4_ladder_part3: for fixed forecasts F_t, the matrix K minimising the mean Stein loss of F_t^(1/2) K F_t^(1/2)
against S_t is the arithmetic mean of F_t^(-1/2) S_t F_t^(-1/2). Numerical check on a development series.

    py -m experiments.r4_ladder_part3 [--config tick_w70]

Samples (test windows of the standard folds; forecasts from the frozen files): the windows of the last slot with
base_har_arith; the first 300 test windows (all slots) with base_har_arith; the windows of the last slot with
r3_rob_slot. For each: the closed form, and a numerical minimiser that does not use it (spdcov.r4_ladder.
numeric_minimiser: K = expm(X), L-BFGS-B on the window-by-window loss, from X = 0 and from a random symmetric X).
Writes results/r4_ladder/part3.json and part3.md. Seed 0.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from spdcov import airm
from spdcov import evaluate as ev
from spdcov import r4_ladder as L
from spdcov import robust as rb
from spdcov.data import ROOT, forecast_path, standard_folds, standard_series

OUT = ROOT / "results" / "r4_ladder"


def one(f: np.ndarray, s: np.ndarray, rng: np.random.Generator) -> dict:
    n = f.shape[-1]
    r, ir = rb._sym_roots(f)
    nt = L.sym(ir @ s @ ir)
    k_closed = nt.mean(0)
    loss = lambda k: float(ev.loss_qlike(L.sym(r @ k @ r), s).mean())
    res0 = L.numeric_minimiser(f, s)
    x = 0.3 * rng.standard_normal((n, n))
    x = 0.5 * (x + x.T)
    res1 = L.numeric_minimiser(f, s, x[np.triu_indices(n)])
    # the closed form against 200 random perturbations of itself (a direct look at the minimum)
    worse, lk = [], airm.logm(k_closed)
    for _ in range(200):
        d = 0.02 * rng.standard_normal((n, n))
        worse.append(loss(airm.expm(lk + 0.5 * (d + d.T))))
    out = {"windows": int(len(f)), "n": int(n), "loss_no_factor": loss(np.eye(n)), "loss_closed_form": loss(k_closed),
           "loss_formula": L.stein_mean(k_closed, k_closed, float(np.linalg.slogdet(nt)[1].mean())),
           "dist_closed_from_identity": float(airm.dist(np.eye(n), k_closed)),
           "min_loss_of_200_perturbations_minus_closed": float(min(worse) - loss(k_closed))}
    for tag, res in (("start_identity", res0), ("start_random", res1)):
        out[tag] = {"loss_numerical": loss(res["K"]), "loss_numerical_minus_closed": loss(res["K"]) - loss(k_closed),
                    "airm_dist_numerical_closed": float(airm.dist(k_closed, res["K"])),
                    "rel_frobenius_diff": float(np.linalg.norm(res["K"] - k_closed) / np.linalg.norm(k_closed)),
                    "max_abs_entry_diff": float(np.abs(res["K"] - k_closed).max()), "iterations": res["iterations"], "converged": res["ok"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tick_w70")
    args = ap.parse_args()
    L.check_name(args.config)
    series = standard_series(args.config)
    idx = ev.test_index(standard_folds(series))
    rng = np.random.default_rng(0)
    last = idx[series.slot[idx] == series.per_day - 1]
    samples = {"base_har_arith, last slot": ("base_har_arith", last), "base_har_arith, first 300 test windows": ("base_har_arith", idx[:300]),
               "r3_rob_slot, last slot": ("r3_rob_slot", last)}
    res = {}
    for name, (model, rows) in samples.items():
        with np.load(forecast_path(args.config, model)) as z:
            f = L.sym(np.asarray(z["F"][rows], float))
        res[name] = one(f, series.cov[rows], rng)
        print(name, json.dumps(res[name]), flush=True)
    (OUT / "part3.json").write_text(json.dumps({"config": args.config, "seed": 0, "samples": res}, indent=1))
    lines = [f"| sample ({args.config}) | windows | Stein, no factor | Stein, closed form | Stein, numerical (from I) | numerical - closed | distance of the two K "
             "(affine-invariant) | relative Frobenius difference | iterations | numerical from a random start: loss - closed, distance |",
             "|" + "---|" * 10]
    for name, r in res.items():
        a, b = r["start_identity"], r["start_random"]
        lines.append(f"| {name} | {r['windows']} | {r['loss_no_factor']:.6f} | {r['loss_closed_form']:.6f} | {a['loss_numerical']:.6f} | "
                     f"{a['loss_numerical_minus_closed']:.1e} | {a['airm_dist_numerical_closed']:.1e} | {a['rel_frobenius_diff']:.1e} | {a['iterations']} | "
                     f"{b['loss_numerical_minus_closed']:.1e}, {b['airm_dist_numerical_closed']:.1e} |")
    (OUT / "part3.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
