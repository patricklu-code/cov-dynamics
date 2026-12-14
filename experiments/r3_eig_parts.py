"""r3_eig_parts: which part of the forecast carries the loss, for our variants and for the references.

    py -m experiments.r3_eig_parts --variants A_asset_ewma A_jd_ewma [--configs <dev names>] [--jobs 6]

In the asset frame the Stein loss of a forecast F against the realized matrix S splits exactly into

    correlation part   Stein(corr(F), corr(S))                      the loss if the n variances were forecast perfectly
    variance part      the remainder: r' K r - 2 sum log r - tr K,  r_i = sqrt(s_ii / f_ii),  K = corr(F)^-1 o corr(S)

(the variance part is zero when f_ii = s_ii for all i; it contains the interaction with the correlations). The same
split is applied to the reference forecasts, so the two parts can be compared model against model. The variants
are re-run here (forecasts are not stored by the development runner). Output: results/r3_eigframe/parts/<config>.json
and TABLE.md. Development names only.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import r3_eig_common as rc
from experiments import r3_eig_dev as dev
from spdcov import eigframe as ef

OUT = rc.OUT / "parts"


def split(f: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(correlation part, variance part) of the Stein loss, per window."""
    df, ds = np.sqrt(np.einsum("tii->ti", f)), np.sqrt(np.einsum("tii->ti", s))
    cf = f / (df[:, :, None] * df[:, None, :])
    cs = s / (ds[:, :, None] * ds[:, None, :])
    corr = ef.stein(cf, cs)
    return corr, ef.stein(f, s) - corr


def spec_of(variant: str):
    for stage in dev.VARIANTS.values():
        if variant in stage:
            return stage[variant]
    raise KeyError(variant)


def one(config: str, variants: list[str]) -> dict:
    data = rc.Data(config)
    s = data.cov[data.idx]
    out = {}
    for m in rc.REFS:
        p = rc.FORECASTS / config / f"{m}.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            f = z["F"][data.idx]
        if np.isfinite(f).all():
            c, v = split(f, s)
            out[m] = {"corr": float(c.mean()), "var": float(v.mean()), "total": float((c + v).mean())}
    for v_ in variants:
        spec, grid = spec_of(v_)
        F, _ = ef.run_series(data.cov, data.slot, data.day, data.folds, spec, grid)
        c, v = split(F[data.idx], s)
        out[v_] = {"corr": float(c.mean()), "var": float(v.mean()), "total": float((c + v).mean())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{config}.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--configs", nargs="+", default=rc.DEV)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    for c in args.configs:
        rc.check_name(c)
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=min(args.jobs, 6))(delayed(one)(c, args.variants) for c in args.configs)
    models = [m for m in rc.REFS if any(m in r for r in res)] + args.variants
    L = ["# Stein loss split in the asset frame: correlation part + variance part (mean per window)", "",
         "| config | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for c, r in zip(args.configs, res):
        L.append(f"| {c} | " + " | ".join(f"{r[m]['corr']:.3f} + {r[m]['var']:.3f}" if m in r else "" for m in models) + " |")
    (OUT / "TABLE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
