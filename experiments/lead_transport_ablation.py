"""Check: inside the intrinsic step model, what does parallel transport do?

Three versions of the same autoregression on steps: with transport (direct geodesic), with the transport left
out (each past step kept in the whitened coordinates of its own base point), and the log-Euclidean chart.

    py -m experiments.lead_transport_ablation daily half w70 six35
"""
import json
import sys
from pathlib import Path

import numpy as np

import spdcov.riem_models as rm
from spdcov import airm, evaluate as ev
from spdcov.airm import logm, sym
from spdcov.data import standard_folds, standard_series
from spdcov.riem_models import Ctx, DiffAR, _t, _tr

LAGS = (1, 2, 4, 8, 16, 32, 64)
OUT = Path(__file__).resolve().parents[1] / "results" / "lead_checks"
_orig = rm._diff_features


def _features(ctx, geom, transport, P):
    if transport != "none":
        return _orig(ctx, geom, transport, P)
    cov, T, n = ctx.cov, ctx.T, ctx.n
    X = np.zeros((T, P, n, n))
    Y = np.zeros((T, n, n))
    _, ir = ctx.roots
    W = logm(sym(ir[:-1] @ cov[1:] @ ir[:-1]))
    Y[1:] = W
    for k in range(P):
        t = np.arange(k + 2, T)
        X[t, k] = W[t - 2 - k]  # no rotation: the step as seen from its own base point
    xf = X.reshape(T, P, -1)
    tx, ty = _tr(X), _tr(Y)
    return {"X": X, "trX": tx, "G": xf @ _t(xf), "Gtr": tx[:, :, None] * tx[:, None, :] / n,
            "b": (xf @ Y.reshape(T, -1, 1))[..., 0], "btr": tx * ty[:, None] / n}


rm._diff_features = _features


def run(cfg: str) -> dict:
    s = standard_series(cfg)
    folds = standard_folds(s)
    ctx = Ctx(s.cov, s.slot)
    idx = ev.test_index(folds)
    models = {"transport": DiffAR("airm", lags=LAGS), "no_transport": DiffAR("airm", lags=LAGS, transport="none"),
              "log_euclid": DiffAR("le", lags=LAGS)}
    F = {k: np.full(s.cov.shape, np.nan) for k in models}
    picked = {k: [] for k in models}
    for f in folds:
        for k, m in models.items():
            p = m.fit(ctx, f.train)
            F[k][f.test] = m.predict(ctx, p, f.test)
            picked[k].append(p["h"]["p"])
    sc = ev.score(F, s, idx)
    out = {"config": cfg, "n_test": int(len(idx)), "lags_picked_median": {k: int(np.median(v)) for k, v in picked.items()}, "loss": {}}
    print(f"== {cfg}: {len(idx)} test points; lags picked (median): " + ", ".join(f"{k} {v}" for k, v in out["lags_picked_median"].items()))
    for loss in ("airm", "qlike", "frobenius"):
        base = sc["mean"]["transport"][loss]
        line = f"   {loss:9s} transport {base:9.4g}"
        out["loss"][loss] = {"transport": base}
        for k in ("no_transport", "log_euclid"):
            dm = ev.diebold_mariano(sc["per_obs"][k][loss], sc["per_obs"]["transport"][loss])
            rel = sc["mean"][k][loss] / base - 1
            out["loss"][loss][k] = {"rel_to_transport": rel, "dm_t": dm["stat"], "dm_p": dm["p"]}
            line += f" | {k} {100 * rel:+6.1f}% (t = {dm['stat']:+.1f})"
        print(line)

    r, ir = ctx.roots

    def rotation(lag):  # 0 = identity, 1 = a random orthogonal matrix
        t = np.arange(lag + 1, len(s.cov))
        a = t - 1 - lag
        Q = ir[t - 1] @ r[a] @ airm.sqrtm(sym(ir[a] @ s.cov[t - 1] @ ir[a]))
        return float(np.sqrt(((Q - np.eye(ctx.n)) ** 2).sum((-1, -2))).mean() / np.sqrt(2 * ctx.n))

    out["rotation_by_lag"] = {str(l): rotation(l) for l in (1, 2, 4, 8, 16, 32, 64)}
    print("   rotation of the frame carried over 1/2/4/8/16/32/64 windows (0 none, 1 random): "
          + " / ".join(f"{v:.3f}" for v in out["rotation_by_lag"].values()))

    m0 = airm.frechet_mean(s.cov[folds[0].train])
    far = airm.dist(s.cov[idx - 1], m0)
    q = np.quantile(far, [0, 0.5, 0.8, 0.95, 1.0])
    bins = list(zip(q[:-1], q[1:]))
    out["by_distance_from_mean"] = {"bins": ["bottom 50%", "50-80%", "80-95%", "top 5%"]}
    print("   AIRM loss minus transport's, by distance of the last matrix from the training mean (bottom 50%, 50-80%, 80-95%, top 5%):")
    base = sc["per_obs"]["transport"]["airm"]
    out["by_distance_from_mean"]["transport_loss"] = [float(base[(far >= lo) & (far <= hi)].mean()) for lo, hi in bins]
    for name in ("log_euclid", "no_transport"):
        d = sc["per_obs"][name]["airm"] - base
        vals = [float(d[(far >= lo) & (far <= hi)].mean()) for lo, hi in bins]
        out["by_distance_from_mean"][name] = vals
        print(f"     {name:12s} " + "  ".join(f"{v:+.3f}" for v in vals) + "   (transport's loss per bin: "
              + " ".join(f"{v:.2f}" for v in out["by_distance_from_mean"]["transport_loss"]) + ")")
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for cfg in sys.argv[1:]:
        res = run(cfg)
        (OUT / f"transport_ablation_{cfg}.json").write_text(json.dumps(res, indent=1))
