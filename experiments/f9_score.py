"""Score every forecast file of a configuration on the standard test indices.

    OMP_NUM_THREADS=1 python -m experiments.f9_score --config w70          # one configuration
    OMP_NUM_THREADS=1 python -m experiments.f9_score                       # the four development ones, then TABLES.md
    OMP_NUM_THREADS=1 python -m experiments.f9_score --config v2_w70 tick_w15   # any name of spdcov.data.standard_series
    OMP_NUM_THREADS=1 python -m experiments.f9_score --proxy-noise         # the proxy-noise demonstration

Reads every `.npz` in results/forecasts/<config>/ (whoever wrote it), checks it (array `F` of the shape
of the series; on every test index finite, symmetric and positive definite) and writes to
results/f9_scores/<config>/:

    files.csv        every file found, whether it was scored, and why not if not
    scores.csv/.md   mean losses per model, ratios to `ewma` and to `persistence`, model-confidence-set
                     p-values, the forward-smoothed-target check, flags
    dm.csv           Diebold-Mariano tests and block-bootstrap intervals of every model against `ewma`
                     and against `persistence`, for each loss
    per_fold.csv/.md mean losses per fold
    cumulative_vs_ewma.png   cumulative loss differences against `ewma` over the test period
    summary.json     settings, noise floor, the models in each confidence set

A file that cannot be read or fails a check is reported in files.csv and skipped. Nothing here depends
on the model names except the two reference models `ewma` and `persistence` (ratios and tests against a
reference that is missing are left empty).

Losses (per test window, forecast F, realized C):
    frobenius   ||F - C||_F^2
    qlike       Stein loss tr(F^-1 C) - log det(F^-1 C) - n
    airm        squared affine-invariant distance
    logeuclid   ||logm F - logm C||_F^2
    gmv_var     realized variance of the global minimum variance portfolio built from F,
                w' C_raw w with w = F^-1 1 / (1' F^-1 1) and C_raw the realized covariance of the window
                without the series' shrinkage (the off-diagonal elements of the series divided by
                1 - shrink; for a bar-based series the sum of squared one-minute portfolio returns, for a
                tick-based series the tick-based estimate of the same quantity).
                gmv_vol_ann = sqrt(mean(gmv_var) * windows per day * 252): annualised volatility of the
                portfolio during the session hours only (280 minutes a day, no overnight returns).

Frobenius and Stein losses rank forecasts consistently when the realized matrix is a noisy but unbiased
proxy of the conditional covariance; the geodesic and log-Euclidean losses do not (Patton 2011; Laurent,
Rombouts and Violante 2013). `--proxy-noise` demonstrates it by simulation.

Forward-smoothed target (columns *_fwd5): the forecast of window t is compared with the average of the
realized matrices of the same slot on the day of t and the next four days. That target has about a fifth
of the measurement noise and its noise is independent of anything a forecast could have used, at the
price of a different estimand (the level over the coming week rather than the next window), which
favours smooth forecasts. It is a check on the noise-sensitive losses, not a replacement.

Any configuration name: the series is `standard_series(name)`; nothing else is needed for the losses. The
two noise floors need the one-minute returns the series was built from, so they are computed for bar-based
series (panel `panel_for(name)`) and left out for tick-based series (`tick_*`, `hold_tick_*`). The combined
file is TABLES.md for the development names and TABLES_<group>.md (v2, tick, hold) for the others.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import digamma

from spdcov import airm
from spdcov import evaluate as ev
from spdcov.data import CONFIGS, load_panel, panel_for, split_name, standard_folds, standard_series
from spdcov.rcov import shrink_to_diagonal

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "results" / "forecasts"
OUT = ROOT / "results" / "f9_scores"
LOSSES = ["frobenius", "qlike", "airm", "logeuclid", "gmv_var"]
REFS = ["ewma", "persistence"]
SESSIONS_PER_YEAR = 252
MCS_SIZE = 0.10
FWD_DAYS = 5
BOOT_RESAMPLES = 20  # resamples of every window in the market-return version of the proxy-noise demonstration
SEED = 0


# ---------------------------------------------------------------- reading and checking

def check_forecast(f: np.ndarray, cov: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray | None, str]:
    """The forecasts on the test indices (symmetrised) if the array is valid, else None and the reason."""
    if not isinstance(f, np.ndarray) or f.shape != cov.shape:
        return None, f"shape {getattr(f, 'shape', None)}, expected {cov.shape}"
    if not np.issubdtype(f.dtype, np.floating):
        return None, f"dtype {f.dtype}"
    ft = np.asarray(f[idx], float)
    finite = np.isfinite(ft).all((1, 2))
    if not finite.all():
        return None, f"{int((~finite).sum())} of {len(idx)} test forecasts are missing or not finite"
    asym = np.abs(ft - ft.transpose(0, 2, 1)).max((1, 2)) / np.abs(ft).max((1, 2))
    if asym.max() > 1e-8:
        return None, f"{int((asym > 1e-8).sum())} test forecasts are not symmetric"
    ft = 0.5 * (ft + ft.transpose(0, 2, 1))
    w = np.linalg.eigvalsh(ft)
    if w[:, 0].min() <= 0:
        return None, f"{int((w[:, 0] <= 0).sum())} test forecasts are not positive definite"
    return ft, "ok"


def load_forecasts(folder: Path, cov: np.ndarray, idx: np.ndarray) -> tuple[dict, list[dict]]:
    """name -> forecasts on the test indices for every valid file, and one report row per file."""
    good, report = {}, []
    for path in sorted(folder.glob("*.npz")):
        row = {"model": path.stem, "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
               "scored": False, "reason": "", "description": ""}
        try:
            with np.load(path) as z:
                f = z["F"]
            ft, why = check_forecast(f, cov, idx)
        except Exception as e:  # noqa: BLE001  unreadable file, missing key, ...
            ft, why = None, f"cannot read: {type(e).__name__}: {e}"
        meta = path.with_suffix(".json")
        if meta.exists():
            try:
                row["description"] = str(json.loads(meta.read_text()).get("description", ""))
            except Exception:  # noqa: BLE001
                row["description"] = "(unreadable json)"
        row["reason"] = why
        if ft is not None:
            row["scored"] = True
            row["max_condition_number"] = float((np.linalg.eigvalsh(ft)[:, -1] / np.linalg.eigvalsh(ft)[:, 0]).max())
            good[path.stem] = ft
        report.append(row)
    return good, report


# ---------------------------------------------------------------- losses

def per_obs_losses(ft: np.ndarray, c: np.ndarray, c_raw: np.ndarray) -> dict[str, np.ndarray]:
    out = {k: fn(ft, c) for k, fn in ev.LOSSES.items()}
    out["gmv_var"] = ev.gmv_realized_variance(ft, c_raw)
    return out


def forward_target(series, idx: np.ndarray, days: int = FWD_DAYS) -> tuple[np.ndarray, np.ndarray]:
    """(mask over idx, target): the mean of the matrices of the same slot on the day of t and the next
    days - 1 days of the series, where all of them exist (found by day and slot, so days may lack windows)."""
    cov, day, slot = series.cov, series.day, series.slot
    pos = np.full((int(day.max()) + days, int(slot.max()) + 1), -1)
    pos[day, slot] = np.arange(len(cov))
    t = np.stack([pos[day[idx] + j, slot[idx]] for j in range(days)])  # (days, len(idx))
    ok = (t >= 0).all(0)
    return ok, cov[t[:, ok]].mean(0)


def is_tick(config: str) -> bool:
    return split_name(config)[1].startswith("tick_")


def group_of(config: str) -> str:
    """development, v2, tick or hold (`hold_tick_*` is hold)."""
    prefix, base = split_name(config)
    if prefix == "hold_":
        return "hold"
    if base.startswith("tick_"):
        return "tick"
    return "v2" if prefix == "v2_" else "development"


def unshrunk(series) -> np.ndarray:
    """The series without its shrinkage towards the diagonal: off-diagonal elements divided by 1 - shrink."""
    if not series.shrink:
        return series.cov
    n = series.cov.shape[-1]
    eye = np.eye(n, dtype=bool)
    return np.where(eye, series.cov, series.cov / (1.0 - series.shrink))


def window_returns(panel, series) -> np.ndarray:
    """(T, window, n): the one-minute returns of every window of a bar-based series, checked against it."""
    w = int(series.window)
    r = panel.ret[series.day[:, None], series.slot[:, None] * w + np.arange(w)[None, :]]
    raw = np.einsum("tmi,tmj->tij", r, r)
    back = shrink_to_diagonal(raw, series.shrink) if series.shrink else raw
    if not np.allclose(back, series.cov, rtol=1e-8, atol=1e-12 * np.abs(series.cov).max()):
        raise ValueError("the panel does not reproduce the series")
    return r


# ---------------------------------------------------------------- model confidence set

def model_confidence_set(losses: np.ndarray, names: list[str], size: float = MCS_SIZE, block: int = 10, reps: int = 1000,
                         seed: int = SEED) -> dict[str, dict]:
    """Model confidence set of Hansen, Lunde and Nason (2011) with `arch.bootstrap.MCS` (range statistic,
    stationary bootstrap). losses is (T, k). Models whose losses are identical on every observation are
    entered once and share the result. Returns name -> {"p": MCS p-value, "in": p > size}."""
    from arch.bootstrap import MCS
    losses = np.asarray(losses, float)
    keep, alias = [], {}
    for j in range(losses.shape[1]):
        same = next((i for i in keep if np.array_equal(losses[:, i], losses[:, j])), None)
        if same is None:
            keep.append(j)
        else:
            alias[j] = same
    if len(keep) == 1:
        return {n: {"p": 1.0, "in": True} for n in names}
    x = losses[:, keep] / np.abs(losses[:, keep]).mean()
    mcs = MCS(pd.DataFrame(x, columns=[str(j) for j in keep]), size=size, reps=reps, block_size=block, method="R",
              bootstrap="stationary", seed=seed)
    mcs.compute()
    pv = mcs.pvalues["Pvalue"]
    p_of = {j: float(pv.loc[str(j)]) for j in keep}
    p_of.update({j: p_of[i] for j, i in alias.items()})
    return {names[j]: {"p": p_of[j], "in": bool(p_of[j] > size)} for j in range(len(names))}


# ---------------------------------------------------------------- proxy noise

def wishart_scale(n: int, m: int) -> float:
    """exp(E log det(W / m) / n) for W ~ Wishart_n(m, I): the scalar c that minimises the expected squared
    affine-invariant (and log-Euclidean) distance between c * Sigma and the realized matrix of m Gaussian
    returns with covariance Sigma / m each. Below one: the log of a noisy sample covariance is biased down."""
    i = np.arange(1, n + 1)
    return float(np.exp((digamma((m - i + 1) / 2).sum() + n * np.log(2.0 / m)) / n))


def simulate_proxies(sigma: np.ndarray, m: int, shrink: float, n_sim: int, rng: np.random.Generator, dist: str = "gaussian",
                     chunk: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Realized matrices of m returns with constant per-return covariance sigma, built like the series
    (sum of outer products, then the shrinkage). Returns (truth, proxies (n_sim, n, n))."""
    n = len(sigma)
    low = np.linalg.cholesky(sigma)
    out = np.empty((n_sim, n, n))
    for a in range(0, n_sim, chunk):
        b = min(n_sim, a + chunk)
        x = rng.standard_normal((b - a, m, n)) @ low.T
        if dist.startswith("student_t"):
            df = float(dist.removeprefix("student_t"))
            x *= np.sqrt((df - 2) / rng.chisquare(df, (b - a, m, 1)))  # multivariate t with covariance sigma
        elif dist != "gaussian":
            raise ValueError(dist)
        out[a:b] = np.einsum("tmi,tmj->tij", x, x)
    truth = m * sigma
    if shrink:
        out, truth = shrink_to_diagonal(out, shrink), shrink_to_diagonal(truth, shrink)
    return truth, out


def scalar_family(truth: np.ndarray, proxies: np.ndarray) -> dict:
    """Expected loss of the forecast c * truth as a function of c, from per-draw sufficient statistics.
    truth is (n, n) or one matrix per draw (N, n, n). Draws with a singular proxy are dropped (counted).

    With lam the eigenvalues of truth^-1/2 C truth^-1/2 and A = logm(truth) - logm(C):
        frobenius(c) = c^2 ||truth||^2 - 2 c <truth, C> + ||C||^2          minimum at mean <truth, C> / mean ||truth||^2
        qlike(c)     = sum(lam) / c - sum(log lam) + n log c - n            minimum at mean(sum lam) / n
        airm(c)      = sum((log lam - log c)^2)                             minimum at exp(mean(sum log lam) / n)
        logeuclid(c) = ||A||^2 + 2 log c tr(A) + n log(c)^2                 minimum at exp(-mean(tr A) / n)
    """
    n = truth.shape[-1]
    truth = np.broadcast_to(truth, proxies.shape)
    w = np.linalg.eigvalsh(proxies)
    ok = w[:, 0] > 1e-13 * w[:, -1]
    truth, proxies = truth[ok], proxies[ok]
    isq = airm.invsqrtm(truth)
    lam = np.linalg.eigvalsh(airm.sym(isq @ proxies @ isq))
    a = airm.logm(truth) - airm.logm(proxies)
    return {"n": n, "dropped_singular": int((~ok).sum()), "tt": (truth ** 2).sum((1, 2)), "tc": (truth * proxies).sum((1, 2)),
            "cc": (proxies ** 2).sum((1, 2)), "sum_lam": lam.sum(1), "sum_log": np.log(lam).sum(1),
            "sum_log2": (np.log(lam) ** 2).sum(1), "tr_a": np.trace(a, axis1=1, axis2=2), "a2": (a ** 2).sum((1, 2))}


def family_losses(s: dict, c) -> dict[str, np.ndarray]:
    """Per-draw losses (n_sim, len(c)) of the forecasts c * truth."""
    c = np.atleast_1d(np.asarray(c, float))[None, :]
    n, lc = s["n"], np.log(c)
    return {"frobenius": c ** 2 * s["tt"][:, None] - 2 * c * s["tc"][:, None] + s["cc"][:, None],
            "qlike": s["sum_lam"][:, None] / c - s["sum_log"][:, None] + n * lc - n,
            "airm": s["sum_log2"][:, None] - 2 * lc * s["sum_log"][:, None] + n * lc ** 2,
            "logeuclid": s["a2"][:, None] + 2 * lc * s["tr_a"][:, None] + n * lc ** 2}


def family_optimum(s: dict) -> dict[str, tuple[float, float]]:
    """The minimising c of each expected loss and its simulation standard error."""
    n, k = s["n"], len(s["tc"])
    se = lambda x: float(np.std(x, ddof=1) / np.sqrt(k))  # noqa: E731
    c_a = float(np.exp(s["sum_log"].mean() / n))
    c_l = float(np.exp(-s["tr_a"].mean() / n))
    c_f = float(s["tc"].mean() / s["tt"].mean())
    return {"frobenius": (c_f, se(s["tc"] - c_f * s["tt"]) / float(s["tt"].mean())),
            "qlike": (float(s["sum_lam"].mean() / n), se(s["sum_lam"]) / n),
            "airm": (c_a, c_a * se(s["sum_log"]) / n), "logeuclid": (c_l, c_l * se(s["tr_a"]) / n)}


def bootstrap_proxies(r: np.ndarray, shrink: float, rng: np.random.Generator) -> np.ndarray:
    """One bootstrap realized matrix per window: the window's own one-minute returns r (N, m, n) resampled
    with replacement, built like the series. Its expectation given the data is the window's realized matrix."""
    n_win, m, _ = r.shape
    pick = rng.integers(0, m, (n_win, m))
    x = np.take_along_axis(r, pick[:, :, None], axis=1)
    c = np.einsum("tmi,tmj->tij", x, x)
    return shrink_to_diagonal(c, shrink) if shrink else c


def bootstrap_floor(r: np.ndarray, cov: np.ndarray, shrink: float, seed: int = SEED) -> dict[str, float]:
    """Mean loss of the forecast "the realized matrix itself" against a bootstrap resample of the same
    window: the size of the losses that sampling noise alone produces with the returns as they are
    (heavy tails, zero returns), if the returns inside a window were exchangeable."""
    s = scalar_family(cov, bootstrap_proxies(r, shrink, np.random.default_rng(seed)))
    out = {k: float(v.mean()) for k, v in family_losses(s, 1.0).items() if k != "frobenius"}
    out["dropped_singular"] = s["dropped_singular"]
    return out


def panel_sigma(panel, roots) -> np.ndarray:
    """Per-minute second-moment matrix of the panel's returns (only used as a realistic Sigma to simulate from)."""
    p = panel if roots is None else panel.select(roots)
    r = p.ret.reshape(-1, p.ret.shape[-1])
    return r.T @ r / len(r)


def noise_floor(panel, series, n_sim: int = 3000, seed: int = SEED) -> dict[str, float]:
    """Expected loss of the perfect forecast (the true covariance of the window) if the returns of a window
    were i.i.d. Gaussian: what the losses would show for a forecaster that cannot be improved. panel: the
    one-minute returns of the series' assets."""
    truth, prox = simulate_proxies(panel_sigma(panel, None), int(series.window), series.shrink, n_sim, np.random.default_rng(seed))
    s = scalar_family(truth, prox)
    return {k: float(v.mean()) for k, v in family_losses(s, 1.0).items() if k != "frobenius"}


def proxy_noise(panel, out: Path, n_sim: int = 20000, seed: int = SEED) -> None:
    """For each configuration's (assets, returns per window, shrinkage): simulate realized matrices from a
    known constant covariance and find which scalar multiple of the truth minimises each expected loss."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    grid = np.round(np.linspace(0.5, 1.5, 201), 4)
    rows, curves = [], {}
    names = ["frobenius", "qlike", "airm", "logeuclid"]
    for config, cfg in CONFIGS.items():
        sigma = panel_sigma(panel, cfg["roots"])
        n, m = len(sigma), cfg["window"]
        for dist in ("gaussian", "student_t5"):
            for shrink in sorted({0.0, cfg["shrink"]}):
                rng = np.random.default_rng([seed, n, m, int(1000 * shrink), len(dist)])
                truth, prox = simulate_proxies(sigma, m, shrink, n_sim, rng, dist)
                s = scalar_family(truth, prox)
                opt = family_optimum(s)
                at1 = family_losses(s, 1.0)
                curve = {k: v.mean(0) for k, v in family_losses(s, grid).items()}
                if dist == "gaussian" and shrink == cfg["shrink"]:
                    curves[config] = (n, m, shrink, curve, opt)
                for k in names:
                    c_star = opt[k][0]
                    gain = at1[k][:, 0] - family_losses(s, c_star)[k][:, 0]  # paired, per draw
                    rows.append({
                        "config": config, "assets": n, "returns_per_window": m, "shrink": shrink, "returns": dist, "loss": k,
                        "n_sim": n_sim, "best_multiple_of_truth": c_star, "best_multiple_se": opt[k][1],
                        "best_multiple_theory_gaussian_no_shrink": (wishart_scale(n, m) if k in ("airm", "logeuclid") else 1.0),
                        "expected_loss_at_truth": float(at1[k].mean()), "expected_loss_at_best_multiple": float(at1[k].mean() - gain.mean()),
                        "loss_reduction_by_leaving_truth": float(gain.mean()), "loss_reduction_se": float(gain.std(ddof=1) / np.sqrt(n_sim)),
                        "loss_reduction_pct": float(100 * gain.mean() / at1[k].mean()),
                        "expected_loss_ratio_at_0.9_truth": float(curve[k][np.searchsorted(grid, 0.9)] / at1[k].mean()),
                        "expected_loss_ratio_at_1.1_truth": float(curve[k][np.searchsorted(grid, 1.1)] / at1[k].mean())})
        # the same question with the market's own returns: truth = the realized matrix of a window,
        # proxy = a bootstrap resample of that window's returns (two resamples per window)
        series = standard_series(config, panel)
        sub = panel if cfg["roots"] is None else panel.select(cfg["roots"])
        r = sub.ret[:, : series.per_day * m].reshape(len(series), m, n)
        rng = np.random.default_rng([seed, n, m, 7])
        parts = [scalar_family(series.cov, bootstrap_proxies(r, cfg["shrink"], rng)) for _ in range(BOOT_RESAMPLES)]
        s = {k: (np.concatenate([q[k] for q in parts]) if isinstance(parts[0][k], np.ndarray) else parts[0][k]) for k in parts[0]}
        s["dropped_singular"] = int(sum(q["dropped_singular"] for q in parts))
        opt = family_optimum(s)
        at1 = family_losses(s, 1.0)
        curve = {k: v.mean(0) for k, v in family_losses(s, grid).items()}
        for k in names:
            c_star = opt[k][0]
            gain = at1[k][:, 0] - family_losses(s, c_star)[k][:, 0]
            rows.append({
                "config": config, "assets": n, "returns_per_window": m, "shrink": cfg["shrink"], "returns": "market_bootstrap", "loss": k,
                "n_sim": len(gain), "best_multiple_of_truth": c_star, "best_multiple_se": opt[k][1],
                "best_multiple_theory_gaussian_no_shrink": (wishart_scale(n, m) if k in ("airm", "logeuclid") else 1.0),
                "expected_loss_at_truth": float(at1[k].mean()), "expected_loss_at_best_multiple": float(at1[k].mean() - gain.mean()),
                "loss_reduction_by_leaving_truth": float(gain.mean()), "loss_reduction_se": float(gain.std(ddof=1) / np.sqrt(len(gain))),
                "loss_reduction_pct": float(100 * gain.mean() / at1[k].mean()),
                "expected_loss_ratio_at_0.9_truth": float(curve[k][np.searchsorted(grid, 0.9)] / at1[k].mean()),
                "expected_loss_ratio_at_1.1_truth": float(curve[k][np.searchsorted(grid, 1.1)] / at1[k].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "proxy_noise.csv", index=False)
    (out / "proxy_noise.json").write_text(json.dumps({"seed": seed, "n_sim": n_sim, "grid": [float(grid[0]), float(grid[-1]), len(grid)],
                                                      "rows": rows}, indent=1))
    main = df[(df.returns == "gaussian") & (df.shrink == df.config.map(lambda c: CONFIGS[c]["shrink"]))]
    lines = ["Forecast c x (true covariance of the window); the realized matrix is built from i.i.d. Gaussian returns exactly as "
             "the series is (same number of returns, same shrinkage). `best c` minimises the expected loss; `theory` is the "
             "Wishart value exp(E log det(W/m)/n) without shrinkage; `reduction` is the fall in expected loss from moving the "
             "forecast away from the truth to best c.", "",
             "| config | assets | returns/window | loss | best c (s.e.) | theory | E loss at truth | at best c | reduction % |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in main.iterrows():
        lines.append(f"| {r.config} | {r.assets} | {r.returns_per_window} | {r.loss} | {r.best_multiple_of_truth:.4f} ({r.best_multiple_se:.4f}) | "
                     f"{r.best_multiple_theory_gaussian_no_shrink:.4f} | {r.expected_loss_at_truth:.4g} | {r.expected_loss_at_best_multiple:.4g} | "
                     f"{r.loss_reduction_pct:.2f} |")
    boot = df[df.returns == "market_bootstrap"]
    lines += ["", "The same with the market's own returns: the truth is the realized matrix of a window and the proxy is built from "
              f"that window's one-minute returns resampled with replacement ({BOOT_RESAMPLES} resamples of every window of the series). "
              "The Frobenius row is dominated by the few windows that contain a very large one-minute return (the squared loss "
              "weights them by the fourth power), so its best c is poorly determined; see its standard error.", "",
              "| config | loss | best c (s.e.) | E loss at truth | at best c | reduction % |", "|---|---|---|---|---|---|"]
    for _, r in boot.iterrows():
        lines.append(f"| {r.config} | {r.loss} | {r.best_multiple_of_truth:.4f} ({r.best_multiple_se:.4f}) | {r.expected_loss_at_truth:.4g} | "
                     f"{r.expected_loss_at_best_multiple:.4g} | {r.loss_reduction_pct:.2f} |")
    lines += ["", "Student-t (5 degrees of freedom) returns with the same covariance, and the configurations without their shrinkage, "
              "are in proxy_noise.csv."]
    (out / "proxy_noise.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.8), sharey=True)
    colors = {"frobenius": "#4c72b0", "qlike": "#55a868", "airm": "#c44e52", "logeuclid": "#8172b2"}
    labels = {"frobenius": "Frobenius", "qlike": "Stein / QLIKE", "airm": "geodesic (AIRM)", "logeuclid": "log-Euclidean"}
    for ax, (config, (n, m, shrink, curve, opt)) in zip(np.atleast_1d(axes), curves.items()):
        for k in names:
            y = curve[k] / curve[k][np.searchsorted(grid, 1.0)]
            ax.plot(grid, y, color=colors[k], lw=1.8, ls="--" if k == "logeuclid" else "-", label=labels[k])
            ax.plot([opt[k][0]], [np.interp(opt[k][0], grid, y)], "o", color=colors[k], ms=5)
        ax.axvline(1.0, color="0.5", lw=0.8)
        ax.axhline(1.0, color="0.5", lw=0.8)
        ax.set_xlim(0.6, 1.4)
        ax.set_ylim(0.9, 1.25)
        ax.set_xlabel("c in forecast = c x true covariance")
        ax.set_title(f"{config}: {n} assets, {m} returns per window" + (f", shrink {shrink:g}" if shrink else ""), fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("expected loss / expected loss at the truth")
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Expected loss of scalar multiples of the true covariance against the noisy realized matrix (dots: minima)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "proxy_noise.png", dpi=150)
    plt.close(fig)
    print((out / "proxy_noise.md").read_text())


# ---------------------------------------------------------------- scoring one configuration

def score_config(config: str, panel=None, folder: Path | None = None, out: Path | None = None, mcs_reps: int = 1000, n_boot: int = 2000,
                 log=print, series=None) -> dict:
    """panel: the one-minute panel behind a bar-based configuration (default `panel_for(config)`; not used for
    tick-based names). series: for tests, a series to score instead of `standard_series(config)`."""
    t_start = time.time()
    folder = FORECASTS / config if folder is None else folder
    out = OUT / config if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    tick = is_tick(config) if series is None else series.label is not None and "tick" in series.label
    if series is None:
        series = standard_series(config) if (tick or panel is None) else standard_series(config, panel)
    folds = standard_folds(series)
    idx = ev.test_index(folds)
    c, c_raw = series.cov[idx], unshrunk(series)[idx]
    block = max(10, 5 * series.per_day)
    fwd_ok, fwd = forward_target(series, idx)
    sub = None
    if not tick:
        sub = panel_for(config) if panel is None else panel
        if list(sub.roots) != list(series.roots):
            sub = sub.select(list(series.roots))

    good, report = load_forecasts(folder, series.cov, idx)
    pd.DataFrame(report).to_csv(out / "files.csv", index=False)
    for r in report:
        if not r["scored"]:
            log(f"  skipped {r['model']}: {r['reason']}")
    names = list(good)
    if not names:
        log(f"{config}: no valid forecast files in {folder}")
        (out / "summary.json").write_text(json.dumps({"config": config, "n_models": 0, "files": report}, indent=1))
        return {"config": config, "n_models": 0}

    # the reference models: `ewma` and `persistence`, or their copies in the frozen list where only that was run
    ref_name = {ref: ref if ref in good else ("base_" + ref if "base_" + ref in good else None) for ref in REFS}
    per_obs = {m: per_obs_losses(good[m], c, c_raw) for m in names}
    for m in names:
        per_obs[m]["airm_fwd5"] = ev.loss_airm(good[m][fwd_ok], fwd)
        per_obs[m]["qlike_fwd5"] = ev.loss_qlike(good[m][fwd_ok], fwd)
    floor, floor_boot = {}, {}
    if sub is not None:
        floor = noise_floor(sub, series)
        floor_boot = bootstrap_floor(window_returns(sub, series)[idx], c, series.shrink)

    # --- main table
    rows = []
    for m in names:
        row = {"model": m, "n_test": int(len(idx))}
        row.update({k: float(per_obs[m][k].mean()) for k in LOSSES})
        row["gmv_vol_ann"] = float(np.sqrt(row["gmv_var"] * series.per_day * SESSIONS_PER_YEAR))
        for ref in REFS:
            for k in LOSSES + ["airm_fwd5", "qlike_fwd5"]:
                row[f"{k}_vs_{ref}"] = float(per_obs[m][k].mean() / per_obs[ref_name[ref]][k].mean()) if ref_name[ref] else np.nan
        row["airm_fwd5"], row["qlike_fwd5"], row["n_fwd5"] = float(per_obs[m]["airm_fwd5"].mean()), float(per_obs[m]["qlike_fwd5"].mean()), int(fwd_ok.sum())
        same = [o for o in names if o != m and np.array_equal(good[o], good[m])]
        row["identical_to"] = " ".join(same)
        row["below_gaussian_noise_floor"] = bool(floor and row["qlike"] < floor["qlike"])
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model")

    # --- per fold
    fold_rows = []
    for j, fold in enumerate(folds):
        pos = np.flatnonzero(np.isin(idx, fold.test))
        dates = series.dates[series.day[fold.test]]
        for m in names:
            fold_rows.append({"model": m, "fold": j, "first_date": str(dates[0]), "last_date": str(dates[-1]), "n": int(len(pos)),
                              **{k: float(per_obs[m][k][pos].mean()) for k in LOSSES}})
    per_fold = pd.DataFrame(fold_rows)
    per_fold.to_csv(out / "per_fold.csv", index=False)
    if ref_name["ewma"]:
        for k in LOSSES:
            wide = per_fold.pivot(index="model", columns="fold", values=k)
            table[f"folds_better_than_ewma_{k}"] = (wide.lt(wide.loc[ref_name["ewma"]], axis=1)).sum(1).reindex(table.index)
    table["n_folds"] = len(folds)

    # --- Diebold-Mariano and bootstrap against the references
    dm_rows = []
    for ref in REFS:
        if ref_name[ref] is None:
            log(f"  reference model {ref} is missing: no ratios or tests against it")
            continue
        for m in names:
            if m == ref_name[ref]:
                continue
            for k in LOSSES:
                a, b = per_obs[m][k], per_obs[ref_name[ref]][k]
                dm = ev.diebold_mariano(a, b)
                boot = ev.block_bootstrap_mean_diff(a, b, block=block, n_boot=n_boot, seed=SEED)
                dm_rows.append({"model": m, "reference": ref, "loss": k, "mean_diff": dm["mean_diff"], "rel_diff": dm["mean_diff"] / b.mean(),
                                "dm_stat": dm["stat"], "dm_p": dm["p"], "n": dm["n"], "nw_lags": dm["lags"],
                                "boot_ci95_lo": boot["ci95"][0], "boot_ci95_hi": boot["ci95"][1],
                                "boot_ci95_lo_rel": boot["ci95"][0] / b.mean(), "boot_ci95_hi_rel": boot["ci95"][1] / b.mean(),
                                "boot_share_below_0": boot["share_boot_below_0"], "boot_block": block})
    dm = pd.DataFrame(dm_rows)
    dm.to_csv(out / "dm.csv", index=False)
    for ref in REFS:
        for k in LOSSES:
            if len(dm):
                d = dm[(dm.reference == ref) & (dm.loss == k)].set_index("model")
                table[f"dm_stat_{k}_vs_{ref}"] = d["dm_stat"].reindex(table.index)
                table[f"dm_p_{k}_vs_{ref}"] = d["dm_p"].reindex(table.index)

    # --- model confidence sets
    mcs_sets = {}
    for k in LOSSES:
        try:
            res = model_confidence_set(np.stack([per_obs[m][k] for m in names], 1), names, MCS_SIZE, block, mcs_reps, SEED)
            table[f"mcs_p_{k}"] = [res[m]["p"] for m in table.index]
            mcs_sets[k] = [m for m in names if res[m]["in"]]
        except Exception as e:  # noqa: BLE001  the confidence set is an extra: report and go on
            log(f"  model confidence set for {k} failed: {type(e).__name__}: {e}")
            table[f"mcs_p_{k}"] = np.nan
    table = table.sort_values("qlike")
    table.to_csv(out / "scores.csv")
    # how far the rankings of the models under two losses agree (Spearman over the models, duplicates dropped)
    rank_cols = LOSSES + ["airm_fwd5", "qlike_fwd5"]
    distinct = table[rank_cols].drop_duplicates()
    rank_corr = distinct.corr(method="spearman").round(3) if len(distinct) > 2 else None

    summary = {"config": config, "series": series.name, "n_models": len(names), "n_test": int(len(idx)), "n_folds": len(folds),
               "test_first_date": str(series.dates[series.day[idx[0]]]), "test_last_date": str(series.dates[series.day[idx[-1]]]),
               "panel_days": int(len(series.dates)), "windows_per_day": series.per_day, "shrink": series.shrink,
               "tick_based": bool(tick), "group": group_of(config), "reference_models": ref_name,
               "annualisation": f"gmv_vol_ann = sqrt(mean gmv_var * {series.per_day} windows per day * {SESSIONS_PER_YEAR}), session hours only",
               "dm": "Newey-West, lags floor(T^(1/3)), Harvey-Leybourne-Newbold correction (spdcov.evaluate.diebold_mariano)",
               "bootstrap": {"kind": "circular block", "block": block, "n_boot": n_boot, "seed": SEED},
               "mcs": {"size": MCS_SIZE, "method": "R (range)", "bootstrap": "stationary", "block": block, "reps": mcs_reps, "seed": SEED,
                       "sets": mcs_sets},
               "gaussian_noise_floor": floor, "bootstrap_noise_floor": floor_boot, "forward_target_days": FWD_DAYS,
               "spearman_of_model_rankings": None if rank_corr is None else {a: rank_corr[a].to_dict() for a in rank_corr},
               "n_distinct_models": int(len(distinct)), "n_fwd5": int(fwd_ok.sum()),
               "skipped_files": [r for r in report if not r["scored"]], "seconds": None}
    write_markdown(table, per_fold, summary, out)
    try:
        figure(per_obs, table, series, folds, idx, out / "cumulative_vs_ewma.png", config, ref_name["ewma"])
    except Exception as e:  # noqa: BLE001
        log(f"  figure failed: {type(e).__name__}: {e}")
    summary["seconds"] = round(time.time() - t_start, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"{config}: scored {len(names)} models on {len(idx)} test windows, skipped {len(report) - len(names)} files, {summary['seconds']}s")
    return summary


def _fmt(x: float, digits: int = 3) -> str:
    return "" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def _stars(p: float) -> str:
    return "" if not np.isfinite(p) else "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def write_markdown(table: pd.DataFrame, per_fold: pd.DataFrame, summary: dict, out: Path) -> None:
    short = {"frobenius": "Frob", "qlike": "QLIKE", "airm": "AIRM", "logeuclid": "LogE", "gmv_var": "GMV var"}
    floor = summary["gaussian_noise_floor"]
    refs = summary.get("reference_models") or {r: r for r in REFS}
    alias = [f"`{r}` is `{v}`" for r, v in refs.items() if v and v != r]
    lines = [f"# {summary['config']}: {summary['n_models']} models, {summary['n_test']} test windows "
             f"({summary['test_first_date']} to {summary['test_last_date']}), {summary['n_folds']} folds", ""]
    if alias:
        lines += ["Reference models in this folder: " + ", ".join(alias) + " (the same model under its name in the frozen list).", ""]
    lines += [
             "Mean loss per test window, sorted by QLIKE. Columns `x/ewma` are ratios of mean losses to the model `ewma` "
             "(below 1 is better), with the Diebold-Mariano test of equal loss against `ewma` marked * p<0.10, ** p<0.05, *** p<0.01. "
             f"GMV vol is {summary['annualisation']}. MCS lists the losses (F Q A L G) for which the model is in the {int(100 * MCS_SIZE)}% "
             "model confidence set. Frobenius and QLIKE are robust to the noise in the realized matrix; AIRM and LogE are not.", ""]
    for ref in REFS:
        if f"qlike_vs_{ref}" not in table or table[f"qlike_vs_{ref}"].isna().all():
            continue
        head = ["model", "QLIKE", "AIRM"] + [f"{short[k]}/{ref}" for k in LOSSES] + ["GMV vol %", "MCS", "folds better than ewma (QLIKE)"]
        lines += [f"## Against `{ref}`", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for m, r in table.iterrows():
            cells = [m + (f" (= {r['identical_to']})" if r["identical_to"] else ""), _fmt(r["qlike"], 4), _fmt(r["airm"], 4)]
            for k in LOSSES:
                p = r.get(f"dm_p_{k}_vs_{ref}", np.nan)
                cells.append(_fmt(r[f"{k}_vs_{ref}"]) + _stars(p))
            cells.append(_fmt(100 * r["gmv_vol_ann"], 2))
            cells.append("".join(s for k, s in zip(LOSSES, "FQALG") if r.get(f"mcs_p_{k}", 0) > MCS_SIZE))
            cells.append(f"{int(r['folds_better_than_ewma_qlike'])}/{int(r['n_folds'])}" if "folds_better_than_ewma_qlike" in r else "")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    fb = summary.get("bootstrap_noise_floor") or {}
    lines += ["## Noise checks", "",
              (f"Loss of a perfect forecast from sampling noise alone. If the returns in a window were i.i.d. Gaussian (simulated): QLIKE "
               f"{floor['qlike']:.3f}, AIRM {floor['airm']:.3f}, LogE {floor['logeuclid']:.3f}. "
               + (f"Resampling each test window's own one-minute returns (realized matrix as the truth): QLIKE {fb['qlike']:.3f}, AIRM "
                  f"{fb['airm']:.3f}, LogE {fb['logeuclid']:.3f}. " if fb else "")
               + "These are lower bounds on the loss of any honest forecast, so a model below the Gaussian QLIKE floor is flagged (in "
               "practice that only catches a forecast that contains the target itself). The gap between these floors and the best "
               "model is forecast error plus noise that i.i.d. sampling inside a window does not describe (volatility moving inside the "
               "window, jumps).") if floor else
              "The series is not built from the one-minute bars, so the two noise floors (which simulate or resample the returns "
              "behind the matrix) are not computed and no model is flagged.", "",
              f"Forward-smoothed target (mean of the same slot over the day and the next {FWD_DAYS - 1} days, {summary['n_fwd5']} windows): "
              "ratios to `ewma`.", "",
              "| model | AIRM/ewma | AIRM fwd5/ewma | QLIKE/ewma | QLIKE fwd5/ewma | below floor |", "|---|---|---|---|---|---|"]
    for m, r in table.iterrows():
        lines.append(f"| {m} | {_fmt(r['airm_vs_ewma'])} | {_fmt(r['airm_fwd5_vs_ewma'])} | {_fmt(r['qlike_vs_ewma'])} | {_fmt(r['qlike_fwd5_vs_ewma'])} | "
                     f"{'YES' if r['below_gaussian_noise_floor'] else ''} |")
    rc = summary.get("spearman_of_model_rankings")
    if rc:
        lines += ["", f"Agreement of the model rankings (Spearman over the {summary['n_distinct_models']} distinct models): QLIKE and AIRM "
                  f"{rc['qlike']['airm']:.2f}; QLIKE and AIRM on the forward-smoothed target {rc['qlike']['airm_fwd5']:.2f}; QLIKE and QLIKE on the "
                  f"forward-smoothed target {rc['qlike']['qlike_fwd5']:.2f}; QLIKE and Frobenius {rc['qlike']['frobenius']:.2f}; AIRM and LogE "
                  f"{rc['airm']['logeuclid']:.2f}."]
    if summary["skipped_files"]:
        lines += ["", "## Files skipped", ""] + [f"- `{r['model']}`: {r['reason']}" for r in summary["skipped_files"]]
    (out / "scores.md").write_text("\n".join(lines) + "\n")

    # per fold: ratio to ewma (or the raw mean if ewma is missing)
    ew = refs.get("ewma")
    lines = [f"# {summary['config']}: mean loss per fold" + (f" as a ratio to `{ew}`" if ew else ""), ""]
    info = per_fold.drop_duplicates("fold").set_index("fold")
    lines += ["Folds: " + "; ".join(f"{j}: {info.loc[j, 'first_date']} to {info.loc[j, 'last_date']} ({info.loc[j, 'n']})" for j in info.index), ""]
    for k in LOSSES:
        wide = per_fold.pivot(index="model", columns="fold", values=k).reindex(table.index)
        if ew:
            wide = wide / wide.loc[ew]
        lines += [f"## {short[k]}", "", "| model | " + " | ".join(str(j) for j in wide.columns) + " |", "|---|" + "---|" * wide.shape[1]]
        for m, r in wide.iterrows():
            lines.append(f"| {m} | " + " | ".join(_fmt(v, 3) if ew else f"{v:.4g}" for v in r) + " |")
        lines.append("")
    (out / "per_fold.md").write_text("\n".join(lines) + "\n")


def figure(per_obs: dict, table: pd.DataFrame, series, folds, idx: np.ndarray, path: Path, config: str, ewma: str | None = "ewma") -> None:
    """Cumulative loss difference against ewma, in units of ewma's mean loss per window, for the main models:
    the three best under each loss plus persistence. `ewma`: the name of the reference model in this folder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if ewma is None or ewma not in per_obs:
        return
    if ewma != "ewma":
        per_obs = {**per_obs, "ewma": per_obs[ewma]}
        table = table.drop(index=ewma)
    main = []
    for k in LOSSES:
        ranked = [m for m in table.sort_values(k).index if m != "ewma" and "ewma" not in table.loc[m, "identical_to"].split()]
        seen_losses = []
        for m in ranked:  # skip exact duplicates of a model already taken
            if any(np.array_equal(per_obs[m][k], x) for x in seen_losses):
                continue
            seen_losses.append(per_obs[m][k])
            if m not in main:
                main.append(m)
            if len(seen_losses) == 3:
                break
    if "persistence" in per_obs and "persistence" not in main:
        main.append("persistence")
    cmap = plt.get_cmap("tab20")
    color = {m: cmap(i % 20) for i, m in enumerate(main)}
    titles = {"frobenius": "squared Frobenius", "qlike": "Stein / QLIKE", "airm": "squared geodesic (AIRM)",
              "logeuclid": "squared log-Euclidean", "gmv_var": "minimum-variance portfolio realized variance"}
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    x = np.arange(len(idx))
    starts = np.array([np.flatnonzero(idx == f.test[0])[0] for f in folds])
    tick = starts[:: max(1, len(starts) // 7)]
    for ax, k in zip(axes.ravel(), LOSSES):
        base = per_obs["ewma"][k]
        for m in main:
            ax.plot(x, np.cumsum(per_obs[m][k] - base) / base.mean(), color=color[m], lw=1.3, label=m)
        ax.axhline(0, color="k", lw=0.8)
        for s in starts:
            ax.axvline(s, color="0.85", lw=0.6, zorder=0)
        ax.set_xticks(tick)
        ax.set_xticklabels([str(series.dates[series.day[idx[t]]])[2:] for t in tick], fontsize=8)
        ax.set_title(titles[k], fontsize=10)
        ax.set_ylabel("cumulative loss - ewma (ewma mean losses)", fontsize=8)
        lo, hi = ax.get_ylim()
        if "persistence" in main and len(main) > 1:  # keep the scale readable: persistence may run off the panel
            vals = np.concatenate([np.cumsum(per_obs[m][k] - base) / base.mean() for m in main if m != "persistence"])
            pad = 0.25 * (vals.max() - vals.min() + 1e-12)
            ax.set_ylim(max(lo, vals.min() - pad), min(hi, vals.max() + pad))
    ax = axes.ravel()[-1]
    ax.axis("off")
    handles = [plt.Line2D([0], [0], color=color[m], lw=2) for m in main]
    ax.legend(handles, main, loc="center", frameon=False, fontsize=10,
              title="below zero: better than ewma\n(the three best models under each loss, and\npersistence, which may leave the panel)")
    fig.suptitle(f"{config}: cumulative loss difference against ewma over the test windows (grey lines: fold starts)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def combined_tables(configs: list[str], name: str = "TABLES.md") -> None:
    """results/f9_scores/<name>: the per-configuration tables one after the other."""
    parts = [f"Generated by experiments/f9_score.py on {time.strftime('%Y-%m-%d %H:%M')} UTC. Details and definitions: the module "
             "docstring; tests and intervals: <config>/dm.csv; per fold: <config>/per_fold.md.", ""]
    for c in configs:
        p = OUT / c / "scores.md"
        if p.exists():
            parts += [p.read_text(), ""]
    (OUT / name).write_text("\n".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=list(CONFIGS))
    ap.add_argument("--proxy-noise", action="store_true", help="run the proxy-noise demonstration instead of scoring")
    ap.add_argument("--mcs-reps", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-sim", type=int, default=20000)
    args = ap.parse_args()
    if args.proxy_noise:
        proxy_noise(load_panel(), OUT / "proxy_noise", n_sim=args.n_sim)
        return
    for config in args.config:
        try:
            score_config(config, mcs_reps=args.mcs_reps, n_boot=args.n_boot)
        except Exception as e:  # noqa: BLE001  one configuration failing must not stop the others
            print(f"{config}: FAILED {type(e).__name__}: {e}", flush=True)
    groups = {group_of(c) for c in args.config}
    if "development" in groups:
        combined_tables(list(CONFIGS))
    for g in sorted(groups - {"development"}):  # every scored configuration of the group, in name order
        names = sorted(p.name for p in OUT.iterdir() if (p / "scores.md").exists() and p.name not in CONFIGS and group_of(p.name) == g)
        combined_tables(names, f"TABLES_{g}.md")


if __name__ == "__main__":
    main()
