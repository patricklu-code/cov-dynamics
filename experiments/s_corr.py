"""s_corr: prediction 3 of amendment A22 (average correlation of the eleven sector funds), from stored matrices.

    py -m experiments.s_corr            -> results/s_final/corr/CORR.md, HEADLINE_CORR.csv, levels.csv, folds.csv,
                                           pooled.csv, verdict.json, windows_<series>.npz

Reads, per period p in s1..s4 (series <p>_tick_w70), and fits nothing:
    F   results/s_final_forecasts/<p>/<series>/forecasts.npz   the forecast matrices the frozen scorer stored for every
                                                               test window and model (experiments.r4_final.assemble)
    C   spdcov.data.standard_series(<series>).cov[test]        the realised matrices the scorer scored against (the
                                                               series as stored: shrunk 0.05 toward the diagonal)
    w   data/eq_grid/side/<p>_weights.npz, `w[day]`            the weights of the test day (experiments/s_build.py): least squares
                                                               without intercept of SPY's five-minute returns on the
                                                               sectors' over the 60 days before the day
    folds, dates   results/s_final/<p>_tick/<series>/windows.npz (the scorer's test blocks)

Definitions of A22, for a matrix M and the day's w:
    index variance        I(M) = w' M w
    cross term            X(M) = w' M w - sum_i w_i^2 M_ii
    average correlation   rho(M) = X(M) / sum_{i != j} w_i w_j sqrt(M_ii M_jj)
Errors of a model on a test window:
    corr    (atanh rho(F) - atanh rho(C))^2                    prediction 3
    index   (log I(F) - log I(C))^2                            description only
A window where rho is not inside (-1, 1) or I is not positive, for the realised matrix or for any model, is counted
and left out for every model.

Comparison of A against B, as the frozen scorer pools a loss (experiments.r4_final.fold_step, pooled): for a series
and a test block, (mean error of A in the block - mean error of B in the block) / (mean error of B over the series'
test windows); mean over blocks, then over the four series; 95% interval from 5,000 resamples of the blocks with
experiments.r3_test_score.pooled_by_calendar and its seed (each period's blocks resampled independently).

Verdict of prediction 3 (rule written in results/s_final/PROGRESS.md before any run): met when the pooled point of
`r3_rob_slot` against `har_matrix` on the statistic `corr` is below zero; the interval may include zero.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from experiments import s_periods as sp
from experiments.r3_test_score import POOL_BOOT, pooled_by_calendar
from experiments.r4_final import BANK, BANK0, MATRIX, md, pc
from spdcov.data import ROOT, standard_series

SCORES = ROOT / "results" / "s_final"
FC = ROOT / "results" / "s_final_forecasts"
SIDE = ROOT / "data" / "eq_grid" / "side"
OUT = SCORES / "corr"
PERIODS = tuple(sp.PERIODS)
YEARS = {p: f"{a[:7]} to {b[:7]}" for p, (a, b) in sp.PERIODS.items()}
WINS, GEO, FIN = "har_wins99", "har_geocorr", "fin_riem_ar_xs"
MAIN = (MATRIX, WINS, GEO, FIN, BANK0, BANK, "r3_avg", "ewma", "persistence")
STATS = {"corr": "avgcorr|fisher_se", "index": "index|log_se"}
TEXT = {"corr": "average correlation, squared error of the Fisher transform", "index": "index variance w'Mw, squared error of the log"}
COMPS = tuple((m, MATRIX) for m in MAIN if m != MATRIX) + ((BANK, WINS), (BANK, GEO), (BANK, FIN), (BANK, BANK0), ("r3_avg", BANK))
SET = "A22 average correlation and index variance (experiments/s_corr.py)"


def avg_corr(m: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """m (..., T, n, n), w (T, n) -> rho (..., T), index variance (..., T)."""
    d = np.diagonal(m, axis1=-2, axis2=-1)
    iv = np.einsum("ti,...tij,tj->...t", w, m, w)
    own = (w ** 2 * d).sum(-1)
    s = (w * np.sqrt(d)).sum(-1)
    return (iv - own) / (s ** 2 - own), iv


def self_test() -> None:
    """A matrix with one common correlation r has rho = r for any weights; I and X by direct sums."""
    rng = np.random.default_rng(0)
    n, t = 11, 5
    sd = np.exp(rng.normal(size=(t, n)))
    w = rng.dirichlet(np.ones(n), t)
    w[:, 3] = -0.01
    for r in (0.0, 0.35, 0.9):
        m = (r * np.ones((n, n)) + (1 - r) * np.eye(n)) * sd[:, :, None] * sd[:, None, :]
        rho, iv = avg_corr(m, w)
        assert np.allclose(rho, r, atol=1e-12), (r, rho)
        direct = np.array([sum(w[k, i] * w[k, j] * m[k, i, j] for i in range(n) for j in range(n)) for k in range(t)])
        assert np.allclose(iv, direct, rtol=1e-12)
    a = rng.normal(size=(t, n, 3 * n))
    m = a @ a.transpose(0, 2, 1)
    rho, iv = avg_corr(m, w)
    for k in range(t):
        num = sum(w[k, i] * w[k, j] * m[k, i, j] for i in range(n) for j in range(n) if i != j)
        den = sum(w[k, i] * w[k, j] * np.sqrt(m[k, i, i] * m[k, j, j]) for i in range(n) for j in range(n) if i != j)
        assert abs(rho[k] - num / den) < 1e-12
    assert avg_corr(np.stack([m, 2 * m]), w)[0].shape == (2, t)


class Series:
    def __init__(self, period: str):
        self.period, self.name = period, f"{period}_tick_w70"
        s = standard_series(self.name)
        with np.load(FC / period / self.name / "forecasts.npz", allow_pickle=False) as z:
            self.models, test, F = [str(x) for x in z["names"]], z["test"], np.asarray(z["F"], float)
        with np.load(SCORES / f"{period}_tick" / self.name / "windows.npz", allow_pickle=False) as z:
            assert np.array_equal(z["test"], test) and [str(x) for x in z["names"]] == self.models, self.name
            self.fold, self.date, self.slot = z["fold"], z["date"].astype(str), z["slot"]
            assert [str(r) for r in z["roots"]] == list(s.roots)
        with np.load(SIDE / f"{period}_weights.npz", allow_pickle=False) as z:
            assert np.array_equal(z["dates"].astype("datetime64[D]"), np.asarray(s.dates).astype("datetime64[D]")), self.name
            assert [str(x) for x in z["sectors"]] == list(s.roots), self.name
            day = s.day[test]
            self.w, self.days_used, self.r2, self.sum_w = z["w"][day], z["days_used"][day], z["r2"][day], z["sum_w"][day]
        assert np.isfinite(self.w).all() and np.array_equal(np.asarray(s.dates)[day].astype("datetime64[D]").astype(str), self.date), self.name
        C = s.cov[test]
        self.rho_c, self.iv_c = avg_corr(C, self.w)
        rho_f, iv_f = avg_corr(F, self.w)
        self.rho_f, self.iv_f = dict(zip(self.models, rho_f)), dict(zip(self.models, iv_f))
        self.ok = (np.abs(self.rho_c) < 1) & (self.iv_c > 0) & (np.abs(rho_f) < 1).all(0) & (iv_f > 0).all(0)
        self.X = {"corr": {m: (np.arctanh(np.clip(self.rho_f[m], -1, 1)) - np.arctanh(np.clip(self.rho_c, -1, 1))) ** 2 for m in self.models},
                  "index": {m: (np.log(np.abs(self.iv_f[m])) - np.log(np.abs(self.iv_c))) ** 2 for m in self.models}}
        self.fold_ids = sorted(set(self.fold.tolist()))
        all_pos = [np.flatnonzero(self.fold == j) for j in self.fold_ids]
        self.fold_dates = tuple((str(self.date[p[0]]), str(self.date[p[-1]])) for p in all_pos)
        self.fold_pos = [p[self.ok[p]] for p in all_pos]
        self.n_test, self.n_used = len(test), int(self.ok.sum())

    def mean(self, st: str, m: str) -> float:
        return float(self.X[st][m][self.ok].mean())

    def fold_rel(self, st: str, a: str, b: str) -> np.ndarray:
        x = self.X[st]
        return np.array([(x[a][p].mean() - x[b][p].mean()) / self.mean(st, b) if len(p) else np.nan for p in self.fold_pos])

    def fold_rows(self) -> list:
        return [{"series": self.name, "statistic": STATS[st], "model": m, "fold": j, "first_date": d[0], "last_date": d[1], "n": len(p),
                 "mean": float(self.X[st][m][p].mean()) if len(p) else np.nan}
                for st in STATS for m in self.models for j, d, p in zip(self.fold_ids, self.fold_dates, self.fold_pos)]


def pooled(runs: list, st: str, a: str, b: str) -> dict:
    keys, rel, cal = {}, [], []
    for s in runs:
        rel.append(s.fold_rel(st, a, b))
        cal.append(keys.setdefault(s.fold_dates, len(keys)))
    out = pooled_by_calendar(rel, cal, POOL_BOOT)
    out.update({"n_series": len(rel), "folds": int(sum(len(r) for r in rel))})
    return out


def main() -> None:
    self_test()
    sp.register()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [Series(p) for p in PERIODS]
    models = runs[0].models
    assert all(r.models == models for r in runs)
    scopes = {"pooled": runs, **{r.period: [r] for r in runs}}
    fig, head = {}, []
    for st in STATS:
        for a, b in list(COMPS) + [(m, MATRIX) for m in models if m not in MAIN]:
            for sc, rs in scopes.items():
                x = fig[st, a, b, sc] = pooled(rs, st, a, b)
                head.append({"set": SET, "comparison": f"{TEXT[st]}: {a} vs {b}", "statistic": STATS[st], "a": a, "b": b, "relative_to": b,
                             "scope_kind": "pooled" if sc == "pooled" else "period", "scope": sc, "years": YEARS.get(sc, ""),
                             "n_series": x["n_series"], "n_blocks": x["folds"], "point_pct": round(100 * x["mean"], 4),
                             "lo_pct": round(100 * x["lo"], 4), "hi_pct": round(100 * x["hi"], 4)})
    pd.DataFrame(head).to_csv(OUT / "HEADLINE_CORR.csv", index=False)
    pd.DataFrame([{"statistic": STATS[st], "a": a, "b": b, "scope": sc, **x} for (st, a, b, sc), x in fig.items()]).to_csv(OUT / "pooled.csv", index=False)
    pd.DataFrame([row for r in runs for row in r.fold_rows()]).to_csv(OUT / "folds.csv", index=False)

    levels = []
    for r in runs:
        ok = r.ok
        zc = np.arctanh(r.rho_c[ok])
        levels.append({"series": r.name, "model": "(realised)", "test_windows": r.n_test, "windows_used": r.n_used, "mean_avg_corr": float(r.rho_c[ok].mean()),
                       "sd_avg_corr": float(r.rho_c[ok].std()), "mean_index_vol_annualised_session": float(np.sqrt(252 * 4 * r.iv_c[ok].mean()))})
        for m in models:
            zf = np.arctanh(r.rho_f[m][ok])
            lr = np.log(r.iv_f[m][ok]) - np.log(r.iv_c[ok])
            levels.append({"series": r.name, "model": m, "test_windows": r.n_test, "windows_used": r.n_used, "mean_avg_corr": float(r.rho_f[m][ok].mean()),
                           "sd_avg_corr": float(r.rho_f[m][ok].std()), "mean_index_vol_annualised_session": float(np.sqrt(252 * 4 * r.iv_f[m][ok].mean())),
                           "fisher_mse": r.mean("corr", m), "fisher_rmse": float(np.sqrt(r.mean("corr", m))), "fisher_bias": float((zf - zc).mean()),
                           "corr_of_forecast_and_realised_fisher": float(np.corrcoef(zf, zc)[0, 1]),
                           "log_index_mse": r.mean("index", m), "log_index_rmse": float(np.sqrt(r.mean("index", m))), "log_index_bias": float(lr.mean())})
        np.savez_compressed(OUT / f"windows_{r.name}.npz", models=np.array(models), date=r.date, slot=r.slot, fold=r.fold, ok=r.ok, w=r.w,
                            rho_real=r.rho_c, rho_fore=np.stack([r.rho_f[m] for m in models]), index_var_real=r.iv_c,
                            index_var_fore=np.stack([r.iv_f[m] for m in models]))
    lev = pd.DataFrame(levels)
    lev.to_csv(OUT / "levels.csv", index=False)

    x3 = fig["corr", BANK, MATRIX, "pooled"]
    met = bool(x3["mean"] < 0)
    verdict = {"prediction": "3. Average correlation: r3_rob_slot has the lower error than har_matrix; interval may include zero",
               "figure_pct": round(100 * x3["mean"], 4), "lo_pct": round(100 * x3["lo"], 4), "hi_pct": round(100 * x3["hi"], 4),
               "interval_includes_zero": bool(x3["lo"] <= 0 <= x3["hi"]), "verdict": "met" if met else "not met",
               "per_period_pct": {p: round(100 * fig["corr", BANK, MATRIX, p]["mean"], 4) for p in PERIODS},
               "windows_left_out": {r.name: r.n_test - r.n_used for r in runs}}
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=1))

    def table(st: str, comps) -> str:
        return md(pd.DataFrame([{"A vs B": f"{a} vs {b}", **{sc: pc(fig[st, a, b, sc]) for sc in scopes}} for a, b in comps]))

    def level_table(col: str, fmt: str, realised: bool) -> str:
        rows = []
        for m in (["(realised)"] if realised else []) + [m for m in MAIN]:
            row = {"model": m}
            for r in runs:
                v = lev[(lev.series == r.name) & (lev.model == m)][col].iloc[0]
                row[r.period] = format(v, fmt)
            rows.append(row)
        return md(pd.DataFrame(rows))

    wstat = md(pd.DataFrame([{"series": r.name, "test windows": r.n_test, "left out (rho or index variance out of range)": r.n_test - r.n_used,
                              "test days": len(set(r.date)), "days of the fit: min": int(r.days_used.min()), "sum of weights: min": f"{r.sum_w.min():.3f}",
                              "max": f"{r.sum_w.max():.3f}", "smallest single weight": f"{r.w.min():+.4f}", "windows with a negative weight": int((r.w < 0).any(1).sum()),
                              "R-squared of the fit: min": f"{r.r2.min():.3f}"} for r in runs]))
    L = ["# A22, prediction 3: the average correlation of the eleven sectors", "",
         f"Written {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} by `experiments/s_corr.py` from the forecast matrices the frozen scorer stored "
         "(`results/s_final_forecasts/`), the realised matrices of the series and the daily weights of `experiments/s_build.py` (`data/eq_grid/side/s<k>_weights.npz`). "
         "Nothing is fitted here. Percent; negative = the first model has the lower error; brackets are 95% intervals (fold-level relative difference, "
         "test blocks resampled, 5,000 draws, each period independently), as for the Stein loss.", "",
         "rho(M) = (w' M w - sum_i w_i^2 M_ii) / sum_{i != j} w_i w_j sqrt(M_ii M_jj). Error of a model on a window: (atanh rho(F) - atanh rho(C))^2. "
         "C is the realised matrix as the scorer uses it (shrunk 0.05 toward its diagonal, so its rho is 0.95 times that of the unshrunk matrix; the "
         "forecasts target the same shrunk matrices).", "",
         "## Verdict", "",
         f"Prediction 3 (`r3_rob_slot` has the lower error than `har_matrix`; interval may include zero): pooled {pc(x3)} percent. "
         f"**{verdict['verdict']}**. The interval {'includes zero' if verdict['interval_includes_zero'] else 'does not include zero'}.", "",
         "## Average correlation: relative difference of the mean squared error of the Fisher transform (%)", "", table("corr", COMPS), "",
         "## Description: index variance w' M w, relative difference of the mean squared error of its log (%)", "", table("index", COMPS), "",
         "## Description: mean average correlation, realised and by model (test windows)", "", level_table("mean_avg_corr", ".3f", True), "",
         "Standard deviation of the average correlation over the test windows:", "", level_table("sd_avg_corr", ".3f", True), "",
         "Root mean squared error of the Fisher transform (levels):", "", level_table("fisher_rmse", ".3f", False), "",
         "Mean of atanh rho(F) - atanh rho(C) (bias):", "", level_table("fisher_bias", "+.3f", False), "",
         "Correlation over the test windows of atanh rho(F) with atanh rho(C):", "", level_table("corr_of_forecast_and_realised_fisher", ".3f", False), "",
         "Index variance: root mean squared error of log w'Fw against log w'Cw:", "", level_table("log_index_rmse", ".3f", False), "",
         "Index variance: mean of log w'Fw - log w'Cw (bias):", "", level_table("log_index_bias", "+.3f", False), "",
         "## Weights and windows", "", wstat, "",
         "Every model of the scorer (19) against `har_matrix`, per fold and pooled: `HEADLINE_CORR.csv` (columns of `HEADLINE.csv`), `pooled.csv`, "
         "`folds.csv`, `levels.csv`; per window `windows_<series>.npz` (rho and index variance, realised and by model, and w).", ""]
    (OUT / "CORR.md").write_text("\n".join(L))
    print(f"written {OUT / 'CORR.md'}; prediction 3: {pc(x3)} -> {verdict['verdict']}", flush=True)


if __name__ == "__main__":
    main()
