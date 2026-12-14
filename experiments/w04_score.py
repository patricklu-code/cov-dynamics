"""w04: score the frozen lists on the wide universe and write the table and the figure of idea 3.

    py -m experiments.w04_score [--configs <name ...>] [--n-boot 2000] [--no-f9]

For every configuration (default: every wide tick series that has forecasts):

1. `experiments.f9_final.score_config` (the project's scorer, unchanged) with its output folder set to
   results/w_wide/scores/<config>/ instead of results/f9_scores/final/, so that the group files of the other
   configurations (development.md, hold.md) are not rewritten. It gives models.csv, per_fold.csv, questions.csv.
2. The comparisons of idea 3, with the same per-window losses, the same circular block bootstrap (blocks of
   max(10, 5 x windows per day) windows, 2000 resamples, seed 0, the same resamples for every model) and the
   same Diebold-Mariano test (spdcov.evaluate.diebold_mariano), through f9_final.compare:
     candidates          fin_riem_ar_xs, fin_riem_ard_xs, ae_final_tpca (fixed in the request) and every
                         r3_*.npz in the folder (round-three finalists, when they have been run)
     best classical      the base_* model with the lowest mean loss in the configuration (chosen on the test
                         losses, which favours the classical side); also against base_har_arith, the reference
                         fixed in the plan
     best of three       the candidate of the three with the lowest mean loss (chosen on the test losses, which
                         favours the geometric side), against the best classical model
     transport / chart   fin_riem_ar against fin_le_ar;  Euclidean / transport: fin_euc_ar against fin_riem_ar
   `rel` = loss of A / loss of B - 1 (negative: A better).
Outputs in results/w_wide/scores/: models.csv, comparisons.csv, table.md; results/w_wide/wide_stein_vs_n.png.
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import f9_final
from experiments.f9_score import check_forecast
from spdcov import evaluate as ev
from spdcov import wide
from spdcov.data import standard_folds, standard_series

OUT = wide.ROOT / "results" / "w_wide"
SCORES = OUT / "scores"
CANDIDATES = ("fin_riem_ar_xs", "fin_riem_ard_xs", "ae_final_tpca")
R3 = ("r3_rob_slot", "r3_rob_lead", "r3_eig_aj", "r3_eig_jd", "r3_avg")     # round-three finalists, in this order in the tables
REFERENCE = "base_har_arith"
LOSSES = ("qlike", "frobenius")
LOSS_NAME = {"qlike": "Stein", "frobenius": "Frobenius"}
WINDOW_COLOUR = {15: "#d62728", 35: "#ff7f0e", 70: "#2ca02c", 280: "#1f77b4"}
YLIM = (-10.0, 16.0)                      # per cent; points beyond are drawn at the edge with their value
PERIOD_NAME = {"dev": "2024-26 (development)", "hold": "2022-24 (validation)", "pre": "2021-22 (test)"}


def score_one(config: str, n_boot: int, run_f9: bool) -> tuple[list[dict], list[dict]]:
    period, n, base = wide.parse(config)
    series = standard_series(config)
    folds = standard_folds(series)
    idx = ev.test_index(folds)
    folder = f9_final.FORECASTS / config
    if run_f9:
        f9_final.score_config(config, out=SCORES / config, n_boot=n_boot, series=series, folds=folds, log=lambda s: print(s, flush=True))
    good, skipped, _ = f9_final.load(folder, series.cov, idx)
    for p in sorted(folder.glob("r3_*.npz")):
        with np.load(p) as z:
            ft, why = check_forecast(z["F"], series.cov, idx)
        if ft is None:
            skipped[p.stem] = why
        else:
            good[p.stem] = ft
    if skipped:
        print(f"  {config}: skipped {skipped}", flush=True)
    c = series.cov[idx]
    per_obs = {m: {"qlike": ev.loss_qlike(f, c), "frobenius": ev.loss_frobenius(f, c)} for m, f in good.items()}
    block = max(10, 5 * series.per_day)
    bi = f9_final.boot_index(len(idx), block, n_boot)
    bm = {m: {k: f9_final.boot_means(per_obs[m][k], bi) for k in LOSSES} for m in good}
    fold_pos = [np.flatnonzero(np.isin(idx, f.test)) for f in folds]
    common = {"config": config, "period": period, "n_assets": n, "window": int(series.window), "per_day": series.per_day, "n_test": int(len(idx)),
              "n_folds": len(folds), "shrink": float(series.shrink), "rule_size": bool(n in wide.load_universe()["sizes"])}

    models = []
    for m in good:
        row = {**common, "model": m}
        for k in LOSSES:
            row[k] = float(per_obs[m][k].mean())
            if "base_ewma" in good:
                row[k + "_vs_ewma"] = float(per_obs[m][k].mean() / per_obs["base_ewma"][k].mean())
        models.append(row)

    comps = []
    bases = [m for m in good if m.startswith("base_")]
    r3 = sorted(m for m in good if m.startswith("r3_"))

    def block(po: dict, means: dict, scope: str) -> None:
        def add(kind: str, a: str, b: str, k: str, note: str = "") -> None:
            if a not in good or b not in good:
                return
            r = f9_final.compare(po[a][k], po[b][k], means[a][k], means[b][k], fold_pos)
            comps.append({**common, "scope": scope, "comparison": kind, "A": a, "B": b, "loss": LOSS_NAME[k], **r, "note": note})

        for k in LOSSES:
            best_base = min(bases, key=lambda m: po[m][k].mean()) if bases else None
            have = [m for m in CANDIDATES if m in good]
            best_cand = min(have, key=lambda m: po[m][k].mean()) if have else None
            for a in list(CANDIDATES) + r3:
                if best_base:
                    add("candidate vs best classical", a, best_base, k)
                add("candidate vs reference", a, REFERENCE, k)
                if a in r3:
                    add("candidate vs fin_riem_ar_xs", a, "fin_riem_ar_xs", k)
            if best_base and best_cand:
                add("best of three vs best classical", best_cand, best_base, k, note=f"{len(have)} of 3 candidates present")
            add("transport vs log chart", "fin_riem_ar", "fin_le_ar", k)
            add("Euclidean vs transport", "fin_euc_ar", "fin_riem_ar", k)

    block(per_obs, bm, "all")
    # Sensitivity, added after the series were seen (not part of the rule): the same forecasts scored without the last
    # contract of the largest universe (leading block of forecast and target). No model is refitted.
    if n == max(wide.load_universe()["sizes"]):
        last = series.roots[-1]
        po2 = {m: {"qlike": ev.loss_qlike(f[:, :-1, :-1], c[:, :-1, :-1]), "frobenius": ev.loss_frobenius(f[:, :-1, :-1], c[:, :-1, :-1])} for m, f in good.items()}
        bm2 = {m: {k: f9_final.boot_means(po2[m][k], bi) for k in LOSSES} for m in good}
        block(po2, bm2, f"without {last}")
    return models, comps


def pct(x) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}%"


def cell(r) -> str:
    return f"{pct(r.rel)} [{pct(r.ci95_lo)}, {pct(r.ci95_hi)}] p={r.dm_p:.2f}, {int(r.folds_A_better)}/{int(r.n_folds)}"


def write_table(models: pd.DataFrame, comps: pd.DataFrame) -> None:
    L = ["# Wide universe: scores", "",
         f"Written by experiments/w04_score.py on {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC. `rel` = loss of A / loss of B - 1, negative when A "
         "(the geometric or low-dimensional model) is better; brackets: 95% circular-block-bootstrap interval; p: Diebold-Mariano, two-sided; "
         "k/K: test blocks in which A has the lower loss. The best classical model and the best of the three candidates are chosen "
         "on the test losses of the configuration (the first favours the classical side, the second the geometric side). "
         "n with a star: a size that is not in the universe rule (the largest universe without its last contract, models refitted; "
         "experiments/w05_sensitivity.py), added after the series were seen.", ""]
    for period in [p for p in ("dev", "hold", "pre") if (comps.period == p).any()]:
        ca = comps[comps.period == period]
        cp, mp = ca[ca.scope == "all"], models[models.period == period]
        sens = ca[(ca.scope != "all") & (ca.loss == "Stein")]
        S = []
        if len(sens):
            S += [f"## {PERIOD_NAME[period]}: the largest universe scored {sens.scope.iloc[0]} (Stein loss; same forecasts, the last contract removed "
                  "from forecast and target; added after the series were seen, not part of the rule)", "",
                  "| window | best classical | fin_riem_ar_xs | fin_riem_ard_xs | ae_final_tpca | best of three vs best classical |", "|---|---|---|---|---|---|"]
            for w, d in sens.groupby("window", sort=True):
                cb = d[d.comparison == "candidate vs best classical"].set_index("A")
                bb = d[d.comparison == "best of three vs best classical"]
                cells = [cell(cb.loc[a]) if a in cb.index else "not run" for a in CANDIDATES]
                S.append(f"| {w} | {cb.B.iloc[0] if len(cb) else ''} | " + " | ".join(cells) + f" | {bb.A.iloc[0] + ': ' + cell(bb.iloc[0]) if len(bb) else ''} |")
            S.append("")
        for k in LOSSES:
            ck = cp[cp.loss == LOSS_NAME[k]]
            L += [f"## {PERIOD_NAME[period]}: {LOSS_NAME[k]} loss", "",
                  "| window | n | test windows | best classical (loss / EWMA) | fin_riem_ar_xs | fin_riem_ard_xs | ae_final_tpca | best of three vs best classical |"
                  + (" fin_riem_ar_xs vs base_har_arith |" if k == "qlike" else ""),
                  "|---|---|---|---|---|---|---|---|" + ("---|" if k == "qlike" else "")]
            for (w, n), d in ck.groupby(["window", "n_assets"], sort=True):
                cb = d[d.comparison == "candidate vs best classical"].set_index("A")
                bb = d[d.comparison == "best of three vs best classical"]
                best_base = cb.B.iloc[0] if len(cb) else (bb.B.iloc[0] if len(bb) else "")
                mm = mp[(mp.window == w) & (mp.n_assets == n) & (mp.model == best_base)]
                ratio = f"{mm[k + '_vs_ewma'].iloc[0]:.3f}" if len(mm) and (k + "_vs_ewma") in mm else ""
                cells = [cell(cb.loc[a]) if a in cb.index else "not run" for a in CANDIDATES]
                best = f"{bb.A.iloc[0]}: {cell(bb.iloc[0])}" if len(bb) else ""
                star = "" if bool(d.rule_size.iloc[0]) else "*"
                row = f"| {w} | {n}{star} | {int(d.n_test.iloc[0])} | {best_base} ({ratio}) | " + " | ".join(cells) + f" | {best} |"
                if k == "qlike":
                    ref = d[(d.comparison == "candidate vs reference") & (d.A == "fin_riem_ar_xs")]
                    row += f" {cell(ref.iloc[0]) if len(ref) else ''} |"
                L.append(row)
            L.append("")
        L += S
        r3 = [m for m in R3 if m in set(cp.A)] + sorted(m for m in cp.A.unique() if m.startswith("r3_") and m not in R3)
        for k in (LOSSES if r3 else ()):
            ck = cp[(cp.loss == LOSS_NAME[k]) & cp.A.isin(r3)]
            for kind, title in (("candidate vs best classical", "against the best classical model"), ("candidate vs fin_riem_ar_xs", "against fin_riem_ar_xs")):
                L += [f"## {PERIOD_NAME[period]}: round-three finalists {title}, {LOSS_NAME[k]} loss", "",
                      "| window | n | " + ("best classical | " if "classical" in kind else "") + " | ".join(r3) + " |", "|---|---|" + ("---|" if "classical" in kind else "") + "---|" * len(r3)]
                for (w, n), d in ck[ck.comparison == kind].groupby(["window", "n_assets"], sort=True):
                    x = d.set_index("A")
                    star = "" if bool(d.rule_size.iloc[0]) else "*"
                    L.append(f"| {w} | {n}{star} | " + (f"{d.B.iloc[0]} | " if "classical" in kind else "") + " | ".join(cell(x.loc[a]) if a in x.index else "not run" for a in r3) + " |")
                L.append("")
        if r3 and len(sens):
            d3 = sens[sens.A.isin(r3) & (sens.comparison == "candidate vs best classical")]
            L += [f"## {PERIOD_NAME[period]}: round-three finalists, the largest universe scored {sens.scope.iloc[0]} (Stein loss; same forecasts)", "",
                  "| window | best classical | " + " | ".join(r3) + " |", "|---|---|" + "---|" * len(r3)]
            for w, d in d3.groupby("window", sort=True):
                x = d.set_index("A")
                L.append(f"| {w} | {d.B.iloc[0]} | " + " | ".join(cell(x.loc[a]) if a in x.index else "not run" for a in r3) + " |")
            L.append("")
        ck = cp[cp.loss == "Stein"]
        L += [f"## {PERIOD_NAME[period]}: transport against the log chart, and Euclidean against transport (Stein loss)", "",
              "| window | n | fin_riem_ar vs fin_le_ar | fin_euc_ar vs fin_riem_ar |", "|---|---|---|---|"]
        for (w, n), d in ck.groupby(["window", "n_assets"], sort=True):
            x, y = d[d.comparison == "transport vs log chart"], d[d.comparison == "Euclidean vs transport"]
            L.append(f"| {w} | {n}{'' if bool(d.rule_size.iloc[0]) else '*'} | {cell(x.iloc[0]) if len(x) else 'not run'} | {cell(y.iloc[0]) if len(y) else 'not run'} |")
        L.append("")
        L += [f"## {PERIOD_NAME[period]}: mean Stein loss as a ratio to base_ewma", ""]
        piv = mp.pivot_table(index="model", columns=["window", "n_assets"], values="qlike_vs_ewma")
        order = [m for m in list(f9_final.BASE) + list(f9_final.FIN) + ["ae_final_tpca"] + r3 if m in piv.index]
        piv = piv.loc[order]
        rule_sizes = set(wide.load_universe()["sizes"])
        L += ["| model | " + " | ".join(f"w{w} n{n}{'' if n in rule_sizes else '*'}" for w, n in piv.columns) + " |", "|---|" + "---|" * len(piv.columns)]
        for m, row in piv.iterrows():
            lo = piv.min(axis=0)
            L.append(f"| {m} | " + " | ".join(("" if not np.isfinite(v) else f"**{v:.3f}**" if v == lo[c] else f"{v:.3f}") for c, v in row.items()) + " |")
        L.append("")
    (SCORES / "table.md").write_text("\n".join(L) + "\n")


def figure(comps: pd.DataFrame, cols=None, file: str = "wide_stein_vs_n.png", what: str = "the geometric and low-dimensional models") -> None:
    periods = [p for p in ("dev", "hold", "pre") if (comps.period == p).any()]
    cols = list(CANDIDATES) + ["best of three"] if cols is None else list(cols)
    fig, axes = plt.subplots(len(periods), len(cols), figsize=(3.6 * len(cols), 3.3 * len(periods)), sharey="row", squeeze=False)
    st = comps[(comps.loss == "Stein") & (comps.scope == "all")]
    for i, period in enumerate(periods):
        for j, col in enumerate(cols):
            ax = axes[i, j]
            if col == "best of three":
                d = st[(st.period == period) & (st.comparison == "best of three vs best classical")]
            else:
                d = st[(st.period == period) & (st.comparison == "candidate vs best classical") & (st.A == col)]
            ws = sorted(d.window.unique())
            for q, w in enumerate(ws):
                colour = WINDOW_COLOUR.get(int(w), "k")
                for rule in (True, False):
                    dw = d[(d.window == w) & (d.rule_size == rule)].sort_values("n_assets")
                    if not len(dw):
                        continue
                    x = dw.n_assets.to_numpy() + (q - (len(ws) - 1) / 2) * 0.3
                    y, lo, hi = (np.clip(100 * dw[c].to_numpy(), YLIM[0] + 0.5, YLIM[1] - 1.5) for c in ("rel", "ci95_lo", "ci95_hi"))
                    ax.errorbar(x, y, yerr=[y - lo, hi - y], marker="o", ms=4, lw=1.3 if rule else 0,
                                elinewidth=1.0, capsize=2, color=colour, mfc=colour if rule else "white", label=f"{int(w)} min" if rule else None)
                    for xi, yi, v in zip(x, y, 100 * dw.rel.to_numpy()):
                        if v != yi:                      # off the scale: drawn at the edge, the value written next to it
                            ax.annotate(f"{v:+.0f}%", (xi, yi), textcoords="offset points", xytext=(-3, 3), ha="right", fontsize=6.5, color=colour)
            ax.set_ylim(*YLIM)
            ax.axhline(0, color="k", lw=0.8)
            ax.axhline(-3, color="0.5", lw=0.8, ls="--")
            ax.set_xticks(sorted(d.n_assets.unique()))
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(col, fontsize=10)
            if i == len(periods) - 1:
                ax.set_xlabel("number of contracts")
            if j == 0:
                ax.set_ylabel(f"{PERIOD_NAME[period]}\nStein loss against the best classical model, %", fontsize=8)
            if i == 0 and j == 0:
                ax.legend(fontsize=7, title="window", title_fontsize=7)
    fig.suptitle(f"Wide universe: Stein loss of {what} relative to the best classical model\n"
                 "(negative: better; bars: 95% block-bootstrap intervals; dashed: the predicted 3%; open markers: 39 = the 40 without SR3, not in the rule;\n"
                 "points beyond the scale are drawn at its edge with their value)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / file, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-f9", action="store_true", help="skip the per-configuration files of f9_final (table and figure only)")
    args = ap.parse_args()
    SCORES.mkdir(parents=True, exist_ok=True)
    built = sorted(p.stem for p in (wide.WIDE / "cov").glob("*_tick_*.npz") if not p.stem.startswith("pre_"))
    configs = args.configs or [c for c in built if any((f9_final.FORECASTS / c).glob("*.npz"))]
    m_path, c_path = SCORES / "models.csv", SCORES / "comparisons.csv"
    models = pd.read_csv(m_path) if m_path.exists() else pd.DataFrame()
    comps = pd.read_csv(c_path) if c_path.exists() else pd.DataFrame()
    for config in configs:
        t0 = time.time()
        m, c = score_one(config, args.n_boot, not args.no_f9)
        if len(models):
            models, comps = models[models.config != config], comps[comps.config != config]
        models = pd.concat([models, pd.DataFrame(m)], ignore_index=True)
        comps = pd.concat([comps, pd.DataFrame(c)], ignore_index=True)
        models.to_csv(m_path, index=False)
        comps.to_csv(c_path, index=False)
        print(f"{config}: {len(m)} models scored in {time.time() - t0:.0f} s", flush=True)
    if len(comps):
        write_table(models, comps)
        figure(comps)
        r3 = [m for m in R3 if m in set(comps.A)]
        if r3:
            figure(comps, r3, "wide_stein_vs_n_r3.png", "the round-three finalists")
        (SCORES / "settings.json").write_text(json.dumps({"n_boot": args.n_boot, "seed": 0, "block": "max(10, 5 x windows per day)",
                                                          "candidates": CANDIDATES, "reference": REFERENCE, "configs": sorted(comps.config.unique())}, indent=1))
        print(f"wrote {SCORES / 'table.md'} and {OUT / 'wide_stein_vs_n.png'}")


if __name__ == "__main__":
    main()
