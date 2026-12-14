"""r3_eig_dev: development comparisons of the frame / variance split (development names only).

    py -m experiments.r3_eig_dev --stage A [--configs <dev names>] [--jobs 6] [--xhg]
    py -m experiments.r3_eig_dev --report [--stage A] [--loss qlike]

Every variant that is ever run is stored as results/r3_eigframe/dev/<config>/<variant>.{npz,json} (per-window losses
and the record of every fold), so the directory is the list of variants tried. `--xhg` runs the stage on the series
with copper removed (17 assets; stored under <config>__xHG); every run also stores the losses of the full forecast
restricted to the 17 assets (`qlike_xhg`).

Stages are sets of named variants (VARIANTS below). The report gives, for each variant, the relative Stein loss
against each of base_har_arith, base_har_geocorr, base_har_wins99 and fin_riem_ar_xs on identical test points.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import r3_eig_common as rc
from spdcov.eigframe import Spec

STAGE_DIR = "dev"
BASE = Spec(align="frt", frame="asset", slow_days=None, rest="ewma", rest_hl=5.0)


def _v(**kw) -> tuple[Spec, None]:
    return BASE.with_(**kw), None


def _g(grid: list[dict], **kw) -> tuple[Spec, list[dict]]:
    return BASE.with_(**kw), grid


FRAMES_A = {
    "asset": dict(frame="asset"),
    "jd": dict(frame="jd"),
    "lowdinL": dict(frame="lowdin"),
    "lowdin20": dict(frame="lowdin", slow_days=20),
    "hedgeL": dict(frame="hedge"),
    "eigL": dict(frame="eig"),
    "eig20": dict(frame="eig", slow_days=20),
    "eigc20": dict(frame="eigc", slow_days=20),
    "pencil20": dict(frame="pencil", slow_days=20),
    "pencil60": dict(frame="pencil", slow_days=60),
}

VARIANTS: dict[str, dict[str, tuple[Spec, list | None]]] = {
    # A: the frame, with the rest from an EWMA (half-life 5 days) or dropped (identity)
    "A": {f"A_{f}_{r}": _v(**kw, rest=r) for f, kw in FRAMES_A.items() for r in ("ewma", "id")},
}


# B: one change at a time from the two best frames of stage A (jd, asset) with the EWMA rest
MODS_B = {
    "hl2": dict(rest_hl=2.0), "hl10": dict(rest_hl=10.0), "hl20": dict(rest_hl=20.0), "hl40": dict(rest_hl=40.0),
    "logewma5": dict(rest="logewma"), "logewma20": dict(rest="logewma", rest_hl=20.0),
    "rcorr5": dict(rest="rcorr"), "rcorr20": dict(rest="rcorr", rest_hl=20.0), "har": dict(rest="har"),
    "coord": dict(coef="coord"), "log": dict(form="log"), "nolevel": dict(level=False), "stein": dict(fit="stein"),
    "coordstein": dict(coef="coord", fit="stein"), "noscale": dict(scale="none"), "online": dict(scale="online"),
    "sfgeo": dict(slotfac="geo"), "clip99": dict(clip_q=0.99), "alwins": dict(align="wins99"),
}
VARIANTS["B"] = {f"B_{f}_{m}": _v(frame=f, **kw) for f in ("jd", "asset") for m, kw in MODS_B.items()}


# C: how fast the frame may move. Frames built from a slow mean of slow_days days, refitted once per fold (every 20
# days), every 5 days or every day; lagged variances recomputed in the current frame (refit) or carried over (carry).
# Plus the rest held at the slow mean: for lowdin / eig / pencil that is the identity in the frame (the pure form of
# the idea, F = W^-T diag(d^) W^-1); for the fixed frames it is the correlation matrix of the slow mean.
VARIANTS["C"] = {}
for _f in ("lowdin", "eig", "pencil"):
    for _sd in (5, 20, 60):
        for _rf in (None, 5, 1):
            if _rf is None and (_f, _sd) in (("lowdin", 20), ("eig", 20), ("pencil", 20), ("pencil", 60)):
                continue                                        # already in stage A
            VARIANTS["C"][f"C_{_f}{_sd}_r{_rf or 'fold'}"] = _v(frame=_f, slow_days=_sd, refit_days=_rf)
    for _rf in (5, 1):
        VARIANTS["C"][f"C_{_f}20_r{_rf}_carry"] = _v(frame=_f, slow_days=20, refit_days=_rf, history="carry")
for _sd in (5, 20, 60):
    VARIANTS["C"][f"C_lowdin{_sd}_r1_id"] = _v(frame="lowdin", slow_days=_sd, refit_days=1, rest="id")
    VARIANTS["C"][f"C_pencil{_sd}_r1_id"] = _v(frame="pencil", slow_days=_sd, refit_days=1, rest="id")
for _f in ("asset", "jd"):
    for _sd in (20, 60):
        VARIANTS["C"][f"C_{_f}_slow{_sd}"] = _v(frame=_f, slow_days=_sd, rest="slow")


# D: two frames, nested. The smooth matrix that supplies the correlations of the outer frame (asset or jd) is itself
# a frame forecast: fast variances in an inner frame (eigenvectors / pencil of a slow mean) around a slow matrix.
INNER_D = {
    "eigL_e20": dict(frame="eig", slow_days=None, rest="ewma", rest_hl=20.0),
    "eig20_e20": dict(frame="eig", slow_days=20, rest="ewma", rest_hl=20.0),
    "eigc20_e20": dict(frame="eigc", slow_days=20, rest="ewma", rest_hl=20.0),
    "pencil20_e20": dict(frame="pencil", slow_days=20, rest="ewma", rest_hl=20.0),
    "pencil60_e20": dict(frame="pencil", slow_days=60, rest="ewma", rest_hl=20.0),
    "pencil20_e5": dict(frame="pencil", slow_days=20, rest="ewma", rest_hl=5.0),
    "pencil20_e60": dict(frame="pencil", slow_days=20, rest="ewma", rest_hl=60.0),
    "pencil20_id": dict(frame="pencil", slow_days=20, rest="id"),
    "lowdin20_e20": dict(frame="lowdin", slow_days=20, rest="ewma", rest_hl=20.0),
}
VARIANTS["D"] = {f"D_{o}_n_{i}": _v(frame=o, rest="nest", inner=BASE.with_(scale="none", **kw))
                 for o in ("asset", "jd") for i, kw in INNER_D.items()}
VARIANTS["D"]["D_asset_n_jd_e5"] = _v(frame="asset", rest="nest", inner=BASE.with_(scale="none", frame="jd", rest="ewma", rest_hl=5.0))
VARIANTS["D"]["D_asset_n_jd_e20"] = _v(frame="asset", rest="nest", inner=BASE.with_(scale="none", frame="jd", rest="ewma", rest_hl=20.0))

# E: the half-life of the EWMA that supplies the correlations, fixed and chosen per fold on the validation block
HL_GRID = [{"rest_hl": h} for h in (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)]
VARIANTS["E"] = {}
for _f in ("jd", "asset"):
    for _h in (0.5, 1.0, 3.0):
        VARIANTS["E"][f"E_{_f}_hl{_h:g}"] = _v(frame=_f, rest_hl=_h)
    VARIANTS["E"][f"E_{_f}_hlgrid"] = _g(HL_GRID, frame=_f)
    VARIANTS["E"][f"E_{_f}_hlgrid_plain"] = _g(HL_GRID, frame=_f, scale="none", level=False)


# F: the correlations from a filter on the tangent principal components (one gain per direction), after the split of
# the loss showed that the references forecast the correlations better and the variances worse than stages A to E
VARIANTS["F"] = {}
for _f in ("jd", "asset", "lowdin20"):
    _kw = dict(frame="lowdin", slow_days=20) if _f == "lowdin20" else dict(frame=_f)
    for _b in ("pca", "persist"):
        for _m in ("pick", "ols"):
            VARIANTS["F"][f"F_{_f}_tpca_{_b}_{_m}"] = _v(**_kw, rest="tpca", rest_basis=_b, rest_mode=_m)
VARIANTS["F"]["F_pencil20_tpca_pca_pick"] = _v(frame="pencil", slow_days=20, rest="tpca")
VARIANTS["F"]["F_eig20_tpca_pca_pick"] = _v(frame="eig", slow_days=20, rest="tpca")


# G: the correlations of the fast EWMA shrunk towards the long-run correlations in the frame (fixed weights, and
# half-life and weight chosen per fold on the validation block)
HLSH_GRID = [{"rest_hl": h, "rest_shrink": a} for h in (1.0, 2.0, 3.0, 5.0, 10.0) for a in (0.0, 0.15, 0.3, 0.5)]
VARIANTS["G"] = {}
for _f in ("jd", "asset"):
    for _h in (1.0, 3.0):
        for _a in (0.15, 0.3, 0.5):
            VARIANTS["G"][f"G_{_f}_hl{_h:g}_sh{_a:g}"] = _v(frame=_f, rest_hl=_h, rest_shrink=_a)
    VARIANTS["G"][f"G_{_f}_grid"] = _g(HLSH_GRID, frame=_f)
    VARIANTS["G"][f"G_{_f}_grid_plain"] = _g(HLSH_GRID, frame=_f, scale="none", level=False)
VARIANTS["G"]["G_lowdin5_r1_grid"] = _g(HLSH_GRID, frame="lowdin", slow_days=5, refit_days=1)


# H: the joint diagonaliser from another lag or more matrices; the average of the forecasts of two frames
VARIANTS["H"] = {
    "H_jd_lagday_hl3": _v(frame="jd", rest_hl=3.0, jd_lag="day"),
    "H_jd_top10_hl3": _v(frame="jd", rest_hl=3.0, jd_top=10),
    "H_jd_top100_hl3": _v(frame="jd", rest_hl=3.0, jd_top=100),
    "H_asset+jd_hl3": _v(frame="asset+jd", rest_hl=3.0),
    "H_asset+jd_hl2": _v(frame="asset+jd", rest_hl=2.0),
    "H_asset+jd_hlgrid_plain": _g(HL_GRID, frame="asset+jd", scale="none", level=False),
    "H_asset+jd+lowdin_hl3": _v(frame="asset+jd+lowdin", slow_days=5, refit_days=5, rest_hl=3.0),
    "H_asset+jd+pencil_hl3": _v(frame="asset+jd+pencil", slow_days=20, rest_hl=3.0),
    "H_jd+pencil_hl3": _v(frame="jd+pencil", slow_days=20, rest_hl=3.0),
}

# I: after the 17-asset re-runs (the jd frame gains 2 to 3.5% when HG is absent from its input, the asset frame does
# not): the moment behind the jd frame made robust by capping the norm of the chart logs
VARIANTS["I"] = {}
for _q in (0.99, 0.95, 0.5, 0.0):
    VARIANTS["I"][f"I_jd_clip{_q:g}_hl3"] = _v(frame="jd", rest_hl=3.0, jd_clip=_q)
    VARIANTS["I"][f"I_asset+jd_clip{_q:g}_hl3"] = _v(frame="asset+jd", rest_hl=3.0, jd_clip=_q)


CANDIDATES = ["H_asset+jd_hl3", "H_asset+jd_hlgrid_plain", "E_jd_hl3", "E_asset_hl3"]


def find(variant: str) -> tuple[Spec, list | None]:
    for stage in VARIANTS.values():
        if variant in stage:
            return stage[variant]
    raise KeyError(variant)


def collect(loss: str = "qlike", tag: str = "", stage: str | None = None, configs: list[str] | None = None) -> dict:
    """{variant: {config: {ref: compare-dict, "loss": mean}}} for every stored variant (of a stage: by prefix)."""
    out: dict = {}
    for c in (configs or rc.DEV):
        names = [v for v in rc.variants_of(STAGE_DIR, c, tag) if stage is None or v.startswith(stage + "_")]
        if not names:
            continue
        data = rc.Data(c)
        rl = rc.ref_losses(data)
        bi = rc.boot_index(len(data.idx), data.block)
        for v in names:
            d = rc.load_variant(STAGE_DIR, c, v, tag)
            key = loss
            if key not in d:
                continue
            row = {"loss": float(d[key].mean())}
            for r in rc.MAIN_REFS:
                rkey = loss if not tag else loss + "_xhg"       # 17-asset run: against the references' 17-asset losses
                if r in rl and rkey in rl[r]:
                    row[r] = rc.compare(d[key], rl[r][rkey], data.block, data.fold_pos, bi)
            out.setdefault(v, {})[c] = row
    return out


def summary_rows(res: dict) -> list[dict]:
    rows = []
    for v, per in res.items():
        row = {"variant": v, "n_configs": len(per)}
        for r in rc.MAIN_REFS:
            rel = [per[c][r]["rel"] for c in per if r in per[c]]
            row[r] = float(np.mean(rel)) if rel else np.nan
            row[r + "_wins"] = int(sum(x < 0 for x in rel))
        row["both"] = int(sum(all(per[c][r]["rel"] < 0 for r in ("fin_riem_ar_xs", "base_har_arith" if "six" not in c else "base_har_wins99")
                                  if r in per[c]) for c in per))
        row["per"] = {c: per[c]["fin_riem_ar_xs"]["rel"] for c in per if "fin_riem_ar_xs" in per[c]}
        row["per_w"] = {c: per[c]["base_har_wins99"]["rel"] for c in per if "base_har_wins99" in per[c]}
        rows.append(row)
    rows.sort(key=lambda r: r["fin_riem_ar_xs"])
    return rows


SHORT = {"v2_daily": "v2d", "v2_half": "v2h", "v2_w70": "v2w70", "v2_six35": "v2s35", "tick_daily": "td", "tick_half": "th",
         "tick_w70": "tw70", "tick_w35": "tw35", "tick_w15": "tw15", "tick_six35": "ts35", "tick_six15": "ts15"}


def report(stage: str | None, loss: str, tag: str, configs: list[str] | None = None) -> str:
    res = collect(loss, tag, stage, configs)
    rows = summary_rows(res)
    cfgs = [c for c in (configs or rc.DEV) if any(c in r["per"] for r in rows)]
    L = [f"### {loss}{' (copper removed, 17-asset run)' if tag else ''}: mean over series of the relative loss against each reference "
         "(negative: better); `both` = series where the variant beats fin_riem_ar_xs and the classical reference; then per series against "
         "fin_riem_ar_xs / base_har_wins99", "",
         "| variant | n | vs arith | vs geocorr | vs wins99 | vs riem_ar_xs | both | " + " | ".join(SHORT[c] for c in cfgs) + " |",
         "|---|---|---|---|---|---|---|" + "---|" * len(cfgs)]
    for r in rows:
        per = " | ".join(f"{100 * r['per'][c]:+.1f} / {100 * r['per_w'][c]:+.1f}" if c in r["per"] else "" for c in cfgs)
        L.append(f"| {r['variant']} | {r['n_configs']} | {rc.pct(r['base_har_arith'])} | {rc.pct(r['base_har_geocorr'])} | "
                 f"{rc.pct(r['base_har_wins99'])} | {rc.pct(r['fin_riem_ar_xs'])} | {r['both']} | {per} |")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=None)
    ap.add_argument("--configs", nargs="+", default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--xhg", action="store_true")
    ap.add_argument("--variants", nargs="+", default=None, help="run these named variants (of any stage) instead of a stage")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--loss", default="qlike")
    args = ap.parse_args()
    configs = args.configs or rc.DEV
    for c in configs:
        rc.check_name(c)
    if args.xhg:
        configs = [c for c in configs if "HG" in rc.Data(c).roots]
    if not args.report:
        todo = VARIANTS[args.stage] if args.variants is None else {v: find(v) for v in args.variants}
        errors = rc.run_stage(configs, todo, STAGE_DIR, drop=("HG",) if args.xhg else (), jobs=args.jobs)
        for e in errors:
            print("ERROR", e, flush=True)
        print(f"{len(todo)} variants on {len(configs)} series, {len(errors)} errors", flush=True)
    tag = "__xHG" if args.xhg else ""
    print(report(args.stage, args.loss, tag, configs))
    if not args.xhg and args.loss == "qlike":
        print()
        print(report(args.stage, "qlike_xhg", "", [c for c in configs if "six" not in c]).replace("### qlike_xhg", "### qlike on the 17 assets without copper (submatrix of the 18-asset forecast)"))


if __name__ == "__main__":
    main()
