"""w03: run the frozen model lists on configuration names of the wide universe.

    py -m experiments.w03_run --configs <name ...> --families base fin ae [--jobs 8] [--folds N] [--dcc] [--bekk]

Nothing is designed or tuned here. The models are the frozen ones and are called through their own code:

    base  experiments.f0_final.run_config, with its list cut to base_persistence, base_ewma, base_har_arith,
          base_har_geocorr, base_har_wins99 (and base_dcc_wins99 with --dcc, base_bekk with --bekk). f0_final has no
          flag for a subset, so this wrapper sets its module constants MODELS and DCC_MODELS before the call; the
          model code is untouched.
    fin   experiments.f1_final.run_config, unchanged: fin_riem_ar, fin_le_ar, fin_euc_ar, fin_riem_ar_xs,
          fin_riem_ard_xs, fin_le_kf_xs.
    ae    ae_final_tpca only. experiments.a_final.run_fold also fits ae_final_net and ae_final_n2n, and the latter
          looks up half-sample matrices by configuration name (experiments.a1_common.halves), which does not
          know the wide names. `tpca_fold` below is the part of a_final.run_fold that produces ae_final_tpca,
          with the same calls and constants; `--verify <existing config>` checks that it reproduces the stored
          ae_final_tpca forecasts of an existing configuration exactly.

`--folds N` runs the first N folds only and saves nothing (timing). Forecasts go to results/forecasts/<config>/
as for every other configuration. Timings are appended to results/w_wide/timings.csv.
"""
from __future__ import annotations

import argparse
import datetime
import resource
import time

import numpy as np

from spdcov import wide
from spdcov.data import forecast_path

OUT = wide.ROOT / "results" / "w_wide"
BASE_MODELS = ("base_persistence", "base_ewma", "base_har_arith", "base_har_geocorr", "base_har_wins99")
FIN_MODELS = ("fin_riem_ar", "fin_le_ar", "fin_euc_ar", "fin_riem_ar_xs", "fin_riem_ard_xs", "fin_le_kf_xs")


def log_timing(config: str, family: str, seconds: float, jobs: int, folds, note: str = "") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "timings.csv"
    if not path.exists():
        path.write_text("written,config,family,seconds,jobs,folds,peak_rss_gb_children,note\n")
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    with path.open("a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime())},{config},{family},{seconds:.0f},{jobs},{'all' if folds is None else folds},{rss:.1f},{note}\n")


def run_base(config: str, jobs: int, folds, dcc: bool, bekk: bool) -> None:
    from experiments import f0_final
    models = BASE_MODELS + (("base_dcc_wins99",) if dcc else ()) + (("base_bekk",) if bekk else ())
    f0_final.MODELS = tuple(m for m in f0_final.MODELS if m in models)          # the frozen order
    f0_final.DCC_MODELS = tuple(m for m in f0_final.DCC_MODELS if m in models)
    f0_final.run_config(config, jobs, folds, save=folds is None, log=lambda s: print(s, flush=True))


def run_fin(config: str, jobs: int, folds) -> None:
    from experiments import f1_final
    f1_final.run_config(config, jobs, folds, save=folds is None)


def tpca_fold(name: str, fold_id: int) -> dict:
    """ae_final_tpca on one fold: the lines of experiments.a_final.run_fold that produce it."""
    from experiments.a_final import LATENT, MODELS
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    t0 = time.time()
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    cov, slot = series.cov, series.slot
    tr, te = fold.train, fold.test
    prep = ae.fold_targets(cov, slot, tr, (), by_slot=True)
    encoders = {"tpca8": ae.TangentPCA.fit(prep["x"], LATENT)}
    fc, m = ae.fold_forecasts(cov, slot, tr, te, prep["chart"], encoders, per_day=series.per_day)
    key = MODELS["ae_final_tpca"]
    print(f"done {name} fold {fold_id} in {time.time() - t0:.0f} s", flush=True)
    return {"fold": fold_id, "test": te, "F": fc[key][te], "meta": m[key], "seconds": time.time() - t0}


def run_ae(config: str, jobs: int, folds, save: bool = True) -> np.ndarray:
    from joblib import Parallel, delayed
    from experiments.a_final import DESCRIPTION, LATENT, SEED
    from spdcov.data import save_forecast, standard_folds, standard_series
    from spdcov.evaluate import score, test_index

    series = standard_series(config)
    all_folds = standard_folds(series)
    ids = list(range(len(all_folds))) if folds is None else list(range(folds))
    res = Parallel(n_jobs=min(jobs, 8, len(ids)))(delayed(tpca_fold)(config, f) for f in ids)
    res.sort(key=lambda r: r["fold"])
    f = np.full(series.cov.shape, np.nan)
    for r in res:
        f[r["test"]] = r["F"]
    idx = np.concatenate([r["test"] for r in res])
    w = np.linalg.eigvalsh(f[idx])
    assert np.isfinite(f[idx]).all() and (w[:, 0] > 0).all(), f"{config} ae_final_tpca: forecast not finite or not positive definite"
    if folds is not None or not save:
        print(f"{config}: ae_final_tpca on {len(idx)} windows of folds {ids}: finite and positive definite; nothing saved", flush=True)
        return f
    assert np.array_equal(idx, test_index(all_folds))
    sc = score({"ae_final_tpca": f}, series, idx)
    meta = {"model": "ae_final_tpca", "config": config, "description": DESCRIPTION["ae_final_tpca"],
            "script": "experiments/w03_run.py (tpca_fold: the ae_final_tpca part of experiments/a_final.py run_fold)", "latent": LATENT, "seed": SEED,
            "folds": len(all_folds), "n_forecasts": int(len(idx)), "written": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "losses": sc["mean"]["ae_final_tpca"], "per_fold": {str(r["fold"]): r["meta"] for r in res}}
    path = save_forecast(config, "ae_final_tpca", f, meta)
    print(f"saved {path}; {config} ae_final_tpca " + str({k: float(f'{v:.5g}') for k, v in sc['mean']['ae_final_tpca'].items()}), flush=True)
    return f


def verify_ae(config: str, jobs: int) -> None:
    """The wrapper against the stored ae_final_tpca forecasts of an existing configuration (written by a_final)."""
    from spdcov.data import forecast_path, standard_folds, standard_series
    from spdcov.evaluate import test_index
    f = run_ae(config, jobs, None, save=False)
    old = np.load(forecast_path(config, "ae_final_tpca"))["F"]
    idx = test_index(standard_folds(standard_series(config)))
    diff = np.abs(f[idx] - old[idx]).max((1, 2)) / np.abs(old[idx]).max((1, 2))
    print(f"verify {config}: {len(idx)} forecasts, identical {bool(np.array_equal(f[idx], old[idx]))}, largest relative difference {diff.max():.3g}", flush=True)


def expected(family: str, dcc: bool, bekk: bool) -> list[str]:
    if family == "base":
        return list(BASE_MODELS) + (["base_dcc_wins99"] if dcc else []) + (["base_bekk"] if bekk else [])
    return list(FIN_MODELS) if family == "fin" else ["ae_final_tpca"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=[])
    ap.add_argument("--families", nargs="+", default=["base", "fin", "ae"], choices=["base", "fin", "ae"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--dcc", action="store_true")
    ap.add_argument("--bekk", action="store_true")
    ap.add_argument("--verify", nargs="+", default=[], help="existing configurations on which to check the ae_final_tpca wrapper")
    ap.add_argument("--note", default="")
    ap.add_argument("--mem-gb", type=float, default=None, help="memory budget of the fin family: fewer workers on large series "
                    "(one f1_final worker measured at 14.4 GB on 8226 matrices of 40 assets; taken as proportional to T n^2)")
    ap.add_argument("--skip-done", action="store_true", help="skip a family whose forecast files are all there")
    args = ap.parse_args()
    if args.jobs > 8:
        raise SystemExit("at most 8 processes")
    for config in args.verify:
        verify_ae(config, args.jobs)
    failed = []
    for config in args.configs:
        wide.parse(config)                       # only names of the wide universe
        for family in args.families:
            t0 = time.time()
            jobs = args.jobs
            if args.skip_done and args.folds is None and all(forecast_path(config, m).exists() for m in expected(family, args.dcc, args.bekk)):
                print(f"== {config} {family}: forecasts exist, skipped", flush=True)
                continue
            try:
                if family == "base":
                    run_base(config, args.jobs, args.folds, args.dcc, args.bekk)
                elif family == "fin":
                    if args.mem_gb:
                        z = wide.series(config)
                        est = 14.4 * (z.cov.shape[1] / 40) ** 2 * len(z.cov) / 8226
                        jobs = max(1, min(args.jobs, int(args.mem_gb / est)))
                        print(f"{config} fin: about {est:.1f} GB per worker, {jobs} workers", flush=True)
                    run_fin(config, jobs, args.folds)
                else:
                    run_ae(config, args.jobs, args.folds)
                note = args.note + (" dcc" if args.dcc and family == "base" else "") + (" bekk" if args.bekk and family == "base" else "")
                log_timing(config, family, time.time() - t0, jobs, args.folds, note.strip())
            except Exception as e:  # noqa: BLE001  one failure must not stop the rest
                import traceback
                traceback.print_exc()
                print(f"{config} {family}: FAILED {type(e).__name__}: {e}", flush=True)
                failed.append(f"{config}:{family}")
                log_timing(config, family, time.time() - t0, args.jobs, args.folds, f"FAILED {type(e).__name__}")
            print(f"== {config} {family}: {time.time() - t0:.0f} s", flush=True)
    if failed:
        raise SystemExit("failed: " + " ".join(failed))


if __name__ == "__main__":
    main()
