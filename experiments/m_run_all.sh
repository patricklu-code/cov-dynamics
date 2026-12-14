#!/usr/bin/env bash
# Runs the embedding / regime experiments in order on the compute instance, one at a time (each uses at most 8
# worker processes). From ~/spd_cov on the instance:
#     bash experiments/m_run_all.sh bar        m01 ... m11 on the bar-based series daily, half, w70, six35
#     bash experiments/m_run_all.sh tick       m03, m04, m05, m10, m11 on tick_daily and tick_w70 (folders *_tick)
#     bash experiments/m_run_all.sh rest       m06 ... m11 and the figure redraws (what was left after m05)
#     bash experiments/m_run_all.sh figs       redraw the figures of m03, m04 and the content figures of m05
#     bash experiments/m_run_all.sh m09_extras one experiment by name (several parts can be given in a row)
# Second round (procedure fixed in results/m_embedding/SUMMARY.md section 13 before the holdout was loaded):
#     bash experiments/m_run_all.sh choose     m13: break intervals and the detector's (w, h) on the first period (v2_daily)
#     bash experiments/m_run_all.sh hold       m03, m04, m05, m07, m10 on hold_daily, hold_w70 (folders *_hold); m13 on the
#                                              holdout with the frozen detector; m14 (table first period / holdout)
#     bash experiments/m_run_all.sh four       m12 on all_daily, all_w70 (recurrence, return test, the four-year figure)
#     bash experiments/m_run_all.sh fourtick   m12 on all_tick_daily, all_tick_w70; m13 intervals on the tick series
# Logs go to logs/<experiment>[_tick].log. A failed step is reported and the chain continues.
set -u
cd "$(dirname "$0")/.."
PY=".venv/bin/python -W ignore"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SUFFIX=""
run() {
    name=$1; shift
    echo "$(date -u +%H:%M:%S) start $name $*"
    $PY -m experiments.$name "$@" > "logs/${name}${SUFFIX}.log" 2>&1 || echo "$(date -u +%H:%M:%S) FAILED $name"
}
for part in "$@"; do
    case $part in
        bar)
            SUFFIX=""
            for m in m01_distances m02_events m03_embeddings m04_remove_drivers m05_regimes m06_predictive m07_geometry_compare \
                     m08_out_of_sample m09_extras m10_drift_or_breaks m11_averaged; do run $m; done ;;
        rest)
            SUFFIX=""
            for m in m06_predictive m07_geometry_compare m08_out_of_sample m09_extras m10_drift_or_breaks m11_averaged; do run $m; done
            SUFFIX="_figs"; run m03_embeddings --figures-only; run m04_remove_drivers --figures-only; run m05_regimes --content-figures-only ;;
        tick)
            SUFFIX="_tick"
            T="--configs=tick_daily,tick_w70 --tag=tick"
            run m03_embeddings $T; run m04_remove_drivers $T; run m05_regimes $T --no-calibration --fewer-nulls
            run m10_drift_or_breaks $T; run m11_averaged $T ;;
        choose)
            SUFFIX="_choose"; run m13_breaks_online --stage=choose ;;
        hold)
            SUFFIX="_hold"
            T="--configs=hold_daily,hold_w70 --tag=hold"
            run m03_embeddings $T; run m04_remove_drivers $T; run m05_regimes $T --no-calibration
            run m07_geometry_compare $T; run m10_drift_or_breaks $T
            run m13_breaks_online --stage=holdout; run m14_replication_table ;;
        four)
            SUFFIX=""; run m12_four_years ;;
        fourtick)
            SUFFIX="_tick"; run m12_four_years --configs=all_tick_daily,all_tick_w70 --tag=tick; run m13_breaks_online --stage=tick ;;
        figs)
            SUFFIX="_figs"; run m03_embeddings --figures-only; run m04_remove_drivers --figures-only; run m05_regimes --content-figures-only ;;
        m[0-9][0-9]_*)
            SUFFIX=""; run $part ;;
        *) echo "unknown part $part" ;;
    esac
done
echo "$(date -u +%H:%M:%S) all done"
