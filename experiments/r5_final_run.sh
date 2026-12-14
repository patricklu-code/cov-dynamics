#!/usr/bin/env bash
# The calls of amendment A18 (run on the instance, from the repo root), after the development check of the wrapper:
#
#   experiments/r5_final_run.sh g1 g2 g3          # the periods that were built
#
# Per period: the two intraday bar series in one call -> results/r5_final/<period>_bars/, the daily series in its own
# call -> results/r5_final/<period>_bars_daily/ (writers, scorer, side run without copper: experiments/r5_final.py).
# Then, over the periods given: the last-window files, the check of the pool against the scorer's own pooled figures,
# the pool of the primary series, the sensitivity tables. experiments/r5_test.py is run by hand after the notes.
# A folder that exists is not run again (each name once). At most 12 processes at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py() { .venv/bin/python -W ignore "$@"; }
out=results/r5_final
grep -q "Result: \*\*reproduces\*\*" $out/CHECK.md || { echo "no passing development check of the wrapper ($out/CHECK.md): not run"; exit 1; }
prim=(); daily=()
for p in "$@"; do
  [ -f "data/panel/bars_1m_$p.npz" ] || { echo "data/panel/bars_1m_$p.npz missing: $p not run"; exit 1; }
  date -u +"%Y-%m-%dT%H:%M:%SZ start $p"
  py -m experiments.r5_final --period "$p" --label bars --series "${p}_half" "${p}_w70" --jobs 12
  py -m experiments.r5_final --period "$p" --label bars_daily --series "${p}_daily" --jobs 12
  prim+=("$out/${p}_bars"); daily+=("$out/${p}_bars_daily")
done
py -m experiments.r4_pool --last "${prim[@]}" --check "${prim[@]}" "${daily[@]}" | grep -v folds_last
py -m experiments.r4_pool --folders "${prim[@]}" --out $out/pool_primary --title "Pooled over the primary bar series of A18 ($*)" | tail -1
py -m experiments.r4_test_sens --folders "${prim[@]}" --out $out/sens_primary.md > /dev/null
py -m experiments.r4_test_sens --folders "${daily[@]}" --out $out/sens_daily.md > /dev/null
sha256sum spdcov/r4_ladder.py experiments/r4_final.py
date -u +"%Y-%m-%dT%H:%M:%SZ DONE $*"
