#!/usr/bin/env bash
# The calls of amendment A19 (run on the instance, from the repo root), after the development check of the wrapper
# and after the currency diagnostic on the panels (results/r6_final/fx_days.md):
#
#   experiments/r6_final_run.sh h1 h2 h3
#
# Per period: the two intraday bar series in one call -> results/r6_final/<period>_bars/, the daily series in its own
# call -> results/r6_final/<period>_bars_daily/ (writers, scorer, side run without copper: experiments/r6_final.py).
# Then, over the periods given: the last-window files, the check of the pool against the scorer's own pooled figures,
# the pool of the primary series, the pool of the five periods f1 f2 h1 h2 h3 (a summary not fixed in advance), the
# sensitivity tables. experiments/r6_test.py is run by hand after the notes.
# A folder that exists is not run again (each name once). At most 12 processes at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py() { .venv/bin/python -W ignore "$@"; }
out=results/r6_final
grep -q "Result: \*\*reproduces\*\*" $out/CHECK.md || { echo "no passing development check of the wrapper ($out/CHECK.md): not run"; exit 1; }
[ -f $out/fx_days.md ] || { echo "$out/fx_days.md missing (the currency diagnostic comes before the scores): not run"; exit 1; }
sha256sum spdcov/r4_ladder.py experiments/r4_final.py
prim=(); daily=()
for p in "$@"; do
  [ -f "data/panel/bars_1m_$p.npz" ] || { echo "data/panel/bars_1m_$p.npz missing: $p not run"; exit 1; }
  date -u +"%Y-%m-%dT%H:%M:%SZ start $p"
  py -m experiments.r6_final --period "$p" --label bars --series "${p}_half" "${p}_w70" --jobs 12
  py -m experiments.r6_final --period "$p" --label bars_daily --series "${p}_daily" --jobs 12
  prim+=("$out/${p}_bars"); daily+=("$out/${p}_bars_daily")
done
a17="results/r4_final/f1_bars results/r4_final/f1_ticks results/r4_final/f2_bars results/r4_final/f2_ticks"
py -m experiments.r4_pool --last "${prim[@]}" --check "${prim[@]}" "${daily[@]}" | grep -v folds_last
py -m experiments.r4_pool --folders "${prim[@]}" --out $out/pool_primary --title "Pooled over the primary bar series of the rerun of A19 on repaired bars ($*)" | tail -1
py -m experiments.r4_pool --folders $a17 "${prim[@]}" --out $out/pool_five_periods --title "Summary, not fixed in advance: pooled over the 16 primary series of the five fresh periods f1 f2 $* (h = the periods of A18 on repaired bars)" | tail -1
py -m experiments.r4_test_sens --folders "${prim[@]}" --out $out/sens_primary.md > /dev/null
py -m experiments.r4_test_sens --folders "${daily[@]}" --out $out/sens_daily.md > /dev/null
sha256sum spdcov/r4_ladder.py experiments/r4_final.py
date -u +"%Y-%m-%dT%H:%M:%SZ DONE $*"
