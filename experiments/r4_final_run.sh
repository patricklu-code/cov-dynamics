#!/usr/bin/env bash
# The calls of amendment A17 for one period and one family of series (run on the instance, from the repo root):
#
#   experiments/r4_final_run.sh <period> <label> <daily name or -> <intraday name> [<intraday name> ...]
#   experiments/r4_final_run.sh f1 bars f1_daily f1_half f1_w70
#
# 1. the three frozen round-three writers on every name (experiments.r4_writers), so that the scorer can read r3_avg;
# 2. the frozen scorer on the intraday names in one call  -> results/r4_final/<period>_<label>/
# 3. the frozen scorer on the daily name in its own call   -> results/r4_final/<period>_<label>_daily/
# The scorer writes to results/r4_final/<period>/; the folder is renamed after each call (the frozen file is not
# edited). Refuses to run when a target folder exists (each name is run once). At most 12 processes at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py() { .venv/bin/python -W ignore "$@"; }
period=$1; label=$2; daily=$3; shift 3
out=results/r4_final
for d in "$out/$period" "$out/${period}_${label}" "$out/${period}_${label}_daily"; do
  if [ -e "$d" ]; then echo "$d exists: not run"; exit 1; fi
done
names=("$@")
if [ "$daily" != "-" ]; then names+=("$daily"); fi
date -u +"%Y-%m-%dT%H:%M:%SZ start $period $label: ${names[*]}"
py -m experiments.r4_writers --series "${names[@]}" --jobs 12
date -u +"%Y-%m-%dT%H:%M:%SZ writers done"
if [ $# -gt 0 ]; then
  py -m experiments.r4_final --period "$period" --series "$@" --jobs 12
  mv "$out/$period" "$out/${period}_${label}"
  date -u +"%Y-%m-%dT%H:%M:%SZ intraday scored -> $out/${period}_${label}"
fi
if [ "$daily" != "-" ]; then
  py -m experiments.r4_final --period "$period" --series "$daily" --jobs 12
  mv "$out/$period" "$out/${period}_${label}_daily"
  date -u +"%Y-%m-%dT%H:%M:%SZ daily scored -> $out/${period}_${label}_daily"
fi
echo "DONE $period $label"
