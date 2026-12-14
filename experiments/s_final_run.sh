#!/usr/bin/env bash
# A22 Part 1: the frozen scorer through experiments/s_final.py, each period once, then the four in one call.
#   setsid nohup bash experiments/s_final_run.sh > logs/s_final_run.log 2>&1 < /dev/null &
# Stops after a period whose log shows a failed writer or a failed call (nothing is patched here).
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=".venv/bin/python -W ignore"
mkdir -p logs
for p in s1 s2 s3 s4; do
  echo "== $(date -u +%FT%TZ) start $p"
  $P -m experiments.s_final --period "$p" --label tick --series "${p}_tick_w70" --jobs 12 > "logs/s_final_${p}.log" 2>&1
  rc=$?
  cat "logs/s_final_${p}.log"
  echo "== $(date -u +%FT%TZ) end $p (exit $rc)"
  if [ $rc -ne 0 ] || grep -q "WRITER FAILED" "logs/s_final_${p}.log"; then echo "STOPPED after $p"; exit 1; fi
done
echo "== $(date -u +%FT%TZ) start s (the four in one call)"
$P -m experiments.s_final --period s --label tick --series s1_tick_w70 s2_tick_w70 s3_tick_w70 s4_tick_w70 --jobs 12 > logs/s_final_s.log 2>&1
rc=$?
cat logs/s_final_s.log
echo "== $(date -u +%FT%TZ) end s (exit $rc)"
echo "== done"
