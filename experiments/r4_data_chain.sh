#!/usr/bin/env bash
# r4_data: wait for the bbo-1s files of each period, then tick tables, series and inventory (f1 first, then f2).
# Run detached on the instance from ~/spd_cov:  setsid nohup bash experiments/r4_data_chain.sh > logs/r4_data_chain.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SPDCOV_JOBS=6
PY=".venv/bin/python -W ignore"
for p in f1 f2; do
  until $PY -m experiments.r4_data_build ready --period $p 2>/dev/null; do sleep 30; done
  echo "$(date -u +%FT%TZ) $p: bbo-1s downloaded"
  free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 35 ]; then echo "$p: only ${free} GB free, stopping"; exit 1; fi
  for step in ticks series inventory; do
    $PY -m experiments.r4_data_build $step --period $p > logs/r4_data_${step}_$p.log 2>&1
    code=$?
    echo "$(date -u +%FT%TZ) $p $step: exit $code"
    if [ $code -ne 0 ]; then break; fi
  done
done
echo "$(date -u +%FT%TZ) chain done"
