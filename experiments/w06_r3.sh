#!/usr/bin/env bash
# w06: run a frozen round-three script, unchanged, once per wide name (one invocation per name, so that a failure on
# one name does not stop the others).
#
#   experiments/w06_r3.sh rob|eig|avg <name ...>          (from the project root, on the instance)
#
# rob -> experiments.r3_rob_final (r3_rob_slot, r3_rob_lead), eig -> experiments.r3_eig_final (r3_eig_aj, r3_eig_jd),
# avg -> experiments.r3_avg_final (r3_avg, from the stored r3_rob_slot and r3_eig_aj). The number of workers of a
# name is read from logs/w_r3_jobs_<kind> just before it starts (default 2), so that it can be changed while the
# queue runs. A name whose forecast files exist is skipped. Names of the test period are refused.
kind=$1; shift
case $kind in
  rob) models="r3_rob_slot r3_rob_lead" ;;
  eig) models="r3_eig_aj r3_eig_jd" ;;
  avg) models="r3_avg" ;;
  *) echo "usage: w06_r3.sh rob|eig|avg <name ...>"; exit 2 ;;
esac
for c in "$@"; do
  case $c in
    wide_n*|hold_wide_n*) ;;
    *) echo "== $c $kind: not a development or validation name of the wide universe, refused"; continue ;;
  esac
  done_all=1
  for m in $models; do [ -f results/forecasts/$c/$m.npz ] || done_all=0; done
  if [ $done_all = 1 ]; then echo "== $c $kind: forecasts exist, skipped"; continue; fi
  jobs=$(cat logs/w_r3_jobs_$kind 2>/dev/null || echo 2)
  t0=$(date +%s)
  if [ $kind = avg ]; then
    .venv/bin/python -W ignore -m experiments.r3_avg_final --configs $c
  else
    .venv/bin/python -W ignore -m experiments.r3_${kind}_final --configs $c --jobs $jobs
  fi
  rc=$?
  if [ $rc = 0 ]; then echo "== $c $kind: done in $(( $(date +%s) - t0 )) s, jobs $jobs"; else echo "== $c $kind: FAILED rc $rc after $(( $(date +%s) - t0 )) s"; fi
done
echo "== queue $kind finished $(date -u +%H:%M:%S)"
