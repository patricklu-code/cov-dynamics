#!/usr/bin/env bash
# w09: list, for every wide name, what the three round-three queues did (results/w_wide/r3_runs.csv), from the
# forecast files and the queue logs logs/w_r3_{rob,eig,avg}.log. Run on the instance from the project root.
out=results/w_wide/r3_runs.csv
echo "name,kind,status" > $out
for base in tick_w15 tick_w35 tick_w70 tick_daily; do for n in 40 39 36 27 18; do for c in wide_n${n}_$base hold_wide_n${n}_$base; do
  for kind in rob eig avg; do
    case $kind in rob) ms="r3_rob_slot r3_rob_lead" ;; eig) ms="r3_eig_aj r3_eig_jd" ;; avg) ms="r3_avg" ;; esac
    have=1; for m in $ms; do [ -f results/forecasts/$c/$m.npz ] || have=0; done
    line=$(grep -h "^== $c $kind: done in" logs/w_r3_$kind.log 2>/dev/null | tail -1)
    fail=$(grep -h "^== $c $kind: FAILED" logs/w_r3_$kind.log 2>/dev/null | tail -1)
    if [ $have = 1 ] && [ -n "$line" ]; then st=$(echo "$line" | sed -E 's/.*done in ([0-9]+) s, jobs ([0-9]+).*/\1 s (\2)/')
    elif [ $have = 1 ]; then st="yes"
    elif [ $kind = avg ] && { [ ! -f results/forecasts/$c/r3_rob_slot.npz ] || [ ! -f results/forecasts/$c/r3_eig_aj.npz ]; }; then st="cut (a component was not run)"
    elif [ -n "$fail" ]; then st="FAILED"
    else st="cut"; fi
    echo "$c,$kind,$st" >> $out
  done
done; done; done
grep -c . $out
