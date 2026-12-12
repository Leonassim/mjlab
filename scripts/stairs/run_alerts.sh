#!/usr/bin/env bash
# run_alerts.sh <tag>:<first_it> ...: wait until one of the walk_plan.md alerts holds (means over the last 200 its), print
# it and exit: crash/NaN, mean episode length < 70 % of its value at first_it+100..200, stairs_fall > FALL_MAX (default 0.1) of the episode
# ends (over 534 its: time-outs come in waves every 6400 steps = 267 its at 200 Hz), action std > 1.5. Also: ONNX push failure, disk > 97 %, end of level_watch (= end of the run).
cd "$HOME/mjlab-rhps1" || exit 1
while true; do
  for a in "$@"; do
    T=${a%:*}; I0=${a#*:}; L=logs/stairs_runs/$T.log
    pgrep -f "level_watch.sh $T " > /dev/null || { echo "$T: level_watch ended"; grep "LVL ${T}_" logs/stairs_runs/levels.txt | tail -n 2; exit 0; }
    grep -qE "Traceback|OutOfMemory|out of memory|No space" "$L" && { echo "$T: ERROR"; grep -E "Error|No space" "$L" | tail -n 3; exit 0; }
    grep -qiE "(:|=) *nan\b" "$L" && { echo "$T: NaN"; exit 0; }
    R=$(awk -v i0="$I0" -v fm="${FALL_MAX:-0.1}" '
      /Learning iteration/ { match($0, /[0-9]+\//); it = substr($0, RSTART, RLENGTH-1) + 0 }
      /Mean episode length/ { e[it] = $NF; if (it >= i0+100 && it < i0+200) { b += $NF; nb++ } }
      /Mean action std/ { s[it] = $NF }
      /Episode_Termination\// { t[it] += $NF; if (/stairs_fall/) f[it] = $NF }
      END { if (it < i0+840) exit  # skip the 300 its after a resume
        for (i = it-200; i < it; i++) { E += e[i]; S += s[i] }
        for (i = it-534; i < it; i++) { F += f[i]; Z += t[i] }
        if (nb && E/200 < 0.7*b/nb) printf "episode length %.0f (start %.0f) ", E/200, b/nb
        if (Z && F/Z > fm) printf "stairs_fall %.0f %% of ends ", 100*F/Z
        if (S/200 > 1.5) printf "std %.2f ", S/200 }' "$L")
    [ -n "$R" ] && { echo "$T: $R"; exit 0; }
  done
  tail -n 3 logs/stairs_runs/levels.txt | grep -qE "FAILED|cannot|rejected" && { echo "push error"; tail -n 3 logs/stairs_runs/levels.txt; exit 0; }
  U=$(df --output=pcent / | tail -n 1 | tr -dc 0-9); [ "$U" -gt 97 ] && { echo "disk $U %"; exit 0; }
  sleep 600
done
