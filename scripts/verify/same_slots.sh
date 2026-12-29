#!/usr/bin/env bash
# same_slots.sh <commit on the robot> [new commit, default HEAD]: before an install on the robot, shows that the policies already there do not change.
#   Builds rl_controller at both commits aside (logs/verify/same_slots, nothing installed) and runs every slot of the old one with each, its own yaml included, the way the robot runs them.
#   SAME: the logs of old and new compared channel by channel, sample by sample; the old one runs twice (control: a run repeats itself to the bit). Slots 0 and 1 walk 62 s, slot 2 climbs stairs with the exact map.
#   CLIMB: slot 2 on a 6.5 cm block through the vision program of each commit, 8 starts, twice (a, b); it follows the clock, so only the counts compare, with nothing else running.
#   MAP: the height map of the two vision programs on the same points.
set -u; R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); cd "$R" || exit 1; G=$HOME/src/rl_controller; D=$R/logs/verify/same_slots; I=$HOME/install/lib; U=$HOME/.config/mc_rtc/mc_mujoco
OLD=$(git -C "$G" rev-parse --short "$1") NEW=$(git -C "$G" rev-parse --short "${2:-HEAD}") || exit 1; source ~/ff_drive/robot_env.sh; mkdir -p "$D"
build() { local d=$D/$1; [ -f "$d/ok" ] && return 0; rm -rf "${d:?}"; mkdir -p "$d/src"; git -C "$G" archive "$1" | tar -x -C "$d/src"
  { cmake -S "$d/src" -B "$d/build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_PREFIX_PATH="$HOME/install" -DCMAKE_INSTALL_PREFIX="$HOME/install" && nice -n 10 cmake --build "$d/build" -j3; } > "$d/build.log" 2>&1 || { tail -15 "$d/build.log"; return 1; }
  for f in libNewRLQPController.so NewRLQPController_controller.so NewRLQPController_Initial.so NewRLQPController.yaml; do cp "$(find "$d/build" -name $f -type f | head -1)" "$d/" || return 1; done
  for p in $(command grep -oE "$HOME/install/share[^\"]*onnx" "$d/NewRLQPController.yaml"); do [ -f "$p" ] || { echo "policy of $1 missing here: $p"; return 1; }; done; rm -rf "${d:?}/build"; touch "$d/ok"; }
cell() { local d=$D/$1 s=$2 out=$3 W L; W=$(mktemp -d "$R/logs/stairs_runs/cell.XXXXXX"); mkdir "$W"/{tmp,u,runs,log,keep}; cp -a "$U/." "$W/u/" 2> /dev/null; rm -f "$W/u/mc_mujoco.yaml" "$W"/u/rhps1_stairs.*
  local B=(env RHPS1_RUNS="$W/runs" bwrap --dev-bind / / --ro-bind "$d/NewRLQPController.yaml" $I/mc_controller/etc/NewRLQPController.yaml --ro-bind "$d/libNewRLQPController.so" $I/libNewRLQPController.so
    --ro-bind "$d/NewRLQPController_controller.so" $I/mc_controller/NewRLQPController_controller.so --ro-bind "$d/NewRLQPController_Initial.so" $I/mc_controller/NewRLQPController/states/NewRLQPController_Initial.so
    --ro-bind "$d/src/scripts/vision" "$G/scripts/vision" --bind "$W/tmp" /tmp --tmpfs /dev/shm --bind "$W/u" "$U" --bind "$W/log" "$HOME/logs/mc_rtc" --unshare-net --unshare-pid --proc /proc --die-with-parent)
  export RLQP_BENCH_DELAY_MS=10 MC_MUJOCO_RHPS1_CHEST_COM_X=-0.037
  case $s in
    0|1) KEEP_LOGS=$W/keep "${B[@]}" bash scripts/stairs/walkbench.sh "$s" x > "$W/o" 2>&1; mv "$W/keep/x.bin" "$out" 2> /dev/null || { echo "slot $s of $1: no log"; tail -3 "$W/o" "$W/runs/headless.log"; };;
    2) L=$(RLQP_BENCH_POLICY_INDEX=2 "${B[@]}" bash scripts/stairs/headless.sh 0.065 0.15 32 2> /dev/null | tail -1); mv "$W/log/$(basename "$L")" "$out" || { echo "slot 2 of $1: no log"; tail -3 "$W/runs/headless.log"; };;
    climb) read -r x y <<< "$4"; read -r a b c < <(python3 -c "print(round($x + .4, 3), round($y - .2, 2), round($y + .2, 2))")
      L=$(RLQP_BENCH_POLICY_INDEX=2 RLQP_VISION=1 RLQP_BOXES="$x $a $b $c 0.065" RLQP_VISION_BOXES="$x $a $b $c 0.065" RLQP_STAIRS_GAP=0.30 RLQP_STAIRS_YAW_DEG=0 VST=9.0 BENCH_MINB=90000000 "${B[@]}" bash scripts/stairs/headless.sh 0.065 0.15 32 2> /dev/null | tail -1)
      TB="$x $a $b $c 0.065" SB="$x $a $b $c 0.065" .venv/bin/python logs/stairs_runs/touch/touch.py "$W/log/$(basename "$L")" "same_$1_x${x}_y$y" > "$out" 2>&1;;
  esac; rm -rf "${W:?}"; }
export -f cell; export R D I U G
build "$OLD" && build "$NEW"  # one after the other: 8 GB do not hold both
[ -f "$D/$OLD/ok" ] && [ -f "$D/$NEW/ok" ] || { echo SAMEFAIL; exit 1; }
O=$D/${OLD}_$NEW; mkdir -p "$O"; rm -f "$O"/*.bin "$O"/*.txt
for s in 0 1 2; do echo "$OLD $s $O/${s}_old.bin"; echo "$OLD $s $O/${s}_old2.bin"; echo "$NEW $s $O/${s}_new.bin"; done | xargs -P "${P:-5}" -L1 bash -c 'cell "$@"' _
python3 - "$O" <<'PY'
import os, sys
import mc_log_ui, numpy as np
O = sys.argv[1]
def same(s, a, b):
  f = [f"{O}/{s}_{k}.bin" for k in (a, b)]
  if not all(map(os.path.exists, f)): return print(f"SAME slot {s} {a}/{b}: a log is missing")
  A, B = (mc_log_ui.read_log(k) for k in f); n = min(len(A["t"]), len(B["t"])); t = np.asarray(A["t"][:n]); bad, m = [], 0
  for k in sorted(set(A) & set(B)):
    x, y = np.asarray(A[k][:n]), np.asarray(B[k][:n])
    if k.startswith("perf") or "Server" in k or x.dtype.kind not in "fiub" or x.shape != y.shape: continue
    m += 1
    if not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
      i = np.nonzero(~((x == y) | ((x != x) & (y != y))))[0]; bad.append((len(i), int(i[0]), k))
  # The speeds of the posture tasks are not initialised at the first step: they differ between two runs of the same controller.
  late = sorted(((c, k, t[i]) for c, i, k in bad if k != "timeWall" and (c > 1 or t[i] - t[0] > 0.02)), reverse=True); first = sorted(k for c, i, k in bad if k != "timeWall" and c == 1 and t[i] - t[0] <= 0.02)
  print(f"SAME slot {s} {a}/{b}: {t[-1] - t[0]:.0f} s, {m} channels, {len(late)} differ", [f"{k}: {c} samples from {u:.2f} s" for c, k, u in late[:4]], f"| first step only: {len(first)}", sorted({k.rstrip("0123456789").rstrip("_") for k in first}),
        "| only in one:", sorted(k for k in set(A) ^ set(B) if not k.startswith("perf"))[:6])
for s in (0, 1, 2):
  same(s, "old", "old2"); same(s, "old", "new")
PY
for n in a b; do for c in "$OLD" "$NEW"; do for x in 0.6 0.7 0.8 0.9; do for y in -0.05 0.05; do echo "$c climb $O/climb_$c${n}_ok_x${x}_y$y.txt '$x $y'"; done; done; done; done | xargs -P "${P:-5}" -L1 bash -c 'cell "$@"' _
(cd "$O" && python3 "$R/logs/stairs_runs/touch/crossed.py" "climb_${OLD}a" "climb_${OLD}b" "climb_${NEW}a" "climb_${NEW}b" | command grep " ok:" | sed "s/^CROSS/CLIMB/")
python3 - "$D/$OLD" "$D/$NEW" <<'PY'
import importlib.util, sys
import numpy as np
M = []
for i, d in enumerate(sys.argv[1:]):
  s = importlib.util.spec_from_file_location(f"v{i}", d + "/src/scripts/vision/rhps1_vision.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); M.append(m)
a, b = (m.HeightMap(alpha=0.5) for m in M); g = np.random.default_rng(0); worst = 0.0
for k in range(400):
  c = np.array([0.01 * k, 0.0]); p = np.c_[g.uniform(-1.5, 1.5, (3000, 2)) + c, 0.065 * (g.random(3000) < 0.3) + g.normal(0, 0.01, 3000)]
  a.centre = b.centre = c; a.write(p, replace=k % 50 == 0); b.write(p, replace=k % 50 == 0, cam_xy=c)
  ha, hb = a.grid()[1], b.grid()[1]; worst = max(worst, float(np.nanmax(np.abs(ha - hb)))); assert np.array_equal(np.isnan(ha), np.isnan(hb))
print(f"MAP 400 images: largest difference {worst} m")
PY
rm -f "$O"/*.bin; echo SAMEDONE
