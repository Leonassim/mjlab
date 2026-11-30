# H1 policies on the robot (unitree_sdk2)

`h1_deploy.py` runs the exported mjlab policies on the Unitree H1 over DDS
(`rt/lowstate` in, `rt/lowcmd` out, 500 Hz), the policies at 50 Hz: a
**standing policy** (holds the pose hanging, being lowered and on the floor)
and a **walking policy** (velocity command). The same code runs on a local
MuJoCo replica (`--sim`) to rehearse the procedure.

## Install (robot PC or the laptop on the robot network)

```bash
pip install onnxruntime numpy matplotlib
# unitree_sdk2_python (needs cyclonedds 0.10.2, see its README)
git clone https://github.com/unitreerobotics/unitree_sdk2_python && pip install -e unitree_sdk2_python
```

The simulation mode also needs this repository's mjlab environment (`uv run`).

## Policy files

| File | Policy | Use |
|---|---|---|
| `walk.onnx` | f6 model_22998 | walking, and standing on the floor at zero command |
| `stand.onnx` | s7 model_26997 | hanging and being lowered (see below for the floor) |
| `walk_r5.onnx`, `stand_s6.onnx` | r5, s6 | ran on the robot on 2026-11-30 |
| `walk_f3.onnx`, `walk_f2.onnx`, `walk_f1.onnx` | f3, f2, f1 | older walking policies (f3 ran on the robot on 2026-11-27) |
| `stand_s1.onnx` | s1 model_20000 | older standing policy |

f6 (walking: r6 from scratch, then a 3000-iteration finetune) and s7 (standing,
from f6) address what the robot showed with r5 and s6 on 2026-11-30:
- **Tremor at rest**: r5 and s6 had been trained with much less sensor noise and
  reacted about 5x more strongly to joint velocity noise (14-16 Hz joint vibration,
  0.6 Hz sway). The noise is back to the earlier level.
- **Forward walking (12 % of the command with r5)**: the torso centre of mass,
  estimated from the ankle torques of the robot standing still, is 3 to 8 cm
  **behind** the model (mean 5.5 cm), not 4 to 10 cm ahead as assumed for r5.
  f6 and s7 are trained with -9 to -2 cm. On the bench with -5.5 cm, f6 follows
  0.8-0.85 of the forward command (the bench reproduces r5's 12 % with -6 to -8 cm).
- **Asymmetric arms and legs of s6** (10 deg between the elbows, 8 deg hip yaw):
  s7 is trained with a left/right mirror penalty; largest difference 4 deg (elbow).

On the bench, with the centre of mass 5.5 cm behind:
- f6: no falls, turns in place (1.1 of the command), survives a push standing at
  59.3 and 62.6 kg. At zero command it stands still (0.6 cm in 60 s) but **leans on
  the right ankle** (57 % of peak torque for most of the minute, left 29 %).
- s7: still on the floor for 60 s (0.6 cm, tilt 1 deg, both ankles about 30 %),
  hangs and lowers softly, survives the push at 59.3 and 62.6 kg. With the centre of
  mass where the model puts it (0 cm), it falls on the push: it depends on the
  real centre of mass being behind.

So: s7 hangs and lowers the robot, f6 takes over (A) before the gantry is slackened,
as before. If the robot is to stand still on the floor for long, B (s7) with the
gantry slightly tensioned is gentler on the right ankle than f6 at zero command.

## What the policies need

| | |
|---|---|
| IMU | `LowState.imu_state`: quaternion (w, x, y, z, IMU to world) and gyroscope, assumed on the torso link as in Unitree's model. To check on the first run: the logged gravity must read about (0, 0, -1) with the robot upright. |
| Joints | `motor_state[i].q, dq` for the 19 joints (SDK indices in `SDK_INDEX`) |
| Output | `motor_cmd[i].q` with the active policy's `kp`, `kd` (from the ONNX), `dq = 0`, `tau = 0`; mode 0x0A for hips, knees, torso, 0x01 for ankles and arms |

## States

| State | What runs | Enter with |
|---|---|---|
| PASSIVE | damping only (kp 0); start state, and after any fault | Select, from any state |
| RAMP | 3 s PD ramp from the current pose to the default pose (FixStand gains) | Start, from PASSIVE |
| STAND | the standing policy (zero command) | automatic at the end of RAMP; B from WALK |
| WALK | the walking policy (velocity command) | A from STAND, sticks released |

Both policies get every observation (the inactive one with the applied action
and a zero command), so either takes over at once.

Without `--stand`, RAMP holds the pose with the PD after the ramp and B goes
back to it. That hold is **for the gantry only**: a joint PD cannot balance the
H1 on the floor, whatever the gains (hips, knees and ankles act as springs in
series, far softer than the robot's gravity stiffness m g h, about
475 N*m/rad); in simulation it falls within ~2 s even with all gains x6.

On the robot a PlayStation pad plugged into the laptop (`--pad`, default
`/dev/input/js0`) replaces the Unitree remote when it is there at start, same
buttons as in simulation; if it disconnects while running, the emergency stop
triggers. Without a pad the Unitree remote is used.

The emergency stop (Y / Triangle, or `kill`) is software: it does not cut the motor
power. Keep the robot's hardware e-stop at hand. A Unitree remote that disconnects is
not detected (only the pad is).

Automatic PASSIVE on: tilt over 35 deg, a joint 0.1 rad beyond its limit, robot
state older than 50 ms, a non-finite policy output.

## Controls

| Unitree remote | PlayStation pad (`--sim`) | Terminal (Enter after each) | Action |
|---|---|---|---|
| **X** | **Cross** | | policies on / off: PASSIVE -> RAMP -> STAND, or any state -> PASSIVE (damping) |
| Start | Options | `start` (sim) | PASSIVE -> RAMP -> STAND |
| A | Square | `walk` (sim) | STAND -> WALK |
| B | Circle | `stand` (sim) | WALK -> STAND |
| Select | Share | `passive` | -> PASSIVE |
| **Y** | **Triangle** | `kill` | **EMERGENCY STOP**: every motor off (mode 0, kp = kd = 0, no torque), the robot goes limp, the controller exits; relaunch to restart |
| L1 held + left stick | L1 + left stick | `v VX VY WZ` (sim) | forward/back, sideways velocity |
| L1 held + right stick | L1 + right stick | (same) | yaw rate |
| | | `stop` (sim) | zero velocity command |
| | R1 | `gantry` (sim) | gantry: hanging -> feet on the floor, still held -> released -> hanging |
| | | `kp GROUP S`, `kd GROUP S` | gain scale (see Gains) |
| | | `gains`, `help` | print the scales, the commands |

Velocity limits: `--max-vx 0.5 --max-back 0.3 --max-vy 0.3 --max-wz 0.5`. On the
robot the terminal only takes `passive` and the gain commands.

## Procedure on the robot

0. Check, sending nothing: `python h1_deploy.py --policy walk.onnx --check --net <interface>`
   prints the IMU gravity (about 0 0 -1 upright), every joint with its default
   and limits, and the remote buttons, once a second. Move one joint by hand
   (robot in damping) and check that the right name changes, with the sign of
   the simulation (knee bent = positive); press buttons and check them.
1. Robot hanging from the gantry, feet off the ground, e-stop at hand. Unitree's
   sport mode is released by the script (motion switcher).
2. `python h1_deploy.py --policy walk.onnx --stand stand.onnx --net <interface>`:
   starts in PASSIVE.
3. **Start**: 3 s PD ramp, then STAND (the standing policy), still hanging.
4. Lower the gantry slowly until the feet carry the robot, gantry still slightly
   tensioned.
5. **A**: WALK at zero command (sticks released): the walking policy stands
   still. Then slacken the gantry: it holds the robot on the floor.
6. **L1 + sticks** to walk, starting small. Released sticks: it stands still,
   stay in WALK on the floor.
7. Tension the gantry again, **B** (STAND) if wanted, and lift, or **Select**
   (PASSIVE) with the gantry carrying.

## Gains

For the first tests the gains can be scaled per joint group (`all`, `legs`,
`hips`, `knees`, `ankles`, `torso`, `arms`; 0 to 1.5), in RAMP, STAND and WALK
(PASSIVE damping is never scaled):

```bash
python h1_deploy.py ... --kp-scale 0.01 --kd-scale 0.3
python h1_deploy.py ... --kp-scale legs=0.3 arms=1     # per group, left to right
```

and while it runs, from the terminal: `kp all 0.3`, `kd legs 0.5`, `kp ankles
1`, `gains`. Every change is ramped over 1 s, printed and logged (`events`).
`--no-console` disables the terminal.

Reduced gains are for tests **with the gantry carrying the robot** (for example
1 %, 30 %, 70 %, 100 %, checking at each step that nothing oscillates or jumps).
On the floor use 100 %: in simulation the policies do not hold the robot with
reduced gains (at 30-50 % it sags and falls within seconds); the controller
warns.

## Logs

Every run writes `logs/h1_<date>.npz` under `--log-dir` (default `logs/` in the
current directory): 500 Hz time, state, q, dq, estimated torques, targets, gains,
IMU, command, state age; 50 Hz actions; both policy files and their sha256;
state changes, faults and gain changes.

```bash
python analyze_log.py logs/h1_<date>.npz          # -> logs/h1_<date>/
```

prints a summary (loop timing, events, per-state torques and tracking, tilt)
into `logs/h1_<date>/summary.txt` and writes `legs_q_target.png` and
`torques_imu_cmd.png` next to it.

## Rehearsal in simulation (the whole sequence)

From the repository root:

```bash
uv run python deploy/h1_sdk2/h1_deploy.py --sim \
  --policy logs/h1_release/walk.onnx --stand logs/h1_release/stand.onnx
```

A MuJoCo viewer opens with the robot hanging from the gantry. The replica uses
MuJoCo's noslip solver: without it the soft contacts let the soles creep apart
by millimetres per second while standing, which a real sole does not do. Drive it with a
PlayStation pad (`--pad /dev/input/js0`) or type in the terminal:

```
start            # PASSIVE -> 3 s PD ramp -> STAND (standing policy), hanging
gantry           # lowered: feet on the floor, still held
gantry           # released: the standing policy holds the robot
walk             # WALK
v 0.3 0 0        # walk forward 0.3 m/s (v VX VY WZ)
v 0 0 0.4        # turn in place 0.4 rad/s
stop             # zero command
stand            # back to STAND
gantry           # raised: hanging again
kp all 0.3       # gains to 30 % (hanging), then: kp all 1
passive          # PASSIVE (damping)
```

Mouse forces as in MuJoCo: double-click a body, Ctrl + right drag. Ctrl+C in the
terminal stops (damping) and saves the log; then:

```bash
uv run python deploy/h1_sdk2/analyze_log.py logs/h1_<date>.npz
```
