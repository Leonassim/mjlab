# H1 walking policy on the robot (unitree_sdk2)

`h1_deploy.py` runs an exported mjlab policy on the Unitree H1 over DDS
(`rt/lowstate` in, `rt/lowcmd` out, 500 Hz), with the policy at 50 Hz. The same
code runs on a local MuJoCo replica (`--sim`) to rehearse the procedure.

## Install (robot PC or the laptop on the robot network)

```bash
pip install onnxruntime numpy matplotlib
# unitree_sdk2_python (needs cyclonedds 0.10.2, see its README)
git clone https://github.com/unitreerobotics/unitree_sdk2_python && pip install -e unitree_sdk2_python
```

The simulation mode also needs this repository's mjlab environment (`uv run`).

## What the policy needs

| | |
|---|---|
| IMU | `LowState.imu_state`: quaternion (w, x, y, z, IMU to world) and gyroscope, assumed on the torso link as in Unitree's model. To check on the first run: the logged gravity must read about (0, 0, -1) with the robot upright. |
| Joints | `motor_state[i].q, dq` for the 19 joints (SDK indices in `SDK_INDEX`) |
| Output | `motor_cmd[i].q` with the policy's `kp`, `kd` (from the ONNX), `dq = 0`, `tau = 0`; mode 0x0A for hips, knees, torso, 0x01 for ankles and arms |

## Procedure

1. Robot hanging from the gantry, feet off the ground, e-stop at hand. Unitree's
   sport mode is released by the script (motion switcher).
2. `python h1_deploy.py --policy policy.onnx --net <interface>`: starts in
   **PASSIVE** (damping only).
3. **Start**: 3 s ramp to the default pose, then **STAND** (Unitree's FixStand
   gains). Lower the gantry until the feet touch the floor, the gantry still
   carrying most of the weight.
4. **A** (sticks released): **WALK**, the policy, as soon as the feet touch:
   the FixStand ankles are soft and the held robot slowly tips on them (about
   10 deg in a few seconds in simulation). At the switch the policy corrects the
   lean with one or two short steps (about 20 cm, well within the gantry slack).
   Then slacken the gantry gradually; the policy carries the robot.
5. **L1 held + sticks**: velocity command (left stick forward/sideways, right
   stick yaw). Start small; the limits are `--max-vx 0.5 --max-vy 0.3
   --max-wz 0.5` (back 0.3).
6. To stop: release the sticks (the policy stands still), tension the gantry,
   then **B** (back to STAND, stiff hold) or **Select** (PASSIVE).

**B (STAND) only with the gantry carrying the robot**: a joint PD hold cannot
balance the H1 on the floor, whatever the gains. Hips, knees and ankles act as
springs in series, far softer than the robot's gravity stiffness (m g h, about
475 N*m/rad): in simulation it tips and falls within ~2 s on the floor with
FixStand gains, and also with all gains x6, even with the CoM over the soles.
On the floor the robot is held by the walking policy at zero command (stable
for 40 s in the rehearsal: ~2 cm drift, torso within 2.2 deg). A standing
policy, trained to hold the pose hanging, being lowered and on the floor, is in
training and will replace the PD hold.
**Select** goes to PASSIVE (damping) from any state.

Automatic PASSIVE on: tilt over 35 deg, a joint 0.1 rad beyond its limit, robot
state older than 50 ms, a non-finite policy output.

## Gains

For the first tests the gains can be scaled per joint group, in STAND and WALK
(PASSIVE damping is never scaled). Groups: `all`, `legs`, `hips`, `knees`,
`ankles`, `torso`, `arms`; scales 0 to 1.5.

```bash
python h1_deploy.py --policy policy.onnx --net <interface> --kp-scale 0.01 --kd-scale 0.3
python h1_deploy.py ... --kp-scale legs=0.3 arms=1     # per group, applied left to right
```

While it runs, type in the same terminal (Enter after each line):

```
kp all 0.3        # kp of every joint to 30 % of its nominal value
kd legs 0.5       # kd of the leg joints to 50 %
kp ankles 1       # back to nominal
gains             # print the current scales
help
```

Every change is ramped over 1 s, printed and logged (`events` in the log).
`--no-console` disables the terminal commands.

Reduced gains are for tests with the robot hanging (for example 1 %, 30 %,
70 %, 100 % with the gantry carrying the robot, checking at each step that
nothing oscillates or jumps). On the floor use 100 %: in simulation the walking
policy does not hold the robot below that (at 30 % it sags and falls within
seconds), and the controller prints a warning when WALK starts with reduced
gains.

## Logs

Every run writes `logs/h1_<date>.npz` (500 Hz: time, state, q, dq, estimated
torques, targets, gains, IMU, command, state age; 50 Hz: policy actions; the
policy file and its sha256; state changes and faults).

```bash
python analyze_log.py logs/h1_<date>.npz
```

prints a summary (loop timing, state changes, per-joint torque and tracking) and
writes plots next to the log.

## Rehearsal in simulation

```bash
uv run python deploy/h1_sdk2/h1_deploy.py --policy policy.onnx --sim
```

MuJoCo viewer, the robot hanging from a gantry, a PlayStation pad as the remote:
Options = Start, Cross = A, Circle = B, Share = Select, L1 = L1, Triangle = gantry
(hanging -> feet on the floor, still held -> released -> hanging).
