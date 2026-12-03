# GoldenLungs V2: straight-knee walking and hip-layout codesign

Handoff notes for whoever (person or agent) continues this work.

## Goal

GoldenLungs V2 is a small humanoid: 23 DOF, ~0.45 m, ~2 kg, with Feetech bus
servos. A colleague designed it in CadQuery and MuJoCo
(github.com/bastien-muraccioli/goldenlungs2-configTest). We want two things:

1. A walking policy with the knees almost straight, "pour voir".
2. Codesign: the best hip layout for that kind of walking. Train the same task,
   with the same reward, seed and budget, on each layout, then compare.

## Commit rules

- The repo owner is the only author: no mention of Claude or of any AI
  anywhere, and no `Co-Authored-By` line.
- Use the git identity already configured on the machine.
- Work on the `goldenlungs` branch of `origin` (github.com/Leonassim/mjlab).

## What is here

| Path | Content |
|---|---|
| `asset_zoo/robots/goldenlungs/goldenlungs_constants.py` | Robot config: servo models, actuators, default pose, collisions, IMU sensors |
| `asset_zoo/robots/goldenlungs/xmls/<layout>/` | One MJCF and its meshes per hip layout, copied from the CAD repo (commit 495098e, `build*_sf_petg/mjcf/robot_sim.xml`: PETG brackets, small feet) |
| `tasks/velocity/config/goldenlungs/env_cfgs.py` | The task: the H1 recipe scaled to this robot, plus the knee penalty and the codesign metrics |
| `asset_zoo/robots/goldenlungs/backlash_actuator.py` | DC motor actuator with gear backlash (dead band on the position error) |
| `tasks/velocity/config/goldenlungs/events.py` | Backlash randomization |
| `tasks/velocity/config/goldenlungs/rewards.py` | Knee and feet-distance rewards, codesign metrics |
| `tasks/velocity/config/goldenlungs/rl_cfg.py` | PPO, H1 settings, 6000 iterations, experiment `goldenlungs_<layout>` |

Hip layouts and their task IDs. All layouts use the same joint names.

| Layout | Task ID | Hip |
|---|---|---|
| raf | `Mjlab-Velocity-Flat-GoldenLungs-Raf` | conventional rotation → abduction → flexion (the colleague's main design) |
| khrx | `...-Khrx` | KHR-3HV thigh, crossing roll/pitch axes |
| khr | `...-Khr` | KHR-3HV stack (508 mm tall, over the 500 mm limit) |
| arf | `...-Arf` | abduction → rotation → flexion (Poppy), rotation servo backward |
| arf_out | `...-ArfOut` | the same, rotation servo outward |
| far | `...-Far` | Unitree-H2 style, flexion axis tilted 45°, STS3250 at the hips |

## Running

```sh
git fetch origin && git checkout goldenlungs
uv sync
uv run train Mjlab-Velocity-Flat-GoldenLungs-Raf \
  --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name raf
uv run play Mjlab-Velocity-Flat-GoldenLungs-Raf  # see the play script's options
```

Replace `Raf` with `Khrx`, `Khr`, `Arf`, `ArfOut` or `Far` for the other
layouts. For the codesign comparison, keep the seed and the iteration budget
identical across layouts.

## Status (2026-12-01)

- All 6 layouts build and stand 5 s with zero action (0 falls out of 64 envs,
  1-3° of tilt).
- No run has finished yet. The only test, RAF on a busy RTX 2080 Ti, reached
  iteration 51 before it was stopped, before backlash was added. It ran at about 3.4 s per
  iteration with 4096 envs. Episodes lasted 0.56 s at the start and 0.7 s by
  iteration 50.
- So it is not yet known whether this recipe learns to walk.

## Things to watch

- **Very short episodes at the start.** The initial exploration noise
  (`init_std` 1.0 × action scale 0.25 rad) tips a 2 kg robot over in about
  0.5 s. If episode length stalls after a few hundred iterations, lower
  `init_std` to 0.5 in `rl_cfg.py`.
- **MuJoCo warnings "linesearch iterations limit reached (20)".** If the
  simulation misbehaves, raise `cfg.sim.mujoco.ls_iterations` (and
  `iterations`) in `env_cfgs.py`.
- **Only the 8 sole pads collide** (with the floor and with each other). The
  legs can pass through each other; the `feet_too_close` penalty (feet closer
  than 6 cm) stands in for self-collision. A fall is a pelvis tilt over 60° or
  the pelvis below half its standing height.

## Comparing the layouts

Compare in tensorboard, in `Episode_Metrics/`:

- `knee_bend_walking`: mean knee flexion under a command, in rad.
- `mechanical_power`: positive actuator power, in W.
- `torque_stall_ratio_peak`: peak |torque| / stall torque.
- `torque_rated_ratio_mean_max`: |torque| / continuous rating, highest joint.
- `lin_vel_error`: velocity tracking error, in m/s.

Also compare episode length, `Episode_Termination/fell_over` and
`Episode_Termination/base_too_low`. Report a table with one row per layout.

## Modelling choices

All of these are guesses until the robot is measured.

- **Servo model.** It is the CAD repo's `servo_model.py`:
  `tau = stall * (clip(kp_u * e, -1, 1) - w / w0)`. This is exactly mjlab's
  `DcMotorActuator` with damping = stall / w0 (back-EMF, 0.62 N·m·s/rad for the
  STS3215 and STS3250), the torque-speed curve and the effort limit at stall.
- **Servo values.** Stall torque, no-load speed and rated torque come from the
  datasheets. The 12 V parts run at 10.5 V (loaded 3S battery); the STS3032
  runs at 6 V. Each joint's servo is read from the MJCF motor's `ctrlrange`,
  which is the stall torque at that voltage.
- **Stiffness.** `GOLDENLUNGS_KP_PER_STALL = 3` (kp = 3 × stall per rad: hips
  ~7.7 N·m/rad, knees ~12.9 N·m/rad).
  - A standalone PD study (pose hold with a floating base, 5 ms step) found
    that the robot holds a crouch from about 1.5 × stall per rad and takes
    0.4 N·s pushes.
  - The CAD repo guesses the real servo at about 14 × stall per rad (full duty
    at 4° of error). On the robot this is the servo's P register; it must be
    measured.
- **Backlash.** As in the CAD repo's `servo_model.py`: a dead band of half the
  gear play on the position error (`asset_zoo/robots/goldenlungs/backlash_actuator.py`).
  The nominal value is the datasheet's 0.5°. Training draws it per env and per
  joint between 0 and 1° at startup (one user measured ~1° on an STS3215); see
  the `backlash` event in `env_cfgs.py`.
- **Armature.** 0.005 kg·m² per joint (the CAD repo's guess), randomized ×0.5
  to ×2.
- **Default pose.** Knee 0.2 rad, hip and ankle pitch -0.1 rad. Knee flexion
  beyond `KNEE_MAX_BEND` = 0.35 rad (20°) costs `-20 · excess²`.
- **Scaling from H1.** Lengths scale by leg length (~0.2 m vs 0.9 m), speeds by
  its square root (Froude), torque penalty weights by ×1e4.
