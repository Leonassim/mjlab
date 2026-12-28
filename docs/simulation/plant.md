# What the RHPS1 simulation contains, and where each value comes from

Checked on real robot logs, 2026-12-23. "On" means used by the recipes from `pn1.env` onwards; older recipes keep the previous model.

## From the policy to the ground

| Step | On the robot | In the simulation | Source | State |
|---|---|---|---|---|
| Policy | 50 Hz, target held between two inferences | same (8 physics steps of 2.5 ms) | controller yaml | on |
| Posture task | critically damped filter, K 1000, 63 ms of lag | same equation; the direct mode (20 ms) is an option | controller, checked to 0.15 deg on 10 of 12 leg joints | on |
| QP limits | joint range, speed, self-collision | speed, since pr1 (`RHPS1_VEL_LIMITS=robot`); nothing before | rl_controller | slot 32 never meets them (knee 2.5 of 5.7 rad/s, hips moved by less than 0.1 deg); young gaits do |
| Command delay | about 10 ms, plus one controller tick | 5 to 25 ms since pr1, 0 to 20 before, drawn per episode | slot 32's walk, `scripts/wm/gait_delay.sh` | on |
| Hip and ankle cylinders | two motors per joint pair, closed linkage | exact geometry, two motors | RHPS1.in.conf, verified on 6 lengths | on |
| Drive loops | P position + series PI speed | same gains as the drives | export of 2026-08-03, ankle KI 0.02 since 2026-10-29 | on; real effect 0.70 x nominal: the drive amps are peak, not rms (RHPS1_gains). 0.53, used so far, counted the cylinder lever twice |
| Knee drive | same kind of loop | same | same export | on since pn1 |
| Hip yaw drive | same kind of loop | motor follows its target | the full loop shook at rest in October | simplified on purpose |
| Speed reference to the drives | multiplied by 0 today | option `RHPS1_VEL_FF` | IOB source | off, never tried on the robot |
| Current limits | per drive | hips and ankles from the drives, knee at 108 N.m | export; knee value from Léo | on |
| Rotor inertia | on the motor side, 0.016 to 0.42 kg.m2 seen at the joint | same place | motor plates and datasheets | on since pn1, was 1.0 on every joint |
| Knee reducer | TwinSpin TS 050-63-M, 2.5 N.m/arcmin | spring of 8600 N.m/rad | Spinea datasheet | on since pn1, was rigid |
| Hidden flexibility | ankles about 1400 (pitch) and 900 (roll), hips about 7000, hip yaw about 2200 N.m/rad | springs, random around these values | measured on real stance and walking | on; the first training stage keeps the hips stiff |
| Sole | 1 cm of soft material on a rigid steel plate | stiffness 1500, damping 20 (MuJoCo: 2500, 100), friction 100 times harder than the normal force | sway of the standing robot, 3 drive settings | mc_mujoco benches since 29 December; training: `RHPS1_FOOT_SOLREF=-1500,-20 RHPS1_IMPRATIO=100` |
| Arms, trunk, head | real rotors 0.003 to 0.21 kg.m2 | still 1.0 | datasheets | open, little effect expected on the legs |

## How close it is

160 real landings replayed from 100 ms before contact, medians (`scripts/wm/impact.py`):

| | Robot | Before | Now |
|---|---:|---:|---:|
| Peak force | 606 N | 806 N | 650 to 670 N |
| Mean force over 50 ms | 242 N | 382 N | 236 to 248 N |
| Force rise in 5 ms | 67 N | 299 N | 77 to 85 N |
| Knee gives by | 0.8 deg | 1.2 deg | 0.8 deg |

Normal walking, 0.5 s replayed on logs never used to fit anything (`scripts/wm/replay.py`): joints 0.2 deg, pelvis 1.3 deg, before and after.

## A fault that touched every training until 2026-12-24

Each time one simulated robot restarted, the motor state of **all** robots advanced by one extra physics step. With 4096 robots that is nearly every policy step, so
policies learnt on motors that were too fast: 12 % with 8 physics steps per policy step (slot 32), 25 % with 4 (pn4, pn5, pn6), up to 50 % with 2 (the 200 Hz policies:
slots 18 to 28, 30). Benches with a few dozen robots hardly showed it. Same policies, 64 robots, 20 s, correct motors against the ones they were trained on
(`scripts/learn/leak.sh`): pn4 8 falls against 6, pn1 7 against 3, 8 to 14 % slower, slightly harder landings. A real gap, not the main cause of the falls.
Fixed in both motor models; `tests` of the library and `scripts/learn/motor_check.sh` pass.

## Which delay matches the robot

Slot 32, 48 robots, 5 ms physics step, forward walk, same code as on its real log (`scripts/wm/gait_delay.sh`).

| | Robot | 0-20 ms | 5-25 ms | 10-30 ms |
|---|---:|---:|---:|---:|
| Steps per second | 1.17 | 1.21 | 1.16 | 1.14 |
| Leg vibration 2-6 Hz (deg/s) | 5.4 | 6.1 | 5.5 | 5.3 |
| Lift (cm) | 8.1 | 8.3 | 8.1 | 7.8 |
| Knee, hip, ankle stroke (deg) | 32.3, 16.3, 9.4 | 33.4, 16.1, 10.5 | 32.8, 16.0, 10.3 | 31.9, 15.8, 9.9 |
| Lag target to encoder (ms) | 95 | 82 | 87 | 92 |

## Strength of the drives

Scale on the nominal gains and current limits of the hips, ankles and knees, replayed on logs never used to fit anything (`scripts/wm/drive_scale.sh`, 5 ms step).
Trainings draw it between 0.35 and 0.8 until the recipes of 2026-12-25; 0.35 is not this robot. The landings (peak 641 to 666 N) do not tell the scales apart, nor do these logs 0.70 from 1.0.

| Error after 0.5 s (deg) | 0.35 | 0.53 | 0.70 | 1.0 |
|---|---:|---:|---:|---:|
| Joints | 0.50 | 0.19 | 0.14 | 0.13 |
| Pelvis roll and pitch | 1.87 | 1.44 | 1.39 | 1.33 |

## Physics step

**5 ms, four steps per policy step instead of eight, provided the hips have the robot's own stiffness** (5800 to 8500 N.m/rad). 93 robots on this plant, falls in 20 s
(`scripts/wm/dt4.sh`, `scripts/wm/dt5.sh`); landings and replay against the robot's logs.

| | 1 ms | 2.5 ms | 4 ms | 5 ms |
|---|---:|---:|---:|---:|
| Quiet walk | 2 | 3 | 3 | 4 |
| Exploration noise | 20 | 19 | 14 | 19 |
| Double pushes | | 4 | | 4 |
| Step edges, trained climber | | 29 | | 28 |
| Landing: force rise in 5 ms (robot 67 N) | 78 N | 80 N | 86 N | 92 N |
| Unseen logs: joints, pelvis (deg) | 0.19, 1.31 | 0.20, 1.32 | | 0.20, 1.37 |
| Quiet walk with 50 000 N.m/rad hips | 9 | 9 | 816 | 1934 |

**The same policy walks the same.** Slot 32 (avgee29000), proven on the robot, 48 simulated robots, 9 s forward, means of the robot's own metrics (`scripts/wm/gait_dt.sh`);
robot = its forward walks of 2026-12-18. No fall at any step. What separates the simulation from the robot is the same at 1 ms and at 5 ms.

| | Robot | 1 ms | 2.5 ms | 5 ms |
|---|---:|---:|---:|---:|
| Steps per second | 1.17 | 1.15 | 1.17 | 1.21 |
| Lift (cm) | 8.1 | 8.1 | 8.2 | 8.3 |
| Knee, hip, ankle stroke (deg) | 32.3, 16.3, 9.4 | 32.8, 16.0, 10.2 | 33.1, 16.1, 10.2 | 33.5, 16.2, 10.3 |
| Leg vibration 2-6 Hz (deg/s) | 5.4 | 5.4 | 5.5 | 6.0 |
| Pelvis 2-6 Hz (deg/s) | 4.6 | 3.8 | 3.8 | 3.9 |
| Peak load at landing (body weights) | 1.19 | 1.06 | 1.08 | 1.12 |
| Sole speed at contact (m/s) | 0.14 | 0.10 | 0.10 | 0.11 |
| Lag target to encoder (ms) | 95 | 89 | 86 | 82 |

**mc_mujoco with the same corrections is as close to the robot** (slot 32, 10 ms of delay, hips at 7000, `scripts/verify/verify.sh`): no fall in 9 walks, leg vibration 5.1 deg/s, pelvis 3.5,
contact 0.10 m/s, lift 8.0 cm; its landing peak is higher, 1.44 body weights against 1.19 on the robot.

**Old and new policies keep their ranking** (`scripts/wm/dtall.sh`, 2 x 93 robots, 20 s, falls at 2.5 then 5 ms). Through the posture task: cz6 5, 4; pn1 6, 9; cz0g 31, 36. Direct mode:
pd1 18, 22; pn2 27, 35. Together 87 then 106 of 930: 5 ms may be slightly harsher, within chance. wkvmr (made for the old plant) falls over 500 times at both.
Direct mode with exploration noise, on the fragile pn2 only: 22 then 36 of 93.

The last line is the hip stiffness of cz0g and pn1 to pn3: they need 2.5 ms. Before the rotors moved to the motor side, 5 ms also distorted the landings
(force rise 375 N).

The link side keeps 0.03 kg.m2: with 0 the explicit springs become unstable over the training ranges, and 0.02 to 0.05 leaves the landings unchanged
(`scripts/wm/linkarm.sh`).

## The sole, found on the sway of the standing robot (29 December 2026)

Pushed by hand, targets frozen, the robot sways sideways much longer than the simulation did. Tried without effect: hip and ankle springs and dampers, strength of the drives, dry friction in the
motors. The cause is the contact. MuJoCo's default soles creep sideways under a steady force, and are heavily damped when they give; each brings about 4 % of damping. With friction made harder than the normal
force (elliptic cones, `impratio` 100) and a sole of stiffness 1500 and damping 20, plus a light dry friction in the motors (5 N per ankle cylinder, 18 N per hip cylinder, 3 N.m at the knee), frequency and
damping come out right for the three drive settings, in both directions. Ankle springs at 4000 N.m/rad.

| Sway after a push | A, robot | A, sim | B, robot | B, sim | C, robot | C, sim |
|---|---:|---:|---:|---:|---:|---:|
| Sideways, default contact | 1.83 Hz, 4.4 % | 2.07 Hz, 12 % | 1.79 Hz, 7.5 % | 1.91 Hz, 12 % | 1.80 Hz, 9.3 % | 1.82 Hz, 16 % |
| Sideways, new contact | | 1.92 Hz, 4.5 % | | 1.84 Hz, 6.8 % | | 1.81 Hz, 10.3 % |
| Fore-aft, new contact | 1.17 Hz, 5.7 % | 1.23 Hz, 3.8 % | 1.14 Hz, 10.2 % | 1.09 Hz, 8.1 % | 1.07 Hz, 12.9 % | 1.01 Hz, 12.1 % |

Nothing was fitted on walking. The operator's commands of the three tests, replayed on the simulated robot:

| Walk, policy 1 | A, robot | default | new | B, robot | default | new | C, robot | default | new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Peak at landing (body weights) | 1.21 | 1.31 | 1.18 | 1.14 | 1.32 | 1.17 | 1.23 | 1.49 | 1.28 |
| Sole speed at contact (m/s) | 0.16 | 0.11 | 0.13 | 0.10 | 0.10 | 0.10 | 0.11 | 0.10 | 0.10 |
| Lift (cm) | 8.0 | 7.0 | 7.6 | 6.7 | 6.5 | 7.4 | 7.5 | 7.1 | 7.9 |
| Legs, 2-6 Hz (deg/s) | 5.2 | 5.6 | 5.4 | 5.9 | 5.2 | 5.0 | 11.4 | 9.7 | 9.5 |
| Trunk, 2-6 Hz (deg/s) | 4.2 | 4.4 | 5.3 | 5.3 | 4.9 | 5.1 | 6.3 | 5.1 | 5.3 |

The benches of mc_mujoco use this plant by default since 29 December, 01:10 (`MC_MUJOCO_RHPS1_PLANT=1228`: the one before). Landings and falls before and after that date do not compare.

## Known limits

- The left foot sensor of the robot is unreliable (zero jumps since 2026-12-11). On the right foot alone the peak is 714 N on the robot, 759 N here.
- The foot force sensor may be filtered; even with a simulated filter the new model stays closer to the robot.
- The replay lasts 0.5 s: it checks the motors and the landings, not a whole walk.
- Joint positions come from the motor side, so the hidden flexibility is only seen through the pelvis and the forces.

## Robot and simulation with three drive settings (28 December 2026)

Hand pushes, then the same walk, with the drive gains A (today), B (softer) and C (softest, with the target speed sent to the drives). The operator's commands were replayed in mc_mujoco.

| robot / simulation | A | B | C |
| --- | ---: | ---: | ---: |
| damping of the fore-aft sway, % | 5.7 / 5.1 | 10.2 / 8.9 | 12.9 / 12.9 |
| damping of the sideways sway, % | 4.4 / 12 | 7.5 / 12 | 9.3 / 16 |
| action to joint read back, hip pitch, ms | 106 / 111 | 91 / 94 | 82 / 84 |
| action to joint read back, knee, ms | 95 / 100 | 103 / 109 | 79 / 84 |
| action to joint read back, ankle pitch, ms | 93 / 95 | 111 / 109 | 80 / 78 |
| leg speed 2 to 3.5 Hz, walking forward, deg/s | 7.9 / 6.7 | 7.7 / 6.7 | 12.6 / 10.7 |

- mc_mujoco with its nominal 10 ms has the total delay of the robot. The lag from target to encoder is 10 to 15 ms larger on the robot only because its delay comes after the QP and the simulated one before it.
- The same random joint motion sent to both simulators (`scripts/stairs/exmj.py`): 10 ms in mc_mujoco are 18 ms of `RHPS1_ACTION_DELAY` in mjlab. The robot is at 10 to 20 ms, inside the 5 to 25 ms used in training.
- The sideways sway is still damped two to three times too much in simulation.
