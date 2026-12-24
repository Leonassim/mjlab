# What the RHPS1 simulation contains, and where each value comes from

Checked on real robot logs, 2026-12-23. "On" means used by the recipes from `pn1.env` onwards; older recipes keep the previous model.

## From the policy to the ground

| Step | On the robot | In the simulation | Source | State |
|---|---|---|---|---|
| Policy | 50 Hz, target held between two inferences | same (8 physics steps of 2.5 ms) | controller yaml | on |
| Posture task | critically damped filter, K 1000, 63 ms of lag | same equation; the direct mode (20 ms) is an option | controller, checked to 0.15 deg on 10 of 12 leg joints | on |
| QP limits | joint range, speed, self-collision | range and speed only | rl_controller | hip roll differs by about 0.9 deg |
| Command delay | about 10 ms | 0 to 20 ms, random | replay of real logs | on |
| Hip and ankle cylinders | two motors per joint pair, closed linkage | exact geometry, two motors | RHPS1.in.conf, verified on 6 lengths | on |
| Drive loops | P position + series PI speed | same gains as the drives | export of 2026-08-03, ankle KI 0.02 since 2026-10-29 | on; real effect 0.53 x nominal (measured) |
| Knee drive | same kind of loop | same | same export | on since pn1 |
| Hip yaw drive | same kind of loop | motor follows its target | the full loop shook at rest in October | simplified on purpose |
| Speed reference to the drives | multiplied by 0 today | option `RHPS1_VEL_FF` | IOB source | off, never tried on the robot |
| Current limits | per drive | hips and ankles from the drives, knee at 108 N.m | export; knee value from Léo | on |
| Rotor inertia | on the motor side, 0.016 to 0.42 kg.m2 seen at the joint | same place | motor plates and datasheets | on since pn1, was 1.0 on every joint |
| Knee reducer | TwinSpin TS 050-63-M, 2.5 N.m/arcmin | spring of 8600 N.m/rad | Spinea datasheet | on since pn1, was rigid |
| Hidden flexibility | ankles about 1400 (pitch) and 900 (roll), hips about 7000, hip yaw about 2200 N.m/rad | springs, random around these values | measured on real stance and walking | on; the first training stage keeps the hips stiff |
| Sole | 1 cm of soft material on a rigid steel plate | MuJoCo's default contact, 20 ms | not measured | open |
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

## Known limits

- The left foot sensor of the robot is unreliable (zero jumps since 2026-12-11). On the right foot alone the peak is 714 N on the robot, 759 N here.
- The foot force sensor may be filtered; even with a simulated filter the new model stays closer to the robot.
- The replay lasts 0.5 s: it checks the motors and the landings, not a whole walk.
- Joint positions come from the motor side, so the hidden flexibility is only seen through the pelvis and the forces.
