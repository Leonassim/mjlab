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

Landings: 160 real ones against the robot (`scripts/wm/impact.py`). Policy: 93 robots walking 20 s on this plant, falls quiet / with exploration noise
(`scripts/wm/dt4.sh`).

| Step | Landing, force rise (robot 67 N) | Policy | Verdict |
|---|---:|---|---|
| 1 ms | 78 N | 9 / 43 | reference |
| **2.5 ms** | 80 N | 9 / 43 | **kept, same as 1 ms** |
| 4 ms | 86 N | 816 / 613 | rejected: the hip springs become unstable |
| 5 ms | 92 N | 1934 / 1738 | rejected |

With the rotors on the motor side, landings no longer limit the step; the stiff hip springs (50 000 N.m/rad, first training stage) do. Solving those springs
implicitly was tried and dropped: more falls at every step (26 at 1 ms, 88 at 2.5 ms).

The link side keeps 0.03 kg.m2: with 0 the explicit springs become unstable over the training ranges, and 0.02 to 0.05 leaves the landings unchanged
(`scripts/wm/linkarm.sh`).

## Known limits

- The left foot sensor of the robot is unreliable (zero jumps since 2026-12-11). On the right foot alone the peak is 714 N on the robot, 759 N here.
- The foot force sensor may be filtered; even with a simulated filter the new model stays closer to the robot.
- The replay lasts 0.5 s: it checks the motors and the landings, not a whole walk.
- Joint positions come from the motor side, so the hidden flexibility is only seen through the pelvis and the forces.
