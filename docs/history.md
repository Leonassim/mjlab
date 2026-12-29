# What was tried on RHPS1, and what came out

Newest first. "Slot" is the number a policy had in the controller between 2026-10-20 and 2026-12-24.

## Walking and climbing on the robot

Since 2026-12-24 the controller keeps three policies: 0 = imitation (old 18), 1 = RL from scratch (old 32), 2 = vision (old 23). Since 2026-12-29 a fourth one: 3 = the walk learnt with the soft drive gains (`pr1rm`), for these gains only. This repository uses the old numbers. The other policies and how to get one back: `docs/slots.md` of rl_controller.

| Date | Policy | Result on the robot |
|---|---|---|
| 2026-12-24 | slot 23, climbs through the camera map | climbed a 6.5 cm block and stood on it, after a correction of the camera's height error |
| 2026-12-23 | slot 23 | hit the edge of the block (map 2 cm too low near the feet); the second try climbed, then fell sideways |
| 2026-12-18 | slot 32, 50 Hz, learnt from scratch in nine stages | best walk so far: least vibration, 8 cm of lift. A slow push by hand to 17 deg toppled it |
| 2026-12-14 | slot 28 | walks as in simulation, but shakes at 4 Hz; less at posture K 1000 than at 1600, which became the setting |
| 2026-12-11 | slot 27, stairs policy on flat ground | one fall forward, one clean run. The ankles still had their old integral gain in the two night runs, not in the evening one |
| 2026-11-25 | slots 24, 25, first walks without a reference motion | right speed in all directions; one loss of balance, seen in the log a month later |
| 2026-10-29 | slots 18, 19, learnt on the real drives' model | no fall in 5 min armed, vibration of the standing ankle divided by three. Slot 18 stays the witness for comparisons |
| 2026-10-28 | slots 16, 17 | stand still on the robot as in simulation: the drive model is right |
| 2026-10-23 | slot 11, learnt with the 1 Hz rocking | no fall in 97 s, where slot 10, same style without it, fell in two steps |
| 2026-10-21 | slot 7, human-like style | style reproduced forward, 10 cm of lift; fell backward |
| 2026-08-06 | slot 0 | first policy on the robot |

## What changed the way we simulate

| Date | Change | Why |
|---|---|---|
| 2026-12-24 | motors as GPU kernels; a reset no longer moves the motors of the other robots | half of the training time; motors 12 to 50 % too fast in every earlier training |
| 2026-12-24 | drives at 0.70 of nominal, delay 5 to 25 ms, 5 ms physics step | measured on the drives and on real logs |
| 2026-12-23 | rotors on the motor side, knee reducer as a spring | real landings are half as hard as the simulated ones were |
| 2026-12-14 | hidden flexibility of the hips | the pelvis shook on the robot, not in simulation |
| 2026-11-14 | policy at 50 Hz instead of 200 | longer view of the consequences at the same cost |
| 2026-10-26 to 29 | cylinder drives, 1 Hz rocking and 5.5 Hz twist | both seen on the robot, absent from the simulation |
| 2026-10-16 | springs behind the encoders | the robot leans while its joints read perfectly |

## What changed the way we learn

| Date | Change | Effect |
|---|---|---|
| 2026-12-24 | critic that sees the tilt, no value clip, legs only, floor on the running reward, one run instead of nine stages | the level of 3500 iterations in 1000; details in [learning.md](simulation/learning.md) |
| 2026-12-17 | learning starts easy, costs come in by stages (cz0 to cz9) | a walk from scratch that also lands softly and stops cleanly: slot 32 |
| 2026-12-13 | policies judged on the mean of several checkpoints | one checkpoint is a draw: 4 to 30 falls per 100 pushes between neighbours |
| 2026-11-06 | stairs, then obstacles | slots 22, 26, 27, then 23 with the camera |
| 2026-09-18 | copy of a reference walk (BaselineWalkingController) | slots 2 to 21 |
| 2026-07 | walking from scratch, velocity task | slot 0 |

## Mistakes worth remembering

- A bench at 200 Hz for a 50 Hz policy, one robot instead of 4096, a level file from another run: check the launch before reading the result.
- A penalty that is flat where the gait is gives no direction, only a price per step.
- An unbounded penalty during falls hides everything else.
- The left foot sensor jumped from 2026-12-11 to 12-18 and misled the speed estimate: verdicts of those days are partly the sensor's.
