# Why RHPS1 learnt slowly, and what was changed (2026-12-24)

Slot 32, the best walker on the robot, took nine stages resumed by hand and 29 000 iterations. This page lists what slowed the learning, how each point was
measured, and the switch that corrects it. Switches are off by default; the recipes `pq1.env` and `pr1.env` turn them on.

## Time per iteration

One policy step, 4096 robots, RTX 4080, measured with `scripts/learn/speed.sh pn4 avgpnd3500` (GPU synchronised around each part):

| Part | Time | What was done |
|---|---:|---|
| Motor model | 31.9 ms | about 1450 small GPU operations per physics step in PyTorch; now 3 Warp kernels in one graph (`RHPS1_WARP_ACT`, on by default) |
| Physics | 16.0 ms | self-collision between the legs only (`RHPS1_LEG_COLLISIONS`): 311 mesh pairs become 15; lighter solver (`RHPS1_SOLVER`) |
| Rewards | 5.8 ms | |
| Kinematics after resets | 4.2 ms | |
| Commands and task state | 3.5 ms | |
| Observations | 2.6 ms | the policy's inputs were computed and stored twice |
| Sensors, rays, networks, rest | 3.5 ms | |
| **Total** | **67.5 ms** | |

With the new motors alone, same card and same policy: motors 0.7 ms, 37.3 ms per policy step instead of 69.2 (free running), 110 000 steps per second instead of 59 000.
`pr1`, with 10 instants of history, runs at 1.49 s per iteration; pn4 took 2.27 without history.

The new motors give the same torques as the old ones to 0.001 N.m on 228 (`scripts/learn/motor_check.sh`, 400 physics steps from the same state, saturated motors included).
The solver changes nothing measurable from 50 iterations down to 3: falls, vibration, landing speed (`scripts/wm/gait_solver.sh`, `leak_test.py` with `LT_ITER`).
For comparison, mjlab's own G1 walking task runs at 218 000 steps per second on the same card.

## What the learner saw

Measured on stochastic rollouts of the policies themselves (`scripts/learn/probe.sh`).

| Finding | Measure | Correction |
|---|---|---|
| A falling robot drowned the rest | on slot 32's final rewards the squared sole cost reaches -2000/s during a fall and makes 59 % of the return's variance; steps under -50/s are 2.6 % of the time and multiply the return's spread by 2.9 | `RHPS1_REWARD_FLOOR=-100`: floor on the running reward; what is paid once (a fall, a landing, a step) is kept apart |
| The critic could hardly correct itself | PPO clips its correction to 0.2; it needs 10 on average, 92 % of the samples were past the clip. In one iteration on the same data it gains twice as much without the clip | `RHPS1_VALUE_CLIP=0` |
| The critic did not see the robot's tilt, its feet, nor the reward timers | on unseen robots it can explain 64 % of the return with them, 60 % without | `RHPS1_CRITIC_STATE=1` |
| 18 of the 30 actions do nothing | arms, trunk and head move by 0.007 rad per unit; their noise grew to 2.1 with the entropy bonus | `RHPS1_LEGS_ONLY=1` |
| Fixed learning rate of 1e-4 | rsl-rl's adaptive one got stuck at 1e-5 several times | `RHPS1_LR_KL`: moved once per iteration on the policy's own move; not proven yet (`pr1k`) |

The first three corrections without the reward floor (`pq1`) against the same recipe before (`pn4`): same rewards, same robot, same seed, both on the old motors.

| Iteration | Falls, pn4 | Falls, pq1 | Reward, pn4 | Reward, pq1 |
|---:|---:|---:|---:|---:|
| 300 | 98 % | 37 % | -32 | 127 |
| 500 | 80 % | 11 % | 25 | 378 |
| 1000 | 39 % | 9 % | 264 | 596 |
| 1500 | 33 % | 6 % | 410 | 674 |
| 3500 | 17 % | | 600 | |

Falls: share of the training episodes. pq1 reaches in 1000 iterations what took pn4 3500. One seed each. Without noise, 64 robots, 20 s, correct motors
(`scripts/learn/walk.sh`): pq1 falls 11 times at 1000 and 4 at 1500; pn4 23 times at 2000 and 8 to 12 at 3500.

## One run instead of nine

`RHPS1_STAIRS_AUTO` gives each tightening term, and the pushes, a place on one progress between 0 and 1. The progress is moved by the robots themselves, once per iteration:
up while 60 % of the episodes reach their end and half of the commanded speed is followed, down under 45 %, still in between. It is logged as
`Curriculum/w_sched/auto_progress`, next to `auto_end_reached` and `auto_speed`. A run that stays near 0 does not walk yet; one that oscillates has met a term it cannot satisfy.

### What the first complete run showed

`pr1`'s first run (2026-12-24 16:14, stopped at 2300 by a full disk) fell in 2 % of its training episodes at iteration 2000 and followed 87 % of the commanded speed. Without
noise, 64 robots, 20 s: 3 falls and 5.6 deg/s of leg vibration, where slot 32 gives 7 falls and 6.0 on the same plant. Its landings stayed hard, 0.30 m/s against 0.07, for two reasons
in the recipe, both corrected before the second run:

- the reward floor also cut what is paid in a single step, so a landing cost 1 instead of up to 15;
- the landing cost was flat above 0.24 m/s, a price per step rather than a slope: the robot took fewer steps instead of softer ones (`RHPS1_STAIRS_LAND_SHAPE=log`).

## Tools

All run on the processor with the recipe's settings.

- `scripts/learn/smoke.sh <recipe>`: builds, mirrors, exports and learns one iteration. Run it before every launch of a new recipe.
- `scripts/learn/probe.sh <recipe> <checkpoint>`: what each reward weighs in the return, the critic's error, the noise per joint.
- `scripts/learn/mirror_check.sh <recipe>`: the left-right mirror against geometry.
- `scripts/learn/motor_check.sh <recipe>`: the motor kernels against the reference model.
- `scripts/learn/speed.sh <recipe> [checkpoint]`: time per part (on the GPU to be meaningful).
