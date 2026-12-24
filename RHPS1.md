# RHPS1 in this repository

This is [mjlab](README.md) (a simulator and a reinforcement-learning library) plus everything needed to teach RHPS1 to walk and climb. Start here.

## What happens, from simulation to robot

1. **Train.** 4096 simulated robots learn a policy: a small network that reads the robot's sensors 50 times a second and gives a target angle for each joint.
   A training is one recipe file, `scripts/recipes/walk.env`. It runs on the rtx4080 and publishes its own page in [docs/trainings](docs/trainings/CURRENT.md).
2. **Check.** `scripts/verify/verify.sh` runs the policy in mc_mujoco with the robot's real controller: 9 walks, with delay, soft hips and pushes, next to the reference policies.
3. **Install.** The policy (one ONNX file) becomes a slot of the controller, [rl_controller](https://github.com/leonassim/new-rl-qp-controller). Its README describes what runs on the robot.
4. **Learn from the robot.** Logs of real walks are replayed and compared with the simulation. What they show is written in [docs/simulation](docs/simulation/choices.md).

## Where to read

| Question | Page |
|---|---|
| Why is the robot simulated this way, and what does each choice imply? | [docs/simulation/choices.md](docs/simulation/choices.md) |
| How close is the simulation to the robot? Numbers and tests | [docs/simulation/plant.md](docs/simulation/plant.md) |
| How does it learn, and what made it slow? | [docs/simulation/learning.md](docs/simulation/learning.md) |
| What was tried, when, and with what result? | [docs/history.md](docs/history.md) |
| What does this training do, setting by setting? | [docs/trainings](docs/trainings/README.md), written by the training itself |
| How do I write, compare or clean a recipe? | [scripts/recipes](scripts/recipes/README.md) |
| How do the two training machines share the work? | [docs/coordination](docs/coordination/README.md) |
| Older plans and notes, not maintained | [docs/archive](docs/archive/README.md) |

## Where the code is

| Part | Place |
|---|---|
| Robot model: masses, joints, motors, limits | `src/mjlab/asset_zoo/robots/RHPS1/` (meshes and XML stay local: confidential) |
| Motors at each physics step | `src/mjlab/actuator/fd_warp.py`; reference version `finite_difference_pd_actuator.py` and `rhps1_cylinders.py` |
| Task: sensors, delays, disturbances | `src/mjlab/tasks/tracking/config/rhps1/env_cfgs.py`, `pushes.py` |
| Task: commands, terrain, rewards, curriculum | `src/mjlab/tasks/tracking/config/rhps1/stairs.py` (used on flat ground too) |
| Learner | `.../rl_cfg.py`, `rl_ext.py`, `learner.py` |
| Camera map and camera students | `.../vision_map.py`, `depth_student.py` |
| First walking task, summer 2026 | `src/mjlab/tasks/velocity/config/rhps1/` (its mirror and proximity functions are still used) |

## Everyday commands

```sh
bash scripts/learn/smoke.sh walk                                       # does the recipe build and learn? before any launch
STAIRS_ENV=$PWD/scripts/recipes/walk.env bash scripts/stairs/train_s50.sh <tag>   # train
bash scripts/verify/verify.sh <checkpoint tag> ref <label> <recipe>    # check a policy (HISTORY=1 when it uses 10 instants)
bash scripts/recipes/compare.sh a.env b.env                            # what differs between two recipes
```

## Rules that cost us time when we broke them

- One change at a time, judged by a number written down before the run.
- A policy is judged without exploration noise and in mc_mujoco, never on its training curves alone.
- Commit messages in English, no generated co-author.
