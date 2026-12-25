# Unitree H1

Locomotion policies of the Unitree H1 humanoid (19 joints): training and tests. Built on
[mjlab](https://github.com/mujocolab/mjlab) at commit `1b5c91c92`; the framework is
unchanged except for the files listed at the end.

| Folder | Content |
|---|---|
| `src/mjlab/asset_zoo/robots/unitree_h1` | robot: model, motors, hand plates |
| `src/mjlab/tasks/velocity/config/h1` | training tasks; the box task is in `carry/` |
| `scripts/h1` | tests of the policies and export |
| `docs/trainings` | one page per training, written by the training itself |

The controller that runs the policies on the robot is in a separate repository.

## Set up

```bash
uv sync
```

When ROS is sourced, start the Python commands with `env -u PYTHONPATH`.

## Train

| Task | Use | Continues from | Iterations | Entropy |
|---|---|---|---|---|
| `Mjlab-Velocity-Flat-Unitree-H1` | walk | scratch | 20000 | 0.01 |
| `Mjlab-Velocity-Flat-Unitree-H1-Finetune` | walk, softer steps | Flat | 3000 | 0.002 |
| `Mjlab-Velocity-Stand-Unitree-H1` | stand, on the floor and on the crane | Finetune | 4000 | 0.002 |
| `Mjlab-Velocity-Flat-Unitree-H1-Human` | walk with a human-like gait | scratch | 20000 | 0.01 |
| `Mjlab-Velocity-Blind-Unitree-H1` | walk over steps and slopes, without vision | Finetune | 3500 | 0.002 |
| `Mjlab-Velocity-Limp-Unitree-H1` | walk with a dead right hip roll motor | Finetune | 2000 | 0.01 |
| `Mjlab-Velocity-Carry-Unitree-H1` | take a box, walk with it, put it down | Finetune | 6000 | 0.01 |
| `Mjlab-Velocity-Rough-Unitree-H1` | walk on uneven floor | scratch | | |

The human-like gait, the box and the dead motor took several trainings in a row, each from
the last one (1500 to 4000 iterations), while the rewards were being set. The tasks hold
the last settings: one training from the start with them has not been tried.

```bash
uv run train Mjlab-Velocity-Flat-Unitree-H1 --env.scene.num-envs 4096 \
  --agent.run-name <name> --agent.max-iterations 20000 --video True
uv run train Mjlab-Velocity-Flat-Unitree-H1-Finetune --env.scene.num-envs 4096 \
  --agent.run-name <name> --agent.max-iterations 3000 --video True \
  --agent.algorithm.entropy-coef 0.002 \
  --agent.resume True --agent.load-run <run> --agent.load-checkpoint <model.pt>
```

The box task starts from a walking checkpoint converted by `scripts/h1/carry_init.py`, and
its legs follow two trained policies: put the converted checkpoint in
`logs/h1_carry/walk.pt` and the one of Stand in `logs/h1_carry/stand.pt`.

`MJLAB_TRAIN_NOTE="what changes and why"` goes at the top of the training page.
`MJLAB_TRAIN_DOC=0` turns the page off.

## Test

```bash
uv run play Mjlab-Velocity-Flat-Unitree-H1-Finetune --checkpoint-file <model.pt>
uv run python scripts/h1/gait_audit.py <model.pt>         # gait, in the training simulation
uv run python scripts/h1/export_onnx.py <model.pt> <policy.onnx>
uv run python scripts/h1/deploy_bench.py <policy.onnx>    # control chain of the robot
```

`uv run --with inputs play ... --gamepad True` drives the robot with a gamepad. A policy
goes on the robot only after `deploy_bench.py` with `--suite full`, and `--suite stand`
then `--suite still` for the standing policy.

## Changes to mjlab

`rl/exporter_utils.py` (gains of the motors with a torque-speed curve, more digits),
`scripts/play.py` (gamepad), `scripts/train.py` and `utils/training_doc.py` (training
pages), `utils/gamepad.py`.

## License

[Apache 2.0](LICENSE), as mjlab. The H1 model comes from Unitree
([license](src/mjlab/asset_zoo/robots/unitree_h1/xmls/LICENSE)).
