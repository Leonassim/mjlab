"""Export a checkpoint to ONNX with the metadata read by the deployment code.

uv run python scripts/h1/export_onnx.py <model.pt> <policy.onnx> [--task <task>]
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def main() -> None:
  parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  parser.add_argument("checkpoint")
  parser.add_argument("out", type=Path)
  parser.add_argument("--task", default="Mjlab-Velocity-Flat-Unitree-H1")
  args = parser.parse_args()

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = load_env_cfg(args.task, play=True)
  cfg.scene.num_envs = 1
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device))
  runner_cls = load_runner_cls(args.task)
  assert runner_cls is not None
  folder = str(args.out.resolve().parent)
  runner = runner_cls(env, asdict(load_rl_cfg(args.task)), folder, device)
  runner.load(args.checkpoint, map_location=device)
  runner.export_policy_to_onnx(folder, args.out.name)
  attach_metadata_to_onnx(str(args.out), runner.get_export_metadata(args.checkpoint))
  print(f"exported {args.out}")


if __name__ == "__main__":
  main()
