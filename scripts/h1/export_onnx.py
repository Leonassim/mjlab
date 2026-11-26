"""Export a checkpoint of an H1 velocity run to ONNX with the deployment metadata.

uv run python scripts/h1/export_onnx.py <model_XXXX.pt> <out.onnx> [--task ...]
"""

import argparse
import os
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("checkpoint")
  p.add_argument("out")
  p.add_argument("--task", default="Mjlab-Velocity-Flat-Unitree-H1")
  a = p.parse_args()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = load_env_cfg(a.task, play=True)
  cfg.scene.num_envs = 1
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device))
  out_dir, name = os.path.split(os.path.abspath(a.out))
  runner = load_runner_cls(a.task)(env, asdict(load_rl_cfg(a.task)), out_dir, device)
  runner.load(a.checkpoint, map_location=device)
  runner.export_policy_to_onnx(out_dir, name)
  attach_metadata_to_onnx(a.out, runner.get_export_metadata(a.checkpoint))
  print("exported", a.out)


if __name__ == "__main__":
  main()
