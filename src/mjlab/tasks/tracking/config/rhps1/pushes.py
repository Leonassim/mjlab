"""RHPS1_LEAN_N (> 0, N): slow horizontal pushes on the pelvis, as a hand or a person leaning on the robot.

The training pushes are instant speed changes of 0.1 m/s. On 2026-12-18 Léo leaned slot 32 forward slowly, 3 to 17 deg in 1.5 s: it lifted a foot too
late and the harness caught it. Here a force grows over 0.5 s to a strength drawn between 0 and RHPS1_LEAN_N, in a random direction, holds for 1 to 3 s and
fades over 0.3 s, then leaves the robot alone for 3 to 8 s. 50 N at the pelvis is what flat feet can just hold by shifting the pressure 7 cm.
On the automatic curriculum under the name lean_robot.
"""

from __future__ import annotations

import math
import os

import torch

LEAN_N = float(os.environ.get("RHPS1_LEAN_N", "0"))
LEAN_FREE = float(os.environ.get("RHPS1_LEAN_FREE", "0"))  # N, > 0: the terms of PUSH_FREE_TERMS cost nothing while the push is above this force


def lean_force(env, env_ids, newtons: float) -> None:
  del env_ids  # every robot, every policy step
  from . import stairs as S

  n, dev, dt = env.num_envs, env.device, env.step_dt
  s = getattr(env, "_lean", None)
  if s is None:
    rob = env.scene["robot"]
    s = env._lean = {"t": torch.full((n,), 1e9, device=dev), "dur": torch.zeros(n, device=dev), "f": torch.zeros(n, 2, device=dev),
                     "body": [list(rob.body_names).index("BODY")], "zero": torch.zeros(n, 1, 3, device=dev)}
  fresh = (env.episode_length_buf <= 1) | (s["t"] > s["dur"])
  a, u = 2 * math.pi * torch.rand(n, device=dev), torch.rand(n, 3, device=dev)
  # A negative time is the wait before the next push.
  s["t"] = torch.where(fresh, -(3.0 + 5.0 * u[:, 0]), s["t"] + dt)
  s["dur"] = torch.where(fresh, 1.0 + 2.0 * u[:, 1], s["dur"])
  s["f"] = torch.where(fresh[:, None], (u[:, 2] * newtons)[:, None] * torch.stack([torch.cos(a), torch.sin(a)], -1), s["f"])
  shape = torch.minimum(s["t"] / 0.5, (s["dur"] - s["t"]) / 0.3).clamp(0.0, 1.0) * S.auto_share(env, "lean_robot")
  f = torch.cat([s["f"] * shape[:, None], torch.zeros(n, 1, device=dev)], -1)
  if LEAN_FREE > 0:
    env._lean_hard = f.norm(dim=-1) > LEAN_FREE
  env.scene["robot"].write_external_wrench_to_sim(f[:, None], s["zero"], body_ids=s["body"])


def apply(cfg, play: bool = False) -> None:
  if LEAN_N > 0 and not play:
    from mjlab.managers.event_manager import EventTermCfg

    cfg.events["lean_robot"] = EventTermCfg(func=lean_force, mode="step", params={"newtons": LEAN_N})
