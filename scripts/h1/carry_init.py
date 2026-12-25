"""Turn a walking checkpoint into the start of the box task.

  uv run python scripts/h1/carry_init.py <walk.pt> <output.pt>

The policy walks as before: the arm outputs are scaled to the smaller action scale of the
box task, and the critic receives the inputs on the box with zero weights.
"""

import sys

import torch

from mjlab.asset_zoo.robots.unitree_h1.h1_constants import H1_ACTION_SCALE
from mjlab.tasks.velocity.config.h1.carry.env_cfg import ARM_ACTION_SCALE
from mjlab.tasks.velocity.config.h1.carry.legs import (
  HISTORY,
  NUM_JOINTS,
  NUM_LEG_ACTIONS,
  FrozenPolicy,
)

BOX_INPUTS = 17  # last inputs of the critic
CRITIC_ACTIONS = 47  # first column of the last action in the critic


def main(source: str, output: str) -> None:
  checkpoint = torch.load(source, map_location="cpu", weights_only=False)
  actor, critic = checkpoint["actor_state_dict"], checkpoint["critic_state_dict"]
  ratio = H1_ACTION_SCALE[".*"] / ARM_ACTION_SCALE
  arms = torch.arange(NUM_LEG_ACTIONS, NUM_JOINTS)
  actor["mlp.6.weight"][arms] *= ratio
  actor["mlp.6.bias"][arms] *= ratio
  frames = NUM_JOINTS * torch.arange(HISTORY)
  actor_columns = FrozenPolicy.JOINT_TERMS[-1] + (frames[:, None] + arms).flatten()
  for network, columns in ((actor, actor_columns), (critic, CRITIC_ACTIONS + arms)):
    for name, factor in (("_mean", ratio), ("_var", ratio**2), ("_std", ratio)):
      network[f"obs_normalizer.{name}"][0, columns] *= factor

  def widen(x: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    return torch.cat([x, torch.full((len(x), BOX_INPUTS), value)], dim=1)

  shape = critic["mlp.0.weight"].shape
  critic["mlp.0.weight"] = widen(critic["mlp.0.weight"])
  for name, value in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
    critic[f"obs_normalizer.{name}"] = widen(critic[f"obs_normalizer.{name}"], value)
  for state in checkpoint["optimizer_state_dict"]["state"].values():
    if state["exp_avg"].shape == shape:
      state["exp_avg"] = widen(state["exp_avg"])
      state["exp_avg_sq"] = widen(state["exp_avg_sq"])
  torch.save(checkpoint, output)
  print(f"saved {output}")


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
