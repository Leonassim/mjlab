"""Legs of the carry task: the frozen walking policy, plus a bounded correction.

Trained freely with a box, the gait decays into a shuffle. During the grasp the legs are
those of the standing policy, which does not drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.tasks.velocity.config.h1.carry.state import carry_state

NUM_LEG_ACTIONS = 11  # legs and torso, before the 8 arm joints
NUM_JOINTS, HISTORY = 19, 10


class FrozenPolicy:
  """Actor of a Flat or Stand checkpoint. It sees average arms: it never met a box."""

  # First column of the joint positions, joint velocities and last actions.
  JOINT_TERMS = (60, 250, 440)

  def __init__(self, checkpoint: str, device: str):
    if not Path(checkpoint).exists():
      raise FileNotFoundError(f"{checkpoint}: the carry task needs this checkpoint")
    weights = torch.load(checkpoint, map_location=device, weights_only=False)
    self.weights = weights["actor_state_dict"]
    self.arm_columns = [
      term + NUM_JOINTS * step + joint
      for term in self.JOINT_TERMS
      for step in range(HISTORY)
      for joint in range(NUM_LEG_ACTIONS, NUM_JOINTS)
    ]

  def __call__(self, obs: torch.Tensor) -> torch.Tensor:
    w = self.weights
    x = (obs - w["obs_normalizer._mean"]) / (w["obs_normalizer._std"] + 1e-2)
    x[:, self.arm_columns] = 0.0
    for layer in (0, 2, 4):
      x = x @ w[f"mlp.{layer}.weight"].T + w[f"mlp.{layer}.bias"]
      x = torch.nn.functional.elu(x)
    return x @ w["mlp.6.weight"].T + w["mlp.6.bias"]


class FrozenLegsAction(JointPositionAction):
  cfg: FrozenLegsActionCfg  # ty: ignore[invalid-attribute-override]

  def __init__(self, cfg: FrozenLegsActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.walk = FrozenPolicy(cfg.walk_checkpoint, env.device)
    self.stand = FrozenPolicy(cfg.stand_checkpoint, env.device)
    self.correction = torch.zeros(env.num_envs, NUM_LEG_ACTIONS, device=env.device)

  def process_actions(self, actions: torch.Tensor) -> None:
    obs = self._env.obs_buf["actor"]
    assert isinstance(obs, torch.Tensor)
    walking = carry_state(self._env).walking
    legs = torch.where(walking[:, None], self.walk(obs), self.stand(obs))
    legs = legs[:, :NUM_LEG_ACTIONS]
    asked = actions[:, :NUM_LEG_ACTIONS].clamp(-1.0, 1.0)
    self.correction = self.cfg.max_correction * asked
    actions = torch.cat([legs + self.correction, actions[:, NUM_LEG_ACTIONS:]], dim=1)
    # The observations and the action penalties see what is applied.
    self._env.action_manager.action[:, :NUM_LEG_ACTIONS] = actions[:, :NUM_LEG_ACTIONS]
    super().process_actions(actions)


@dataclass(kw_only=True)
class FrozenLegsActionCfg(JointPositionActionCfg):
  walk_checkpoint: str
  stand_checkpoint: str
  max_correction: float

  def build(self, env: ManagerBasedRlEnv) -> FrozenLegsAction:
    return FrozenLegsAction(self, env)


def leg_correction(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared correction of the frozen legs, in action units."""
  action = env.action_manager.get_term("joint_pos")
  assert isinstance(action, FrozenLegsAction)
  return torch.square(action.correction).sum(dim=1)
