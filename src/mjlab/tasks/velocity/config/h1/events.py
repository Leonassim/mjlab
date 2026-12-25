"""Events of the H1 tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.utils.lab_api.math import matrix_from_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("geom_solref")
def sole_contact_stiffness(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  geom_names: tuple[str, ...],
  timeconst_range: tuple[float, float],
  entity_name: str = "robot",
) -> None:
  """One contact time constant per robot. The soles have priority over the floor."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  geoms = [env.sim.mj_model.geom(f"{entity_name}/{name}").id for name in geom_names]
  time_constant = torch.empty(len(env_ids), 1, device=env.device)
  time_constant.uniform_(*timeconst_range)
  geoms = torch.tensor(geoms, device=env.device)
  env.sim.model.geom_solref[env_ids[:, None], geoms, 0] = time_constant


class gantry_rope:
  """A gantry holding the robot by an elastic rope, one scenario per episode.

  - on the ground, without gantry (`p_ground`);
  - hanging `lift_range` above the ground for the whole episode (`p_hang`);
  - otherwise hanging for `hold_air_s`, then lowered until the rope carries
    `final_support` of the weight, and lifted again with probability `p_relift`.

  The rope only pulls. It is tied `attach_offset` above the origin of the torso, and the
  hook is off by `hook_xy_range`, so it also pulls sideways. `env.crane_support` is the
  share of the weight that it carries.
  """

  MAX_TENSION = 3.0  # weights

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    self.asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    (self.body,) = cfg.params["asset_cfg"].body_ids
    self.params = cfg.params
    self.device = env.device
    self.weight = cfg.params["robot_mass"] * 9.81

    def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
      return torch.zeros(env.num_envs, *shape, dtype=dtype, device=env.device)

    self.enabled, self.starting = zeros(dtype=torch.bool), zeros(dtype=torch.bool)
    self.stiffness, self.damping = zeros(), zeros()
    self.attach_offset, self.lift = zeros(), zeros()
    self.hook_xy = zeros(2)
    self.hook_top, self.hook_bottom, self.speed = zeros(), zeros(), zeros()
    self.final_support = zeros()
    self.lower_time, self.ground_time = zeros(), zeros()
    env.crane_support = zeros()  # ty: ignore[unresolved-attribute]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = torch.arange(len(self.enabled), device=self.device)
    if env_ids is not None:
      ids = ids[env_ids]
    p = self.params

    def draw(name: str, *shape: int) -> torch.Tensor:
      return torch.empty(len(ids), *shape, device=self.device).uniform_(*p[name])

    scenario = torch.rand(len(ids), device=self.device)
    ground = scenario < p["p_ground"]
    hanging = ~ground & (scenario < p["p_ground"] + p["p_hang"])
    self.enabled[ids] = self.starting[ids] = ~ground
    self.stiffness[ids] = draw("stiffness_range")
    critical = 2 * torch.sqrt(self.stiffness[ids] * self.weight / 9.81)
    self.damping[ids] = draw("damping_ratio_range") * critical
    self.attach_offset[ids] = draw("attach_offset_range")
    self.lift[ids] = torch.where(ground, 0.0, draw("lift_range"))
    self.speed[ids] = draw("speed_range")
    self.final_support[ids] = draw("final_support_range")
    self.lower_time[ids] = torch.where(hanging, torch.inf, draw("hold_air_s"))
    relift = torch.rand(len(ids), device=self.device) < p["p_relift"]
    self.ground_time[ids] = torch.where(relift, draw("hold_ground_s"), torch.inf)
    self.hook_xy[ids] = draw("hook_xy_range", 2)
    zeros = torch.zeros(len(ids), 1, 3, device=self.device)
    self.asset.write_external_wrench_to_sim(
      zeros, zeros, env_ids=ids, body_ids=[self.body]
    )

  def __call__(self, env: ManagerBasedRlEnv, env_ids, **params) -> None:
    del env_ids, params
    attach, velocity = self._attach_point()
    if self.starting.any():
      attach = self._hang(attach)
    hook_z, hook_vz = self._hook_height(env.episode_length_buf * env.step_dt)

    rope = torch.cat([self.hook_xy, hook_z[:, None]], dim=-1) - attach
    length = torch.norm(rope, dim=-1).clamp(min=1e-6)
    direction = rope / length[:, None]
    stretch = length - self.params["rope_length"]
    stretch_rate = hook_vz * direction[:, 2] - (velocity * direction).sum(dim=-1)
    tension = self.stiffness * stretch + self.damping * stretch_rate
    tension = torch.where((stretch > 0) & self.enabled, tension, 0.0)
    tension = tension.clamp(0.0, self.MAX_TENSION * self.weight)

    force = direction * tension[:, None]
    com = self.asset.data.body_com_pos_w[:, self.body]
    torque = torch.cross(attach - com, force, dim=-1)
    self.asset.write_external_wrench_to_sim(
      force[:, None], torque[:, None], body_ids=[self.body]
    )
    support = tension / self.weight
    env.crane_support = support  # ty: ignore[unresolved-attribute]
    env.extras["log"]["Metrics/gantry_support_mean"] = support.mean()
    env.extras["log"]["Metrics/gantry_hanging_frac"] = (support > 0.9).float().mean()

  def _attach_point(self) -> tuple[torch.Tensor, torch.Tensor]:
    data = self.asset.data
    up = matrix_from_quat(data.body_link_quat_w[:, self.body])[..., 2]
    arm = up * self.attach_offset[:, None]
    omega = data.body_link_ang_vel_w[:, self.body]
    velocity = data.body_link_lin_vel_w[:, self.body]
    return (
      data.body_link_pos_w[:, self.body] + arm,
      velocity + torch.cross(omega, arm, dim=-1),
    )

  def _hang(self, attach: torch.Tensor) -> torch.Tensor:
    """Lift the robots of the new episodes. Not done at the reset, where the body poses
    are not updated yet."""
    ids = self.starting.nonzero().squeeze(-1)
    root = self.asset.data.root_link_pose_w[ids].clone()
    root[:, 2] += self.lift[ids]
    self.asset.write_root_link_pose_to_sim(root, env_ids=ids)
    standing = attach[ids, 2] + self.params["rope_length"]
    stretch = self.weight / self.stiffness[ids]
    self.hook_top[ids] = standing + self.lift[ids] + stretch
    self.hook_bottom[ids] = standing + self.final_support[ids] * stretch
    self.hook_xy[ids] += attach[ids, :2]
    self.starting[:] = False
    attach = attach.clone()
    attach[ids, 2] += self.lift[ids]
    return attach

  def _hook_height(self, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Height and vertical speed of the hook, `time` s into the episode."""
    travel = (self.hook_top - self.hook_bottom).clamp(min=0.0) / self.speed
    lift_time = self.lower_time + travel + self.ground_time
    lowered = (time - self.lower_time).clamp(min=0.0).minimum(travel)
    lifted = (time - lift_time).clamp(min=0.0).minimum(travel)
    lowering = (time > self.lower_time) & (time < self.lower_time + travel)
    lifting = (time > lift_time) & (time < lift_time + travel)
    height = self.hook_top - self.speed * (lowered - lifted)
    return height, self.speed * (lifting.float() - lowering.float())
