"""Events of the H1 velocity task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("geom_solref")
def sole_contact_stiffness(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  geom_names: tuple[str, ...],
  timeconst_range: tuple[float, float],
  entity_name: str = "robot",
) -> None:
  """Contact stiffness of the soles (solref time constant), one draw per robot.
  The soles have contact priority over the floor, so theirs is used."""
  ids = [env.sim.mj_model.geom(f"{entity_name}/{g}").id for g in geom_names]
  ids_t = torch.tensor(ids, device=env.device)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  lo, hi = timeconst_range
  tc = lo + (hi - lo) * torch.rand(len(env_ids), 1, device=env.device)
  env.sim.model.geom_solref[env_ids[:, None], ids_t, 0] = tc


class gantry_rope:
  """A gantry holding the robot by an elastic rope, for the standing task.

  On the robot the standing policy runs with the robot hanging from a gantry,
  which is then lowered until the feet carry the weight (and may be raised
  again). The rope pulls on `asset_cfg`'s body (the torso) at a point
  `attach_offset` above its origin (a shoulder harness), along the line to a
  hook. Tension k * stretch + c * stretch rate when taut, zero when slack (a rope
  only pulls).

  Per episode, one scenario:
  - ground (`p_ground`): no gantry;
  - hanging (`p_hang`): lifted `lift_range` m off the ground and never lowered;
  - lowering (otherwise): lifted, held `hold_air_s`, the hook lowered at
    `speed_range` m/s down to where the rope carries `final_support` x the
    weight once standing (<= 0: slack), and with probability `p_relift` raised
    again after `hold_ground_s`.
  The hook sits `hook_xy_range` m off the attachment point horizontally, so the
  rope also pulls sideways. Exposes env.crane_support: tension / weight.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    body_ids = cfg.params["asset_cfg"].body_ids
    assert isinstance(body_ids, list) and len(body_ids) == 1
    self.body = body_ids[0]
    n, dev = env.num_envs, env.device
    self.n, self.dev = n, dev
    self.params = cfg.params
    self.weight = float(cfg.params["robot_mass"]) * 9.81
    z = lambda: torch.zeros(n, device=dev)  # noqa: E731
    self.enabled = torch.zeros(n, dtype=torch.bool, device=dev)
    self.needs_init = torch.zeros(n, dtype=torch.bool, device=dev)
    self.k, self.c, self.offset, self.lift = z(), z(), z(), z()
    self.z_top, self.z_bottom, self.speed = z(), z(), z()
    self.t_lower, self.t_relift, self.frac = z(), z(), z()
    self.hook_xy = torch.zeros(n, 2, device=dev)
    env.crane_support = z()  # ty: ignore[missing-attribute]

  def _u(self, rng, m: int) -> torch.Tensor:
    return torch.empty(m, device=self.dev).uniform_(*rng)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self.n, device=self.dev)
    p = self.params
    m = len(env_ids)
    r = torch.rand(m, device=self.dev)
    ground = r < p["p_ground"]
    hang = (~ground) & (r < p["p_ground"] + p["p_hang"])
    self.enabled[env_ids] = ~ground
    self.needs_init[env_ids] = ~ground
    self.k[env_ids] = self._u(p["stiffness_range"], m)
    zeta = self._u(p["damping_ratio_range"], m)
    self.c[env_ids] = 2 * zeta * torch.sqrt(self.k[env_ids] * self.weight / 9.81)
    self.offset[env_ids] = self._u(p["attach_offset_range"], m)
    self.lift[env_ids] = torch.where(ground, 0.0, self._u(p["lift_range"], m))
    self.speed[env_ids] = self._u(p["speed_range"], m)
    self.frac[env_ids] = self._u(p["final_support_range"], m)
    hold = self._u(p["hold_air_s"], m)
    self.t_lower[env_ids] = torch.where(hang, float("inf"), hold)
    relift = torch.rand(m, device=self.dev) < p["p_relift"]
    self.t_relift[env_ids] = torch.where(
      relift, self._u(p["hold_ground_s"], m), float("inf")
    )
    self.hook_xy[env_ids] = torch.empty(m, 2, device=self.dev).uniform_(
      *p["hook_xy_range"]
    )
    # The robot is lifted at its first step (see __call__): the body poses are
    # not updated yet after the reset events.
    zeros = torch.zeros(m, 1, 3, device=self.dev)
    self.asset.write_external_wrench_to_sim(
      zeros, zeros, env_ids=env_ids, body_ids=[self.body]
    )

  def _attach(self):
    d = self.asset.data
    pos = d.body_link_pos_w[:, self.body]
    quat = d.body_link_quat_w[:, self.body]
    w, x, y, zq = quat.unbind(-1)
    # Body z axis in the world (third column of the rotation matrix).
    axis = torch.stack(
      [2 * (x * zq + w * y), 2 * (y * zq - w * x), 1 - 2 * (x * x + y * y)], dim=-1
    )
    attach = pos + axis * self.offset[:, None]
    omega = d.body_link_ang_vel_w[:, self.body]
    vel = d.body_link_lin_vel_w[:, self.body] + torch.cross(omega, attach - pos, dim=-1)
    return attach, vel

  def __call__(self, env: ManagerBasedRlEnv, env_ids, **params) -> None:
    del env_ids
    attach, vel = self._attach()
    rest = params["rope_length"]
    init = self.needs_init
    if init.any():
      # Lift the robot by `lift` and place the hook so that it hangs there
      # (stretch = weight / k).
      ids = init.nonzero(as_tuple=False).squeeze(-1)
      root = self.asset.data.root_link_pose_w[ids].clone()
      root[:, 2] += self.lift[ids]
      self.asset.write_root_link_pose_to_sim(root, env_ids=ids)
      attach = attach.clone()
      attach[:, 2] += torch.where(init, self.lift, 0.0)
      e = self.weight / self.k
      self.z_top = torch.where(init, attach[:, 2] + rest + e, self.z_top)
      self.z_bottom = torch.where(
        init, attach[:, 2] - self.lift + rest + self.frac * e, self.z_bottom
      )
      self.hook_xy = torch.where(
        init[:, None], attach[:, :2] + self.hook_xy, self.hook_xy
      )
      self.needs_init = torch.zeros_like(init)
    t = env.episode_length_buf.float() * env.step_dt
    span = torch.clamp(self.z_top - self.z_bottom, min=0.0) / self.speed
    down = torch.clamp(t - self.t_lower, min=0.0, max=1.0e6)
    down = torch.minimum(down, span)
    t_up = self.t_lower + span + self.t_relift
    up = torch.minimum(torch.clamp(t - t_up, min=0.0), span)
    hook_z = self.z_top - self.speed * (down - up)
    moving = ((t > self.t_lower) & (t < self.t_lower + span)) | (
      (t > t_up) & (t < t_up + span)
    )
    hook_vz = torch.where(moving, torch.where(t > t_up, self.speed, -self.speed), 0.0)
    hook = torch.cat([self.hook_xy, hook_z[:, None]], dim=-1)
    d = hook - attach
    dist = torch.norm(d, dim=-1).clamp(min=1e-6)
    u = d / dist[:, None]
    stretch = dist - rest
    rate = hook_vz * u[:, 2] - torch.sum(vel * u, dim=-1)
    tension = torch.where(
      (stretch > 0) & self.enabled,
      torch.clamp(self.k * stretch + self.c * rate, min=0.0),
      0.0,
    )
    tension = torch.clamp(tension, max=3.0 * self.weight)
    force = u * tension[:, None]
    com = self.asset.data.body_com_pos_w[:, self.body]
    torque = torch.cross(attach - com, force, dim=-1)
    self.asset.write_external_wrench_to_sim(
      force[:, None], torque[:, None], body_ids=[self.body]
    )
    support = tension / self.weight
    env.crane_support = support  # ty: ignore[missing-attribute]
    log = env.extras["log"]
    log["Metrics/gantry_support_mean"] = support.mean()
    log["Metrics/gantry_hanging_frac"] = (support > 0.9).float().mean()
