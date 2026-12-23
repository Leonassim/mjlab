"""PD actuator with desired velocity estimated from position target changes."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(kw_only=True)
class FiniteDifferencePdActuatorCfg(IdealPdActuatorCfg):
  """PD actuator using finite differences on position targets for desired velocity."""

  position_target_filter_alpha: float = 0.0
  """EMA coefficient for filtering the position target itself.

  Higher values keep more of the previous filtered target and reduce abrupt
  setpoint jumps seen by the PD loop. ``0.0`` means no position filtering.
  """

  lowlevel_lag_hz: float = 0.0
  """Cutoff of a first-order low-pass on the PD's position and velocity targets,
  applied last, after the damper and the projection. ``0.0`` disables it.

  The real RHPS1 joints do not follow the drive command instantly: identified on
  the 2026-10-15 walking logs (qOut -> qIn), each joint is a 4-8 Hz first-order
  low-pass plus 8-16 ms delay (hips ~5 Hz, knees and ankle pitch ~7.5 Hz),
  linear-actuator joints included. mc_mujoco and this PD follow within one step.
  The delay part is already ``delay_*_lag``; this is the low-pass part.
  """

  lowlevel_lag_scale_range: tuple[float, float] = (1.0, 1.0)
  """Per environment and joint, the cutoff is scaled by a factor drawn uniformly
  in this range at every reset."""

  series_stiffness_range: tuple[float, float] | None = None
  """Hidden transmission compliance [N.m/rad], drawn log-uniform per env and joint
  at each reset; ``None`` disables it.

  Two stages, as on the robot: the motor (and its encoder) follows the target
  with the low-level response (``lowlevel_lag_hz`` + delay, identified on
  qOut -> qIn), and the link hangs on it through a spring-damper of stiffness k
  and damping ``series_damping_ratio * damping``. The policy observes the motor
  side (``Entity._rhps1_deflection`` = motor - link, read by the tracking task's
  joint observations). On the robot the pelvis tilts 1.2-2 deg in pitch and yaws
  8x more than the hip encoders explain (2026-10-16 logs); mc_mujoco shows none.
  A quasi-static version (deflection = tau / k) closed an instantaneous loop
  through the observation and chattered at 100 Hz.
  """

  series_damping_ratio: tuple[float, float] = (0.3, 1.0)
  """Spring damping as a fraction of the PD damping, uniform per env and joint."""

  drive_damping: float | None = None
  """Joint-side velocity-loop gain of the real Elmo drive at the neutral pose
  [N.m.s/rad]; ``None`` keeps the kinematic motor. Needs ``series_stiffness_range``.

  Replaces the series model's kinematic motor by the drive cascade, motor
  massless: the velocity loop's own pole c/J_motor is 840 Hz on the ankle
  cylinders (J 0.016-0.048 kg.m^2) and 107 Hz on the hip ones (J 0.20-0.42),
  above what the 2.5 ms step resolves:

      e_v = drive_kp_pos*(q* - q_m) - qd_m
      c*(e_v + w_i*integral(e_v)) = k*(q_m - q) + c_s*(qd_m - qd)

  Series PI, w_i = 2*pi*KI[2], no velocity feedforward, as on the robot. Below
  sqrt(kp_pos*w_i) the integral makes the drive's damping negative: 4.4 Hz on
  the ankles at KI 2 Hz (0.44 Hz at 0.02, the robot since 2026-10-29), ~15 Hz on
  the hips (KI 45 Hz). On the 2026-10-27 disarmed log (KI 2) the ankle drive
  force lags the motor deflection by 58 deg at
  0.97 Hz (model 58.3), which is what sustains the ~1 Hz rocking on the
  compliance beyond the encoders. KP[3] is also the joints' 4-8 Hz pole, so
  leave ``lowlevel_lag_hz`` off. Cylinder joints scale c with the summed
  (dL/dq)^2 of their two cylinders.
  """

  drive_cylinders: bool = False
  """Hip and ankle roll/pitch: run the two cylinder drives of each joint pair as on
  the robot (rhps1_cylinders.CylinderDrive) instead of the per-joint cascade. All
  four owning actuators must set it; needs ``series_stiffness_range``."""

  drive_rotor_inertia: float = 0.0
  """Reflected rotor inertia [kg.m^2] on the motor side of the hidden spring (``drive_damping`` cascade only; the
  cylinder drives have their own, RHPS1_DRIVE_ROTOR). 0 keeps the massless motor."""

  drive_kp_pos: float = 60.0
  drive_ki_hz: float = 2.0
  drive_gain_scale_range: tuple[float, float] = (1.0, 1.0)
  """Per env and joint scale on ``drive_damping``, drawn at each reset."""

  posture_task_stiffness: float | None = None
  # With the posture filter on, the damping target is the FILTER's velocity, as
  # mc_mujoco's PD uses mc_rtc's alpha_ref (mj_sim.cpp:830) -- not a finite
  # difference of the target smoothed by velocity_target_filter_alpha, which is
  # hidden state the deployed chain does not have (Leo, 2026-09-18).
  posture_velocity_target: bool = True
  """mc_rtc PostureTask stiffness to reproduce, ``None`` to disable.

  On the robot the policy output does not reach the PD directly: it goes through
  the QP PostureTask first, a second order system at ``sqrt(K)`` with damping
  ``2*sqrt(K)``. At K=1600 that is ~25 ms, five policy steps of delay training
  otherwise ignores.

      qdd_f = K*(q_cmd - q_f) - 2*sqrt(K)*qd_f

  The PD then follows ``q_f``. Everything else in this actuator works on the
  filter output, as it does downstream of the QP on the robot.
  """

  posture_task_damping_ratio: float = 1.0
  posture_task_accel_max: float = math.inf
  """mc_rtc's pass-through posture mode (NewRLQPController setPostureRefAccel) is the same second-order system:
  refAccel = 2*(q* - q - qd*T)/T^2 clamped to 200 rad/s^2, i.e. K = 2/T^2 and damping ratio 1/sqrt(2)."""

  velocity_ff_lead: float = 0.0
  """Velocity reference sent to the drive with the position one (CiA 402 0x60B1): the inverse of the joint's
  position-loop pole [s], 0 for none. kp*(q* - q) + qd* = kp*((q* + qd*/kp) - q), so the target is led by
  qd*/kp."""

  velocity_target_limit: float | None = None
  """Optional clamp on the estimated desired velocity."""

  target_change_epsilon: float = 1e-6
  """Minimum target change magnitude considered as a new command."""

  velocity_target_filter_alpha: float = 0.8
  """EMA coefficient for desired velocity.

  Higher values keep more of the previous target velocity and reduce spikes from
  abrupt action changes. ``0.0`` means no filtering.
  """

  velocity_damper_di: float = 0.0
  """Inflection zone as a fraction of joint range (matches mc_rtc KinematicsConstraint
  ``diPercent``). ``0.0`` disables the velocity damper. Typical value: ``0.4``."""

  velocity_damper_ds: float = 0.0
  """Safety margin as a fraction of joint range (matches mc_rtc ``dsPercent``).
  Typical value: ``0.01``."""

  velocity_damper_vel_percent: float = 1.0
  """Fraction of nominal joint velocity limit used as max velocity in the damper
  (matches mc_rtc ``velPercent``). Typical value: ``0.9``."""

  velocity_limits: dict[str, float] | float | None = None
  """Per-joint or global velocity limit [rad/s] used by the velocity damper.
  If ``None`` and ``velocity_damper_di > 0``, the damper position projection is
  applied without a velocity clamping stage."""

  torque_feasibility_ratio: float | None = None
  """Cap on ``|kp*(q*-q) + kd*(qd*-qd)| / effort_limit``, enforced by projecting
  the position target. ``None`` disables the projection.

  Why this exists: without it the PD demand is clamped *silently* by the
  effort limit, so every action that asks for more than the limit produces the
  exact same torque, the exact same dynamics and the exact same reward. PPO is
  model-free -- no gradient crosses that clamp -- so the whole saturated region
  is one flat plateau in the return, the policy mean random-walks inside it,
  and the exploration noise is invisible there too (entropy becomes free, std
  runs away, the executed torque degenerates into bang-bang). Projecting the
  target instead keeps every commanded action executable, which is what makes
  the reward landscape informative near the limit and what makes a
  position-controlled deployment faithful to training.

  Set this together with the leg ``action_scale``: the projection window is
  ``ratio * effort_limit / stiffness``, which is exactly ``ratio`` raw action
  units when the scale equals the actuator's own ``effort_limit / stiffness``
  (``_LEG_SCALE_MULTIPLIER = 1.0``). At a 7x leg scale the same window is 1/7
  of an action unit, i.e. nearly every action lands on the projection and the
  plateau comes straight back -- worse than no projection at all.

  Use ``1.0``, always, and do not ramp it. At ``1.0`` this projection is not a
  new constraint on the physics at all -- it delivers *exactly* the torque
  MuJoCo's effort clamp already delivered:

      tau(q*) = kp*(q* - q) + kd*(qd* - qd)  is affine and increasing in q*,
      so clamping tau to [-e, e] and projecting q* onto tau's preimage of
      [-e, e] are the same operation. Above the window both give +e, below it
      both give -e, inside it neither changes anything.

  So it cannot strangle a gait, cap a joint velocity, or alter a reward: same
  applied torque, same dynamics, same return. What it changes is the *record*:
  the target that leaves this actuator is now one a plain PD with no clamp
  downstream would execute identically. That is the entire point -- mc_rtc in
  position/QP mode has no torque clamp, so a policy whose commanded target only
  works because something clips it does not transfer, while one whose target is
  already inside the window transfers exactly.

  Any ratio above 1.0 gives the identical physics too (MuJoCo clamps the
  residual), and buys nothing: it just re-admits the un-executable commands
  this exists to remove. There is no trade-off to tune, hence no curriculum.

  Note this projection is local to ``compute``: ``data.joint_pos_target`` keeps
  the raw, un-projected target, so ``pd_demand_excess`` and
  ``Metrics/pd_demand_ratio_*`` still measure how far the policy's *command*
  is from feasible. That is deliberate -- it is the gradient that moves the raw
  action into the window, which the projection alone cannot supply.
  """

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> FiniteDifferencePdActuator:
    return FiniteDifferencePdActuator(self, entity, target_ids, target_names)


class FiniteDifferencePdActuator(IdealPdActuator[FiniteDifferencePdActuatorCfg]):
  """Ideal PD actuator with cached desired velocity from target deltas.

  This is useful for high-gain position control where using qd_des=0 makes the
  derivative term act like pure damping and can suppress locomotion.
  """

  def __init__(
    self,
    cfg: FiniteDifferencePdActuatorCfg,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self._last_position_target: torch.Tensor | None = None
    self._filtered_position_target: torch.Tensor | None = None
    # PostureTask second order state. The substep dt is only known in
    # update(dt); until then the filter passes through.
    self._posture_q: torch.Tensor | None = None
    self._posture_velocity: torch.Tensor | None = None
    self._posture_qd: torch.Tensor | None = None
    # Per environment rather than the cfg scalar, so it can be randomised.
    self.posture_stiffness: torch.Tensor | None = None
    self.default_posture_stiffness: torch.Tensor | None = None
    self._substep_dt: float | None = None
    self._lag_q: torch.Tensor | None = None
    self._lag_qd: torch.Tensor | None = None
    self._lag_scale: torch.Tensor | None = None
    self._series_k: torch.Tensor | None = None
    self._series_c: torch.Tensor | None = None
    self._drive_qm: torch.Tensor | None = None
    self._drive_int: torch.Tensor | None = None
    self._drive_v: torch.Tensor | None = None
    self._drive_scale: torch.Tensor | None = None
    self._drive_grid: torch.Tensor | None = None
    self._desired_velocity_target: torch.Tensor | None = None
    self._elapsed_since_target_update: torch.Tensor | None = None
    self._initialized: torch.Tensor | None = None
    self._q_lower: torch.Tensor | None = None
    self._q_upper: torch.Tensor | None = None
    self._v_max: torch.Tensor | None = None
    # Curriculum progress [0, 1]: 0 = no damper, 1 = full mc_rtc QP constraints.
    self.velocity_damper_progress: float = 0.0
    # Curriculum progress (0, 1]: the effective ratio is
    # ``torque_feasibility_ratio / progress``, so 1 = the configured ratio and
    # values below 1 loosen it (0 = disabled). Unlike the damper this defaults
    # to fully active: it is a structural constraint on the action space, not a
    # penalty routed through the advantage, so there is no timidity loop to ramp
    # around -- the entire point is that exploration never leaves the feasible
    # set. Drop it below 1 for the early iterations only if a gait fails to form
    # at all.
    self.torque_feasibility_progress: float = 1.0
    # The position target as actually executed, recorded on the substep where a
    # new command arrives. Fed back to the policy in place of its raw action:
    # what a policy observes about its own past has to be what happened, not
    # what it asked for, or the dynamics look inconsistent on exactly the steps
    # where the projection bit. Same class of defect as the EMA hidden state
    # this actuator no longer carries.
    self._executed_position_target: torch.Tensor | None = None
    # Peak |tau_raw| / effort_limit over the physics substeps of one policy step,
    # where tau_raw is the PD sum BEFORE MuJoCo's effort clamp. Two reasons this
    # is the pre-clamp value and not data.actuator_force:
    #   - post-clamp, every command past the limit reports the same torque, so
    #     the quantity carries no information about how far past it went;
    #   - the peak is what sizes the hardware, and it lives inside the decimation
    #     window, invisible to anything sampled at the policy rate.
    # Fed to the actor as an observation and charged by a reward term, which is
    # what gives PPO a gradient across the clamp -- the job the target projection
    # was doing structurally.
    self._raw_torque_peak: torch.Tensor | None = None
    # Same peak-hold, on each half of the PD sum separately: kp*(q*-q) and
    # kd*(qd*-qdot). Diagnostic only, and note these are peak-held independently,
    # so they do not add up to _raw_torque_peak -- each answers "how big does this
    # half get", not "what was the other half worth at the peak instant".
    #
    # Why it matters: a ratio of 75 on CROTCH_Y (35 N.m, kp 20000, kd 400, action
    # scale 7*e/kp) needs either q*-q = 0.131 rad, i.e. 10.7 raw action units,
    # which the policy never emits -- or qd*-qdot = 6.6 rad/s, which is ordinary
    # for a swinging leg. If the kd half dominates, a penalty on the total is
    # really asking the policy to move its joints more slowly, which fights the
    # gait, rather than to stop commanding impossible targets.
    self._raw_torque_peak_kp: torch.Tensor | None = None
    self._raw_torque_peak_kd: torch.Tensor | None = None

  def initialize(self, mj_model, model, data, device: str) -> None:
    super().initialize(mj_model, model, data, device)
    shape = (data.nworld, len(self._target_names))
    # Per-target parameters read by the hot path: the cfg scalars here, per-target
    # tensors once several actuators are fused (mjlab.actuator.fd_fusion).
    self._p_vtl = self.cfg.velocity_target_limit
    self._p_vf_alpha = float(self.cfg.velocity_target_filter_alpha)
    self._p_lag_hz = self.cfg.lowlevel_lag_hz
    self._p_vff_lead = self.cfg.velocity_ff_lead
    self._p_lag_rng = self.cfg.lowlevel_lag_scale_range
    self._p_sk_rng = self.cfg.series_stiffness_range
    self._p_sc_rng = self.cfg.series_damping_ratio
    self._p_dg_rng = self.cfg.drive_gain_scale_range
    self._p_vd_di = self.cfg.velocity_damper_di
    self._p_vd_ds = self.cfg.velocity_damper_ds

    if self.cfg.velocity_damper_di > 0.0:
      # Read position limits from the standard MuJoCo model (jnt_range shape: (njnt, 2)).
      # mj_name2id gives the global joint ID for each target joint name.
      import mujoco as _mj

      global_ids = [
        _mj.mj_name2id(mj_model, _mj.mjtObj.mjOBJ_JOINT, n) for n in self._target_names
      ]
      self._q_lower = torch.tensor(
        [mj_model.jnt_range[jid, 0] for jid in global_ids],
        dtype=torch.float,
        device=device,
      )
      self._q_upper = torch.tensor(
        [mj_model.jnt_range[jid, 1] for jid in global_ids],
        dtype=torch.float,
        device=device,
      )

      # Velocity limits.
      vl = self.cfg.velocity_limits
      if vl is None:
        self._v_max = None
      elif isinstance(vl, (int, float)):
        self._v_max = torch.full(
          (len(self._target_names),),
          float(vl) * self.cfg.velocity_damper_vel_percent,
          device=device,
        )
      else:
        self._v_max = torch.tensor(
          [
            vl.get(n, float("inf")) * self.cfg.velocity_damper_vel_percent
            for n in self._target_names
          ],
          device=device,
        )
    # Allocated here, not lazily in compute(). compute() runs under
    # torch.inference_mode() during rollouts, so a buffer created there is an
    # inference tensor and reset() may not write to it from outside that mode --
    # training happens to survive (its resets are called from inside the rollout)
    # but play and any offline evaluation raise. Same pattern as the buffers
    # below, which is what it should have been from the start.
    self._executed_position_target = torch.zeros(
      shape, device=device, dtype=torch.float
    )
    self._raw_torque_peak = torch.zeros(shape, device=device, dtype=torch.float)
    self._raw_torque_peak_kp = torch.zeros(shape, device=device, dtype=torch.float)
    self._raw_torque_peak_kd = torch.zeros(shape, device=device, dtype=torch.float)
    self._last_position_target = torch.zeros(shape, device=device, dtype=torch.float)
    self._filtered_position_target = torch.zeros(
      shape, device=device, dtype=torch.float
    )
    self._posture_q = torch.zeros(shape, device=device, dtype=torch.float)
    self._posture_qd = torch.zeros(shape, device=device, dtype=torch.float)
    if self.cfg.posture_task_stiffness is not None:
      self.posture_stiffness = torch.full(
        shape, float(self.cfg.posture_task_stiffness), device=device,
        dtype=torch.float)
      self.default_posture_stiffness = self.posture_stiffness.clone()
    self._desired_velocity_target = torch.zeros(shape, device=device, dtype=torch.float)
    self._elapsed_since_target_update = torch.zeros(
      shape, device=device, dtype=torch.float
    )
    self._initialized = torch.zeros(shape, device=device, dtype=torch.bool)
    if self.cfg.series_stiffness_range is not None:
      self._series_k = torch.ones(shape, device=device, dtype=torch.float)
      self._series_c = torch.ones(shape, device=device, dtype=torch.float)
      self._sample_series_k(slice(None))
      ent = self.entity
      if not hasattr(ent, "_rhps1_deflection"):
        nj = len(ent.joint_names)
        ent._rhps1_deflection = torch.zeros(shape[0], nj, device=device, dtype=torch.float)
        ent._rhps1_deflection_rate = torch.zeros(shape[0], nj, device=device, dtype=torch.float)
    if self.cfg.drive_cylinders:
      assert self._series_k is not None, "drive_cylinders needs series_stiffness_range"
      from mjlab.asset_zoo.robots.RHPS1.rhps1_cylinders import CylinderDrive

      self._mj_dt = float(mj_model.opt.timestep)
      ent = self.entity
      if not hasattr(ent, "_rhps1_cyl"):
        ent._rhps1_cyl = CylinderDrive(ent, mj_model, shape[0], device)
      ent._rhps1_cyl.register(self)
    if self.cfg.drive_damping is not None:
      assert self._series_k is not None, "drive_damping needs series_stiffness_range"
      self._mj_dt = float(mj_model.opt.timestep)
      self._drive_qm = torch.zeros(shape, device=device, dtype=torch.float)
      self._drive_int = torch.zeros(shape, device=device, dtype=torch.float)
      self._drive_scale = torch.ones(shape, device=device, dtype=torch.float)
      self._sample_drive_scale(slice(None))
      self._init_drive_lever(mj_model, device)
    if self.cfg.lowlevel_lag_hz > 0.0:
      self._lag_q = torch.zeros(shape, device=device, dtype=torch.float)
      self._lag_qd = torch.zeros(shape, device=device, dtype=torch.float)
      self._lag_scale = torch.ones(shape, device=device, dtype=torch.float)
      self._sample_lag_scale(slice(None))

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    assert self._last_position_target is not None
    assert self._filtered_position_target is not None
    assert self._desired_velocity_target is not None
    assert self._elapsed_since_target_update is not None
    assert self._initialized is not None

    uninitialized = ~self._initialized
    # Unconditional (tardis 2026-11-30): every update below is masked, so it is a no-op
    # where false, and torch.any() cost a GPU->CPU sync per actuator per substep.
    if True:
      self._last_position_target = torch.where(
        uninitialized, cmd.position_target, self._last_position_target
      )
      self._filtered_position_target = torch.where(
        uninitialized, cmd.position_target, self._filtered_position_target
      )
      self._desired_velocity_target = torch.where(
        uninitialized,
        torch.zeros_like(self._desired_velocity_target),
        self._desired_velocity_target,
      )
      self._elapsed_since_target_update = torch.where(
        uninitialized,
        torch.zeros_like(self._elapsed_since_target_update),
        self._elapsed_since_target_update,
      )
      self._initialized = torch.ones_like(self._initialized)
      if self._posture_q is not None:
        # Seeder sur la cible, pas sur zero : sinon le filtre demarre a la
        # position nulle et envoie le robot chercher q=0 au premier pas.
        self._posture_q = torch.where(uninitialized, cmd.position_target,
                                      self._posture_q)
        assert self._posture_qd is not None
        self._posture_qd = torch.where(uninitialized,
                                       torch.zeros_like(self._posture_qd),
                                       self._posture_qd)

    # PostureTask du QP, reproduite en amont de tout le reste : sur le robot le
    # QP est bien avant la difference finie et la projection.
    posture_k = self.posture_stiffness
    if posture_k is not None and self._substep_dt is not None:
      assert self._posture_q is not None and self._posture_qd is not None
      dt = self._substep_dt
      # Damping 2*sqrt(K), computed like mc_rtc does, so it tracks a randomised K.
      acc = posture_k * (cmd.position_target - self._posture_q) \
          - 2.0 * self.cfg.posture_task_damping_ratio * torch.sqrt(posture_k) * self._posture_qd
      if math.isfinite(self.cfg.posture_task_accel_max):
        acc = acc.clamp(-self.cfg.posture_task_accel_max, self.cfg.posture_task_accel_max)
      # Semi-implicit: velocity first, then position with the updated velocity.
      self._posture_qd = self._posture_qd + acc * dt
      self._posture_q = self._posture_q + self._posture_qd * dt
      cmd = replace(cmd, position_target=self._posture_q)
      if self.cfg.posture_velocity_target:
        self._posture_velocity = self._posture_qd.clone()
      else:
        self._posture_velocity = None

    filtered_position_target = cmd.position_target
    pos_alpha = float(self.cfg.position_target_filter_alpha)
    if pos_alpha > 0.0:
      filtered_position_target = (
        pos_alpha * self._filtered_position_target
        + (1.0 - pos_alpha) * cmd.position_target
      )
      self._filtered_position_target = filtered_position_target

    changed = (
      torch.abs(filtered_position_target - self._last_position_target)
      > self.cfg.target_change_epsilon
    )
    if True:  # masked by `changed` below; unconditional for the same reason
      safe_dt = torch.clamp(self._elapsed_since_target_update, min=1e-6)
      estimated_velocity = (
        filtered_position_target - self._last_position_target
      ) / safe_dt
      if self._p_vtl is not None:
        estimated_velocity = torch.clamp(estimated_velocity, -self._p_vtl, self._p_vtl)
      alpha = self._p_vf_alpha
      if self.cfg.velocity_target_filter_alpha > 0.0:
        estimated_velocity = (
          alpha * self._desired_velocity_target + (1.0 - alpha) * estimated_velocity
        )
      self._desired_velocity_target = torch.where(
        changed, estimated_velocity, self._desired_velocity_target
      )
      self._last_position_target = torch.where(
        changed, filtered_position_target, self._last_position_target
      )
      self._elapsed_since_target_update = torch.where(
        changed,
        torch.zeros_like(self._elapsed_since_target_update),
        self._elapsed_since_target_update,
      )

    if getattr(self, "_posture_velocity", None) is not None:
      self._desired_velocity_target = self._posture_velocity

    # Captured BEFORE the damper and the feasibility projection. Everything below
    # this line bends the target back inside the actuator's budget, so a torque
    # computed from the result is capped at exactly the effort limit by
    # construction -- measured, it reads 1.0000 on every joint, which looks like a
    # perfectly saturated robot and is really just the projection reporting itself.
    # The quantity worth observing and charging is the one the policy *asked* for.
    pre_projection_target = filtered_position_target

    # Damper first, feasibility last. The order matters for a specific reason:
    # applied last, the feasibility projection makes the delivered torque
    # *provably identical* to what MuJoCo's effort clamp would have produced
    # from the un-projected target -- clamping tau and projecting q* onto the
    # preimage of that clamp are the same operation, since tau is affine and
    # increasing in q*. Anything applied after it would break that identity.
    filtered_position_target = self._apply_velocity_damper(
      filtered_position_target, cmd.pos, cmd.vel
    )
    filtered_position_target = self._apply_torque_feasibility(
      filtered_position_target, cmd.pos, cmd.vel
    )

    # Record on the substep that carries a fresh command. Later substeps
    # re-project against evolved state, so they answer a different question --
    # this one is "what did the decision I just made actually become".
    self._executed_position_target = torch.where(
      changed | uninitialized, filtered_position_target, self._executed_position_target
    )

    pd_pos, pd_vel = filtered_position_target, self._desired_velocity_target
    if self.cfg.velocity_ff_lead > 0.0:
      lead = self._p_vff_lead if self._lag_scale is None else self._p_vff_lead / self._lag_scale
      pd_pos = pd_pos + lead * pd_vel
    if self._lag_q is not None and self._substep_dt is not None:
      assert self._lag_qd is not None and self._lag_scale is not None
      self._lag_q = torch.where(uninitialized, pd_pos, self._lag_q)
      self._lag_qd = torch.where(uninitialized, pd_vel, self._lag_qd)
      a = 1.0 - torch.exp(
        -2.0 * math.pi * self._p_lag_hz * self._lag_scale * self._substep_dt
      )
      self._lag_q = self._lag_q + a * (pd_pos - self._lag_q)
      self._lag_qd = self._lag_qd + a * (pd_vel - self._lag_qd)
      pd_pos, pd_vel = self._lag_q, self._lag_qd

    pd_cmd = ActuatorCmd(
      position_target=pd_pos,
      velocity_target=pd_vel,
      effort_target=cmd.effort_target,
      pos=cmd.pos,
      vel=cmd.vel,
    )

    # Peak-hold over the decimation window. `changed` marks the substep carrying a
    # fresh command, i.e. the start of a policy step, so the peak resets there and
    # accumulates over the substeps that follow. Same boundary the executed target
    # is recorded on, so the two always describe the same decision.
    assert self.stiffness is not None
    assert self.damping is not None
    assert self.force_limit is not None
    assert self._raw_torque_peak is not None
    raw_cmd = ActuatorCmd(
      position_target=pre_projection_target,
      velocity_target=self._desired_velocity_target,
      effort_target=cmd.effort_target,
      pos=cmd.pos,
      vel=cmd.vel,
    )
    raw_ratio = torch.abs(pd_torque(self.stiffness, self.damping, raw_cmd)) / torch.clamp(
      self.force_limit, min=1e-6
    )
    start = changed | uninitialized
    self._raw_torque_peak = torch.where(
      start, raw_ratio, torch.maximum(self._raw_torque_peak, raw_ratio)
    )

    assert self._raw_torque_peak_kp is not None
    assert self._raw_torque_peak_kd is not None
    inv_lim = 1.0 / torch.clamp(self.force_limit, min=1e-6)
    kp_ratio = torch.abs(self.stiffness * (pre_projection_target - cmd.pos)) * inv_lim
    kd_ratio = (
      torch.abs(self.damping * (self._desired_velocity_target - cmd.vel)) * inv_lim
    )
    self._raw_torque_peak_kp = torch.where(
      start, kp_ratio, torch.maximum(self._raw_torque_peak_kp, kp_ratio)
    )
    self._raw_torque_peak_kd = torch.where(
      start, kd_ratio, torch.maximum(self._raw_torque_peak_kd, kd_ratio)
    )

    if self._series_k is None:
      return super().compute(pd_cmd)
    # Motor at pd_pos / pd_vel (the target through the low-level response), link
    # on a spring-damper behind it; the encoder reads the motor.
    assert self._series_c is not None and self.damping is not None and self.force_limit is not None
    c = self._series_c * self.damping
    if self.cfg.drive_cylinders:
      return self.entity._rhps1_cyl.compute(
        self, pd_pos, self._series_k, c, uninitialized, self._substep_dt or self._mj_dt)
    if self._drive_qm is not None:
      tau, motor_q, motor_qd = self._drive(pd_pos, cmd.pos, cmd.vel, c, uninitialized)
    else:
      motor_q, motor_qd = pd_pos, pd_vel
      tau = self._series_k * (pd_pos - cmd.pos) + c * (pd_vel - cmd.vel)
      tau = torch.clamp(tau, -self.force_limit, self.force_limit)
    ent = self.entity
    ent._rhps1_deflection[:, self._target_ids_list] = motor_q - cmd.pos
    ent._rhps1_deflection_rate[:, self._target_ids_list] = motor_qd - cmd.vel
    return tau

  def _drive(self, q_ref, q, qd, c_s, fresh):
    """One substep of the drive cascade on a massless motor, backward Euler in the
    motor position and the integral (the hips' KI 45 Hz puts a pole past 400 /s).
    Returns the link torque and the motor position and speed."""
    assert self._drive_qm is not None and self._drive_int is not None
    assert self._drive_scale is not None and self._series_k is not None
    assert self.force_limit is not None
    dt = self._substep_dt or self._mj_dt
    self._drive_qm = torch.where(fresh, q_ref, self._drive_qm)
    self._drive_int = torch.where(fresh, torch.zeros_like(self._drive_int), self._drive_int)
    if self.cfg.drive_rotor_inertia > 0.0:
      return self._drive_rotor(q_ref, q, qd, c_s, fresh, dt)
    k = self._series_k
    c = self.cfg.drive_damping * self._drive_scale * self._drive_lever()
    kp = self.cfg.drive_kp_pos
    wi = 2.0 * math.pi * self.cfg.drive_ki_hz
    kpi = c * kp * (1.0 + wi * dt)
    den = c + c_s + c * wi * dt
    a = kpi * q_ref + c * wi * self._drive_int + k * q + c_s * qd
    qm0 = self._drive_qm
    qm = (qm0 + dt * a / den) / (1.0 + dt * (kpi + k) / den)
    qdm = (qm - qm0) / dt
    ev = kp * (q_ref - qm) - qdm
    tau = k * (qm - q) + c_s * (qdm - qd)
    sat = tau.abs() > self.force_limit
    tau = torch.clamp(tau, -self.force_limit, self.force_limit)
    # Anti-windup: hold the integral while saturated and pushing further.
    self._drive_int = self._drive_int + torch.where(sat & (ev * tau > 0), 0.0, ev * dt)
    self._drive_qm = qm
    return tau, qm, qdm

  def _drive_rotor(self, q_ref, q, qd, c_s, fresh, dt):
    """`_drive` with the rotor's inertia: J dv/dt = drive torque (held at the current limit) - spring torque."""
    assert self._drive_qm is not None and self._drive_int is not None and self._drive_scale is not None
    if self._drive_v is None:
      self._drive_v = torch.zeros_like(q)
    k, Jr = self._series_k, self.cfg.drive_rotor_inertia
    c = self.cfg.drive_damping * self._drive_scale * self._drive_lever()
    kp, wi = self.cfg.drive_kp_pos, 2.0 * math.pi * self.cfg.drive_ki_hz
    v0 = torch.where(fresh, qd, self._drive_v)
    e0 = q_ref - self._drive_qm
    f0 = c * ((1.0 + wi * dt) * kp * e0 + wi * self._drive_int)
    D = c * (1.0 + wi * dt) * (1.0 + kp * dt)
    rhs = -k * (self._drive_qm - q) + c_s * qd + Jr * v0 / dt
    den = k * dt + c_s + Jr / dt
    v = (f0 + rhs) / (D + den)
    f = f0 - D * v
    sat = f.abs() > self.force_limit
    v = torch.where(sat, (torch.sign(f) * self.force_limit + rhs) / den, v)
    ev = kp * (e0 - dt * v) - v
    self._drive_int = self._drive_int + torch.where(sat & (ev * f > 0), 0.0, ev * dt)
    self._drive_qm = self._drive_qm + dt * v
    self._drive_v = v
    return k * (self._drive_qm - q) + c_s * (v - qd), self._drive_qm, v

  def _drive_lever(self) -> torch.Tensor:
    """Bilinear lookup of the (pitch, roll) lever grids at the current joint pose."""
    assert self._drive_grid is not None
    q = self.entity.data.joint_pos
    n = self._drive_grid.shape[-1]
    u = ((q[:, self._drive_jid[0]] - self._drive_lo[:, 0]) / self._drive_step[:, 0]).clamp(0, n - 1 - 1e-4)
    v = ((q[:, self._drive_jid[1]] - self._drive_lo[:, 1]) / self._drive_step[:, 1]).clamp(0, n - 1 - 1e-4)
    i, j = u.long(), v.long()
    a, b = u - i, v - j
    t = self._drive_tid
    G = self._drive_grid
    return ((1 - a) * (1 - b) * G[t, i, j] + a * (1 - b) * G[t, i + 1, j]
            + (1 - a) * b * G[t, i, j + 1] + a * b * G[t, i + 1, j + 1])

  def _init_drive_lever(self, mj_model, device: str) -> None:
    import numpy as np

    from mjlab.asset_zoo.robots.RHPS1.rhps1_cylinders import PAIRS, lever_grid

    names = self.entity.joint_names
    prefix = next((mj_model.joint(i).name[: -len(names[0])] for i in range(mj_model.njnt)
                   if mj_model.joint(i).name.endswith(names[0])), "")
    n = 33
    grids, lo, step, pid, rid = [], [], [], [], []
    for t in self._target_names:
      if t in PAIRS:
        P, R, G = lever_grid(mj_model, t, n, prefix=prefix)
        grids.append(G); lo.append((P[0], R[0])); step.append((P[1] - P[0], R[1] - R[0]))
        pid.append(names.index(PAIRS[t][0])); rid.append(names.index(PAIRS[t][1]))
      else:
        # Rotary joint: constant gear, lever 1 everywhere.
        grids.append(np.ones((n, n))); lo.append((0.0, 0.0)); step.append((1.0, 1.0))
        pid.append(names.index(t)); rid.append(names.index(t))
    self._drive_grid = torch.tensor(np.stack(grids), device=device, dtype=torch.float)
    self._drive_lo = torch.tensor(lo, device=device, dtype=torch.float)
    self._drive_step = torch.tensor(step, device=device, dtype=torch.float)
    self._drive_jid = torch.tensor([pid, rid], device=device, dtype=torch.long)
    self._drive_tid = torch.arange(len(self._target_names), device=device)

  def _sample_drive_scale(self, env_ids: torch.Tensor | slice) -> None:
    assert self._drive_scale is not None
    lo, hi = self._p_dg_rng
    n = self._drive_scale[env_ids].shape
    self._drive_scale[env_ids] = lo + (hi - lo) * torch.rand(n, device=self._drive_scale.device)

  def _sample_series_k(self, env_ids: torch.Tensor | slice) -> None:
    assert self._series_k is not None and self._p_sk_rng is not None
    lo, hi = self._p_sk_rng
    n = self._series_k[env_ids].shape
    u = torch.rand(n, device=self._series_k.device)
    log = torch.log if isinstance(lo, torch.Tensor) else math.log
    self._series_k[env_ids] = torch.exp(log(lo) + (log(hi) - log(lo)) * u)
    assert self._series_c is not None
    clo, chi = self._p_sc_rng
    self._series_c[env_ids] = clo + (chi - clo) * torch.rand(n, device=self._series_c.device)

  def _apply_torque_feasibility(
    self,
    q_target: torch.Tensor,
    q: torch.Tensor,
    qdot: torch.Tensor,
  ) -> torch.Tensor:
    """Project the position target so the PD demand stays inside the budget.

    The demand ``tau = kp*(q* - q) + kd*(qd* - qd)`` is affine in ``q*``, so
    ``|tau| <= budget`` is a closed interval on ``q*``:

        q* in q + [(-budget - kd*v_err) / kp, (budget - kd*v_err) / kp]

    The interval is always non-empty (its width is ``2*budget/kp > 0``); the
    velocity term only shifts it. When the velocity error alone would already
    blow the budget the interval sits entirely on one side of ``q``, i.e. the
    projection commands the joint *back* -- which is exactly what the effort
    clamp was doing implicitly, except now the policy can see it in the return.

    ``qd*`` is the finite-difference estimate computed just above, so this runs
    after velocity estimation and reuses it rather than re-deriving it.
    """
    ratio = self.cfg.torque_feasibility_ratio
    p = self.torque_feasibility_progress
    if ratio is None or p <= 0.0:
      return q_target
    assert self.stiffness is not None
    assert self.damping is not None
    assert self.force_limit is not None
    assert self._desired_velocity_target is not None

    # progress < 1 loosens the cap (progress -> 0 gives an unbounded budget).
    budget = (ratio / p) * self.force_limit
    v_term = self.damping * (self._desired_velocity_target - qdot)
    kp = torch.clamp(self.stiffness, min=1e-6)
    q_lo = q + (-budget - v_term) / kp
    q_hi = q + (budget - v_term) / kp
    return torch.clamp(q_target, q_lo, q_hi)

  def _apply_velocity_damper(
    self,
    q_target: torch.Tensor,
    q: torch.Tensor,
    qdot: torch.Tensor,
  ) -> torch.Tensor:
    """Project position target into the velocity damper safe region.

    Matches the mc_rtc KinematicsConstraint second-order velocity damper.
    When ``velocity_damper_progress`` is 0 this is a no-op; at 1 the full
    mc_rtc QP constraints are active.
    """
    p = self.velocity_damper_progress
    if p <= 0.0 or self._q_lower is None or self._q_upper is None:
      return q_target

    di = p * self._p_vd_di
    ds = p * self._p_vd_ds

    q_lo = self._q_lower  # (n_targets,)
    q_hi = self._q_upper

    range_ = q_hi - q_lo
    di_abs = di * range_
    ds_abs = ds * range_

    # Optional velocity clamp: reduce the velocity feedforward if too fast.
    if self._v_max is not None and self._desired_velocity_target is not None:
      self._desired_velocity_target = self._desired_velocity_target.clamp(
        min=-self._v_max, max=self._v_max
      )

    # Upper damper: how far above q_current the target is allowed to go.
    # alpha_hi = 1 → outside inflection zone, can reach q_hi - ds_abs
    # alpha_hi = 0 → at safety margin, can't move toward upper limit at all
    dist_hi = (q_hi - ds_abs) - q  # (n_envs, n_targets), + = away from upper limit
    span = di_abs - ds_abs  # (n_targets,)
    alpha_hi = torch.clamp(dist_hi / torch.clamp(span, min=1e-6), 0.0, 1.0)
    q_max = q + alpha_hi * dist_hi.clamp(min=0.0)

    # Lower damper: symmetric.
    dist_lo = q - (q_lo + ds_abs)
    alpha_lo = torch.clamp(dist_lo / torch.clamp(span, min=1e-6), 0.0, 1.0)
    q_min = q - alpha_lo * dist_lo.clamp(min=0.0)

    return torch.clamp(q_target, q_min, q_max)

  def update(self, dt: float) -> None:
    assert self._elapsed_since_target_update is not None
    self._elapsed_since_target_update += dt
    # Only place the substep dt is known; compute() needs it for the filter.
    self._substep_dt = dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    assert self._last_position_target is not None
    assert self._filtered_position_target is not None
    assert self._desired_velocity_target is not None
    assert self._elapsed_since_target_update is not None
    assert self._initialized is not None
    if self._executed_position_target is not None:
      self._executed_position_target[env_ids] = 0.0
    # Filter state must clear with _initialized, or the new episode inherits the
    # previous posture and the filter drags the robot toward it.
    for _buf in (self._posture_q, self._posture_qd):
      if _buf is not None:
        _buf[env_ids] = 0.0
    for _buf in (
      self._raw_torque_peak,
      self._raw_torque_peak_kp,
      self._raw_torque_peak_kd,
    ):
      if _buf is not None:
        _buf[env_ids] = 0.0
    self._last_position_target[env_ids] = 0.0
    self._filtered_position_target[env_ids] = 0.0
    self._desired_velocity_target[env_ids] = 0.0
    self._elapsed_since_target_update[env_ids] = 0.0
    self._initialized[env_ids] = False
    if self._lag_scale is not None:
      self._sample_lag_scale(env_ids)
    if self._series_k is not None:
      self._sample_series_k(env_ids)
    if self._drive_scale is not None:
      self._sample_drive_scale(env_ids)
    if self.cfg.drive_cylinders:
      self.entity._rhps1_cyl.reset(env_ids)

  def _sample_lag_scale(self, env_ids: torch.Tensor | slice) -> None:
    assert self._lag_scale is not None
    lo, hi = self._p_lag_rng
    n = self._lag_scale[env_ids].shape
    self._lag_scale[env_ids] = lo + (hi - lo) * torch.rand(n, device=self._lag_scale.device)
