"""Starts at rest: the reference resets would only teach the robot to go on walking,
never to start from standing."""

from dataclasses import dataclass

import os

import torch

from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg


class StandingStartMotionCommand(MotionCommand):
  """MotionCommand with a share of the episodes starting at rest."""

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if hasattr(self._env, "_hold_offset_q"):
      self._env._hold_offset_q[env_ids] = 0.0
    p = float(getattr(self.cfg, "standing_start_prob", 0.0))
    if p <= 0.0 or len(env_ids) == 0:
      return

    pick = env_ids[torch.rand(len(env_ids), device=self.device) < p]
    if len(pick) == 0:
      return

    # Robot and reference together, both standing just before a walk of the reference. A
    # robot in another posture or phase than the reference learns to drag itself toward
    # it, or to stand still.
    w0 = int(self._standing_end())
    st = getattr(self, "_stride", 1)  # clip frames per policy step (RHPS1_MOTION_REALTIME)
    hmax = float(os.environ.get("RHPS1_ACTION_HOLD_S", "3.0"))
    hold_steps = torch.randint(
      0, max(int(hmax / self._env.step_dt), 1), (len(pick),), device=self.device
    )
    # RHPS1_STAND_SEGMENTS=1: start before every walk of the clip (lateral, yaw),
    # not only the first, forward one. Hold clamped to the stillness before it.
    if os.environ.get("RHPS1_STAND_SEGMENTS", "0") == "1":
      starts, still = self._segment_starts()
      k = torch.randint(0, len(starts), (len(pick),), device=self.device)
      w0 = starts[k]
      hold_steps = torch.minimum(hold_steps, still[k] // st)
      # RHPS1_STAND_PRE_S: 0..PRE_S of standing under the policy's control between the
      # hold and the walk, inside the reference's stillness (~10 s before each walk).
      # Without it the hold ends on the first step: the policy never stands on its own.
      pre = float(os.environ.get("RHPS1_STAND_PRE_S", "0"))
      if pre > 0.0:
        free_steps = (torch.rand(len(pick), device=self.device) * (pre / self._env.step_dt)).long()
        free_steps = torch.minimum(free_steps, (self._segment_still_full[k] // st - hold_steps).clamp(min=0))
        w0 = w0 - free_steps * st
    # Free stand: the policy holds the robot at command 0 for a random time
    # after the hold, then the command flips where the reference's does. The
    # operator's joystick push on the robot, which training never showed in
    # control (a jolt at the flip, 2026-09-30).
    free = [float(x) for x in os.environ.get("RHPS1_STAND_FREE_S", "0,0").split(",")]
    if free[1] > 0.0:
      lo, hi = int(free[0] / self._env.step_dt), int(free[1] / self._env.step_dt)
      free_steps = torch.randint(lo, max(hi, lo + 1), (len(pick),), device=self.device)
      self.time_steps[pick] = (self._command_flip() - (free_steps + hold_steps) * st).clamp(min=0)
    else:
      self.time_steps[pick] = (w0 - hold_steps * st).clamp(min=0)

    # Root and posture of the reference at that frame, speeds zero.
    root_pos = self.body_pos_w[pick, 0].clone()
    root_ori = self.body_quat_w[pick, 0].clone()
    zeros3 = torch.zeros(len(pick), 3, device=self.device)
    q = self.joint_pos[pick].clone()

    # A share of the starts from q0, the robot's own posture: from the reference's
    # posture only, the policy never starts on the robot.
    import os as _os

    frac = float(_os.environ.get("RHPS1_STANDING_Q0_FRAC", "0.5"))
    if frac > 0.0:
      robot = self._env.scene["robot"]
      at_q0 = torch.rand(len(pick), device=self.device) < frac
      q = torch.where(at_q0[:, None], robot.data.default_joint_pos[pick], q)
      # The pelvis height goes with the posture: q0 bends the knees more.
      root_pos[:, 2] = torch.where(
        at_q0, robot.data.default_root_state[pick, 2], root_pos[:, 2]
      )
      # RHPS1_HOLD_POSTURE_NOISE="legs,upper" (rad): the controller arms from the
      # policy's measured stance (arm_posture), 0.06-0.2 rad off q0 on the legs,
      # and seeds that stance's action as last action. Hold a perturbed q0 instead
      # of q0 exactly, and present the same seed (hold_action.stance_action).
      _pn = os.environ.get("RHPS1_HOLD_POSTURE_NOISE")
      if _pn:
        legs, upper = (float(x) for x in _pn.split(","))
        if not hasattr(self._env, "_hold_offset_q"):
          self._env._hold_offset_q = torch.zeros_like(robot.data.default_joint_pos)
          is_leg = torch.tensor(
            [any(k in n for k in ("CROTCH", "KNEE", "ANKLE")) for n in robot.joint_names],
            device=self.device,
          )
          self._env._hold_noise_amp = torch.where(is_leg, legs, upper)
        off = (torch.rand(len(pick), q.shape[1], device=self.device) * 2 - 1) * self._env._hold_noise_amp
        off = off * at_q0[:, None]
        self._env._hold_offset_q[pick] = off
        q = q + off
    # Steps during which the actions are ignored and the robot held, as before ARM (0 to
    # 3 s).
    hold = getattr(self._env, "_action_hold_steps", None)
    if hold is None:
      hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
      self._env._action_hold_steps = hold
    hold[env_ids] = 0  # only RSI envs resampled here keep no hold
    hold[pick] = hold_steps  # meme tirage que le recul du temps de reference

    self._write_reference_state_to_sim(
      pick, root_pos, root_ori, zeros3, zeros3, q, torch.zeros_like(q)
    )

  def _command_flip(self) -> int:
    """First frame of the command that the walk after the prologue carries."""
    if not hasattr(self, "_command_flip_cache"):
      from mjlab.tasks.tracking.config.rhps1.env_cfgs import _reference_velocity_command

      _reference_velocity_command(self._env, "motion")  # builds self._dir_cmd
      on = (self._dir_cmd != 0).any(dim=1)
      f = self._standing_end()
      while f > 0 and on[f - 1]:
        f -= 1
      self._command_flip_cache = f
    return self._command_flip_cache

  def _segment_starts(self) -> tuple[torch.Tensor, torch.Tensor]:
    """First foot-lift frame of each walk after >= 1.5 s of standing, and that
    standing duration in steps (capped at 3 s)."""
    if not hasattr(self, "_segment_starts_cache"):
      idx = [self.cfg.body_names.index(n) for n in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")]
      moving = (self.motion.body_pos_w[:, idx, 2].max(dim=1).values > 0.11).cpu()
      fdt = self._env.step_dt / getattr(self, "_stride", 1)  # one clip frame, s
      min_still = int(1.5 / fdt)
      starts, still, full, run = [], [], [], 0
      clip_start = self.motion.clip_start.cpu()
      for f, m in enumerate(moving.tolist()):
        if clip_start[f] == f:
          run = 0
        if m and run >= min_still:
          starts.append(f)
          still.append(min(run, int(3.0 / fdt)) - 1)
          full.append(run - 1)
        run = 0 if m else run + 1
      self._segment_still_full = torch.tensor(full, device=self.device)
      self._segment_starts_cache = (
        torch.tensor(starts, device=self.device),
        torch.tensor(still, device=self.device),
      )
    return self._segment_starts_cache

  def _standing_end(self) -> int:
    """Last frame of the standing prologue."""
    if not hasattr(self, "_standing_end_cache"):
      idx = [self.cfg.body_names.index(n) for n in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")]
      z = self.motion.body_pos_w[:, idx, 2]
      moving = (z.max(dim=1).values > 0.11).nonzero()
      self._standing_end_cache = int(moving[0]) if len(moving) else z.shape[0] // 10
    return self._standing_end_cache


@dataclass(kw_only=True)
class StandingStartMotionCommandCfg(MotionCommandCfg):
  standing_start_prob: float = 0.0
  """Fraction des reinitialisations qui placent le robot ARRETE dans la posture
  de la reference, juste avant le depart de la marche du BWC."""

  def build(self, env) -> StandingStartMotionCommand:
    return StandingStartMotionCommand(self, env)
