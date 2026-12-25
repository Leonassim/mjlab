"""Cardboard boxes: model, randomization and difficulty.

A rigid core and, on each gripped side, a face on a spring whose travel is the gap to the
contents. Loose contents move on damped springs. A face pushed harder than its crush force
ends the episode, so the policy has to squeeze just enough.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.managers.event_manager import requires_model_fields
from mjlab.tasks.velocity.config.h1.carry import arms
from mjlab.tasks.velocity.config.h1.carry.state import carry_state
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

Range = tuple[float, float]

DEPTH: Range = (0.18, 0.32)  # m, along the forearms
WIDTH: Range = (0.20, 0.36)  # between the forearms
HEIGHT: Range = (0.15, 0.28)
CENTRE_X: Range = (-0.02, 0.02)  # m, box centre ahead of the hand plates
CENTRE_Z: Range = (-0.02, 0.02)  # below them
MASS: Range = (0.2, 2.0)  # kg
FRICTION: Range = (0.25, 1.0)
FULL_DENSITY = 300.0  # kg/m^3, box without empty space

# Stiffness of a face, D / (alpha * area): D of a single-wall board, alpha from clamped to
# simply supported edges.
BOARD_STIFFNESS: Range = (3.0, 14.0)  # N m
PLATE_FACTOR: Range = (0.0056, 0.0116)
FACE_STIFFNESS: Range = (1500.0, 30000.0)  # N/m
# A stiffer spring rattles at the 5 ms step: the travel is shortened instead, to stop where
# the face would carry FACE_STOP_FORCE.
MAX_SPRING = 5000.0  # N/m
FACE_STOP_FORCE = 80.0  # N
# Thicker than cardboard: a forearm sunk past the middle of the plate gets a slanted
# contact normal.
FACE_THICKNESS = 0.03  # m

CONTENTS_SHARE: Range = (0.0, 0.8)  # of the mass
CONTENTS_FREQUENCY: Range = (2.0, 8.0)  # Hz
CONTENTS_DAMPING: Range = (0.2, 1.0)  # ratio

CRUSH_FORCE: Range = (40.0, 120.0)  # N per forearm
EASY_CRUSH_FORCE: Range = (250.0, 400.0)  # at level 0
CRUSH_MARGIN = 2.0  # over the squeeze needed at the lowest friction

# The level follows the share of episodes that last until the time-out.
LEVEL_UP, LEVEL_DOWN, LEVEL_STEP = 0.6, 0.4, 0.0005
# The defects of the robot stay near their full range at any level.
MIN_ROBOT_LEVEL = 0.85

FACE_GEOMS = ("wall_l_geom_f", "wall_l_geom_b", "wall_r_geom_f", "wall_r_geom_b")
SIDES = (("l", 1.0), ("r", -1.0))
HALVES = (("f", 1.0), ("b", -1.0))


def get_box_spec() -> mujoco.MjSpec:
  """The sizes, masses and springs are set by `randomize_box`."""
  spec = mujoco.MjSpec()
  box = mujoco.mjtGeom.mjGEOM_BOX
  slide = mujoco.mjtJoint.mjJNT_SLIDE
  limited = mujoco.mjtLimited.mjLIMITED_TRUE
  color = (0.72, 0.56, 0.36, 1.0)
  # Torsional friction of a contact patch of 2 cm: with point contacts, the box pivots
  # between the forearms.
  solid = {
    "type": box,
    "rgba": color,
    "friction": (0.3, 0.02, 0.0001),
    "condim": 4,
  }
  visual = {"type": box, "mass": 0.0, "contype": 0, "conaffinity": 0}

  body = spec.worldbody.add_body(name="box")
  body.add_freejoint(name="box_joint")
  body.add_geom(name="box_core", size=(0.1, 0.1, 0.1), mass=1.0, **solid)
  body.add_geom(name="box_ghost", size=(0.1,) * 3, rgba=(*color[:3], 0.25), **visual)
  for side, sign in SIDES:
    y = sign * (0.1 - FACE_THICKNESS / 2)
    wall = body.add_body(name=f"wall_{side}", pos=(0, y, 0))
    wall.add_joint(
      name=f"wall_{side}_joint",
      type=slide,
      axis=(0, -sign, 0),
      range=(0.0, 0.03),
      limited=limited,
      stiffness=3000.0,
      damping=20.0,
      armature=0.3,
    )
    # In two halves, for two contact points per forearm.
    for half, x in HALVES:
      wall.add_geom(
        name=f"wall_{side}_geom_{half}",
        size=(0.05, FACE_THICKNESS / 2, 0.1),
        pos=(x * 0.05, 0, 0),
        mass=0.025,
        **solid,
      )
    wall.add_geom(
      name=f"wall_{side}_fill",
      size=(0.1, 0.01, 0.1),
      pos=(0, -sign * 0.013, 0),
      rgba=color,
      **visual,
    )
  contents = body.add_body(name="contents", mass=0.2, inertia=(1e-3, 1e-3, 1e-3))
  for name, axis in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1))):
    contents.add_joint(
      name=f"contents_{name}",
      type=slide,
      axis=axis,
      range=(-0.02, 0.02),
      limited=limited,
      stiffness=20.0,
      damping=10.0,
      armature=0.05,
    )
  return spec


def _update_level(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> float:
  state = carry_state(env)
  if hasattr(env, "reset_terminated"):  # not before the first step
    kept = env.reset_time_outs[env_ids]
    ended = env.reset_terminated[env_ids] | kept
    if ended.any():
      state.success += 0.02 * (kept[ended].float().mean().item() - state.success)
      if state.success > LEVEL_UP:
        state.level = min(1.0, state.level + LEVEL_STEP)
      elif state.success < LEVEL_DOWN:
        state.level = max(0.0, state.level - LEVEL_STEP)

  robot_level = max(state.level, MIN_ROBOT_LEVEL)
  events = env.event_manager
  com_x_max = -0.02 + 0.04 * robot_level
  events.get_term_cfg("base_com").params["ranges"][0] = (-0.07, com_x_max)
  bias = 0.04 + 0.16 * robot_level
  events.get_term_cfg("encoder_bias_arm_pitch").params["bias_range"] = (-bias, bias)
  log = env.extras.setdefault("log", {})
  log["Curriculum/box_level"] = state.level
  log["Curriculum/box_success"] = state.success
  log["Curriculum/com_x_max"] = com_x_max
  return state.level


def _between(easy: Range, full: Range, level: float) -> Range:
  low, high = (e + level * (f - e) for e, f in zip(easy, full, strict=True))
  return low, high


@requires_model_fields(
  "geom_size",
  "geom_pos",
  "body_pos",
  "jnt_range",
  "jnt_stiffness",
  "dof_damping",
  "body_mass",
  "body_inertia",
  "body_ipos",
)
def randomize_box(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Draw a box, and place it where the arms will grasp it."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n, device = len(env_ids), env.device
  state, level = carry_state(env), _update_level(env, env_ids)

  def draw(bounds: Range, size: int = 1) -> torch.Tensor:
    return torch.rand(n, size, device=device) * (bounds[1] - bounds[0]) + bounds[0]

  depth, width, height = draw(DEPTH), draw(WIDTH), draw(HEIGHT)
  size = torch.cat([depth, width, height], 1)
  log_board = draw((math.log(BOARD_STIFFNESS[0]), math.log(BOARD_STIFFNESS[1])))
  stiffness = torch.exp(log_board) / (draw(PLATE_FACTOR) * depth * height)
  stiffness = stiffness.clamp(*FACE_STIFFNESS)
  crush_force = draw(_between(EASY_CRUSH_FORCE, CRUSH_FORCE, level))
  mass = draw((MASS[0], 0.5 + level * (MASS[1] - 0.5)))
  needed = mass * 9.81 / (2 * FRICTION[0])
  crush_force = torch.maximum(crush_force, CRUSH_MARGIN * needed)
  empty = 1.0 - (mass / (depth * width * height) / FULL_DENSITY).clamp(max=1.0)
  face_travel = draw((0.0, 1.0)) * (0.01 + 0.04 * empty)
  face_travel = torch.minimum(face_travel, FACE_STOP_FORCE / stiffness)
  share = draw((CONTENTS_SHARE[0], 0.2 + level * (CONTENTS_SHARE[1] - 0.2)))
  contents_travel = draw((0.0, 1.0)) * (0.01 + 0.03 * empty)
  offset = torch.cat(
    [draw(CENTRE_X), torch.zeros(n, 1, device=device), -draw(CENTRE_Z)], 1
  )

  state.size[env_ids], state.offset[env_ids] = size, offset
  state.face_stiffness[env_ids], state.face_travel[env_ids] = stiffness, face_travel
  state.crush_force[env_ids] = crush_force
  state.contents_share[env_ids] = share
  state.contents_travel[env_ids] = contents_travel
  state.squeeze[env_ids] = 0.0
  state.crushed[env_ids] = False

  _set_faces(env, env_ids, size, stiffness, face_travel)
  shell = mass * (1.0 - share)
  model, box = env.sim.model, env.scene["box"]
  body = int(box.indexing.body_ids[box.body_names.index("box")])
  model.body_mass[env_ids, body] = shell[:, 0]
  squares = torch.square(size)
  model.body_inertia[env_ids, body] = shell / 12 * (squares.sum(1, True) - squares)
  model.body_ipos[env_ids, body] = draw((-1.0, 1.0), 3) * 0.3 * size / 2
  _set_contents(env, env_ids, (mass * share).clamp(min=1e-3), contents_travel, draw)

  arms.start_grasp(env, env_ids)
  robot = env.scene["robot"]
  root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
  pose = torch.zeros(n, 13, device=device)
  pose[:, :3] = root[:, :3] + quat_apply(
    root[:, 3:7], arms.plates_in_pelvis(device) + offset
  )
  pose[:, 3:7] = root[:, 3:7]
  box.write_root_state_to_sim(pose, env_ids=env_ids)
  rest = torch.zeros(n, len(box.joint_names), device=device)
  box.write_joint_state_to_sim(rest, rest, env_ids=env_ids)


def _set_faces(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  size: torch.Tensor,
  stiffness: torch.Tensor,
  travel: torch.Tensor,
) -> None:
  model, box = env.sim.model, env.scene["box"]
  geom = dict(zip(box.geom_names, box.indexing.geom_ids.tolist(), strict=True))
  body = dict(zip(box.body_names, box.indexing.body_ids.tolist(), strict=True))
  joint = dict(zip(box.joint_names, box.indexing.joint_ids.tolist(), strict=True))
  depth, width, height = size.split(1, dim=1)
  zero = torch.zeros_like(depth)
  half_thickness = torch.full_like(depth, FACE_THICKNESS / 2)
  half_fill = (travel + 0.002) / 2
  half_core = (width / 2 - FACE_THICKNESS - travel - 0.002).clamp(min=0.03)
  half_face = torch.cat([depth / 4 - 5e-4, half_thickness, height / 2], 1)
  fill_size = torch.cat([depth / 2, half_fill, height / 2], 1)

  core_size = torch.cat([depth / 2, half_core, height / 2], 1)
  model.geom_size[env_ids, geom["box_core"]] = core_size
  model.geom_size[env_ids, geom["box_ghost"]] = size / 2 - 5e-4
  for side, sign in SIDES:
    for half, x in HALVES:
      face = geom[f"wall_{side}_geom_{half}"]
      model.geom_size[env_ids, face] = half_face
      model.geom_pos[env_ids, face] = torch.cat([x * depth / 4, zero, zero], 1)
    fill = geom[f"wall_{side}_fill"]
    fill_y = -sign * (half_thickness + half_fill)
    model.geom_size[env_ids, fill] = fill_size
    model.geom_pos[env_ids, fill] = torch.cat([zero, fill_y, zero], 1)
    wall_y = sign * (width / 2 - half_thickness)
    wall_pos = torch.cat([zero, wall_y, zero], 1)
    model.body_pos[env_ids, body[f"wall_{side}"]] = wall_pos
    slide = joint[f"wall_{side}_joint"]
    model.jnt_range[env_ids, slide] = torch.cat([zero, travel.clamp(min=1e-3)], 1)
    model.jnt_stiffness[env_ids, slide] = stiffness.clamp(max=MAX_SPRING)[:, 0]


def _set_contents(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  mass: torch.Tensor,
  travel: torch.Tensor,
  draw,
) -> None:
  model, box = env.sim.model, env.scene["box"]
  body = int(box.indexing.body_ids[box.body_names.index("contents")])
  size = carry_state(env).size[env_ids]
  model.body_pos[env_ids, body] = draw((-1.0, 1.0), 3) * 0.3 * size / 2
  model.body_mass[env_ids, body] = mass[:, 0]
  model.body_inertia[env_ids, body] = (mass * 1e-3).expand(-1, 3)
  pulsation = 2 * math.pi * draw(CONTENTS_FREQUENCY)
  for axis in ("x", "y", "z"):
    i = box.joint_names.index(f"contents_{axis}")
    joint, dof = int(box.indexing.joint_ids[i]), int(box.indexing.joint_v_adr[i])
    model.jnt_range[env_ids, joint] = torch.cat([-travel, travel], 1)
    model.jnt_stiffness[env_ids, joint] = (mass * pulsation**2)[:, 0]
    damping = 2 * draw(CONTENTS_DAMPING) * mass * pulsation
    model.dof_damping[env_ids, dof] = damping[:, 0]
