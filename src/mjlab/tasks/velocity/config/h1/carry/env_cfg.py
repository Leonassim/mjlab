"""Walking of the H1 with a cardboard box squeezed between its forearms.

The robot stands, grasps the box, then walks with it. The actor does not see the box: it
feels it through its joints and IMU. The legs come from frozen policies, see legs.py.
"""

import re
from dataclasses import fields, replace
from pathlib import Path

from mjlab.asset_zoo.robots.unitree_h1.h1_constants import get_spec_with_plates
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.config.h1.carry import arms, box, legs, mdp
from mjlab.tasks.velocity.config.h1.curriculums import bump_scale
from mjlab.tasks.velocity.config.h1.env_cfgs import (
  STEPS_PER_ITERATION,
  robot_joints,
  unitree_h1_flat_finetune_env_cfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

CHECKPOINTS = Path("logs/h1_carry")
ARM_DAMPING = 6.0  # with the 2 of the walk, the forearms bounce on the box
ARM_ACTION_SCALE = 0.125  # half the one of the walk, whose exploration crushes boxes
MAX_BOX_ERROR = 0.15  # m
GRACE_STEPS = 15  # after the release, before the box can be crushed


def _set_robot(cfg: ManagerBasedRlEnvCfg) -> None:
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  actuators = tuple(
    replace(actuator, damping=ARM_DAMPING)
    if any(re.search("shoulder|elbow", name) for name in actuator.target_names_expr)
    else actuator
    for actuator in robot.articulation.actuators
  )
  cfg.scene.entities = {
    "robot": replace(
      robot,
      init_state=arms.carry_keyframe(),
      spec_fn=get_spec_with_plates,
      articulation=replace(robot.articulation, actuators=actuators),
    ),
    "box": EntityCfg(spec_fn=box.get_box_spec),
  }

  walk = cfg.actions["joint_pos"]
  assert isinstance(walk, JointPositionActionCfg)
  params = {f.name: getattr(walk, f.name) for f in fields(walk) if f.init}
  params.pop("transmission_type", None)
  params["scale"] = {
    r".*_(hip_.*|knee|ankle)_joint": 0.25,
    r"torso_joint": 0.25,
    r".*_(shoulder_.*|elbow)_joint": ARM_ACTION_SCALE,
  }
  cfg.actions["joint_pos"] = legs.FrozenLegsActionCfg(
    **params,
    walk_checkpoint=str(CHECKPOINTS / "walk.pt"),
    stand_checkpoint=str(CHECKPOINTS / "stand.pt"),
    max_correction=0.75,
  )


def _set_scene(cfg: ManagerBasedRlEnvCfg) -> None:
  # With the default contacts, a squeezed box slides down slowly. A higher impratio locks
  # the soles on the floor.
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.impratio = 3.0
  cfg.sim.njmax = 400
  cfg.scene.sensors += tuple(
    ContactSensorCfg(
      name=name,
      primary=ContactMatch(mode="geom", pattern=geoms, entity="box"),
      secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    )
    for name, geoms in (
      ("forearm_box_contact", box.FACE_GEOMS),
      ("box_body_contact", "box_core"),
    )
  )


def _set_events(cfg: ManagerBasedRlEnvCfg) -> None:
  def on_reset(func, **params) -> EventTermCfg:
    return EventTermCfg(func=func, mode="reset", params=params)

  # Redrawn at every episode: the box level widens their ranges.
  cfg.events["base_com"].mode = "reset"
  cfg.events["base_com"].params["ranges"][0] = (-0.07, 0.02)
  cfg.events["encoder_bias"].params["asset_cfg"] = robot_joints("torso_joint")
  # The arm zeros of the robot are set by hand at power-on.
  for name, joints, bias in (
    ("arm_roll", (".*_shoulder_roll_joint",), 0.07),
    ("arm", (".*_shoulder_yaw_joint", ".*_elbow_joint"), 0.04),
    ("arm_pitch", (".*_shoulder_pitch_joint",), 0.2),
  ):
    cfg.events[f"encoder_bias_{name}"] = on_reset(
      dr.encoder_bias, asset_cfg=robot_joints(*joints), bias_range=(-bias, bias)
    )
  cfg.events["box_reset"] = on_reset(box.randomize_box)
  cfg.events["box_friction"] = on_reset(
    dr.geom_friction,
    asset_cfg=SceneEntityCfg("box", geom_names=("box_core", *box.FACE_GEOMS)),
    ranges=box.FRICTION,
    operation="abs",
    axes=[0],
    shared_random=True,
  )
  cfg.events["grip"] = EventTermCfg(func=arms.grasp_step, mode="step")

  hands = ("left_elbow_link_ball_hand", "right_elbow_link_ball_hand")
  for name, entity, bodies in (("arm", "robot", hands), ("box", "box", ("box",))):
    cfg.events[f"{name}_bump"] = EventTermCfg(
      func=mdp.bump_when_held,
      mode="step",
      params={
        "asset_cfg": SceneEntityCfg(entity, body_names=bodies),
        "force_range": (-15.0, 15.0),
        "torque_range": (0.0, 0.0),
        "duration_s": (0.1, 0.3),
        "cooldown_s": (3.0, 8.0),
      },
    )
  cfg.curriculum["bump_scale"] = CurriculumTermCfg(
    func=bump_scale,
    params={
      "event_names": ("arm_bump", "box_bump"),
      "scale0": 0.3,
      "steps": 1500 * STEPS_PER_ITERATION,
    },
  )
  if "push_robot" in cfg.events:
    push = cfg.events["push_robot"]
    push.func = mdp.push_when_held
    push.params.setdefault("asset_cfg", SceneEntityCfg("robot"))


def _set_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  r = cfg.rewards
  del r["arm_posture"]
  for name in ("std_standing", "std_walking", "std_running"):
    tolerance = r["pose"].params[name]
    for joints in tolerance:
      if re.search("shoulder|elbow", joints):
        tolerance[joints] = 0.5
  r["track_linear_velocity"].weight = 4.0
  r["stuck_under_command"].weight = -6.0
  r["self_collisions"].weight = -5.0

  # Without a bonus to live and a cost to lose the box, dropping it early pays.
  r["alive"] = RewardTermCfg(func=envs_mdp.is_alive, weight=1.0)
  r["terminated"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=-400.0)
  for func, weight, params in (
    (mdp.box_held, 2.0, {"std": 0.05}),
    (mdp.box_lost, -100.0, {"max_dist": MAX_BOX_ERROR}),
    (mdp.box_height, -200.0, {}),
    (mdp.box_upright, -20.0, {}),
    (mdp.box_slip, -5.0, {}),
    (mdp.box_spin, -0.5, {}),
    (mdp.box_hits_body, -1.0, {}),
    (mdp.squeeze_near_crush, -10.0, {"start": 0.6}),
    (mdp.squeeze_force, -0.2, {}),
    (mdp.squeeze_symmetry, -0.5, {}),
    (mdp.arm_mirror, -2.0, {}),
    (mdp.grasp_arm_follow, -20.0, {}),
    (mdp.carry_arm_posture, -5.0, {}),
    (legs.leg_correction, -1.0, {}),
  ):
    r[func.__name__] = RewardTermCfg(func=func, weight=weight, params=params)


def unitree_h1_carry_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_h1_flat_finetune_env_cfg(play=play)
  _set_robot(cfg)
  _set_scene(cfg)
  _set_events(cfg)
  _set_rewards(cfg)

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (-0.3, 0.4)
  twist.ranges.lin_vel_y = (-0.2, 0.2)
  twist.ranges.ang_vel_z = (-0.5, 0.5)

  # Last: the critic of a Flat checkpoint is padded at the end.
  cfg.observations["critic"].terms["box_privileged"] = ObservationTermCfg(
    func=mdp.box_privileged
  )
  cfg.terminations["nan"] = TerminationTermCfg(func=envs_mdp.nan_detection)
  cfg.terminations["box_dropped"] = TerminationTermCfg(
    func=mdp.box_dropped, params={"max_dist": MAX_BOX_ERROR}
  )
  cfg.terminations["box_crushed"] = TerminationTermCfg(
    func=mdp.box_crushed, params={"grace_steps": GRACE_STEPS}
  )
  for group in cfg.observations.values():
    for term in group.terms.values():
      term.func = mdp.nan_safe(term.func)
  for term in cfg.rewards.values():
    term.func = mdp.nan_safe(term.func)
  return cfg
