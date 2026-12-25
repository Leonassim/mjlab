"""Walking of the H1 with a human-like gait, hand plates mounted."""

from dataclasses import replace

from mjlab.asset_zoo.robots.unitree_h1.h1_constants import get_spec_with_plates
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.h1 import gait_rewards, rewards
from mjlab.tasks.velocity.config.h1.env_cfgs import (
  COMMAND,
  FEET_SENSOR,
  FOOT_BODIES,
  FOOT_SITES,
  STEPS_PER_ITERATION,
  robot_joints,
  schedule_weights,
  unitree_h1_flat_env_cfg,
)

# Shoulders back, elbows bent: the plates clear the hips.
ARM_POSE = {
  r".*_shoulder_pitch_joint": 0.50,
  r"left_shoulder_roll_joint": 0.06,
  r"right_shoulder_roll_joint": -0.06,
  r"left_shoulder_yaw_joint": 0.15,
  r"right_shoulder_yaw_joint": -0.15,
  r".*_elbow_joint": 0.65,
}

# Joint -> stiffness, damping. Loose arms swing by themselves.
ARM_GAINS = {
  "shoulder_pitch": (30.0, 1.5),
  "shoulder_roll": (30.0, 1.5),
  "shoulder_yaw": (20.0, 1.0),
  "elbow": (20.0, 1.0),
}

# Iteration -> weight. The gait of the Flat task forms first, then each trait comes in
# turn: from the start, they keep the robot from stepping.
HUMAN_WEIGHTS = {
  # Rhythm.
  "long_swing": [(0, 0.0), (4000, 0.0), (6000, 30.0)],
  "short_swing": [
    (0, 0.0),
    (11000, 0.0),
    (11600, -15.0),
    (24000, -15.0),
    (24200, -30.0),
    (24400, -45.0),
  ],
  "step_length": [(0, 0.0), (9000, 0.0), (9500, 25.0), (10500, 60.0)],
  "double_support": [(0, 0.0), (9000, 0.0), (10500, 2.0)],
  # Feet.
  "heel_strike": [
    (0, 0.0),
    (1500, 1.0),
    (3000, 2.0),
    (9000, 2.0),
    (10500, 4.0),
    (11000, 4.0),
    (11300, 1.0),
    (18000, 1.0),
    (18300, 3.0),
  ],
  "toe_off": [(0, 0.0), (1500, 0.25), (3000, 0.5), (9000, 0.5), (10500, 2.0)],
  "heel_rise": [(0, 0.0), (8000, 0.0), (9000, 1.0), (10500, 2.0)],
  "foot_swing_height": [
    (0, 0.0),
    (3000, 0.0),
    (4500, -0.25),
    (9000, -0.25),
    (10500, -1.0),
    (14500, -1.0),
    (14800, -1.5),
  ],
  "swing_rise_speed": [(0, 0.0), (22500, 0.0), (22900, -20.0)],
  "landing_speed": [(0, 0.0), (1500, -0.1), (2000, -0.5), (4500, -0.5), (6000, -1.0)],
  "foot_slap": [
    (0, 0.0),
    (2000, -0.05),
    (4000, -0.1),
    (11000, -0.1),
    (12000, -0.2),
    (14000, -0.2),
    (14400, -0.5),
  ],
  # Legs and trunk.
  "knee_extended_touchdown": [(0, 0.0), (18000, 0.0), (18300, 1.0)],
  "loading_flexion": [
    (0, 0.0),
    (25500, 0.0),
    (25650, 2.0),
    (25800, 4.0),
    (25950, 6.0),
  ],
  "human_joint_profile": [
    (0, 0.0),
    (19500, 0.0),
    (19800, 2.0),
    (21000, 2.0),
    (21300, 4.0),
  ],
  "pelvis_vertical_speed": [(0, 0.0), (2000, -2.5), (4000, -5.0)],
  "torso_twist": [(0, 0.0), (18000, 0.0), (18300, -10.0)],
  # Arms.
  "arm_swing": [
    (0, 0.0),
    (3000, 0.0),
    (4500, 1.0),
    (7000, 1.0),
    (8000, 4.0),
    (11500, 4.0),
    (11800, 1.5),
  ],
  "arm_torques": [(0, 0.0), (11500, 0.0), (12000, -0.01)],
  # Speed and starts.
  "track_angular_velocity": [(0, 2.0), (15000, 2.0), (15200, 3.0)],
  "track_lateral_velocity": [
    (0, 0.0),
    (14500, 1.0),
    (14800, 3.0),
    (15000, 3.0),
    (15200, 1.5),
  ],
  "track_backward": [(0, 0.0), (22500, 0.0), (22700, 2.0)],
  "pelvis_forward_accel": [
    (0, 0.0),
    (9000, 0.0),
    (10500, -0.05),
    (14500, -0.05),
    (14800, -0.2),
  ],
  "gait_start": [(0, 0.0), (14500, 0.0), (14800, -1.0), (15000, -1.0), (15300, -4.0)],
  "start_accel": [(0, 0.0), (16500, 0.0), (16700, -5.0)],
}


def _set_robot(cfg: ManagerBasedRlEnvCfg) -> None:
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  pose = {
    joint: angle
    for joint, angle in robot.init_state.joint_pos.items()
    if "shoulder" not in joint and "elbow" not in joint
  }
  actuators = []
  for actuator in robot.articulation.actuators:
    for joint, (stiffness, damping) in ARM_GAINS.items():
      if any(joint in target for target in actuator.target_names_expr):
        actuator = replace(actuator, stiffness=stiffness, damping=damping)
    actuators.append(actuator)
  cfg.scene.entities["robot"] = replace(
    robot,
    spec_fn=get_spec_with_plates,
    init_state=replace(robot.init_state, joint_pos=pose | ARM_POSE),
    articulation=replace(robot.articulation, actuators=tuple(actuators)),
  )


def _set_shared_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  """Changes to the terms of the Flat task."""
  r = cfg.rewards
  r["pose"].params["std_walking"] |= {
    r".*shoulder_pitch.*": 0.4,
    r"torso_joint": 0.3,
    r".*hip_yaw.*": 0.2,
  }
  r["torso_posture"].params["moving_scale"] = 0.1
  r["arm_posture"].params |= {
    "asset_cfg": robot_joints(
      r".*_shoulder_roll_joint", r".*_shoulder_yaw_joint", r".*_elbow_joint"
    ),
    "moving_scale": 0.15,
  }
  cfg.curriculum.pop("arm_vel_weight", None)
  r["arm_vel"].weight = -0.005
  r["foot_clearance"].params["target_height"] = 0.09
  r["foot_swing_height"].params["target_height"] = 0.09
  r["foot_slap"].params["max_speed"] = 0.5
  r["landing_speed"].params["free_start_landings"] = 0
  r["track_linear_velocity"] = RewardTermCfg(
    func=gait_rewards.track_linear_velocity_soft_start,
    weight=r["track_linear_velocity"].weight,
    params={"std": 0.25, "command_name": "twist", "start_std_scale": 3.0},
  )
  r["air_time"].func = gait_rewards.feet_air_time_scheduled
  r["air_time"].params = {
    "sensor_name": FEET_SENSOR,
    "stages": [
      (0, 0.05, 0.4),
      (4000 * STEPS_PER_ITERATION, 0.05, 0.4),
      (7000 * STEPS_PER_ITERATION, 0.05, 0.6),
    ],
    **COMMAND,
  }


def _add_gait_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  feet = SceneEntityCfg("robot", body_names=FOOT_BODIES, preserve_order=True)
  soles = SceneEntityCfg("robot", site_names=FOOT_SITES)
  knees = robot_joints("left_knee_joint", "right_knee_joint", preserve_order=True)

  def add(func, sensor: bool = True, **params) -> None:
    sensor_params = {"sensor_name": FEET_SENSOR} if sensor else {}
    cfg.rewards[func.__name__] = RewardTermCfg(
      func=func, weight=0.0, params=sensor_params | params
    )

  twist = {"command_name": "twist"}
  g = gait_rewards
  add(g.long_swing, min_swing=0.15, max_bonus=0.4, track_std=0.15, **COMMAND)
  add(g.short_swing, min_swing=0.45, **COMMAND)
  add(
    g.step_length,
    coef=0.45,
    exponent=0.42,
    std=0.15,
    min_speed=0.15,
    asset_cfg=soles,
    **twist,
  )
  add(g.double_support, window=0.12, **COMMAND)
  add(g.heel_strike, angle=0.15, window=0.1, asset_cfg=feet, **COMMAND)
  add(g.toe_off, angle=0.2, window=0.1, asset_cfg=feet, **COMMAND)
  add(g.heel_rise, rise=0.005, asset_cfg=feet, **COMMAND)
  add(g.swing_rise_speed, max_speed=0.7, asset_cfg=soles, **twist)
  add(
    g.knee_extended_touchdown,
    window=0.1,
    bent=0.45,
    straight=0.1,
    asset_cfg=knees,
    **twist,
  )
  add(g.loading_flexion, target=0.15, t0=0.03, t1=0.2, asset_cfg=knees, **twist)
  add(
    g.human_joint_profile,
    std=0.25,
    hip_offset=0.14,
    knee_weight=2.0,
    asset_cfg=robot_joints(
      "left_hip_pitch_joint",
      "left_knee_joint",
      "right_hip_pitch_joint",
      "right_knee_joint",
      preserve_order=True,
    ),
    **twist,
  )
  add(
    g.torso_twist,
    sensor=False,
    lateral_gain=4.0,
    asset_cfg=robot_joints("torso_joint"),
    **twist,
  )
  add(
    g.arm_swing,
    sensor=False,
    gain=0.7,
    hip_speed_full=1.0,
    std=1.6,
    asset_cfg=robot_joints(
      "left_hip_pitch_joint",
      "right_hip_pitch_joint",
      "left_shoulder_pitch_joint",
      "right_shoulder_pitch_joint",
      preserve_order=True,
    ),
    **COMMAND,
  )
  add(g.track_lateral_velocity, sensor=False, std=0.1, **twist)
  add(g.track_backward, sensor=False, std=0.15, **twist)
  add(g.pelvis_forward_accel, sensor=False, max_accel=1.0, **COMMAND)
  add(g.gait_start, min_delay=0.3, max_delay=1.0, min_swing=0.45, **COMMAND)
  add(
    g.start_accel,
    sensor=False,
    max_accel=[
      (iteration * STEPS_PER_ITERATION, limit)
      for iteration, limit in ((16500, 1.2), (17000, 0.8), (17500, 0.5))
    ],
    **twist,
  )
  cfg.rewards["arm_torques"] = RewardTermCfg(
    func=mdp.joint_torques_l2,
    weight=0.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", actuator_names=(r".*_shoulder_.*", r".*_elbow_joint")
      )
    },
  )
  cfg.rewards["shoulder_pitch_rest"] = RewardTermCfg(
    func=rewards.joint_deviation_l2,
    weight=-2.0,
    params={
      "asset_cfg": robot_joints(r".*_shoulder_pitch_joint"),
      "moving_scale": 0.0,
      **COMMAND,
    },
  )


def unitree_h1_human_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_h1_flat_env_cfg(play=play)
  _set_robot(cfg)
  _set_shared_rewards(cfg)
  _add_gait_rewards(cfg)
  schedule_weights(cfg, HUMAN_WEIGHTS)
  if play:
    cfg.curriculum = {}
  return cfg
