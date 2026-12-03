"""GoldenLungs velocity environment: straight-knee walking on flat ground, one
configuration per hip layout (codesign: same task, reward and budget for all).

The H1 recipe (deployable actor, rest posture, swing bonus, motion penalties and
pushes ramped in once a gait exists), scaled to a 0.45 m, 2 kg robot: lengths
by the leg length (~0.2 m vs 0.9 m), speeds by its square root (Froude), torque
penalties by the servo torques (~1 N*m vs ~100 N*m).

Straight knees: the default pose bends them 0.2 rad, and flexion beyond
KNEE_MAX_BEND costs quadratically.
"""

import math
from dataclasses import replace

from mjlab.asset_zoo.robots import GOLDENLUNGS_ACTION_SCALE, get_goldenlungs_robot_cfg
from mjlab.asset_zoo.robots.goldenlungs.goldenlungs_constants import (
  GOLDENLUNGS_BACKLASH_RANGE,
  rated_torque,
  stall_torque,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.goldenlungs import events as gl_events
from mjlab.tasks.velocity.config.goldenlungs import rewards as gl_rewards
from mjlab.tasks.velocity.config.h1 import curriculums as h1_curriculums
from mjlab.tasks.velocity.config.h1 import rewards as h1_rewards
from mjlab.tasks.velocity.config.h1.commands import TurnVelocityCommandCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

_SITE_NAMES = ("l_foot_sole", "r_foot_sole")
_FOOT_PADS = tuple(f"{s}_foot_pad{i}" for s in ("l", "r") for i in range(4))
_KNEES = (r".*_knee$",)
# Knee flexion free up to this angle [rad] (20 deg), quadratic beyond.
KNEE_MAX_BEND = 0.35
# Policy steps per iteration (curriculum stages are counted in env steps).
_IT = 24


def _ramp(
  cfg: ManagerBasedRlEnvCfg, name: str, stages: list[tuple[int, float]]
) -> None:
  cfg.curriculum[f"{name}_weight"] = CurriculumTermCfg(
    func=mdp.reward_weight,
    params={
      "reward_name": name,
      "weight_stages": [{"step": it * _IT, "weight": w} for it, w in stages],
    },
  )


def goldenlungs_flat_env_cfg(
  layout: str = "raf", play: bool = False
) -> ManagerBasedRlEnvCfg:
  """GoldenLungs straight-knee walking on flat ground for one hip layout."""
  cfg = make_velocity_env_cfg()

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum.pop("terrain_levels", None)

  robot_cfg = get_goldenlungs_robot_cfg(layout)
  # Bus latency 0-10 ms (2 physics steps), resampled every policy step.
  assert robot_cfg.articulation is not None
  robot_cfg.articulation.actuators = tuple(
    replace(a, delay_min_lag=0, delay_max_lag=2, delay_update_period=4)
    for a in robot_cfg.articulation.actuators
  )
  cfg.scene.entities = {"robot": robot_cfg}

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in _SITE_NAMES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.015, num_samples=6)

  # Slots in (left, right) order, like _SITE_NAMES.
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="subtree", pattern=r"^(l_foot|r_foot)$", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg,)

  # Actor: the pelvis IMU (gyro, gravity) and the servo encoders, 100 ms of
  # history; no base linear velocity (critic only).
  del cfg.observations["actor"].terms["base_lin_vel"]
  actor_terms = cfg.observations["actor"].terms
  cfg.observations["actor"].history_length = 5
  actor_terms["projected_gravity"] = replace(
    actor_terms["projected_gravity"],
    func=envs_mdp.projected_gravity_from_sensor,
    params={"sensor_name": "robot/imu_upvector"},
  )
  for name, half_width in (
    ("base_ang_vel", 0.1),
    ("projected_gravity", 0.015),
    ("joint_vel", 1.0),
  ):
    actor_terms[name] = replace(
      actor_terms[name], noise=Unoise(n_min=-half_width, n_max=half_width)
    )

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = GOLDENLUNGS_ACTION_SCALE

  cfg.viewer.body_name = "pelvis"
  cfg.viewer.distance = 1.0

  # Commands: up to 0.3 m/s forward (Froude ~0.05, as H1 at 0.8 m/s), then
  # 0.45 m/s after 3000 iterations.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.5
  twist_cmd.ranges.lin_vel_x = (-0.2, 0.3)
  twist_cmd.ranges.lin_vel_y = (-0.15, 0.15)
  twist_cmd.ranges.ang_vel_z = (-0.6, 0.6)
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": 0, "lin_vel_x": (-0.2, 0.3), "ang_vel_z": (-0.6, 0.6)},
    {"step": 3000 * _IT, "lin_vel_x": (-0.25, 0.45), "ang_vel_z": (-0.8, 0.8)},
  ]
  twist_cmd.rel_standing_envs = 0.2
  cfg.commands["twist"] = TurnVelocityCommandCfg.from_base(
    twist_cmd, rel_turn_envs=0.2, turn_max_rate=0.6
  )

  ##
  # Events.
  ##

  cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = _FOOT_PADS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("chest",)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.01, 0.01),
    1: (-0.01, 0.01),
    2: (-0.01, 0.01),
  }
  # Link masses and inertias +-10 % (CAD masses: brackets, cables, horns).
  cfg.events["link_masses"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
      "alpha_range": (0.5 * math.log(0.9), 0.5 * math.log(1.1)),
      "d_range": (-0.05, 0.05),
    },
  )
  # base_com after the masses (pseudo_inertia rewrites the CoMs).
  cfg.events["base_com"] = cfg.events.pop("base_com")
  # Servo model guesses: reflected inertia, P gain (register), gear friction.
  cfg.events["armature"] = EventTermCfg(
    mode="startup",
    func=dr.joint_armature,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "scale",
      "ranges": (0.5, 2.0),
    },
  )
  cfg.events["pd_gains"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg("robot", actuator_names=[".*"]),
      "kp_range": (0.8, 1.25),
      "kd_range": (0.8, 1.25),
      "operation": "scale",
    },
  )
  # Gear backlash per env and joint, 0 to 1 deg (datasheet <= 0.5, ~1 measured).
  cfg.events["backlash"] = EventTermCfg(
    mode="startup",
    func=gl_events.randomize_backlash,
    params={"backlash_range": GOLDENLUNGS_BACKLASH_RANGE},
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "abs",
      "ranges": (0.0, 0.06),
    },
  )
  # Pushes every 4-8 s, horizontal and rotational (H1's speeds / ~2).
  push = cfg.events["push_robot"]
  push.interval_range_s = (4.0, 8.0)
  push.params["velocity_range"] = {
    "x": (-0.25, 0.25),
    "y": (-0.25, 0.25),
    "roll": (-0.3, 0.3),
    "pitch": (-0.3, 0.3),
    "yaw": (-0.5, 0.5),
  }
  cfg.curriculum["push_scale"] = CurriculumTermCfg(
    func=h1_curriculums.push_scale,
    params={
      "event_name": "push_robot",
      "stages": [
        {"step": 0, "scale": 0.0},
        {"step": 1000 * _IT, "scale": 0.5},
        {"step": 2000 * _IT, "scale": 1.0},
      ],
    },
  )

  ##
  # Rewards.
  ##

  cfg.rewards["pose"].params["std_standing"] = {
    r".*(hip_flexion|knee|ankle_pitch)$": 0.15,
    r"^(?!.*(hip_flexion|knee|ankle_pitch)$).*": 0.05,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_flexion.*": 0.3,
    r".*hip_abduction.*": 0.15,
    r".*hip_rotation.*": 0.15,
    r".*knee.*": 0.2,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    r"torso_.*": 0.15,
    r"head_yaw": 0.1,
    r".*shoulder_pitch.*": 0.2,
    r".*shoulder_roll.*": 0.15,
    r".*upper_arm_yaw.*": 0.1,
    r".*elbow.*": 0.15,
  }
  cfg.rewards["pose"].params["std_running"] = {
    k: 1.5 * v for k, v in cfg.rewards["pose"].params["std_walking"].items()
  }
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("pelvis",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("pelvis",)
  cfg.rewards["body_ang_vel"].weight = -0.05
  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = _SITE_NAMES

  # Tracking tolerances at the robot's speeds (H1 std 0.32 m/s at 1 m/s).
  cfg.rewards["track_linear_velocity"].params["std"] = 0.1
  ang = cfg.rewards["track_angular_velocity"]
  ang.func = h1_rewards.track_yaw_velocity
  ang.params["std"] = math.sqrt(0.1)
  ang.params["command_threshold"] = 0.05

  # Feet: 2.5 cm swing height, steps of 0.03-0.25 s.
  for name in ("foot_clearance", "foot_swing_height"):
    cfg.rewards[name].params["target_height"] = 0.025
  cfg.rewards["foot_clearance"].weight = -10.0
  cfg.rewards["foot_swing_height"].weight = -4.0
  cfg.rewards["foot_slip"].weight = -0.5
  cfg.rewards["soft_landing"].weight = -1e-3
  cfg.rewards["air_time"].weight = 1.0
  cfg.rewards["air_time"].params["threshold_min"] = 0.03
  cfg.rewards["air_time"].params["threshold_max"] = 0.25
  cfg.rewards["air_time"].params["command_threshold"] = 0.05

  # Servo torques ~1 N*m: H1's torque weight x 1e4.
  cfg.rewards["joint_torques_l2"].weight = -0.01
  cfg.rewards["angular_momentum"].weight = 0.0

  cfg.rewards["knee_straight"] = RewardTermCfg(
    func=gl_rewards.knee_bend_excess_l2,
    weight=-20.0,
    params={
      "max_bend": KNEE_MAX_BEND,
      "asset_cfg": SceneEntityCfg("robot", joint_names=_KNEES),
    },
  )
  cfg.rewards["feet_too_close"] = RewardTermCfg(
    func=gl_rewards.feet_too_close,
    weight=-2.0,
    params={
      "min_distance": 0.06,
      "asset_cfg": SceneEntityCfg("robot", site_names=_SITE_NAMES),
    },
  )
  # Neutral stance at rest, relaxed under a command (H1).
  arm_joints = (".*_shoulder_.*", ".*_upper_arm_yaw", ".*_elbow")
  for name, joints, weight, moving_scale in (
    ("arm_posture", arm_joints, -2.0, 0.05),
    ("torso_posture", ("torso_.*", "head_yaw"), -4.0, 0.25),
    (
      "leg_rest_posture",
      (".*_hip_.*", ".*_knee", ".*_ankle_.*"),
      -5.0,
      0.0,
    ),
  ):
    cfg.rewards[name] = RewardTermCfg(
      func=h1_rewards.joint_deviation_l2,
      weight=weight,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=joints),
        "command_name": "twist",
        "command_threshold": 0.05,
        "moving_scale": moving_scale,
      },
    )
  cfg.rewards["feet_air_at_rest"] = RewardTermCfg(
    func=h1_rewards.feet_air_at_rest,
    weight=-1.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "command_name": "twist",
      "command_threshold": 0.05,
    },
  )
  cfg.rewards["stuck_under_command"] = RewardTermCfg(
    func=h1_rewards.stuck_under_command,
    weight=-1.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "command_name": "twist",
      "command_threshold": 0.05,
      "max_double_support": 0.3,
    },
  )
  cfg.rewards["torque_above_rated"] = RewardTermCfg(
    func=h1_rewards.torque_above_rated,
    weight=-0.2,
    params={
      "rated_torque": rated_torque(layout),
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
    },
  )

  # Motion penalties once a gait exists.
  for name in ("foot_clearance", "foot_swing_height"):
    w = cfg.rewards[name].weight
    _ramp(cfg, name, [(0, 0.0), (1000, 0.5 * w), (2000, w)])
  for name in ("action_rate_l2", "action_acc_l2"):
    w = cfg.rewards[name].weight
    _ramp(cfg, name, [(0, 0.0), (1000, 0.5 * w), (2000, w), (4000, 2.0 * w)])
  _ramp(cfg, "torque_above_rated", [(0, -0.2), (2000, -1.0)])
  _ramp(cfg, "joint_torques_l2", [(0, -0.01), (4000, -0.04)])

  ##
  # Terminations: a fall is a pelvis tilt over 60 deg or the pelvis below half
  # its standing height (only the soles collide).
  ##

  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(60.0)
  cfg.terminations["base_too_low"] = TerminationTermCfg(
    func=envs_mdp.root_height_below_minimum,
    params={"minimum_height": 0.5 * robot_cfg.init_state.pos[2]},
  )

  ##
  # Codesign metrics.
  ##

  cfg.metrics["knee_bend_walking"] = MetricsTermCfg(
    func=gl_rewards.knee_bend_walking,
    params={
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_KNEES),
    },
  )
  cfg.metrics["mechanical_power"] = MetricsTermCfg(func=gl_rewards.mechanical_power)
  cfg.metrics["torque_stall_ratio_peak"] = MetricsTermCfg(
    func=gl_rewards.torque_ratio_max,
    params={"reference_torque": stall_torque(layout)},
    reduce="max",
  )
  cfg.metrics["torque_rated_ratio_mean_max"] = MetricsTermCfg(
    func=gl_rewards.torque_ratio_max,
    params={"reference_torque": rated_torque(layout)},
  )
  cfg.metrics["lin_vel_error"] = MetricsTermCfg(
    func=gl_rewards.lin_vel_error, params={"command_name": "twist"}
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.25, 0.45)
    twist_cmd.ranges.ang_vel_z = (-0.8, 0.8)

  return cfg
