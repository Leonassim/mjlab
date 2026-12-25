"""Walking and standing tasks of the Unitree H1.

- Rough, Flat: walking from scratch.
- Flat-Finetune: Flat with every curriculum at its last stage, to resume a policy.
- Stand: standing on the floor or on a gantry, resumed from a walking policy.
- Blind: walking over loose blocks without seeing them, resumed from a Flat policy.
"""

import math
from dataclasses import replace

from mjlab.asset_zoo.robots import H1_ACTION_SCALE, get_h1_robot_cfg
from mjlab.asset_zoo.robots.unitree_h1.h1_constants import H1_RATED_TORQUE
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.h1 import curriculums, events, rewards
from mjlab.tasks.velocity.config.h1.commands import TurnVelocityCommandCfg
from mjlab.tasks.velocity.config.h1.terrains import BLOCKS_TERRAINS_CFG
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg

STEPS_PER_ITERATION = 24

FOOT_SITES = ("left_foot", "right_foot")
FOOT_BODIES = ("left_ankle_link", "right_ankle_link")
FOOT_GEOMS = tuple(f"{s}_foot{i}_collision" for s in ("left", "right") for i in (1, 2))
LEG_JOINTS = (".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_joint")
ARM_JOINTS = (".*_shoulder_.*", ".*_elbow_.*")

FEET_SENSOR = "feet_ground_contact"
COMMAND = {"command_name": "twist", "command_threshold": 0.1}

# Iteration -> weight, for the terms whose weight changes during the training. A frozen
# robot pays none of the motion penalties: at full weight from the start, standing still
# is the best choice.
WALK_WEIGHTS = {
  "air_time": [(0, 1.0), (4000, 0.7)],
  "angular_momentum": [(0, 0.0), (3000, 0.0), (4500, -0.02)],
  "foot_clearance": [(0, 0.0), (3000, 0.0), (4500, -2.0)],
  "foot_swing_height": [(0, 0.0), (3000, 0.0), (4500, -0.25)],
  "arm_vel": [(0, 0.0), (3000, 0.0), (4500, -0.02)],
  "action_rate_l2": [(0, 0.0), (1500, -0.05), (3000, -0.1), (6000, -0.3)],
  "action_acc_l2": [(0, 0.0), (1500, -0.015), (3000, -0.03), (6000, -0.09)],
  "com_over_feet": [(0, 0.0), (3000, 0.5), (5000, 1.0)],
  "com_still_at_rest": [(0, 0.0), (3000, 0.5), (5000, 1.0)],
  "upright_tight": [(0, 0.0), (3000, 0.5), (5000, 1.0)],
  "landing_speed": [(0, 0.0), (1500, -0.1), (2000, -0.5)],
  "foot_slap": [(0, 0.0), (2000, -0.05), (4000, -0.1)],
  "pelvis_vertical_speed": [(0, 0.0), (2000, -10.0), (4000, -20.0)],
  "sole_force": [(0, 0.0), (3000, -10.0)],
  "torque_above_rated": [(0, -0.2), (3000, -1.0)],
  "joint_torques_l2": [(0, -2.5e-6), (6000, -1.0e-5)],
}

# Bodies -> mass of the link in the model, lowest and highest mass of the robot [kg],
# from a later Unitree URDF and from the weighed robot.
LINK_MASSES = {
  "pelvis": (5.390, 5.983, 10.0),
  "torso_link": (17.789, 17.789, 21.5),
  ".*_hip_yaw_link": (2.244, 2.244, 2.965),
  ".*_hip_roll_link": (2.232, 2.232, 2.715),
  ".*_hip_pitch_link": (4.152, 4.953, 5.5),
  ".*_knee_link": (1.721, 1.721, 2.824),
  ".*_ankle_link": (0.552, 0.474, 0.725),
  ".*_shoulder_pitch_link": (1.033, 1.033, 1.142),
  ".*_shoulder_roll_link": (0.793, 0.793, 0.852),
  ".*_shoulder_yaw_link": (0.839, 0.839, 0.862),
  ".*_elbow_.*": (0.669, 0.723, 0.745),
}


def robot_joints(*names: str, preserve_order: bool = False) -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=names, preserve_order=preserve_order)


def schedule_weights(
  cfg: ManagerBasedRlEnvCfg, schedule: dict[str, list[tuple[int, float]]]
) -> None:
  for name, stages in schedule.items():
    cfg.rewards[name].weight = stages[0][1]
    cfg.curriculum[f"{name}_weight"] = CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": name,
        "stages": [
          {"step": iteration * STEPS_PER_ITERATION, "weight": weight}
          for iteration, weight in stages
        ],
      },
    )


def _mass_alpha(model: float, low: float, high: float) -> tuple[float, float]:
  """Pseudo-inertia range that scales mass and inertia together, by exp(2 alpha), from
  5 % under the lowest mass to 5 % over the highest."""
  return 0.5 * math.log(0.95 * low / model), 0.5 * math.log(1.05 * high / model)


def _set_robot(cfg: ManagerBasedRlEnvCfg) -> None:
  robot = get_h1_robot_cfg()
  assert robot.articulation is not None
  # Command latency of 10-35 ms, drawn at every policy step.
  robot.articulation.actuators = tuple(
    replace(actuator, delay_min_lag=2, delay_max_lag=7, delay_update_period=4)
    for actuator in robot.articulation.actuators
  )
  cfg.scene.entities = {"robot": robot}
  cfg.viewer.body_name = "torso_link"

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = H1_ACTION_SCALE


def _set_sensors(cfg: ManagerBasedRlEnvCfg) -> None:
  for sensor in cfg.scene.sensors:
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "pelvis"
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=site, entity="robot") for site in FOOT_SITES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)
  whole_robot = ContactMatch(mode="subtree", pattern="pelvis", entity="robot")
  cfg.scene.sensors += (
    ContactSensorCfg(
      name=FEET_SENSOR,
      primary=ContactMatch(
        mode="subtree", pattern=rf"^({'|'.join(FOOT_BODIES)})$", entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
      history_length=4,
    ),
    ContactSensorCfg(
      name="self_collision",
      primary=whole_robot,
      secondary=whole_robot,
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )


def _set_observations(cfg: ManagerBasedRlEnvCfg) -> None:
  """The actor gets what the robot measures: torso IMU and encoders, over 200 ms."""
  actor = cfg.observations["actor"]
  actor.history_length = 10
  del actor.terms["base_lin_vel"]
  actor.terms["projected_gravity"] = replace(
    actor.terms["projected_gravity"],
    func=mdp.projected_gravity_from_sensor,
    params={"sensor_name": "robot/imu_upvector"},
  )
  for name, bound in (
    ("base_ang_vel", 0.1),
    ("projected_gravity", 0.015),
    ("joint_vel", 1.5),
  ):
    noise = UniformNoiseCfg(n_min=-bound, n_max=bound)
    actor.terms[name] = replace(actor.terms[name], noise=noise)


def _set_commands(cfg: ManagerBasedRlEnvCfg) -> None:
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.viz.z_offset = 1.2
  twist.ranges.lin_vel_x = (-0.5, 0.8)
  twist.ranges.lin_vel_y = (-0.4, 0.4)
  twist.ranges.ang_vel_z = (-0.5, 0.5)
  twist.rel_standing_envs = 0.3
  cfg.commands["twist"] = TurnVelocityCommandCfg.from_base(
    twist, rel_turn_envs=0.3, turn_max_rate=0.5
  )
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": 0, "lin_vel_x": (-0.5, 0.8), "ang_vel_z": (-0.5, 0.5)},
    {
      "step": 5000 * STEPS_PER_ITERATION,
      "lin_vel_x": (-0.6, 1.0),
      "ang_vel_z": (-0.6, 0.6),
    },
  ]


def _set_randomization(cfg: ManagerBasedRlEnvCfg) -> None:
  def startup(func, **params) -> EventTermCfg:
    return EventTermCfg(mode="startup", func=func, params=params)

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["armature"] = startup(
    dr.joint_armature,
    asset_cfg=robot_joints(".*"),
    operation="scale",
    ranges=(0.7, 1.4),
  )
  cfg.events["joint_friction"] = startup(
    dr.joint_friction, asset_cfg=robot_joints(".*"), operation="abs", ranges=(0.0, 1.0)
  )
  for body, masses in LINK_MASSES.items():
    cfg.events[f"mass_{body.strip('._*').removesuffix('_link')}"] = startup(
      dr.pseudo_inertia,
      asset_cfg=SceneEntityCfg("robot", body_names=(body,)),
      alpha_range=_mass_alpha(*masses),
      d_range=(-0.05, 0.05),
    )
  # The centre of mass of the robot is behind the one of the model: 5.5 cm on average
  # when standing still. Moved to the end, as pseudo_inertia rewrites it.
  base_com = cfg.events.pop("base_com")
  base_com.params["asset_cfg"].body_names = ("torso_link",)
  base_com.params["ranges"] = {
    0: (-0.09, -0.02),
    1: (-0.025, 0.025),
    2: (-0.03, 0.03),
  }
  cfg.events["base_com"] = base_com
  cfg.events["imu_mounting"] = startup(
    dr.site_quat,
    asset_cfg=SceneEntityCfg("robot", site_names=("imu_in_torso",)),
    roll_range=(-0.026, 0.026),
    pitch_range=(-0.026, 0.026),
  )
  # Encoder zeros: up to 4 deg at the hip rolls of the robot, 2 deg at the other legs.
  cfg.events["encoder_bias"].params["asset_cfg"] = robot_joints(
    *ARM_JOINTS, "torso_joint"
  )
  cfg.events["encoder_bias_hip_roll"] = startup(
    dr.encoder_bias,
    asset_cfg=robot_joints(".*_hip_roll_joint"),
    bias_range=(-0.07, 0.07),
  )
  cfg.events["encoder_bias_legs"] = startup(
    dr.encoder_bias,
    asset_cfg=robot_joints(
      ".*_hip_yaw_joint", ".*_hip_pitch_joint", ".*_knee_joint", ".*_ankle_joint"
    ),
    bias_range=(-0.035, 0.035),
  )
  cfg.events["sole_stiffness"] = startup(
    events.sole_contact_stiffness, geom_names=FOOT_GEOMS, timeconst_range=(0.01, 0.02)
  )
  # No vertical pushes: they reward a stiff, bouncing stance.
  push = cfg.events["push_robot"]
  push.interval_range_s = (4.0, 8.0)
  push.params["velocity_range"].pop("z", None)


def _set_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  r = cfg.rewards
  torso = SceneEntityCfg("robot", body_names=("torso_link",))
  r["pose"].func = rewards.posture
  r["pose"].params["std_standing"] = {
    r".*(hip_pitch|knee|ankle).*": 0.15,
    r".*(hip_roll|hip_yaw|shoulder|elbow).*": 0.05,
    r"torso_joint": 0.05,
  }
  r["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.3,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.35,
    r".*ankle.*": 0.25,
    r"torso_joint": 0.2,
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.15,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.15,
  }
  r["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.2,
    r".*hip_yaw.*": 0.2,
    r".*knee.*": 0.6,
    r".*ankle.*": 0.35,
    r"torso_joint": 0.3,
    r".*shoulder_pitch.*": 0.5,
    r".*shoulder_roll.*": 0.2,
    r".*shoulder_yaw.*": 0.15,
    r".*elbow.*": 0.35,
  }
  r["upright"].params["asset_cfg"].body_names = ("torso_link",)
  r["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  r["body_ang_vel"].weight = -0.05
  r["foot_slip"].func = rewards.foot_slip
  for name in ("foot_clearance", "foot_slip"):
    r[name].params["asset_cfg"].site_names = FOOT_SITES

  # Tight kernels: with wide ones, standing still under a slow command keeps most of the
  # reward.
  r["track_linear_velocity"].params["std"] = math.sqrt(0.1)
  r["track_angular_velocity"].func = rewards.track_yaw_velocity
  r["track_angular_velocity"].params |= {
    "std": math.sqrt(0.1),
    "command_threshold": 0.1,
  }
  r["air_time"].params |= {"command_threshold": 0.1, "threshold_max": 0.4}
  r["stuck_under_command"] = RewardTermCfg(
    func=rewards.stuck_under_command,
    weight=-1.0,
    params={"sensor_name": FEET_SENSOR, "max_double_support": 0.4, **COMMAND},
  )

  r["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": "self_collision", "force_threshold": 10.0},
  )
  r["torque_above_rated"] = RewardTermCfg(
    func=rewards.torque_above_rated,
    weight=0.0,
    params={"rated_torque": H1_RATED_TORQUE, "asset_cfg": robot_joints(".*")},
  )
  r["action_acc_l2"] = RewardTermCfg(func=mdp.action_acc_l2, weight=0.0)
  r["joint_torques_l2"] = RewardTermCfg(func=mdp.joint_torques_l2, weight=0.0)
  r["arm_vel"] = RewardTermCfg(
    func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": robot_joints(*ARM_JOINTS)}
  )

  # Rest: neutral posture, balance, feet down.
  for name, joints, weight, moving_scale in (
    ("arm_posture", ARM_JOINTS, -2.0, 0.05),
    ("torso_posture", ("torso_joint",), -4.0, 0.25),
    ("leg_rest_posture", LEG_JOINTS, -5.0, 0.0),
  ):
    r[name] = RewardTermCfg(
      func=rewards.joint_deviation_l2,
      weight=weight,
      params={
        "asset_cfg": robot_joints(*joints),
        "moving_scale": moving_scale,
        **COMMAND,
      },
    )
  r["feet_air_at_rest"] = RewardTermCfg(
    func=rewards.feet_air_at_rest,
    weight=-1.0,
    params={"sensor_name": FEET_SENSOR, **COMMAND},
  )
  r["com_over_feet"] = RewardTermCfg(
    func=rewards.com_over_feet,
    weight=0.0,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "site_names": FOOT_SITES,
      "std": 0.03,
      "sensor_name": FEET_SENSOR,
      **COMMAND,
    },
  )
  r["com_still_at_rest"] = RewardTermCfg(
    func=rewards.com_still_at_rest,
    weight=0.0,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "std": 0.03,
      "sensor_name": FEET_SENSOR,
      **COMMAND,
    },
  )
  r["upright_tight"] = RewardTermCfg(
    func=mdp.upright, weight=0.0, params={"std": 0.05, "asset_cfg": torso}
  )

  # Soft landings.
  r["landing_speed"] = RewardTermCfg(
    func=rewards.feet_landing_velocity,
    weight=0.0,
    params={
      "sensor_name": FEET_SENSOR,
      "reference_speed": 0.1,
      "free_speed": 0.1,
      "max_speed": 0.5,
      "linear_slope": 2.0,
      "free_start_landings": 2,
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=FOOT_SITES, body_names=FOOT_BODIES
      ),
    },
  )
  r["foot_slap"] = RewardTermCfg(  # after landing_speed, which finds the first steps
    func=rewards.foot_slap,
    weight=0.0,
    params={
      "sensor_name": FEET_SENSOR,
      "free_speed": 0.1,
      "reference_speed": 0.1,
      "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES),
    },
  )
  r["sole_force"] = RewardTermCfg(
    func=rewards.sole_force_above,
    weight=0.0,
    params={
      "sensor_name": FEET_SENSOR,
      "free_bw": 1.5,
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  r["pelvis_vertical_speed"] = RewardTermCfg(
    func=rewards.pelvis_vertical_speed_l2,
    weight=0.0,
    params={"asset_cfg": SceneEntityCfg("robot"), "free_speed": 0.05},
  )
  schedule_weights(cfg, WALK_WEIGHTS)


def _set_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
  """Pushes and the randomization fitted on the robot come once a gait exists."""
  cfg.curriculum["push_scale"] = CurriculumTermCfg(
    func=curriculums.push_scale,
    params={
      "event_name": "push_robot",
      "stages": [
        {"step": 0, "scale": 0.0},
        {"step": 1000 * STEPS_PER_ITERATION, "scale": 0.5},
        {"step": 2000 * STEPS_PER_ITERATION, "scale": 1.0},
      ],
    },
  )
  easy = {
    "base_com": {"ranges": {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.03, 0.03)}},
    "encoder_bias_hip_roll": {"bias_range": (-0.015, 0.015)},
    "encoder_bias_legs": {"bias_range": (-0.015, 0.015)},
  }
  for name in cfg.events:
    if name.startswith("mass_"):
      easy[name] = {"alpha_range": _mass_alpha(1.0, 1.0, 1.0)}
  cfg.curriculum["dr_scale"] = CurriculumTermCfg(
    func=curriculums.dr_scale,
    params={
      "entity_name": "robot",
      "easy": easy,
      "easy_lag": (0, 4),
      "start": 3000 * STEPS_PER_ITERATION,
      "end": 6000 * STEPS_PER_ITERATION,
      "levels": 12,
    },
  )


def _set_play(cfg: ManagerBasedRlEnvCfg) -> None:
  cfg.episode_length_s = int(1e9)
  cfg.observations["actor"].enable_corruption = False
  cfg.events.pop("push_robot")
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum = {}
  cfg.events["randomize_terrain"] = EventTermCfg(
    func=mdp.randomize_terrain, mode="reset", params={}
  )
  assert cfg.scene.terrain is not None
  terrain = cfg.scene.terrain.terrain_generator
  assert terrain is not None
  terrain.curriculum = False
  terrain.num_cols = terrain.num_rows = 5
  terrain.border_width = 10.0


def unitree_h1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Walking on rough terrain."""
  cfg = make_velocity_env_cfg()
  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70
  assert cfg.scene.terrain is not None
  assert cfg.scene.terrain.terrain_generator is not None
  cfg.scene.terrain.terrain_generator.curriculum = True

  _set_robot(cfg)
  _set_sensors(cfg)
  _set_observations(cfg)
  _set_commands(cfg)
  _set_randomization(cfg)
  _set_rewards(cfg)
  _set_curriculum(cfg)
  if play:
    _set_play(cfg)
  return cfg


def unitree_h1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Walking on flat ground."""
  cfg = unitree_h1_rough_env_cfg(play=play)
  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "terrain_scan")
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.ranges.lin_vel_x = (-0.6, 1.0)
    twist.ranges.ang_vel_z = (-0.6, 0.6)
  return cfg


def unitree_h1_flat_finetune_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat with every curriculum at its last stage."""
  cfg = unitree_h1_flat_env_cfg(play=play)
  for name, term in cfg.curriculum.items():
    if term.func is mdp.reward_curriculum:
      reward = cfg.rewards[term.params["reward_name"]]
      reward.weight = term.params["stages"][-1]["weight"]
    elif name == "command_vel":
      twist = cfg.commands["twist"]
      assert isinstance(twist, UniformVelocityCommandCfg)
      last = term.params["velocity_stages"][-1]
      twist.ranges.lin_vel_x = last["lin_vel_x"]
      twist.ranges.ang_vel_z = last["ang_vel_z"]
    else:
      # The configuration already holds their last stage.
      assert name in ("push_scale", "dr_scale"), name
  cfg.curriculum = {}
  return cfg


def unitree_h1_stand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Holding the rest posture of the walking policy: on the floor, hanging from the
  gantry, lowered or lifted, and pushed."""
  cfg = unitree_h1_flat_finetune_env_cfg(play=play)
  cfg.episode_length_s = 25.0
  twist = cfg.commands["twist"]
  assert isinstance(twist, TurnVelocityCommandCfg)
  twist.ranges.lin_vel_x = (0.0, 0.0)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.rel_standing_envs = 1.0
  twist.rel_turn_envs = 0.0
  twist.rel_heading_envs = 0.0

  cfg.events["gantry"] = EventTermCfg(
    mode="step",
    func=events.gantry_rope,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
      "robot_mass": 61.0,
      "rope_length": 1.0,
      "stiffness_range": (2.7e3, 1.1e4),
      "damping_ratio_range": (0.1, 0.5),
      "attach_offset_range": (0.35, 0.6),
      "hook_xy_range": (-0.1, 0.1),
      "p_ground": 0.15,
      "p_hang": 0.2,
      "p_relift": 0.4,
      "lift_range": (0.0, 0.2),
      "hold_air_s": (0.5, 6.0),
      "speed_range": (0.03, 0.2),
      "final_support_range": (-0.5, 0.8),
      "hold_ground_s": (1.0, 6.0),
    },
  )
  if not play:
    cfg.events["push_robot"].interval_range_s = (4.0, 10.0)
    cfg.events["bumps"] = EventTermCfg(
      mode="step",
      func=mdp.apply_body_impulse,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
        "force_range": (-80.0, 80.0),
        "torque_range": (-16.0, 16.0),
        "duration_s": (0.05, 0.4),
        "cooldown_s": (2.0, 8.0),
      },
    )
  cfg.events["reset_robot_joints"].params |= {
    "position_range": (-0.15, 0.15),
    "velocity_range": (-0.5, 0.5),
  }

  r = cfg.rewards
  for name, weight in {
    "air_time": 0.0,
    "stuck_under_command": 0.0,
    "foot_clearance": 0.0,
    "foot_swing_height": 0.0,
    "leg_rest_posture": -10.0,
    "arm_posture": -10.0,
    "torso_posture": -15.0,
    "arm_vel": -2.0,
    "action_rate_l2": -0.5,
    "action_acc_l2": -0.1,
    "landing_speed": -2.0,
    "foot_slip": -1.0,
  }.items():
    r[name].weight = weight
  r["landing_speed"].params["free_start_landings"] = 0
  r["mirror_asymmetry"] = RewardTermCfg(
    func=rewards.mirror_asymmetry_l2,
    weight=-10.0,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  r["joint_vel"] = RewardTermCfg(
    func=mdp.joint_vel_l2, weight=-0.05, params={"asset_cfg": robot_joints(".*")}
  )
  # On the rope, the gantry decides whether the feet touch and how the pelvis moves.
  r["feet_air_at_rest"] = RewardTermCfg(
    func=rewards.feet_air_unsupported,
    weight=-1.0,
    params={"sensor_name": FEET_SENSOR, "max_support": 0.3},
  )
  r["pelvis_vertical_speed"].func = rewards.pelvis_vertical_speed_unsupported
  r["pelvis_vertical_speed"].params["max_support"] = 0.3
  return cfg


def unitree_h1_blind_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Slow walking over loose blocks, with the observations of Flat."""
  cfg = unitree_h1_flat_finetune_env_cfg(play=play)
  rough = unitree_h1_rough_env_cfg(play=play)
  cfg.sim.njmax = rough.sim.njmax
  cfg.sim.contact_sensor_maxmatch = rough.sim.contact_sensor_maxmatch
  cfg.sim.nconmax = rough.sim.nconmax
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = replace(BLOCKS_TERRAINS_CFG)
  cfg.scene.terrain.max_init_terrain_level = 0
  if play:
    cfg.scene.terrain.terrain_generator.num_rows = 5
    cfg.scene.terrain.terrain_generator.num_cols = 5
  else:
    bounds = rough.terminations["out_of_terrain_bounds"]
    cfg.terminations["out_of_terrain_bounds"] = bounds
    cfg.curriculum["terrain_levels"] = rough.curriculum["terrain_levels"]
    cfg.curriculum["terrain_levels"].params["promotion_fraction"] = 0.6
  cfg.events["reset_base"].params["pose_range"] |= {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (-0.3, 0.5)
  twist.ranges.lin_vel_y = (-0.3, 0.3)
  twist.ranges.ang_vel_z = (-0.5, 0.5)

  r = cfg.rewards
  r["foot_swing_height"].weight *= 4.0
  r["landing_speed"].weight *= 0.5
  r["swing_foot_lift"] = RewardTermCfg(
    func=rewards.swing_foot_lift,
    weight=3.0,
    params={
      "sensor_name": FEET_SENSOR,
      "height_sensor_name": "foot_height_scan",
      "target_height": 0.06,
      "command_name": "twist",
    },
  )
  r["command_progress"] = RewardTermCfg(
    func=rewards.command_progress, weight=1.5, params={"command_name": "twist"}
  )
  return cfg
