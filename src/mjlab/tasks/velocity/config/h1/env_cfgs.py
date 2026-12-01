"""Unitree H1 velocity environment configurations.

The G1 recipe, with what a heavy robot needs to walk gently and safely:
- a deployable actor: torso IMU (angular velocity, gravity) and joint encoders,
  with a 200 ms history, no base linear velocity;
- soft landings: foot speed at touchdown (foot centre and sole corners, for heel
  strikes), forefoot slaps, sole load, body vertical speed;
- time above the continuous torque;
- a still, neutral stance at rest (no stepping in place, no twist), turning in
  place and slow starts from rest;
- motion penalties and pushes ramped in once a gait exists (a frozen robot
  pays none of them, so at full weight from the start standing still wins);
- model randomization: reflected inertias, link inertias, PD gains, torque
  limits, joint friction, IMU mounting, sole contact stiffness, command latency.
"""

import math
from dataclasses import replace

from mjlab.asset_zoo.robots import H1_ACTION_SCALE, get_h1_robot_cfg
from mjlab.asset_zoo.robots.unitree_h1.h1_constants import H1_RATED_TORQUE
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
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
from mjlab.tasks.velocity.config.h1 import curriculums as h1_curriculums
from mjlab.tasks.velocity.config.h1 import events as h1_events
from mjlab.tasks.velocity.config.h1 import rewards as h1_rewards
from mjlab.tasks.velocity.config.h1.commands import TurnVelocityCommandCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

_SITE_NAMES = ("left_foot", "right_foot")
_FOOT_BODIES = ("left_ankle_link", "right_ankle_link")
_FOOT_GEOMS = tuple(
  f"{side}_foot{i}_collision" for side in ("left", "right") for i in (1, 2)
)
FOOT_SLAP_WEIGHT = 0.1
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


def unitree_h1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Unitree H1 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  robot_cfg = get_h1_robot_cfg()
  # Command latency 10-35 ms (policy -> DDS -> motor drivers), resampled every
  # policy step. On the robot the joints follow their targets 12-16 ms later
  # than in the 10 ms deploy replica.
  assert robot_cfg.articulation is not None
  robot_cfg.articulation.actuators = tuple(
    replace(a, delay_min_lag=2, delay_max_lag=7, delay_update_period=4)
    for a in robot_cfg.articulation.actuators
  )
  cfg.scene.entities = {"robot": robot_cfg}

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "pelvis"
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in _SITE_NAMES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

  # Slots in (left, right) order, like _SITE_NAMES.
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree", pattern=r"^(left_ankle_link|right_ankle_link)$", entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
    # Substep forces over the policy step, for the 20 ms sole load.
    history_length=4,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg, self_collision_cfg)

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  # Actor: what the robot measures. No base linear velocity (critic only); the
  # gravity in the torso IMU frame, like the gyroscope; 10 policy steps of
  # history (200 ms) per term, oldest first. 1 s (50 steps, 3300 inputs) did not
  # learn to walk from scratch: still shuffling with 6x more falls at 5600 iterations.
  del cfg.observations["actor"].terms["base_lin_vel"]
  actor_terms = cfg.observations["actor"].terms
  cfg.observations["actor"].history_length = 10
  actor_terms["projected_gravity"] = replace(
    actor_terms["projected_gravity"],
    func=envs_mdp.projected_gravity_from_sensor,
    params={"sensor_name": "robot/imu_upvector"},
  )

  # Sensor noise. Gravity close to the robot's (IMU filter 0.01-0.05 deg, with
  # margin): the default (+-0.05, std 1.7 deg) buries a slow lean of 1-2 deg/s.
  # Joint velocities keep the default +-1.5 rad/s and the gyro half of it
  # (+-0.1 rad/s): trained at the robot's levels (+-0.3, +-0.05), r5 and s6
  # used joint velocities 5x and the gyro 2x more than f3 and s1, and on the
  # robot their targets jittered with 14-16 Hz joint vibration at rest.
  for name, half_width in (
    ("base_ang_vel", 0.1),
    ("projected_gravity", 0.015),
    ("joint_vel", 1.5),
  ):
    actor_terms[name] = replace(
      actor_terms[name], noise=Unoise(n_min=-half_width, n_max=half_width)
    )

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = H1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  # Walking first, faster commands after 5000 iterations; the robot runs at
  # most 0.5 m/s forward, 0.3 m/s back and sideways, 0.5 rad/s.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.2
  twist_cmd.ranges.lin_vel_x = (-0.5, 0.8)
  twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
  twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": 0, "lin_vel_x": (-0.5, 0.8), "ang_vel_z": (-0.5, 0.5)},
    {"step": 5000 * _IT, "lin_vel_x": (-0.6, 1.0), "ang_vel_z": (-0.6, 0.6)},
  ]

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = _FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
  # Torso CoM x from the robot runs of 2026-11-30 (r5, s6, f3 standing still
  # on the floor, 10 windows): the ankle pitch torques balance the gravity
  # moment of everything above the ankles, fitted with the 2025-12 masses and
  # with the lab masses alike: -3 to -8 cm, mean -5.5 cm (the method gives
  # -0.1 cm on the replica, truth 0). The CoM is behind the model's, not ahead:
  # r5, trained at +4 to +10 cm, barely walked forward on the robot (12 % of
  # the command, backward 97 %), as the replica does at -6 to -8 cm. Range
  # -9 to -2 cm.
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.09, -0.02),
    1: (-0.025, 0.025),
    2: (-0.03, 0.03),
  }

  # Model uncertainty. Reflected inertias: Unitree's values for the M107, an
  # estimate for the Go2 motors, hence a wide range.
  cfg.events["armature"] = EventTermCfg(
    mode="startup",
    func=dr.joint_armature,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "scale",
      "ranges": (0.7, 1.4),
    },
  )
  # Link masses between two references for the real robot, +-5 %: the
  # 2025-12 unitree_ros URDF (59.3 kg) and a lab URDF matching the robot's
  # total mass (62.6 kg: pelvis 10.0, torso 21.5, hip pitch 5.5, ankle 0.474,
  # elbow 0.723 kg, the rest as this model). This model is Unitree's MuJoCo H1
  # (51.7 kg), same CoMs in all three. Per link, mass and inertia scaled
  # together (pseudo-inertia alpha, scale e^(2 alpha)); ratios to this model.
  # pseudo_inertia starts from the default model: one event per body.
  for name, bodies, ratios in (
    ("mass_pelvis", ("pelvis",), (5.983 / 5.390, 10.0 / 5.390)),
    ("mass_torso", ("torso_link",), (1.0, 21.5 / 17.789)),
    ("mass_hip_yaw", (".*_hip_yaw_link",), (1.0, 2.965 / 2.244)),
    ("mass_hip_roll", (".*_hip_roll_link",), (1.0, 2.715 / 2.232)),
    ("mass_hip_pitch", (".*_hip_pitch_link",), (4.953 / 4.152, 5.5 / 4.152)),
    ("mass_knee", (".*_knee_link",), (1.0, 2.824 / 1.721)),
    ("mass_ankle", (".*_ankle_link",), (0.474 / 0.552, 0.725 / 0.552)),
    ("mass_shoulder_pitch", (".*_shoulder_pitch_link",), (1.0, 1.142 / 1.033)),
    ("mass_shoulder_roll", (".*_shoulder_roll_link",), (1.0, 0.852 / 0.793)),
    ("mass_shoulder_yaw", (".*_shoulder_yaw_link",), (1.0, 0.862 / 0.839)),
    ("mass_elbow", (".*_elbow_.*",), (0.723 / 0.669, 0.745 / 0.669)),
  ):
    cfg.events[name] = EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=bodies),
        "alpha_range": (
          0.5 * math.log(0.95 * ratios[0]),
          0.5 * math.log(1.05 * ratios[1]),
        ),
        "d_range": (-0.05, 0.05),
      },
    )
  # pseudo_inertia rewrites the CoM from the default model: the torso CoM shift
  # must come after the torso mass (it was lost since the per-link masses).
  cfg.events["base_com"] = cfg.events.pop("base_com")
  # Pushes every 4-8 s, horizontal and rotational only (vertical kicks every
  # second reward a stiff, bouncing stance).
  push = cfg.events["push_robot"]
  push.interval_range_s = (4.0, 8.0)
  push.params["velocity_range"].pop("z", None)
  # IMU mounting error: up to 1.5 deg (gyro and gravity both rotate with it);
  # the robot logs give about 1 deg. Wider, a tilt of a few degrees means little
  # to the policy and it lets the robot drift before reacting.
  cfg.events["imu_mounting"] = EventTermCfg(
    mode="startup",
    func=dr.site_quat,
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=("imu_in_torso",)),
      "roll_range": (-0.026, 0.026),
      "pitch_range": (-0.026, 0.026),
    },
  )
  # Encoder calibration errors. Standing still on a flat floor, the robot
  # reads its hip rolls 2-4 deg off the pose in mirror (left negative, right
  # positive) while the policy targets the pose and the PD pushes 9-15 N*m
  # without moving them, and its soles 2-3 deg toes down from the leg pitch
  # chain: up to 4 deg on the hip rolls, 2 deg on the other leg joints, the
  # default 0.86 deg elsewhere. One event per group (the bias is set, not added).
  cfg.events["encoder_bias"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=(".*_shoulder_.*", ".*_elbow_.*", "torso_joint")
  )
  cfg.events["encoder_bias_hip_roll"] = EventTermCfg(
    mode="startup",
    func=dr.encoder_bias,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_roll_joint",)),
      "bias_range": (-0.07, 0.07),
    },
  )
  cfg.events["encoder_bias_legs"] = EventTermCfg(
    mode="startup",
    func=dr.encoder_bias,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=(
          ".*_hip_yaw_joint",
          ".*_hip_pitch_joint",
          ".*_knee_joint",
          ".*_ankle_joint",
        ),
      ),
      "bias_range": (-0.035, 0.035),
    },
  )
  # Gear friction, not published: 0 to 1 N*m on every joint.
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "abs",
      "ranges": (0.0, 1.0),
    },
  )
  # Floor stiffness under the soles: solref time constant 10-20 ms.
  cfg.events["sole_stiffness"] = EventTermCfg(
    mode="startup",
    func=h1_events.sole_contact_stiffness,
    params={"geom_names": _FOOT_GEOMS, "timeconst_range": (0.01, 0.02)},
  )

  # Posture tolerances (H1: one ankle joint, single-yaw torso, no wrists).
  cfg.rewards["pose"].params["std_standing"] = {
    r".*(hip_pitch|knee|ankle).*": 0.15,
    r".*(hip_roll|hip_yaw|shoulder|elbow).*": 0.05,
    r"torso_joint": 0.05,
  }
  cfg.rewards["pose"].params["std_walking"] = {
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
  cfg.rewards["pose"].params["std_running"] = {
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

  cfg.rewards["upright"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = _SITE_NAMES

  # Tight tracking tolerances: with wide ones, standing still under a slow
  # command keeps most of the tracking reward (dead band at slow commands).
  cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)
  cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.1)

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  # Joint torques scale with the mass (G1 -2e-5 at 35 kg): light while the gait
  # forms, 4x once established (curriculum below).
  cfg.rewards["joint_torques_l2"].weight = -2.5e-6
  # Swing bonus for the first steps, only under a non-zero command.
  cfg.rewards["air_time"].weight = 1.0
  cfg.rewards["air_time"].params["command_threshold"] = 0.1
  cfg.rewards["air_time"].params["threshold_max"] = 0.4

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )
  # Neutral stance at rest: squared deviations (the posture kernel gives up far
  # from the default), relaxed under a command.
  arm_joints = (".*_shoulder_.*", ".*_elbow_.*")
  for name, joints, weight, moving_scale in (
    ("arm_posture", arm_joints, -2.0, 0.05),
    ("torso_posture", ("torso_joint",), -4.0, 0.25),
    (
      "leg_rest_posture",
      (".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_joint"),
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
        "command_threshold": 0.1,
        "moving_scale": moving_scale,
      },
    )
  cfg.rewards["arm_vel"] = RewardTermCfg(
    func=envs_mdp.joint_vel_l2,
    weight=-0.02,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=arm_joints)},
  )
  # Standing practice (30% zero commands) and turning in place (30%).
  twist_cmd.rel_standing_envs = 0.3
  cfg.commands["twist"] = TurnVelocityCommandCfg.from_base(
    twist_cmd, rel_turn_envs=0.3, turn_max_rate=0.5
  )

  cfg.rewards["action_acc_l2"].weight = -0.03

  # No gait clock: tracking, the swing bonus and regularization. Under a
  # command only the yaw rate is tracked (a gait rocks the pelvis); at rest the
  # roll and pitch rates count too.
  ang = cfg.rewards["track_angular_velocity"]
  ang.func = h1_rewards.track_yaw_velocity
  ang.params["command_threshold"] = 0.1
  for name in (
    "angular_momentum",
    "foot_clearance",
    "foot_swing_height",
    "arm_vel",
  ):
    w = cfg.rewards[name].weight
    _ramp(cfg, name, [(0, 0.0), (1500, 0.5 * w), (3000, w)])
  # Smoother targets once the gait is established: the robot runs showed a
  # 6-12 Hz oscillation of the walking policy's targets (knee about 1.2 deg
  # RMS); 3x the usual weights at the end.
  for name in ("action_rate_l2", "action_acc_l2"):
    w = cfg.rewards[name].weight
    _ramp(cfg, name, [(0, 0.0), (1500, 0.5 * w), (3000, w), (6000, 3.0 * w)])

  # Stand still at zero or tiny commands.
  cfg.rewards["feet_air_at_rest"] = RewardTermCfg(
    func=h1_rewards.feet_air_at_rest,
    weight=-1.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )
  # Balance at rest. On the robot the policy stood with the centre of mass
  # ahead of the feet (ankles at 70 % of their limit), let the torso lean and
  # drift slowly forward at zero command, then stepped or fell. Rewarded while
  # standing on both feet: the centre of mass over the middle of the feet, the
  # centre of mass not moving, and the torso upright within a degree (the base
  # "upright" kernel, std^2 0.2, is nearly flat below 10 deg: 0.96 at 5 deg;
  # this one is 0.89 at 1 deg, 0.34 at 3 deg). From 2000 iterations, when the
  # robot can stand.
  rest_gate = {
    "sensor_name": feet_ground_cfg.name,
    "command_name": "twist",
    "command_threshold": 0.1,
  }
  cfg.rewards["com_over_feet"] = RewardTermCfg(
    func=h1_rewards.com_over_feet,
    weight=0.0,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "site_names": _SITE_NAMES,
      "std": 0.03,
      **rest_gate,
    },
  )
  cfg.rewards["com_still_at_rest"] = RewardTermCfg(
    func=h1_rewards.com_still_at_rest,
    weight=0.0,
    params={"asset_cfg": SceneEntityCfg("robot"), "std": 0.03, **rest_gate},
  )
  cfg.rewards["upright_tight"] = RewardTermCfg(
    func=mdp.upright,
    weight=0.0,
    params={
      "std": 0.05,
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
    },
  )
  for name in ("com_over_feet", "com_still_at_rest", "upright_tight"):
    _ramp(cfg, name, [(0, 0.0), (3000, 0.5), (5000, 1.0)])
  # Soft touchdowns: free up to 0.1 m/s, quadratic to 0.5 m/s, then linear; the
  # first 2 touchdowns after standing still are free (slow starts).
  cfg.rewards["landing_speed"] = RewardTermCfg(
    func=h1_rewards.feet_landing_velocity,
    weight=0.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "reference_speed": 0.1,
      "free_speed": 0.1,
      "max_speed": 0.5,
      "linear_slope": 2.0,
      "free_start_landings": 2,
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=_SITE_NAMES, body_names=_FOOT_BODIES
      ),
    },
  )
  cfg.rewards["foot_slap"] = RewardTermCfg(
    func=h1_rewards.foot_slap,
    weight=0.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "free_speed": 0.1,
      "reference_speed": 0.1,
      "asset_cfg": SceneEntityCfg("robot", body_names=_FOOT_BODIES),
    },
  )
  cfg.rewards["stuck_under_command"] = RewardTermCfg(
    func=h1_rewards.stuck_under_command,
    weight=-1.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "command_name": "twist",
      "command_threshold": 0.1,
      "max_double_support": 0.4,
    },
  )
  cfg.rewards["sole_force"] = RewardTermCfg(
    func=h1_rewards.sole_force_above,
    weight=0.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "free_bw": 1.5,
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  cfg.rewards["pelvis_vertical_speed"] = RewardTermCfg(
    func=h1_rewards.pelvis_vertical_speed_l2,
    weight=0.0,
    params={"asset_cfg": SceneEntityCfg("robot"), "free_speed": 0.05},
  )
  cfg.rewards["torque_above_rated"] = RewardTermCfg(
    func=h1_rewards.torque_above_rated,
    weight=-0.2,
    params={
      "rated_torque": H1_RATED_TORQUE,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
    },
  )

  _ramp(cfg, "landing_speed", [(0, 0.0), (1500, -0.1), (2000, -0.5)])
  _ramp(cfg, "pelvis_vertical_speed", [(0, 0.0), (2000, -10.0), (4000, -20.0)])
  _ramp(
    cfg,
    "foot_slap",
    [(0, 0.0), (2000, -FOOT_SLAP_WEIGHT / 2), (4000, -FOOT_SLAP_WEIGHT)],
  )
  _ramp(cfg, "air_time", [(0, 1.0), (4000, 0.7)])
  _ramp(cfg, "sole_force", [(0, 0.0), (3000, -10.0)])
  _ramp(cfg, "torque_above_rated", [(0, -0.2), (3000, -1.0)])
  _ramp(cfg, "joint_torques_l2", [(0, -2.5e-6), (6000, -1.0e-5)])
  # Pushes once a gait exists: from the start they teach a rigid stance.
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
  # The robot's own randomization once a gait exists (3000-6000 iterations);
  # before, the ranges of the run that learned to walk (h1_r2): torso CoM
  # +-2.5 cm, link masses of this model +-5 %, encoder errors 0.86 deg, latency
  # 0-20 ms.
  easy_mass = (0.5 * math.log(0.95), 0.5 * math.log(1.05))
  easy = {
    "base_com": {"ranges": {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.03, 0.03)}},
    "encoder_bias_hip_roll": {"bias_range": (-0.015, 0.015)},
    "encoder_bias_legs": {"bias_range": (-0.015, 0.015)},
    **{
      name: {"alpha_range": easy_mass}
      for name in cfg.events
      if name.startswith("mass_")
    },
  }
  cfg.curriculum["dr_scale"] = CurriculumTermCfg(
    func=h1_curriculums.dr_scale,
    params={
      "entity_name": "robot",
      "easy": easy,
      "easy_lag": (0, 4),
      "start": 3000 * _IT,
      "end": 6000 * _IT,
      "levels": 12,
    },
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_h1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Unitree H1 flat terrain velocity configuration."""
  cfg = unitree_h1_rough_env_cfg(play=play)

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

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.6, 1.0)
    twist_cmd.ranges.ang_vel_z = (-0.6, 0.6)

  return cfg


def unitree_h1_flat_finetune_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat task with every curriculum at its final stage, to resume a trained
  policy (mjlab restores the step counter on resume, so the stages are past)."""
  cfg = unitree_h1_flat_env_cfg(play=play)
  for name, term in list(cfg.curriculum.items()):
    params = term.params
    if "weight_stages" in params:
      cfg.rewards[params["reward_name"]].weight = params["weight_stages"][-1]["weight"]
    elif "velocity_stages" in params:
      twist_cmd = cfg.commands["twist"]
      assert isinstance(twist_cmd, UniformVelocityCommandCfg)
      last = params["velocity_stages"][-1]
      for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        if key in last:
          setattr(twist_cmd.ranges, key, last[key])
    elif name == "push_scale":
      assert params["stages"][-1]["scale"] == 1.0
    elif name == "dr_scale":
      pass  # the events keep the robot's ranges of their configs
    else:
      raise ValueError(f"unhandled curriculum {name}")
    del cfg.curriculum[name]
  return cfg


def unitree_h1_blind_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Blind walking over loose blocks, resumed from a Flat policy (finetune).

  Same observations as Flat for actor and critic (no height scan), so a Flat
  checkpoint resumes as is. Terrain: blocks of 30-60 cm on flat ground, some
  tilted, height and count growing with the terrain level (terrains.py).
  """
  from .terrains import BLOCKS_TERRAINS_CFG

  cfg = unitree_h1_flat_finetune_env_cfg(play=play)
  rough = unitree_h1_rough_env_cfg(play=play)
  cfg.sim.njmax = rough.sim.njmax
  # ccd_iterations stays at Flat's 50: the rough task's 500 sizes the convex
  # collision buffers to 3.4 GB at 4096 envs. Blocks are boxes, 50 is enough.
  cfg.sim.contact_sensor_maxmatch = rough.sim.contact_sensor_maxmatch
  cfg.sim.nconmax = rough.sim.nconmax
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = replace(BLOCKS_TERRAINS_CFG)
  # Everyone starts on the easiest level: started on levels 0-5 (h1_b1 sparse/
  # dense runs) the policy fell, then learned to barely walk (14-55 % of the
  # commanded distance even on flat tiles) and never got promoted.
  cfg.scene.terrain.max_init_terrain_level = 0
  if play:
    cfg.scene.terrain.terrain_generator = replace(
      BLOCKS_TERRAINS_CFG, num_rows=5, num_cols=5
    )
  for name in ("out_of_terrain_bounds",):
    if name in rough.terminations:
      cfg.terminations[name] = rough.terminations[name]
  if "terrain_levels" in rough.curriculum:
    cfg.curriculum["terrain_levels"] = rough.curriculum["terrain_levels"]
    # Promote at 60 % of the commanded distance (80 % by default): f6 itself
    # walks 66-84 % of it on flat tiles, so at 80 % h1_b1 hovered at level 0.5.
    cfg.curriculum["terrain_levels"].params["promotion_fraction"] = 0.6
  # Lift the feet: h1_b1 swung them 1.2 cm high (f6 1.9 cm) into 5-18 cm blocks.
  cfg.rewards["foot_swing_height"].weight *= 4.0
  # Spawn within the 0.6 m free square at the tile centre (not +-0.5 m, which
  # would put the feet on or against a block).
  cfg.events["reset_base"].params["pose_range"]["x"] = (-0.1, 0.1)
  cfg.events["reset_base"].params["pose_range"]["y"] = (-0.1, 0.1)
  return cfg


def unitree_h1_stand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Standing task: hold the walking policy's standing pose, wherever the robot
  is: hanging from the gantry, being lowered onto the floor or raised off it,
  standing on its own, pushed.

  Same observations and actions as the walking policy (the command is always
  zero), resumed from a walking policy: the standing pose is the one the
  walking policy holds at rest, so switching between both on the floor at zero
  command is seamless. A joint PD alone cannot hold the H1 upright on the floor
  (the series compliance of hips, knees and ankles is far below the robot's
  gravity stiffness m g h); this policy balances like the walking one.
  """
  cfg = unitree_h1_flat_finetune_env_cfg(play=play)
  for name in list(cfg.curriculum):
    del cfg.curriculum[name]
  # The pose held hard.
  cfg.rewards["leg_rest_posture"].weight = -10.0
  cfg.rewards["arm_posture"].weight = -10.0
  cfg.rewards["torso_posture"].weight = -15.0
  # Left/right symmetric pose (s6 held its arms 10-14 deg and its legs 5 deg
  # asymmetric): -10, 0.1 rad of asymmetry on one pair costs 0.1 per second.
  cfg.rewards["mirror_asymmetry"] = RewardTermCfg(
    func=h1_rewards.mirror_asymmetry_l2,
    weight=-10.0,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.episode_length_s = 25.0

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, TurnVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (0.0, 0.0)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (0.0, 0.0)
  twist_cmd.rel_standing_envs = 1.0
  twist_cmd.rel_turn_envs = 0.0
  twist_cmd.rel_heading_envs = 0.0

  # The gantry (events.gantry_rope). Rope 1 m, stretch 5-19 cm under the full
  # weight (k 2.7e3-1.1e4 N/m for the H1, about 59-63 kg), harness 0.35-0.6 m above the
  # torso origin (shoulders). The force is updated at 50 Hz (event step).
  cfg.events["gantry"] = EventTermCfg(
    mode="step",
    func=h1_events.gantry_rope,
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
  # Disturbances, hanging and standing, with calm windows between them (so the
  # policy also learns to be still): velocity kicks every 4-10 s and force bumps
  # on the pelvis (up to 80 N per axis for 0.05-0.4 s) 2-8 s apart.
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (4.0, 10.0)
  cfg.events["bumps"] = EventTermCfg(
    mode="step",
    func=envs_mdp.apply_body_impulse,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
      "force_range": (-80.0, 80.0),
      "torque_range": (-16.0, 16.0),
      "duration_s": (0.05, 0.4),
      "cooldown_s": (2.0, 8.0),
    },
  )
  # Started anywhere near the pose: on the robot the controller first ramps the
  # joints to it with the PD; +-0.15 rad covers the ramp's end and the legs
  # swinging on the rope.
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.15, 0.15)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.5, 0.5)

  # Walking terms off.
  for name in (
    "air_time",
    "stuck_under_command",
    "foot_clearance",
    "foot_swing_height",
  ):
    cfg.rewards[name].weight = 0.0
  # Feet down and no vertical bounce only when the robot carries itself: on the
  # rope the gantry decides both.
  cfg.rewards["feet_air_at_rest"] = RewardTermCfg(
    func=h1_rewards.feet_air_unsupported,
    weight=-1.0,
    params={"sensor_name": "feet_ground_contact", "max_support": 0.3},
  )
  cfg.rewards["pelvis_vertical_speed"] = RewardTermCfg(
    func=h1_rewards.pelvis_vertical_speed_unsupported,
    weight=-20.0,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "free_speed": 0.05,
      "max_support": 0.3,
    },
  )
  # Stillness: no joint motion beyond what holding the pose takes, and smooth
  # targets.
  cfg.rewards["joint_vel"] = RewardTermCfg(
    func=envs_mdp.joint_vel_l2,
    weight=-0.05,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
  )
  cfg.rewards["arm_vel"].weight = -2.0
  cfg.rewards["action_rate_l2"].weight = -0.5
  cfg.rewards["action_acc_l2"].weight = -0.1
  # Push recovery: soft steps. Every touchdown counts here (walking exempts the
  # first two after standing still, which are exactly the recovery steps).
  cfg.rewards["landing_speed"].weight = -2.0
  cfg.rewards["landing_speed"].params["free_start_landings"] = 0
  cfg.rewards["foot_slip"].weight = -1.0

  if play:
    cfg.events.pop("bumps", None)
  return cfg
