"""Unitree H1 constants (19 joints, no hands).

The model is Unitree's MuJoCo H1 (unitree_mujoco, BSD-3, see xmls/LICENSE) with the
long narrow foot and the IMU on the torso, as on the robot. The collision meshes are
replaced by the primitives of the MuJoCo Menagerie H1, two boxes per sole and a sphere
per ball hand.
"""

import re
from pathlib import Path

import mujoco
import numpy as np

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

H1_XML: Path = MJLAB_SRC_PATH / "asset_zoo/robots/unitree_h1/xmls/h1.xml"
assert H1_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(H1_XML))


##
# Motors. Effort limits from Unitree's URDF, gains and measured torque-speed curves from
# unitree_rl_lab: M107 for the hips, knees and torso, GO2HV for the ankles and arms.
##

# Reflected inertias [kg m^2].
ARMATURE_M107_15 = 0.063259741
ARMATURE_M107_24 = 0.160478022
# Not published for the GO2HV: the rotor of the Go1 motor through the 6:1 gear, with
# another 2:1 stage at the ankles, shoulder pitch and shoulder roll.
ARMATURE_GO2HV = 0.000111842 * 6.0**2
ARMATURE_GO2HV_2TO1 = ARMATURE_GO2HV * 2.0**2


def _torque_speed(peak: float, knee: float, zero: float) -> tuple[float, float]:
  """(saturation_effort, velocity_limit) of a curve flat at `peak` up to `knee` rad/s,
  then linear to zero at `zero` rad/s."""
  return peak * zero / (zero - knee), zero


HIP_SATURATION, HIP_MAX_SPEED = _torque_speed(200.0, 14.0, 25.6)
KNEE_SATURATION, KNEE_MAX_SPEED = _torque_speed(300.0, 8.8, 16.0)

H1_HIPS = DcMotorActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint"),
  stiffness=150.0,
  damping=2.0,
  effort_limit=200.0,
  saturation_effort=HIP_SATURATION,
  velocity_limit=HIP_MAX_SPEED,
  armature=ARMATURE_M107_15,
)
H1_TORSO = DcMotorActuatorCfg(
  target_names_expr=("torso_joint",),
  stiffness=300.0,
  damping=6.0,
  effort_limit=200.0,
  saturation_effort=HIP_SATURATION,
  velocity_limit=HIP_MAX_SPEED,
  armature=ARMATURE_M107_15,
)
H1_KNEES = DcMotorActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=200.0,
  damping=4.0,
  effort_limit=300.0,
  saturation_effort=KNEE_SATURATION,
  velocity_limit=KNEE_MAX_SPEED,
  armature=ARMATURE_M107_24,
)
# Implicit PD on the light joints: an explicit one is unstable at the 5 ms step.
H1_ANKLES = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_joint",),
  stiffness=40.0,
  damping=2.0,
  effort_limit=40.0,
  armature=ARMATURE_GO2HV_2TO1,
)
H1_SHOULDERS = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"),
  stiffness=100.0,
  damping=2.0,
  effort_limit=40.0,
  armature=ARMATURE_GO2HV_2TO1,
)
H1_ARMS = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_shoulder_yaw_joint", ".*_elbow_joint"),
  stiffness=50.0,
  damping=2.0,
  effort_limit=18.0,
  armature=ARMATURE_GO2HV,
)

H1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(H1_HIPS, H1_TORSO, H1_KNEES, H1_ANKLES, H1_SHOULDERS, H1_ARMS),
  soft_joint_pos_limit_factor=0.9,
)

# Continuous torque [N m], not published: assumed half the peak.
H1_RATED_TORQUE = {
  ".*_hip_.*_joint": 100.0,
  "torso_joint": 100.0,
  ".*_knee_joint": 150.0,
  ".*_ankle_joint": 20.0,
  ".*_shoulder_pitch_joint": 20.0,
  ".*_shoulder_roll_joint": 20.0,
  ".*_shoulder_yaw_joint": 9.0,
  ".*_elbow_joint": 9.0,
}

# As Unitree's H1 policies: 0.25 rad per unit of action, around their default pose.
H1_ACTION_SCALE: dict[str, float] = {".*": 0.25}

STAND_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 1.035),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.2,
    ".*_elbow_joint": 0.32,
  },
  joint_vel={".*": 0.0},
)

##
# Collisions.
##

_SOLES = r"^(left|right)_foot[1-2]_collision$"
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={_SOLES: 3, ".*": 1},
  priority={_SOLES: 1, ".*": 0},
  friction={_SOLES: (0.6,)},
)


def get_h1_robot_cfg() -> EntityCfg:
  """A fresh H1 robot configuration."""
  return EntityCfg(
    init_state=STAND_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=H1_ARTICULATION,
  )


##
# Hand plates: printed parts in place of the ball hands, to hold a box between the
# forearms. 70 x 100 mm face on the inner side, wedged by 2.5 deg.
##

_FOREARM_RADIUS = 0.022
_BALL_CENTRE = np.array([0.2805, 0.0, -0.0185])  # elbow link frame
_FOREARM_AXIS = np.array([0.9985, 0.0, -0.054]) / np.linalg.norm([0.9985, 0.0, -0.054])
_PLATE_ORIGIN = _BALL_CENTRE + 0.0075 * _FOREARM_AXIS
_PLATE_MASS, _BALL_MASS = 0.132, 0.080  # weighed
_WEDGE = np.radians(2.5)
_FACE_CENTRE = np.array([0.0, 0.0472, 0.0025])  # plate frame
# Thicker than the real plate: a box sinking past the middle of a thin slab is pushed out
# on the other side.
_FACE_HALF_SIZE = (0.035, 0.015, 0.05)
_FOREARM_GEOMS = (
  r"(left|right)_elbow_link_ball_hand_[13]_collision|(left|right)_plate_face_collision"
)


def _plate_quat(inward: float) -> np.ndarray:
  """Plate frame in the elbow link: z along the forearm, y towards the box."""
  y = np.array([0.0, inward, 0.0])
  y = y - _FOREARM_AXIS * (y @ _FOREARM_AXIS)
  y /= np.linalg.norm(y)
  rotation = np.stack([np.cross(y, _FOREARM_AXIS), y, _FOREARM_AXIS], 1)
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, rotation.flatten())
  return quat


def get_spec_with_plates() -> mujoco.MjSpec:
  """H1 with the hand plates and a `<side>_forearm_face` site at each face centre."""
  spec = get_spec()
  cos, sin = np.cos(_WEDGE), np.sin(_WEDGE)
  wedge_quat = (np.cos(_WEDGE / 2), np.sin(_WEDGE / 2), 0.0, 0.0)
  for side, inward in (("left", -1.0), ("right", 1.0)):
    tube = spec.geom(f"{side}_elbow_link_ball_hand_1_collision")
    tube.size = (_FOREARM_RADIUS, tube.size[1], 0)
    spec.delete(spec.geom(f"{side}_elbow_link_ball_hand_2_collision"))
    plate = spec.body(f"{side}_elbow_link_ball_hand").add_body(
      name=f"{side}_plate",
      pos=_PLATE_ORIGIN,
      quat=_plate_quat(inward),
      mass=_PLATE_MASS - _BALL_MASS,
      ipos=(0.0, 0.015, 0.0),
      inertia=(1.5e-4, 1.5e-4, 1.5e-4),
      explicitinertial=True,
    )
    plate.add_geom(
      name=f"{side}_plate_face_collision",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=_FACE_HALF_SIZE,
      pos=_FACE_CENTRE - _FACE_HALF_SIZE[1] * np.array([0.0, cos, sin]),
      quat=wedge_quat,
      rgba=(0.9, 0.6, 0.2, 1.0),
      group=2,
      mass=0,
    )
    plate.add_site(name=f"{side}_forearm_face", pos=_FACE_CENTRE, quat=wedge_quat)
  # MuJoCo takes the larger friction of the two geoms: the box sets it.
  for geom in spec.geoms:
    if re.fullmatch(_FOREARM_GEOMS, geom.name):
      geom.friction = (0.05, 0.005, 0.0001)
  return spec
