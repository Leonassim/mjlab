"""Unitree H1 (original, 19 DoF, no hands) constants.

Model: Unitree's own MuJoCo model (unitree_mujoco, BSD-3, see xmls/LICENSE), with
the current long, narrow foot (sole 0.30 x 0.03 m) and the IMU on the torso link,
where the robot's LowState IMU sits. The collision meshes are replaced by the
primitives of MuJoCo Menagerie's H1 (same kinematics), plus two boxes per sole
and a sphere for each ball hand.

Actuators, from Unitree's unitree_rl_lab (the H1 config and its measured motor
models):
- joint limits: Unitree's URDF effort and velocity limits;
- PD gains: the ones Unitree deploys its H1 RL policies with;
- torque-speed curves: Unitree's measured curves (flat up to a knee speed X1,
  then linear to zero at X2), M107 for the hips, knees and torso, the Go2 motor
  (GO2HV) for the ankles and arms;
- reflected inertias: Unitree's values for the M107 variants; the GO2HV value is
  estimated from the Go1 rotor (same motor family) and its gear.
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

H1_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_h1" / "xmls" / "h1.xml"
)
assert H1_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(H1_XML))


##
# Motors.
##

# Reflected inertias [kg*m^2] (unitree_rl_lab, UnitreeActuatorCfg_M107_15/_24).
ARMATURE_M107_15 = 0.063259741
ARMATURE_M107_24 = 0.160478022
# GO2HV: not published. The Go1 motor (same family, rotor 1.118e-4 kg*m^2, gear
# 6) gives 0.004 at the output; the ankles and shoulder pitch/roll reach 40 N*m
# with a GO2HV peak of 23.4 N*m, hence a further ~2:1 stage (x4 inertia).
GO1_ROTOR_INERTIA = 0.000111842
ARMATURE_GO2HV = GO1_ROTOR_INERTIA * 6.0**2
ARMATURE_GO2HV_2TO1 = ARMATURE_GO2HV * 2.0**2


def _knee_line(peak: float, x1: float, x2: float) -> tuple[float, float]:
  """mjlab DC motor parameters for a measured curve flat at `peak` up to x1
  [rad/s], then linear to zero at x2: (saturation_effort, velocity_limit)."""
  return peak * x2 / (x2 - x1), x2


# Hips and torso: URDF 200 N*m, 23 rad/s; M107 ratio 15 curve shape (knee at
# 14 rad/s, zero at 25.6 rad/s).
HIP_SAT, HIP_VMAX = _knee_line(200.0, 14.0, 25.6)
# Knees: URDF 300 N*m, 14 rad/s; M107 ratio 24 curve (knee 8.8, zero 16 rad/s).
KNEE_SAT, KNEE_VMAX = _knee_line(300.0, 8.8, 16.0)

H1_HIPS_TORSO = DcMotorActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint"),
  stiffness=150.0,
  damping=2.0,
  effort_limit=200.0,
  saturation_effort=HIP_SAT,
  velocity_limit=HIP_VMAX,
  armature=ARMATURE_M107_15,
)
H1_TORSO = DcMotorActuatorCfg(
  target_names_expr=("torso_joint",),
  stiffness=300.0,
  damping=6.0,
  effort_limit=200.0,
  saturation_effort=HIP_SAT,
  velocity_limit=HIP_VMAX,
  armature=ARMATURE_M107_15,
)
H1_KNEES = DcMotorActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=200.0,
  damping=4.0,
  effort_limit=300.0,
  saturation_effort=KNEE_SAT,
  velocity_limit=KNEE_VMAX,
  armature=ARMATURE_M107_24,
)
# Ankles and arms: small reflected inertias, so implicit PD (an explicit PD with
# kd 2 is unstable at the 5 ms step on such light joints).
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

# Continuous torque, for the torque_above_rated penalty: not published for these
# motors; assumed half the peak (the H1 knees are known to heat up).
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

##
# Keyframe: the pose Unitree's deploy stands the H1 in before starting a policy
# (FixStand), knees bent.
##

STAND_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.978),
  joint_pos={
    ".*_hip_pitch_joint": -0.28,
    ".*_knee_joint": 0.79,
    ".*_ankle_joint": -0.52,
    ".*_shoulder_pitch_joint": 0.2,
    ".*_elbow_joint": 0.32,
  },
  joint_vel={".*": 0.0},
)

##
# Collisions: soles condim 3 with priority, everything else condim 1 (self
# collisions included).
##

_FEET = r"^(left|right)_foot[1-2]_collision$"
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={_FEET: 3, ".*": 1},
  priority={_FEET: 1, ".*": 0},
  friction={_FEET: (0.6,)},
)

H1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(H1_HIPS_TORSO, H1_TORSO, H1_KNEES, H1_ANKLES, H1_SHOULDERS, H1_ARMS),
  soft_joint_pos_limit_factor=0.9,
)


def get_h1_robot_cfg() -> EntityCfg:
  """A fresh H1 robot configuration."""
  return EntityCfg(
    init_state=STAND_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=H1_ARTICULATION,
  )


# Action scale: a unit action is worth a quarter of the peak torque (mjlab
# convention).
H1_ACTION_SCALE: dict[str, float] = {}
for _a in (H1_HIPS_TORSO, H1_TORSO, H1_KNEES, H1_ANKLES, H1_SHOULDERS, H1_ARMS):
  assert _a.effort_limit is not None
  for _n in _a.target_names_expr:
    H1_ACTION_SCALE[_n] = 0.25 * _a.effort_limit / _a.stiffness
