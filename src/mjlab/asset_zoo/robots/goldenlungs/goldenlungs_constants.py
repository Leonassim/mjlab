"""GoldenLungs V2 (mini humanoid, 23 DOF, ~0.45 m, ~2 kg) constants.

Models: the walking-simulation MJCFs generated from the CAD of
github.com/bastien-muraccioli/goldenlungs2-configTest (commit 495098e,
`build*_sf_petg/mjcf/robot_sim.xml`: PETG brackets, small 70 x 50 mm feet), one
per hip layout. The joint names are the same in every layout:

- raf: conventional hip, rotation -> abduction -> flexion ("cross hip", main
  design);
- khrx: KHR-3HV-style thigh, RAF's crossing roll and pitch axes;
- khr: KHR-3HV stack (roll servo upright);
- arf: abduction -> rotation -> flexion (Poppy hip), rotation servo backward;
- arf_out: the same, rotation servo outward;
- far: Unitree-H2-style, flexion axis tilted 45 deg -> abduction -> rotation.

Only the 4 sole pads of each foot collide (with the floor and with each other);
the CAD meshes are visual. The MJCF's torque motors are replaced by the
actuators below, one per joint, sized from the servo behind it (the MJCF's
ctrlrange is that servo's stall torque at the loaded battery voltage).

Servo model (goldenlungs `servo_model.py`): a Feetech bus servo is a DC motor
behind its internal position PID,
    tau = tau_stall * (clip(kp_u * error, -1, 1) - w / w0),
i.e. a PD whose damping is the back-EMF tau_stall / w0 (0.62 N*m*s/rad for the
STS3215 and STS3250), clipped to the linear torque-speed curve: exactly
mjlab's DcMotorActuator with damping = tau_stall / w0. The stiffness kp_u *
tau_stall is the servo's P register; it is GOLDENLUNGS_KP_PER_STALL times the
stall torque per radian here (the CAD repo guesses 14, full duty at 4 deg of
error; the robot holds a crouch from about 1.5, see the PD study). The gear
backlash is a dead band on the position error (backlash_actuator.py).
"""

import math
import re
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.asset_zoo.robots.goldenlungs.backlash_actuator import (
  BacklashDcMotorActuatorCfg,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

GOLDENLUNGS_XML_DIR: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "goldenlungs" / "xmls"
)
GOLDENLUNGS_LAYOUTS: tuple[str, ...] = ("raf", "khrx", "khr", "arf", "arf_out", "far")


def goldenlungs_xml(layout: str) -> Path:
  if layout not in GOLDENLUNGS_LAYOUTS:
    raise ValueError(f"Unknown hip layout {layout!r}: {GOLDENLUNGS_LAYOUTS}")
  return GOLDENLUNGS_XML_DIR / layout / "robot_sim.xml"


##
# Servos (datasheets; 12 V parts on the 3S battery, 10.5 V loaded; the STS3032
# on its own 6 V rail). Stall torque in N*m, no-load speed in rad/s, rated
# (continuous) torque in N*m, all at the supply voltage.
##

_RPM = 2.0 * math.pi / 60.0
_KGFCM = 0.0980665
_V_BATTERY = 10.5


class _Servo:
  def __init__(self, stall_kgfcm, rated_kgfcm, no_load_rpm, v_nom, v_supply):
    s = v_supply / v_nom
    self.stall = stall_kgfcm * _KGFCM * s
    self.rated = rated_kgfcm * _KGFCM * s
    self.w0 = no_load_rpm * _RPM * s


SERVOS: dict[str, _Servo] = {
  "STS3215": _Servo(30.0, 10.0, 45.0, 12.0, _V_BATTERY),
  "STS3250": _Servo(50.0, 16.0, 75.0, 12.0, _V_BATTERY),
  "STS3032": _Servo(4.5, 1.5, 111.0, 6.0, 6.0),
}

# Servo P gain as a multiple of the stall torque per radian (1/rad).
GOLDENLUNGS_KP_PER_STALL = 3.0
# Reflected rotor inertia per joint, kg*m^2 (the CAD repo's guess, every servo).
GOLDENLUNGS_ARMATURE = 0.005
# Gear backlash, full width at the output [rad]: the datasheet's <= 0.5 deg (the
# CAD repo's gait tests use it). One user measured ~1 deg on an STS3215; the task
# randomizes it over GOLDENLUNGS_BACKLASH_RANGE.
GOLDENLUNGS_BACKLASH = math.radians(0.5)
GOLDENLUNGS_BACKLASH_RANGE = (0.0, math.radians(1.0))


def _servo_from_stall(stall_nm: float) -> str:
  return min(SERVOS, key=lambda name: abs(SERVOS[name].stall - stall_nm))


def joint_servos(layout: str) -> dict[str, str]:
  """Joint name -> servo model, from the MJCF motors' ctrlrange (stall torque)."""
  spec = mujoco.MjSpec.from_file(str(goldenlungs_xml(layout)))
  return {a.target: _servo_from_stall(a.ctrlrange[1]) for a in spec.actuators}


def _actuators(layout: str) -> tuple[BacklashDcMotorActuatorCfg, ...]:
  by_servo: dict[str, list[str]] = {}
  for joint, servo in joint_servos(layout).items():
    by_servo.setdefault(servo, []).append(joint)
  return tuple(
    BacklashDcMotorActuatorCfg(
      target_names_expr=tuple(f"^{re.escape(j)}$" for j in joints),
      stiffness=GOLDENLUNGS_KP_PER_STALL * SERVOS[servo].stall,
      damping=SERVOS[servo].stall / SERVOS[servo].w0,
      effort_limit=SERVOS[servo].stall,
      saturation_effort=SERVOS[servo].stall,
      velocity_limit=SERVOS[servo].w0,
      armature=GOLDENLUNGS_ARMATURE,
      backlash=GOLDENLUNGS_BACKLASH,
    )
    for servo, joints in sorted(by_servo.items())
  )


def rated_torque(layout: str) -> dict[str, float]:
  """Continuous torque per joint (regex -> N*m), for torque_above_rated."""
  return {f"^{re.escape(j)}$": SERVOS[s].rated for j, s in joint_servos(layout).items()}


##
# Spec.
##


def get_spec(layout: str) -> mujoco.MjSpec:
  """The layout's MJCF without its floor, lights and torque motors, with an IMU
  in the pelvis (where the robot carries it) and the sensors mjlab's velocity
  task reads."""
  spec = mujoco.MjSpec.from_file(str(goldenlungs_xml(layout)))
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  for geom in list(spec.worldbody.geoms):
    spec.delete(geom)
  for light in list(spec.worldbody.lights):
    spec.delete(light)
  spec.option.timestep = 0.005
  for name, sensor_type in (
    ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
    ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
    ("imu_lin_acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER),
  ):
    spec.add_sensor(
      name=name, type=sensor_type, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu"
    )
  spec.add_sensor(
    name="imu_upvector",
    type=mujoco.mjtSensor.mjSENS_FRAMEZAXIS,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="world",
    reftype=mujoco.mjtObj.mjOBJ_SITE,
    refname="imu",
  )
  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="pelvis",
  )
  return spec


##
# Default pose: legs almost straight (knee 0.2 rad, hip and ankle pitch -0.1
# rad keep the sole flat with parallel pitch axes), arms slightly open.
##

GOLDENLUNGS_KNEE_DEFAULT = 0.2
DEFAULT_JOINT_POS: dict[str, float] = {
  r".*_hip_flexion": -0.5 * GOLDENLUNGS_KNEE_DEFAULT,
  r".*_knee": GOLDENLUNGS_KNEE_DEFAULT,
  r".*_ankle_pitch": -0.5 * GOLDENLUNGS_KNEE_DEFAULT,
  r".*_shoulder_roll": 0.15,
  r".*_elbow": 0.3,
}


def _standing_height(layout: str) -> float:
  """Pelvis height with the sole pads on the floor in the default pose."""
  model = get_spec(layout).compile()
  data = mujoco.MjData(model)
  for j in range(model.njnt):
    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
      continue
    name = model.joint(j).name
    for pattern, value in DEFAULT_JOINT_POS.items():
      if re.fullmatch(pattern, name):
        data.qpos[model.jnt_qposadr[j]] = value
        break
  mujoco.mj_kinematics(model, data)
  lowest = math.inf
  for g in range(model.ngeom):
    if re.fullmatch(_PADS, model.geom(g).name):
      corner_z = data.geom_xpos[g][2] - model.geom_size[g][2]
      lowest = min(lowest, corner_z)
  return float(data.qpos[2] - lowest)


##
# Collisions: the sole pads only (condim 3, priority over the floor).
##

_PADS = r"^[lr]_foot_pad[0-3]$"
FOOT_PAD_COLLISION = CollisionCfg(
  geom_names_expr=(_PADS,),
  contype=1,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.8,),
)


def get_goldenlungs_robot_cfg(layout: str = "raf") -> EntityCfg:
  """A fresh GoldenLungs configuration for one hip layout."""
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, _standing_height(layout) + 0.002),
      joint_pos=dict(DEFAULT_JOINT_POS),
      joint_vel={".*": 0.0},
    ),
    collisions=(FOOT_PAD_COLLISION,),
    spec_fn=lambda: get_spec(layout),
    articulation=EntityArticulationInfoCfg(
      actuators=_actuators(layout),
      soft_joint_pos_limit_factor=0.95,
    ),
  )


# 0.25 rad per unit action, as for H1.
GOLDENLUNGS_ACTION_SCALE: dict[str, float] = {".*": 0.25}


def stall_torque(layout: str) -> dict[str, float]:
  """Stall torque per joint (regex -> N*m)."""
  return {f"^{re.escape(j)}$": SERVOS[s].stall for j, s in joint_servos(layout).items()}
