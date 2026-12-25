"""Test a walking or standing policy on a replica of the robot's control chain.

Runs in plain MuJoCo on the CPU, away from the training simulator, so that a policy
that exploits it fails here:

  policy   ONNX file at 50 Hz, observations rebuilt from the sensors of the robot
  latency  fixed delay between the policy and the motors
  motors   PD at 1 kHz with the measured torque-speed curves
  physics  1 ms step; masses, centre of mass, friction and stiffness of the floor as options

  uv run python scripts/h1/deploy_bench.py <walk.onnx> [--suite quick|full|com]
  uv run python scripts/h1/deploy_bench.py <stand.onnx> --suite stand --walk <walk.onnx>
  uv run python scripts/h1/deploy_bench.py <stand.onnx> --suite still
  uv run python scripts/h1/deploy_bench.py <walk.onnx> --scenario walk_0.3 --viewer
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from mujoco import viewer as mj_viewer

from mjlab.asset_zoo.robots.unitree_h1 import h1_constants as C
from mjlab.entity import Entity

STEP = 0.001
POLICY_STEPS = 20  # physics steps per policy step
SIDES = ("left", "right")
SOLE_POINTS = np.array(
  [(-0.1, 0, -0.07), (0.2, 0, -0.07), (0.05, 0.015, -0.07), (0.05, -0.015, -0.07)]
)
SETTLE_TIME = 1.0  # the robot is dropped on the floor: not measured

# Level that gives a warning, level that fails.
CRITERIA = {
  "sole_force": (2.0, 3.0),  # peak on one sole, in body weights
  "loading_rate": (40.0, 80.0),  # body weights per second, over 10 ms
  "touchdown_speed": (0.3, 0.5),  # m/s, 95th percentile
  "slap_speed": (0.3, 0.5),  # m/s, sole still moving down on the floor
  "time_above_rated": (1.0, 3.0),  # s in a row, any joint
}
STANDING_CRITERIA = {
  "joint_speed": (2.0, 4.0),  # rad/s
  "target_step": (0.1, 0.2),  # torque change of one policy step over the peak torque
  "posture_error": (10.0, 20.0),  # deg
}
STILL_CRITERIA = {  # over a minute at rest on the floor
  "still_steps": (0, 0),
  "still_drift": (0.01, 0.02),  # m
  "still_foot_slip": (0.005, 0.01),  # m
  "still_tilt": (3.0, 5.0),  # deg, torso
  "still_tilt_range": (0.5, 1.0),  # deg, peak to peak
  "still_joint_range": (0.5, 1.0),  # deg, peak to peak
}
TRACKING_CRITERION = (0.6, 0.4)  # walked over asked speed

CRANE_STIFFNESS = 1.0e4  # N/m
CRANE_DAMPING_RATIO = 0.3
CRANE_ROPE = 1.0  # m
CRANE_ATTACH = 0.45  # m above the torso origin

# Peak torque, speed where it starts to drop, speed without load, peak torque when
# braking. Curves measured by Unitree (unitree_rl_lab), scaled to the limits of the URDF.
_HIP = (200.0, 14.0, 25.6, 200.0 * 182.8 / 150.0)
_ANKLE = (40.0, 6.75, 15.0, 40.0 * 23.4 / 20.2)
MOTORS = {
  ".*_hip_.*_joint|torso_joint": _HIP,
  ".*_knee_joint": (300.0, 8.8, 16.0, 300.0 * 292.5 / 240.0),
  ".*_ankle_joint|.*_shoulder_(pitch|roll)_joint": _ANKLE,
  ".*_shoulder_yaw_joint|.*_elbow_joint": (18.0, 13.5, 30.0, 18.0 * 23.4 / 20.2),
}

# Link masses [kg] that differ from the MuJoCo model (51.7 kg).
MASSES = {
  "model": {},
  "urdf": {  # Unitree, December 2025: 59.3 kg
    "pelvis": 5.983,
    ".*_hip_yaw_link": 2.965,
    ".*_hip_roll_link": 2.715,
    ".*_hip_pitch_link": 4.953,
    ".*_knee_link": 2.824,
    ".*_ankle_link": 0.725,
    ".*_shoulder_pitch_link": 1.142,
    ".*_shoulder_roll_link": 0.852,
    ".*_shoulder_yaw_link": 0.862,
    ".*_elbow_link.*": 0.745,
  },
  "weighed": {  # the robot of the lab: 62.6 kg
    "pelvis": 10.0,
    "torso_link": 21.5,
    ".*_hip_pitch_link": 5.5,
    ".*_ankle_link": 0.474,
    ".*_elbow_link.*": 0.723,
  },
}


class OnnxPolicy:
  """An exported policy, with its metadata and its observation history."""

  def __init__(self, path: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # faster than several for so small a network
    self.session = ort.InferenceSession(path, options, ["CPUExecutionProvider"])
    self.input = self.session.get_inputs()[0].name
    meta = self.session.get_modelmeta().custom_metadata_map

    def numbers(key: str) -> np.ndarray:
      return np.array([float(x) for x in meta[key].split(",")])

    self.joint_names = meta["joint_names"].split(",")
    self.kp, self.kd = numbers("joint_stiffness"), numbers("joint_damping")
    self.default_pos = numbers("default_joint_pos")
    self.action_scale = numbers("action_scale")
    names = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command"
    assert meta["observation_names"] == names, meta["observation_names"]
    self.lengths = [int(h) for h in meta["observation_terms_history_length"].split(",")]
    self.reset()

  def reset(self) -> None:
    self.history: list[deque] = []
    self.action = np.zeros(len(self.joint_names))

  def observe(self, robot: Robot, command: np.ndarray, action: np.ndarray) -> None:
    """Add a frame to the history, filled with the first one after a reset."""
    gyro, gravity = robot.imu()
    joint_pos = robot.joint_pos - self.default_pos
    terms = [gyro, gravity, joint_pos, robot.joint_vel, action, command]
    if not self.history:
      self.history = [
        deque([term] * length, maxlen=length)
        for term, length in zip(terms, self.lengths, strict=True)
      ]
    for buffer, term in zip(self.history, terms, strict=True):
      buffer.append(term)

  def act(self) -> np.ndarray:
    """Joint targets."""
    obs = np.concatenate([frame for buffer in self.history for frame in buffer])
    action = self.session.run(None, {self.input: obs[None].astype(np.float32)})[0]
    self.action = np.asarray(action)[0].astype(np.float64)
    return self.default_pos + self.action_scale * self.action


def by_joint(table: dict[str, Any], joint_names: list[str]) -> np.ndarray:
  """Values of a table indexed by joint name pattern, in the order of the joints."""
  return np.array(
    [
      next(value for pattern, value in table.items() if re.fullmatch(pattern, name))
      for name in joint_names
    ]
  )


@dataclass
class Conditions:
  latency_ms: float = 10.0
  friction: float = 0.8
  contact_timeconst: float = 0.02  # solref time constant, 0.005 for a stiff floor
  noslip: int = 0
  """Solver iterations that stop the creep of the soft contacts: without them a loaded
  sole slides by centimetres in a minute, which a real one does not."""
  com_dx: float = 0.0  # m, centre of mass of the torso moved forward
  masses: str = "urdf"

  def __str__(self) -> str:
    text = (
      f"{self.latency_ms:g} ms, friction {self.friction:g}, "
      f"contact {self.contact_timeconst:g} s, {self.masses} masses"
    )
    text += ", no creep" if self.noslip else ""
    return text + (f", CoM {100 * self.com_dx:+g} cm" if self.com_dx else "")


class Robot:
  """The robot on a plane, with its motors."""

  def __init__(self, joint_names: list[str], conditions: Conditions):
    self.spec = spec = Entity(C.get_h1_robot_cfg()).spec
    for actuator in list(spec.actuators):
      spec.delete(actuator)
    floor = spec.worldbody.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      friction=[conditions.friction, 0.005, 0.0001],
      solref=[conditions.contact_timeconst, 1.0],
    )
    floor.contype = floor.conaffinity = 1
    floor.priority = 2
    spec.option.timestep = STEP
    spec.option.noslip_iterations = conditions.noslip
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for name in joint_names:
      spec.add_actuator(
        name=name,
        target=name,
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        gainprm=[1] + [0] * 9,
      )
    self.model = m = spec.compile()
    self.data = mujoco.MjData(m)
    m.body_ipos[m.body("torso_link").id, 0] += conditions.com_dx
    for pattern, mass in MASSES[conditions.masses].items():
      for body in range(m.nbody):
        if re.fullmatch(pattern, m.body(body).name):
          m.body_inertia[body] *= mass / m.body_mass[body]
          m.body_mass[body] = mass
    mujoco.mj_setConst(m, self.data)
    self.joint_names = joint_names
    joints = [m.joint(name).id for name in joint_names]
    self.qpos_adr, self.dof_adr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    self.joint_range = m.jnt_range[joints].T
    self.floor, self.pelvis = m.geom("floor").id, m.body("pelvis").id
    self.torso = m.body("torso_link").id
    self.feet = [m.body(f"{side}_ankle_link").id for side in SIDES]
    self.foot_sites = [m.site(f"{side}_foot").id for side in SIDES]
    self.mass = float(m.body_subtreemass[self.pelvis])
    self.weight = 9.81 * self.mass

    self.peak, self.knee_speed, self.no_load_speed, self.braking = by_joint(
      MOTORS, joint_names
    ).T
    self.rated = by_joint(C.H1_RATED_TORQUE, joint_names)

  @property
  def joint_pos(self) -> np.ndarray:
    return self.data.qpos[self.qpos_adr]

  @property
  def joint_vel(self) -> np.ndarray:
    return self.data.qvel[self.dof_adr]

  def imu(self) -> tuple[np.ndarray, np.ndarray]:
    """Angular velocity and gravity direction in the IMU frame."""
    gyro, up = (self.data.sensor(f"imu_{x}").data for x in ("ang_vel", "upvector"))
    return gyro.copy(), -up

  def reset(self, joint_pos: np.ndarray) -> None:
    """Default posture, soles on the floor."""
    d = self.data
    mujoco.mj_resetData(self.model, d)
    d.qpos[:3] = C.STAND_KEYFRAME.pos
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[self.qpos_adr] = joint_pos
    mujoco.mj_forward(self.model, d)
    d.qpos[2] -= d.site_xpos[self.foot_sites, 2].min()
    mujoco.mj_forward(self.model, d)
    self.time_above_rated = np.zeros(len(self.peak))

  def step(self, target: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
    """One step of the motors and of the physics."""
    speed = self.joint_vel
    torque = kp * (target - self.joint_pos) - kd * speed
    slope = (self.no_load_speed - np.abs(speed)) / (
      self.no_load_speed - self.knee_speed
    )
    motoring = self.peak * np.clip(slope, 0.0, 1.0)
    limit = np.where(torque * speed > 0, motoring, self.braking)
    torque = np.clip(torque, -limit, limit)
    above = np.abs(torque) > self.rated
    self.time_above_rated = np.where(above, self.time_above_rated + STEP, 0.0)
    self.data.ctrl[:] = torque
    mujoco.mj_step(self.model, self.data)

  def sole_speeds(self, foot: int) -> tuple[float, float]:
    """Speed of the foot, and downward speed of the fastest point of its sole."""
    m, d, body = self.model, self.data, self.feet[foot]
    linear, angular = np.zeros((2, 3, m.nv))
    site = d.site_xpos[self.foot_sites[foot]]
    mujoco.mj_jac(m, d, linear, angular, site, body)
    velocity, spin = linear @ d.qvel, angular @ d.qvel
    arms = SOLE_POINTS @ d.xmat[body].reshape(3, 3).T + d.xpos[body] - site
    down = -(velocity[2] + np.cross(spin, arms)[:, 2])
    return float(np.linalg.norm(velocity)), max(float(down.max()), 0.0)

  def contacts(self) -> tuple[np.ndarray, set[str], float]:
    """Force on each sole, other geoms on the floor, largest self-collision force."""
    m, d, force = self.model, self.data, np.zeros(6)
    soles, others, collision = np.zeros(2), set(), 0.0
    for i in range(d.ncon):
      geoms = [int(d.contact[i].geom1), int(d.contact[i].geom2)]
      mujoco.mj_contactForce(m, d, i, force)
      if self.floor not in geoms:
        collision = max(collision, float(force[0]))
        continue
      geoms.remove(self.floor)
      body = m.geom_bodyid[geoms[0]]
      if body in self.feet:
        soles[self.feet.index(body)] += force[0]
      elif force[0] > 1.0:
        others.add(m.geom(geoms[0]).name)
    return soles, others, collision


@dataclass
class Scenario:
  duration: float
  commands: list[tuple[float, float, float, float]] = field(
    default_factory=lambda: [(0, 0, 0, 0)]
  )
  """Velocity commands (start, vx, vy, wz)."""
  kicks: list[tuple[float, float, float]] = field(default_factory=list)
  """Velocity steps of the pelvis (time, vx, vy)."""
  hook: list[tuple[float, float]] | None = None
  """Height of the crane hook (time, height), 0 when it carries the whole robot with
  the soles just on the floor."""
  walk_at: float | None = None
  """Time of the switch to the walking policy."""
  joint_offset: float = 0.0
  """Random offset of the first joint angles [rad]."""
  still: bool = False
  """Measure how still the robot is once at rest on the floor."""

  def command(self, t: float) -> tuple[float, np.ndarray]:
    """Start time and value of the current command."""
    start, *command = [c for c in self.commands if c[0] <= t][-1]
    return start, np.array(command, dtype=float)

  def hook_height(self, t: float) -> float:
    assert self.hook is not None
    times, heights = zip(*self.hook, strict=True)
    return float(np.interp(t, times, heights))

  def disturbed(self, t: float) -> bool:
    return any(abs(t - start) < 3.0 for start, *_ in self.kicks)


def _walk(vx: float, vy: float, wz: float, stop: float, end: float) -> Scenario:
  return Scenario(end, [(0, 0, 0, 0), (2, vx, vy, wz), (stop, 0, 0, 0)])


_SLACK = -0.2  # hook height that leaves the rope slack

SCENARIOS = {
  "stand": Scenario(12),
  "walk_0.3": _walk(0.3, 0, 0, 11, 16),
  "walk_0.6": _walk(0.6, 0, 0, 11, 16),
  "back_0.3": _walk(-0.3, 0, 0, 9, 14),
  "side_left": _walk(0, 0.3, 0, 9, 14),
  "side_right": _walk(0, -0.3, 0, 9, 14),
  "turn": Scenario(14, [(0, 0, 0, 0), (2, 0, 0, 0.4), (6, 0, 0, -0.4), (10, 0, 0, 0)]),
  "turn_slow": Scenario(
    14, [(0, 0, 0, 0), (2, 0, 0, 0.2), (6, 0, 0, 0), (8, 0, 0, -0.2), (12, 0, 0, 0)]
  ),
  "push_stand": Scenario(
    14, kicks=[(3, 0.4, 0), (6, 0, 0.4), (9, -0.4, 0), (12, 0, -0.4)]
  ),
  "push_walk": Scenario(
    14,
    [(0, 0, 0, 0), (2, 0.3, 0, 0), (12, 0, 0, 0)],
    kicks=[(5, 0, 0.3), (8, 0, -0.3)],
  ),
  "crane_hang": Scenario(
    15, kicks=[(4, 0.3, 0), (8, 0, 0.3), (11, -0.3, 0)], hook=[(0, 0.1)]
  ),
  "crane_odd_start": Scenario(10, hook=[(0, 0.1)], joint_offset=0.15),
  "crane_lower": Scenario(16, hook=[(0, 0.15), (3, 0.15), (10, _SLACK)]),
  "crane_lower_fast": Scenario(12, hook=[(0, 0.15), (2, 0.15), (3.75, _SLACK)]),
  "crane_partial_push": Scenario(
    16,
    kicks=[(8, 0.3, 0), (11, 0, 0.3), (14, -0.3, 0)],
    hook=[(0, 0.1), (2, 0.1), (5, -0.05)],
  ),
  "crane_relift": Scenario(
    22, hook=[(0, 0.1), (2, 0.1), (8, _SLACK), (12, _SLACK), (18, 0.1)]
  ),
  "crane_to_walk": Scenario(
    22,
    [(0, 0, 0, 0), (12, 0.3, 0, 0), (18, 0, 0, 0)],
    hook=[(0, 0.1), (2, 0.1), (8, _SLACK)],
    walk_at=10.0,
  ),
  "stand_60": Scenario(63, still=True),
  "crane_lower_60": Scenario(73, hook=[(0, 0.15), (3, 0.15), (10, _SLACK)], still=True),
}

_WORST = {"latency_ms": 20.0, "contact_timeconst": 0.005}
_NO_CREEP = {"noslip": 10}
SUITES: dict[str, list[tuple[str, dict[str, Any]]]] = {
  "quick": [
    (name, {})
    for name in ("stand", "walk_0.3", "side_left", "turn", "turn_slow", "push_stand")
  ],
  "full": [
    *((name, {}) for name in SCENARIOS),
    ("walk_0.3", {"latency_ms": 20.0}),
    ("walk_0.3", {"contact_timeconst": 0.005}),
    ("walk_0.6", {"contact_timeconst": 0.005}),
    ("walk_0.3", {"friction": 0.4}),
    ("push_stand", _WORST),
  ],
  "com": [  # the real robot stands as if its centre of mass was 5.5 cm behind the model
    ("stand_60", _NO_CREEP | {"com_dx": -0.03}),
    ("stand_60", _NO_CREEP | {"com_dx": -0.08}),
    ("crane_lower_60", _NO_CREEP | {"com_dx": -0.055}),
    ("push_stand", _NO_CREEP | {"com_dx": -0.055}),
    *((name, {"com_dx": -0.055}) for name in ("walk_0.3", "walk_0.6", "turn")),
    ("push_walk", {"com_dx": -0.055}),
  ],
  "stand": [
    *(
      (name, {}) for name in SCENARIOS if name.startswith("crane") and "60" not in name
    ),
    ("stand", {}),
    ("push_stand", {}),
    ("crane_lower", _WORST),
    ("crane_lower", {"friction": 0.4}),
  ],
  "still": [
    ("stand_60", _NO_CREEP),
    ("stand_60", _NO_CREEP | {"latency_ms": 20.0, "friction": 0.4}),
    ("stand_60", _NO_CREEP | {"contact_timeconst": 0.005}),
    ("stand_60", {}),
    *(
      (name, _NO_CREEP)
      for name in (
        *("crane_lower_60", "crane_hang", "crane_partial_push", "crane_relift"),
        "push_stand",
      )
    ),
  ],
}


class Crane:
  """Elastic rope between the hook and a point above the torso."""

  def __init__(self, robot: Robot, scenario: Scenario):
    self.robot, self.scenario = robot, scenario
    self.damping = 2 * CRANE_DAMPING_RATIO * math.sqrt(CRANE_STIFFNESS * robot.mass)
    self.hook = self._attachment()
    self.base = self.hook[2] + CRANE_ROPE + robot.weight / CRANE_STIFFNESS
    robot.data.qpos[2] += max(scenario.hook_height(0.0), 0.0)
    mujoco.mj_forward(robot.model, robot.data)

  def _attachment(self) -> np.ndarray:
    d, torso = self.robot.data, self.robot.torso
    return d.xpos[torso] + CRANE_ATTACH * d.xmat[torso].reshape(3, 3)[:, 2]

  def wrench(self, t: float) -> np.ndarray:
    """Force and torque of the rope at the CoM of the torso."""
    robot, scenario = self.robot, self.scenario
    attachment = self._attachment()
    if scenario.walk_at is not None and t >= scenario.walk_at:
      self.hook[:2] = attachment[:2]
    height = scenario.hook_height(t)
    self.hook[2] = self.base + height
    hook_speed = (scenario.hook_height(t + STEP) - height) / STEP
    jacobian = np.zeros((3, robot.model.nv))
    mujoco.mj_jac(robot.model, robot.data, jacobian, None, attachment, robot.torso)
    rope = self.hook - attachment
    length = float(np.linalg.norm(rope))
    direction = rope / max(length, 1e-6)
    rate = hook_speed * direction[2] - float(jacobian @ robot.data.qvel @ direction)
    tension = CRANE_STIFFNESS * (length - CRANE_ROPE) + self.damping * rate
    force = direction * (max(tension, 0.0) if length > CRANE_ROPE else 0.0)
    arm = attachment - robot.data.xipos[robot.torso]
    return np.concatenate([force, np.cross(arm, force)])


class Measures:
  """Safety and quality measures of a run."""

  def __init__(self, robot: Robot, scenario: Scenario, default_pos: np.ndarray):
    self.robot, self.scenario, self.default_pos = robot, scenario, default_pos
    self.fall_time: float | None = None
    self.floor_contacts: set[str] = set()
    self.largest: dict[str, float] = defaultdict(float)
    self.limit_steps = np.zeros(len(robot.joint_names), dtype=int)
    self.touchdowns: list[float] = []
    self.slaps: list[float] = []
    self.swings: list[float] = []
    self.speeds: dict[tuple[float, ...], list[np.ndarray]] = defaultdict(list)
    self.moving_steps = self.flight_steps = self.rest_steps = 0
    self.still_place: np.ndarray | None = None
    self.still_steps = 0
    self.tilts: list[float] = []
    self.joint_low = np.full(len(robot.joint_names), np.inf)
    self.joint_high = -self.joint_low
    self.planted: list[np.ndarray | None] = [None, None]
    self.rest_place: np.ndarray | None = None
    self.sole_forces: deque[np.ndarray] = deque([np.zeros(2)] * 11, maxlen=11)
    self.on_floor = [True, True]
    self.foot_speed = [0.0, 0.0]
    self.liftoff: list[float | None] = [None, None]

  def keep(self, name: str, value: float) -> None:
    self.largest[name] = max(self.largest[name], float(value))

  def before_step(self, t: float, standing: bool) -> None:
    if t >= SETTLE_TIME and standing:
      self.keep("joint_speed", np.abs(self.robot.joint_vel).max())
      error = np.abs(self.robot.joint_pos - self.default_pos).max()
      self.keep("posture_error", math.degrees(error))

  def after_step(self, t: float, support: float) -> bool:
    """`support`: share of the weight on the rope. Returns False after a fall."""
    robot = self.robot
    start, command = self.scenario.command(t)
    still = not command.any()
    settled = t >= SETTLE_TIME
    if settled:
      low, high = robot.joint_range
      q = robot.joint_pos
      self.limit_steps += (q - low < 0.01) | (high - q < 0.01)
      self.keep("crane_support", support)
      self.keep("time_above_rated", robot.time_above_rated.max())
    self._feet(t, settled, still)
    steady = t - start > 2.0
    at_rest = still and steady and not self.scenario.disturbed(t)
    self._rest(at_rest)
    if self.scenario.still and at_rest:
      lowered = self.scenario.hook[-1][0] if self.scenario.hook else 0.0
      self._stillness(t > max(start, lowered) + 3.0 and support < 0.02)
    if not still and steady:
      self.speeds[tuple(command)].append(self._base_velocity())

    fallen = robot.data.xpos[robot.pelvis, 2] < 0.5
    if fallen or robot.data.xmat[robot.pelvis, 8] < 0.5:
      self.fall_time = round(t, 2)
    return self.fall_time is None

  def _feet(self, t: float, settled: bool, still: bool) -> None:
    robot = self.robot
    forces, others, collision = robot.contacts()
    self.floor_contacts |= others
    self.keep("self_collision", collision)
    self.sole_forces.append(forces)
    if settled:
      rate = (forces - self.sole_forces[0]) / (10 * STEP)
      self.keep("sole_force", forces.max() / robot.weight)
      self.keep("loading_rate", rate.max() / robot.weight)
    for foot in (0, 1):
      speed, down = robot.sole_speeds(foot)
      touching, touched = forces[foot] > 20.0, self.on_floor[foot]
      if touching and touched and settled:
        self.slaps.append(down)
      if touched and not touching:
        self.liftoff[foot] = t
      if touching and not touched and settled:
        self.touchdowns.append(self.foot_speed[foot])
        if (liftoff := self.liftoff[foot]) is not None:
          self.swings.append(t - liftoff)
        if still and self.rest_place is not None:
          self.rest_steps += 1
        self.still_steps += self.still_place is not None
      self.on_floor[foot], self.foot_speed[foot] = touching, max(speed, down)
    if settled and not still:
      self.moving_steps += 1
      self.flight_steps += not any(self.on_floor)

  def _rest(self, at_rest: bool) -> None:
    if not at_rest:
      self.rest_place = None
      return
    place = self.robot.data.qpos[:2].copy()
    if self.rest_place is None:
      self.rest_place = place
    self.keep("rest_drift", np.linalg.norm(place - self.rest_place))
    torso = self.robot.joint_names.index("torso_joint")
    error = abs(self.robot.joint_pos[torso] - self.default_pos[torso])
    self.keep("rest_torso_error", math.degrees(error))

  def _stillness(self, on_floor: bool) -> None:
    robot, d = self.robot, self.robot.data
    if self.still_place is None:
      if not on_floor:
        return
      self.still_place = d.qpos[:2].copy()
    self.largest["still_drift"] = float(np.linalg.norm(d.qpos[:2] - self.still_place))
    self.tilts.append(math.degrees(math.acos(min(d.xmat[robot.torso, 8], 1.0))))
    self.joint_low = np.minimum(self.joint_low, robot.joint_pos)
    self.joint_high = np.maximum(self.joint_high, robot.joint_pos)
    for foot, site in enumerate(robot.foot_sites):
      place = d.site_xpos[site, :2].copy()
      if not self.on_floor[foot]:
        self.planted[foot] = None
        continue
      if (planted := self.planted[foot]) is None:
        self.planted[foot] = planted = place
      self.keep("still_foot_slip", np.linalg.norm(place - planted))

  def _base_velocity(self) -> np.ndarray:
    """Velocity in the heading frame (vx, vy, wz)."""
    d = self.robot.data
    w, x, y, z = d.qpos[3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = d.qvel[:2]
    return np.array([c * vx + s * vy, c * vy - s * vx, d.qvel[5]])

  def report(self, standing_policy: bool) -> dict:
    tracking = {}
    for command, speeds in self.speeds.items():
      axis = int(np.argmax(np.abs(command)))
      ratio = np.mean(speeds, axis=0)[axis] / command[axis]
      tracking[" ".join(f"{v:g}" for v in command)] = round(float(ratio), 2)
    values = dict(self.largest)
    values["touchdown_speed"] = _percentile(self.touchdowns, 95)
    values["slap_speed"] = _percentile(self.slaps, 99)
    if self.tilts:
      values["still_steps"] = self.still_steps
      values["still_tilt"] = max(self.tilts)
      values["still_tilt_range"] = max(self.tilts) - min(self.tilts)
      joint_range = (self.joint_high - self.joint_low).max()
      values["still_joint_range"] = math.degrees(joint_range)
    report = {
      **{name: round(value, 3) for name, value in sorted(values.items())},
      "fall_time": self.fall_time,
      "touchdowns": len(self.touchdowns),
      "swing_time": round(float(np.mean(self.swings)), 3) if self.swings else 0.0,
      "flight_share": round(self.flight_steps / max(self.moving_steps, 1), 3),
      "tracking": tracking,
    }
    failures, warnings = self._issues(values, report, standing_policy)
    report["verdict"] = "FAIL" if failures else "WARN" if warnings else "PASS"
    report["issues"] = failures + warnings
    return report

  def _issues(
    self, values: dict[str, float], report: dict, standing_policy: bool
  ) -> tuple[list[str], list[str]]:
    failures, warnings = [], []
    if self.fall_time is not None:
      failures.append(f"fall at {self.fall_time} s")
    if self.floor_contacts:
      failures.append(f"on the floor: {', '.join(sorted(self.floor_contacts))}")
    if values.get("self_collision", 0.0) > 10:
      failures.append(f"self-collision {values['self_collision']:.0f} N")
    if self.scenario.still and not self.tilts:
      failures.append("never at rest on the floor")
    if report["flight_share"] > 0.02:
      failures.append(f"both feet in the air {100 * report['flight_share']:.0f} %")

    criteria = CRITERIA | STILL_CRITERIA
    criteria |= STANDING_CRITERIA if standing_policy else {}
    for name, (warning, failure) in criteria.items():
      value = values.get(name, 0.0)
      if value > warning:
        (failures if value > failure else warnings).append(f"{name} {value:.3g}")
    warning, failure = TRACKING_CRITERION
    for command, ratio in report["tracking"].items():
      if ratio < warning:
        text = f"tracking {ratio:.2f} at ({command})"
        (failures if ratio < failure else warnings).append(text)

    if report["swing_time"] > 0.5:
      warnings.append(f"long swings, {report['swing_time']:.2f} s")
    if self.rest_steps > 2:
      warnings.append(f"{self.rest_steps} steps at rest")
    if values.get("rest_torso_error", 0.0) > 5.0:
      warnings.append(f"torso turned by {values['rest_torso_error']:.0f} deg at rest")
    if values.get("rest_drift", 0.0) > 0.3:
      warnings.append(f"drift at rest {values['rest_drift']:.2f} m")
    if self.limit_steps.any():
      joint = int(self.limit_steps.argmax())
      name = self.robot.joint_names[joint]
      warnings.append(f"{name} at its limit for {self.limit_steps[joint]} ms")
    return failures, warnings


def _percentile(values: list[float], q: float) -> float:
  return float(np.percentile(values, q)) if values else 0.0


def run(
  policy: OnnxPolicy,
  scenario: Scenario,
  conditions: Conditions,
  walk: OnnxPolicy | None = None,
  standing_policy: bool = False,
  show: bool = False,
) -> dict:
  robot = Robot(policy.joint_names, conditions)
  default_pos = policy.default_pos
  robot.reset(default_pos)
  if scenario.joint_offset:
    offset = np.random.default_rng(0).uniform(-1, 1, len(default_pos))
    joint_pos = robot.joint_pos + scenario.joint_offset * offset
    robot.data.qpos[robot.qpos_adr] = np.clip(joint_pos, *robot.joint_range)
    mujoco.mj_forward(robot.model, robot.data)
  crane = Crane(robot, scenario) if scenario.hook else None
  measures = Measures(robot, scenario, default_pos)

  # Both policies observe from the start: the switch needs a full history.
  policies = [policy] if scenario.walk_at is None or walk is None else [policy, walk]
  for each in policies:
    each.reset()
  active, target, previous = policy, default_pos, None
  action = np.zeros(len(default_pos))
  sent: deque[tuple[int, np.ndarray]] = deque()
  latency = round(conditions.latency_ms / 1000 / STEP)
  kicks = {round(t / STEP): (vx, vy) for t, vx, vy in scenario.kicks}
  window = mj_viewer.launch_passive(robot.model, robot.data) if show else None
  wall_start = time.time()

  for k in range(int(scenario.duration / STEP)):
    t = k * STEP
    if scenario.walk_at is not None and t >= scenario.walk_at:
      active = policies[-1]
    if k % POLICY_STEPS == 0:
      for each in policies:
        each.observe(robot, scenario.command(t)[1], action)
      new_target = active.act()
      action = active.action
      if previous is not None and t >= SETTLE_TIME and active is policy:
        jump = policy.kp * np.abs(new_target - previous) / robot.peak
        measures.keep("target_step", jump.max())
      previous = new_target
      sent.append((k + latency, new_target))
    while sent and sent[0][0] <= k:
      target = sent.popleft()[1]
    if k in kicks:
      robot.data.qvel[:2] += kicks[k]
    wrench = crane.wrench(t) if crane else np.zeros(6)
    robot.data.xfrc_applied[robot.torso] = wrench
    measures.before_step(t, active is policy)
    robot.step(target, policy.kp, policy.kd)
    if not measures.after_step(t, float(np.linalg.norm(wrench[:3])) / robot.weight):
      break
    if window is not None:
      if not window.is_running():
        break
      window.sync()
      time.sleep(max((k + 1) * STEP - (time.time() - wall_start), 0.0))
  if window is not None:
    window.close()
  return measures.report(standing_policy)


def main() -> None:
  parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  parser.add_argument("policy", help="ONNX file")
  parser.add_argument("--walk", help="walking policy for crane_to_walk")
  parser.add_argument("--suite", choices=list(SUITES), default="quick")
  parser.add_argument("--scenario", choices=list(SCENARIOS))
  parser.add_argument("--latency-ms", type=float)
  parser.add_argument("--friction", type=float)
  parser.add_argument("--contact-timeconst", type=float)
  parser.add_argument("--noslip", type=int, help="solver iterations against creep")
  parser.add_argument("--com-dx", type=float, help="centre of mass forward [m]")
  parser.add_argument("--masses", choices=list(MASSES))
  parser.add_argument("--viewer", action="store_true")
  parser.add_argument("--out", type=Path, help="JSON report")
  args = parser.parse_args()

  policy = OnnxPolicy(args.policy)
  walk = OnnxPolicy(args.walk) if args.walk else None
  names = [f.name for f in fields(Conditions)]
  forced = {n: getattr(args, n) for n in names if getattr(args, n) is not None}
  runs = [(args.scenario, {})] if args.scenario else SUITES[args.suite]
  reports = []
  for name, options in runs:
    scenario, conditions = SCENARIOS[name], Conditions(**{**options, **forced})
    if scenario.walk_at is not None and walk is None:
      print(f"skipped {name}: it needs --walk")
      continue
    standing = args.suite == "stand" or name.startswith("crane")
    report = run(policy, scenario, conditions, walk, standing, args.viewer)
    reports.append({"scenario": name, "conditions": asdict(conditions), **report})
    print(
      f"{report['verdict']} {name} ({conditions}): "
      f"sole {report.get('sole_force', 0):.2f} BW, "
      f"touchdown {report['touchdown_speed']:.2f} m/s, "
      f"slap {report['slap_speed']:.2f} m/s, swing {report['swing_time']:.2f} s, "
      f"above rated {report.get('time_above_rated', 0):.2f} s, "
      f"tracking {list(report['tracking'].values())}"
    )
    for issue in report["issues"]:
      print(f"     {issue}")
  if args.out:
    args.out.write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
  main()
