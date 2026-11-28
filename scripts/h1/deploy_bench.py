"""Unitree H1 deployment bench: an exported ONNX policy on a replica of the robot's
control chain, in plain MuJoCo on the CPU, with pass/fail safety criteria.

Not the mjlab training plant, on purpose: a policy that exploits the training
simulation (soft contacts, per-joint torque limits, the 5 ms step, the observation
pipeline) should fail here. What is reproduced:

  policy      ONNX at 50 Hz, observations rebuilt from the sensors the robot has: the
              torso IMU (gyro, gravity in the IMU frame), joint encoders, last action,
              command. Read from the ONNX metadata, nothing from mjlab's env.
  latency     policy to motor drivers (DDS): a fixed delay on the targets (default
              10 ms).
  drives      joint PD at 1 kHz with the gains of the metadata, then Unitree's
              measured torque-speed curves (flat up to a knee speed, linear to zero
              at the no-load speed when motoring; a higher flat limit when braking).
  physics     MuJoCo 1 ms step, plane floor, contact stiffness and friction varied.

Measured: falls, any contact of the ground with something else than the soles,
self-collisions, sole force peaks and loading rate, foot speed at touchdown, joint
limits, torques, time above the continuous torque, velocity tracking, drift and
steps at rest, torque jitter.

  uv run python scripts/h1/deploy_bench.py <policy.onnx> [--suite quick|full]
  uv run python scripts/h1/deploy_bench.py <policy.onnx> --scenario walk_0.3 --viewer
  uv run python scripts/h1/deploy_bench.py --zero-policy --scenario stand
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.unitree_h1 import h1_constants as C
from mjlab.entity import Entity

PHYS_DT = 0.001
POLICY_DT = 0.02
DECIM = round(POLICY_DT / PHYS_DT)
G = 9.81
FALL_HEIGHT = 0.5
# Heel, toe, inner and outer edges of the sole, in the foot (ankle link) frame.
SOLE_POINTS = (
  (-0.10, 0, -0.07),
  (0.20, 0, -0.07),
  (0.05, 0.015, -0.07),
  (0.05, -0.015, -0.07),
)
CONTACT_ON = 20.0  # N, sole contact threshold for touchdowns
SETTLE_S = 1.0  # statistics start after the drop onto the floor

# Safety criteria. (warn, fail)
CRIT = {
  "sole_force_bw": (2.0, 3.0),  # peak normal force of one sole / body weight
  "loading_rate_bw_s": (40.0, 80.0),  # body weights per second, over 10 ms
  "touchdown_speed": (0.3, 0.5),  # m/s, fastest sole point
  "slap_speed": (0.3, 0.5),  # m/s, sole point still moving down on the ground (p99)
  # Longest continuous time above the continuous torque (assumed half the peak).
  "time_above_continuous_s": (1.0, 3.0),
  "tracking_ratio": (0.6, 0.4),  # achieved / commanded speed (lower is worse)
  # Standing policy: no sudden motion, the pose held.
  "joint_speed_max": (2.0, 4.0),  # rad/s, any joint, after the first second
  # Largest PD torque change from one 20 ms target step, kp * dtarget, as a
  # fraction of the joint's peak torque (rad are meaningless across joints).
  "target_step_max": (0.1, 0.2),
  "hold_dev_max_deg": (10.0, 20.0),  # deg, any joint from the standing pose
}
# Strict stillness on the floor ("*_60" scenarios), after the first 3 s at rest:
# (warn, fail).
STILL = {
  "still_steps": (0, 0),  # foot liftoffs
  "still_drift_m": (0.01, 0.02),  # pelvis horizontal drift
  "still_foot_slip_m": (0.005, 0.01),  # a foot's sole sliding while on the floor
  "still_tilt_deg": (3.0, 5.0),  # torso from vertical
  "still_tilt_ptp_deg": (0.5, 1.0),  # torso tilt peak to peak
  "still_joint_ptp_deg": (0.5, 1.0),  # any joint, peak to peak
}

# Motors (Unitree's measured curves, unitree_rl_lab): per joint pattern,
# (peak motoring Y1, knee speed X1, no-load speed X2, braking limit Y2). Y1 is the
# URDF limit; X1, X2 and Y2/Y1 come from the motor type (M107 ratio 15 for the
# hips and torso, ratio 24 for the knees, the Go2 motor with a 2:1 stage for the
# ankles and shoulder pitch/roll, without it for the shoulder yaw and elbows).
MOTORS = (
  ((".*_hip_.*_joint", "torso_joint"), 200.0, 14.0, 25.6, 200.0 * 182.8 / 150.0),
  ((".*_knee_joint",), 300.0, 8.8, 16.0, 300.0 * 292.5 / 240.0),
  (
    (".*_ankle_joint", ".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"),
    40.0,
    6.75,
    15.0,
    40.0 * 23.4 / 20.2,
  ),
  ((".*_shoulder_yaw_joint", ".*_elbow_joint"), 18.0, 13.5, 30.0, 18.0 * 23.4 / 20.2),
)

# Crane: rope from the hook to a point above the torso origin.
CRANE_K = 1.0e4  # N/m
CRANE_ZETA = 0.3
CRANE_REST = 1.0  # m
CRANE_ATTACH = 0.45  # m above the torso_link origin (shoulder harness)


##
# Policy.
##


class OnnxPolicy:
  def __init__(self, path: str):
    import onnxruntime as ort

    self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    self.input = self.sess.get_inputs()[0].name
    meta = self.sess.get_modelmeta().custom_metadata_map

    def floats(key: str) -> np.ndarray:
      return np.array([float(x) for x in meta[key].split(",")])

    self.joint_names = meta["joint_names"].split(",")
    self.kp = floats("joint_stiffness")
    self.kd = floats("joint_damping")
    self.default_pos = floats("default_joint_pos")
    self.action_scale = floats("action_scale")
    self.obs_names = meta["observation_names"].split(",")
    expected = [
      "base_ang_vel",
      "projected_gravity",
      "joint_pos",
      "joint_vel",
      "actions",
      "command",
    ]
    assert self.obs_names == expected, f"unexpected actor terms {self.obs_names}"
    hist = meta.get("observation_terms_history_length", "")
    self.history = [
      max(int(h), 1) if h not in ("", "None") else 1 for h in hist.split(",")
    ]
    self.buffers: list[list[np.ndarray]] | None = None

  def reset(self) -> None:
    self.buffers = None

  def build(self, terms: list[np.ndarray]) -> np.ndarray:
    """Per-term ring buffers, oldest first, backfilled with the first frame
    after a reset: what mjlab does, and what the robot's policy node must do."""
    if self.buffers is None:
      self.buffers = [[t.copy()] * h for t, h in zip(terms, self.history, strict=True)]
    else:
      for buf, t in zip(self.buffers, terms, strict=True):
        buf.pop(0)
        buf.append(t.copy())
    return np.concatenate([x for buf in self.buffers for x in buf])

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    out = self.sess.run(None, {self.input: obs[None].astype(np.float32)})[0]
    return out[0].astype(np.float64)


class ZeroPolicy:
  """Holds the default pose: checks the bench and the standing PD alone."""

  def __init__(self):
    cfg = C.get_h1_robot_cfg()
    ent = Entity(cfg)
    self.joint_names = [
      j.name for j in ent.spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE
    ]
    self.default_pos = _keyframe_pos(self.joint_names)
    kp, kd = {}, {}
    assert cfg.articulation is not None
    for act in cfg.articulation.actuators:
      for n in self.joint_names:
        if any(_match(pat, n) for pat in act.target_names_expr):
          kp[n], kd[n] = act.stiffness, act.damping
    self.kp = np.array([kp[n] for n in self.joint_names])
    self.kd = np.array([kd[n] for n in self.joint_names])
    self.action_scale = np.ones(len(self.joint_names))

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    return np.zeros(len(self.joint_names))

  def reset(self) -> None:
    pass

  def build(self, terms: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(terms)


def _match(pattern: str, name: str) -> bool:
  import re

  return re.fullmatch(pattern, name) is not None


def _keyframe_pos(joint_names: list[str]) -> np.ndarray:
  q = np.zeros(len(joint_names))
  for i, n in enumerate(joint_names):
    for pat, v in C.STAND_KEYFRAME.joint_pos.items():
      if _match(pat, n):
        q[i] = v
  return q


##
# Robot model and drives.
##


# Link masses [kg] that differ from Unitree's MuJoCo H1 (51.7 kg, this model):
# Unitree's 2025-12 unitree_ros URDF (59.3 kg) and the lab URDF (62.6 kg, the
# robot's weighed mass). Same link CoMs in all three; inertias scaled with the
# masses.
_LEGS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
_ARMS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
_SIDE = {"elbow": "elbow_link_ball_hand"}
MASSES = {
  "model": {},
  "unitree2025": {
    "pelvis": 5.983,
    **{
      f"{s}_{_SIDE.get(p, p + '_link')}": v
      for s in ("left", "right")
      for p, v in zip(
        _LEGS + _ARMS,
        (2.965, 2.715, 4.953, 2.824, 0.725, 1.142, 0.852, 0.862, 0.745),
        strict=True,
      )
    },
  },
  "lab": {
    "pelvis": 10.0,
    "torso_link": 21.5,
    **{
      f"{s}_{_SIDE.get(p, p + '_link')}": v
      for s in ("left", "right")
      for p, v in (("hip_pitch", 5.5), ("ankle", 0.474), ("elbow", 0.723))
    },
  },
}


@dataclass
class Conditions:
  latency_ms: float = 10.0
  friction: float = 0.8
  contact_timeconst: float = 0.02  # MuJoCo solref[0]; 0.005 = stiff floor
  # MuJoCo's soft contacts creep: a sole pushed sideways at 10 % of its load
  # slides millimetres per second although friction holds it (0.6-0.8). Over
  # a minute of standing that reads as centimetres of foot slip that a real
  # sole does not do. noslip_iterations > 0 removes the creep (stillness).
  noslip: int = 0
  # Torso centre of mass shifted forward [m] (the real H1 stands as if ~7 cm).
  com_dx: float = 0.0
  # Link masses (MASSES): Unitree's 2025-12 URDF by default.
  masses: str = "unitree2025"

  def label(self) -> str:
    s = f"lat{self.latency_ms:g}ms_mu{self.friction:g}_tc{self.contact_timeconst:g}"
    s += f"_com{100 * self.com_dx:+g}cm" if self.com_dx else ""
    s += f"_m-{self.masses}" if self.masses != "unitree2025" else ""
    return s + ("_noslip" if self.noslip else "")


class Robot:
  def __init__(self, joint_names: list[str], cond: Conditions):
    ent = Entity(C.get_h1_robot_cfg())
    spec = ent.spec
    for act in list(spec.actuators):
      spec.delete(act)
    floor = spec.worldbody.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      friction=[cond.friction, 0.005, 0.0001],
      solref=[cond.contact_timeconst, 1.0],
    )
    floor.contype = 1
    floor.conaffinity = 1
    floor.priority = 2  # the floor sets friction and stiffness of sole contacts
    spec.option.timestep = PHYS_DT
    spec.option.noslip_iterations = cond.noslip
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for n in joint_names:
      spec.add_actuator(
        name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT, gainprm=[1] + [0] * 9
      )
    self.m = spec.compile()
    self.m.body_ipos[self.m.body("torso_link").id, 0] += cond.com_dx
    self.spec = spec
    self.d = mujoco.MjData(self.m)
    if cond.masses != "model":
      for body, mass in MASSES[cond.masses].items():
        b = self.m.body(body).id
        self.m.body_inertia[b] *= mass / self.m.body_mass[b]
        self.m.body_mass[b] = mass
      mujoco.mj_setConst(self.m, self.d)
    m = self.m
    self.names = joint_names
    jid = [m.joint(n).id for n in joint_names]
    self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
    self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
    self.lo = np.array([m.jnt_range[j, 0] for j in jid])
    self.hi = np.array([m.jnt_range[j, 1] for j in jid])
    self.floor = m.geom("floor").id
    self.pelvis = m.body("pelvis").id
    self.mass = float(m.body_subtreemass[self.pelvis])
    self.bw = self.mass * G
    self.foot_body = {
      "left": m.body("left_ankle_link").id,
      "right": m.body("right_ankle_link").id,
    }
    self.foot_site = {s: m.site(f"{s}_foot").id for s in ("left", "right")}
    self.gyro = m.sensor("imu_ang_vel")
    self.upvec = m.sensor("imu_upvector")
    self.imu_site = m.site("imu_in_torso").id
    self.robot_geoms = set(np.where(m.geom_bodyid > 0)[0].tolist())

    # Motor curve of every joint.
    self.peak = np.zeros(len(joint_names))
    self.x1 = np.zeros(len(joint_names))
    self.x2 = np.zeros(len(joint_names))
    self.brake = np.zeros(len(joint_names))
    for i, n in enumerate(joint_names):
      pats, y1, x1, x2, y2 = next(
        mo for mo in MOTORS if any(_match(p, n) for p in mo[0])
      )
      self.peak[i], self.x1[i], self.x2[i], self.brake[i] = y1, x1, x2, y2
    self.rated = np.zeros(len(joint_names))
    for i, n in enumerate(joint_names):
      self.rated[i] = next(v for p, v in C.H1_RATED_TORQUE.items() if _match(p, n))
    self.t_over = np.zeros(len(joint_names))

  def sole_down_speed(self, side: str) -> float:
    """Downward speed of the fastest sole point (heel, toe, edges) [m/s]."""
    m, d = self.m, self.d
    b = self.foot_body[side]
    jac = np.zeros((3, m.nv))
    best = 0.0
    R = d.xmat[b].reshape(3, 3)
    for local in SOLE_POINTS:
      mujoco.mj_jac(m, d, jac, None, d.xpos[b] + R @ np.array(local), b)
      best = max(best, -float(jac[2] @ d.qvel))
    return best

  def reset(self, default_pos: np.ndarray) -> None:
    m, d = self.m, self.d
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = C.STAND_KEYFRAME.pos
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[self.qadr] = default_pos
    mujoco.mj_forward(m, d)
    # Lower the robot onto the floor.
    lowest = min(d.site_xpos[self.foot_site[s], 2] for s in ("left", "right"))
    d.qpos[2] -= lowest - 0.0
    mujoco.mj_forward(m, d)
    self.t_over[:] = 0

  def q(self) -> np.ndarray:
    return self.d.qpos[self.qadr].copy()

  def qd(self) -> np.ndarray:
    return self.d.qvel[self.vadr].copy()

  def imu(self) -> tuple[np.ndarray, np.ndarray]:
    d = self.d
    gyro = d.sensordata[self.gyro.adr[0] : self.gyro.adr[0] + 3].copy()
    up = d.sensordata[self.upvec.adr[0] : self.upvec.adr[0] + 3].copy()
    return gyro, -up

  def drive(self, tau_cmd: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Motor limits: Unitree's torque-speed curve when motoring (torque and speed
    in the same direction), the higher braking limit otherwise."""
    w = np.abs(qd)
    line = self.peak * np.clip((self.x2 - w) / (self.x2 - self.x1), 0.0, 1.0)
    motoring = tau_cmd * qd > 0
    lim = np.where(motoring, line, self.brake)
    tau = np.clip(tau_cmd, -lim, lim)
    above = np.abs(tau) > self.rated
    self.t_over = np.where(above, self.t_over + PHYS_DT, 0.0)
    return tau


##
# Scenarios.
##


@dataclass
class Scenario:
  name: str
  duration: float
  # (t_start, vx, vy, wz): piecewise constant commands.
  commands: list[tuple[float, float, float, float]]
  # (t, dvx, dvy): pelvis velocity kicks.
  pushes: list[tuple[float, float, float]] = field(default_factory=list)
  # Crane hook schedule (t, h), linear in between: h is the hook height above
  # the point where the rope carries the whole weight with the feet just on the
  # floor (h > 0: hanging h m up; h < -weight/k: slack).
  crane: list[tuple[float, float]] | None = None
  # Switch to the walking policy (--walk) at this time.
  walk_at: float | None = None
  # Random initial joint offsets (rad, uniform +-), seeded.
  joint_offset: float = 0.0

  def hook(self, t: float) -> float:
    assert self.crane is not None
    ts = [k[0] for k in self.crane]
    hs = [k[1] for k in self.crane]
    return float(np.interp(t, ts, hs))

  def command(self, t: float) -> np.ndarray:
    c = np.zeros(3)
    for t0, vx, vy, wz in self.commands:
      if t >= t0:
        c = np.array([vx, vy, wz])
    return c


SCENARIOS = {
  "stand": Scenario("stand", 12, [(0, 0, 0, 0)]),
  "walk_0.3": Scenario("walk_0.3", 16, [(0, 0, 0, 0), (2, 0.3, 0, 0), (11, 0, 0, 0)]),
  "walk_0.6": Scenario("walk_0.6", 16, [(0, 0, 0, 0), (2, 0.6, 0, 0), (11, 0, 0, 0)]),
  "back_0.3": Scenario("back_0.3", 14, [(0, 0, 0, 0), (2, -0.3, 0, 0), (9, 0, 0, 0)]),
  "side_left": Scenario("side_left", 14, [(0, 0, 0, 0), (2, 0, 0.3, 0), (9, 0, 0, 0)]),
  "side_right": Scenario(
    "side_right", 14, [(0, 0, 0, 0), (2, 0, -0.3, 0), (9, 0, 0, 0)]
  ),
  "turn": Scenario(
    "turn", 14, [(0, 0, 0, 0), (2, 0, 0, 0.4), (6, 0, 0, -0.4), (10, 0, 0, 0)]
  ),
  "turn_slow": Scenario(
    "turn_slow",
    14,
    [(0, 0, 0, 0), (2, 0, 0, 0.2), (6, 0, 0, 0), (8, 0, 0, -0.2), (12, 0, 0, 0)],
  ),
  "push_stand": Scenario(
    "push_stand",
    14,
    [(0, 0, 0, 0)],
    [(3, 0.4, 0), (6, 0, 0.4), (9, -0.4, 0), (12, 0, -0.4)],
  ),
  "push_walk": Scenario(
    "push_walk",
    14,
    [(0, 0, 0, 0), (2, 0.3, 0, 0), (12, 0, 0, 0)],
    [(5, 0, 0.3), (8, 0, -0.3)],
  ),
}

_SLACK = -0.2  # m: the rope slack once the robot stands (stretch at full weight 0.051)

SCENARIOS.update(
  {
    "crane_hang": Scenario(
      "crane_hang",
      15,
      [(0, 0, 0, 0)],
      [(4, 0.3, 0), (8, 0, 0.3), (11, -0.3, 0)],
      crane=[(0, 0.1), (15, 0.1)],
    ),
    "crane_odd_start": Scenario(
      "crane_odd_start",
      10,
      [(0, 0, 0, 0)],
      crane=[(0, 0.1), (10, 0.1)],
      joint_offset=0.15,
    ),
    "crane_lower": Scenario(
      "crane_lower",
      16,
      [(0, 0, 0, 0)],
      crane=[(0, 0.15), (3, 0.15), (3 + 0.35 / 0.05, _SLACK), (16, _SLACK)],
    ),
    "crane_lower_fast": Scenario(
      "crane_lower_fast",
      12,
      [(0, 0, 0, 0)],
      crane=[(0, 0.15), (2, 0.15), (2 + 0.35 / 0.2, _SLACK), (12, _SLACK)],
    ),
    "crane_partial_push": Scenario(
      "crane_partial_push",
      16,
      [(0, 0, 0, 0)],
      [(8, 0.3, 0), (11, 0, 0.3), (14, -0.3, 0)],
      crane=[(0, 0.1), (2, 0.1), (5, -0.05), (16, -0.05)],
    ),
    "crane_relift": Scenario(
      "crane_relift",
      22,
      [(0, 0, 0, 0)],
      crane=[(0, 0.1), (2, 0.1), (8, _SLACK), (12, _SLACK), (18, 0.1), (22, 0.1)],
    ),
    "crane_to_walk": Scenario(
      "crane_to_walk",
      22,
      [(0, 0, 0, 0), (12, 0.3, 0, 0), (18, 0, 0, 0)],
      crane=[(0, 0.1), (2, 0.1), (8, _SLACK), (22, _SLACK)],
      walk_at=10.0,
    ),
  }
)

SCENARIOS.update(
  {
    "stand_60": Scenario("stand_60", 63, [(0, 0, 0, 0)]),
    "crane_lower_60": Scenario(
      "crane_lower_60",
      3 + 0.35 / 0.05 + 63,
      [(0, 0, 0, 0)],
      crane=[(0, 0.15), (3, 0.15), (3 + 0.35 / 0.05, _SLACK), (80, _SLACK)],
    ),
  }
)

SUITES = {
  "still": [  # the floor without contact creep (see Conditions.noslip)
    ("stand_60", {"noslip": 10}),
    ("stand_60", {"latency_ms": 20.0, "friction": 0.4, "noslip": 10}),
    ("stand_60", {"contact_timeconst": 0.005, "noslip": 10}),
    ("stand_60", {}),  # soft floor with creep: slip expected, steps still 0
    ("crane_lower_60", {"noslip": 10}),
    ("crane_hang", {"noslip": 10}),
    ("crane_partial_push", {"noslip": 10}),
    ("crane_relift", {"noslip": 10}),
    ("push_stand", {"noslip": 10}),
  ],
  "com": [  # centre of mass forward, as the real robot
    ("stand_60", {"noslip": 10, "com_dx": 0.06}),
    ("stand_60", {"noslip": 10, "com_dx": 0.09}),
    ("crane_lower_60", {"noslip": 10, "com_dx": 0.08}),
    ("push_stand", {"noslip": 10, "com_dx": 0.08}),
    ("walk_0.3", {"com_dx": 0.08}),
    ("walk_0.6", {"com_dx": 0.08}),
    ("turn", {"com_dx": 0.08}),
    ("push_walk", {"com_dx": 0.08}),
  ],
  "quick": [
    ("stand", {}),
    ("walk_0.3", {}),
    ("side_left", {}),
    ("turn", {}),
    ("turn_slow", {}),
    ("push_stand", {}),
  ],
  "full": [
    *((s, {}) for s in SCENARIOS),
    ("walk_0.3", {"latency_ms": 20.0}),
    ("walk_0.3", {"contact_timeconst": 0.005}),
    ("walk_0.6", {"contact_timeconst": 0.005}),
    ("walk_0.3", {"friction": 0.4}),
    ("push_stand", {"latency_ms": 20.0, "contact_timeconst": 0.005}),
  ],
  "stand": [
    ("crane_hang", {}),
    ("crane_odd_start", {}),
    ("crane_lower", {}),
    ("crane_lower_fast", {}),
    ("crane_partial_push", {}),
    ("crane_relift", {}),
    ("stand", {}),
    ("push_stand", {}),
    ("crane_lower", {"latency_ms": 20.0, "contact_timeconst": 0.005}),
    ("crane_lower", {"friction": 0.4}),
    ("crane_to_walk", {}),
  ],
}


##
# Run.
##


def run(
  policy,
  scen: Scenario,
  cond: Conditions,
  viewer: bool = False,
  walk=None,
  standing_checks: bool = False,
) -> dict:
  names = policy.joint_names
  robot = Robot(names, cond)
  m, d = robot.m, robot.d
  default = policy.default_pos
  robot.reset(default)
  policy.reset()
  stand_policy = policy
  if scen.walk_at is not None:
    assert walk is not None, f"{scen.name} needs --walk"
    assert walk.joint_names == names
    walk.reset()
  if scen.joint_offset:
    rng = np.random.default_rng(0)
    d.qpos[robot.qadr] += rng.uniform(-scen.joint_offset, scen.joint_offset, len(names))
    d.qpos[robot.qadr] = np.clip(d.qpos[robot.qadr], robot.lo, robot.hi)
  torso = m.body("torso_link").id
  crane_e = robot.bw / CRANE_K
  crane_c = 2 * CRANE_ZETA * math.sqrt(CRANE_K * robot.mass)
  hook_xyz = None
  if scen.crane is not None:
    mujoco.mj_forward(m, d)
    attach0 = d.xpos[torso] + d.xmat[torso].reshape(3, 3)[:, 2] * CRANE_ATTACH
    # Feet on the floor at h = 0; lifted by h(0) if positive.
    d.qpos[2] += max(scen.hook(0.0), 0.0)
    mujoco.mj_forward(m, d)
    hook_xyz = attach0.copy()
    hook_base = attach0[2] + CRANE_REST + crane_e
  jacp = np.zeros((3, m.nv))
  n = len(names)
  last_action = np.zeros(n)
  target = default.copy()
  lat_steps = int(round(cond.latency_ms / 1000 / PHYS_DT))
  queue: list[tuple[int, np.ndarray]] = []

  r: dict = {
    "fell": False,
    "fall_time": None,
    "ground_contact_other": [],
    "self_collision_steps": 0,
    "self_collision_max_n": 0.0,
    "sole_force_max_bw": 0.0,
    "sole_force_20ms_max_bw": 0.0,
    "loading_rate_max_bw_s": 0.0,
    "touchdowns": 0,
    "touchdown_speed_max": 0.0,
    "touchdown_speed_mean": 0.0,
    "slap_speed_max": 0.0,
    "joint_limit_steps": {},
    "torque_peak_ratio_max": {},
    "time_above_continuous_max_s": 0.0,
    "tracking": [],
    "rest_drift_m": 0.0,
    "rest_torso_dev_deg": 0.0,
    "rest_leg_dev_max_deg": 0.0,
    "rest_liftoffs": 0,
    "torque_jitter": 0.0,
    "joint_speed_max": 0.0,
    "joint_speed_max_joint": "",
    "target_step_max": 0.0,
    "hold_dev_max_deg": 0.0,
    "hold_dev_max_joint": "",
    "crane_support_max": 0.0,
  }
  still = scen.name.endswith("_60")
  still_t0 = None  # start of the strict window (3 s into the final rest)
  still_q = None  # running min, max of q
  still_tilt: list[float] = []
  still_anchor = None
  foot_anchor: dict[str, np.ndarray | None] = {"left": None, "right": None}
  still_steps = 0
  still_slip = 0.0
  support_now = 0.0
  prev_target = None
  peak = robot.peak
  tau_ratio_max = np.zeros(n)
  torso_i = names.index("torso_joint")
  leg_i = [
    i for i, j in enumerate(names) if any(k in j for k in ("hip", "knee", "ankle"))
  ]
  lim_steps = np.zeros(n, dtype=int)
  in_contact = {"left": True, "right": True}
  prev_speed = {"left": 0.0, "right": 0.0}
  f_hist = {s: [0.0] * 11 for s in ("left", "right")}
  f_avg: dict[str, list[float]] = {"left": [], "right": []}
  td_speeds: list[float] = []
  slap_speeds: list[float] = []
  swings: list[float] = []
  pelvis_vz_td: list[float] = []
  liftoff_t: dict[str, float | None] = {"left": None, "right": None}
  moving_steps = flight_steps = 0
  jitter = []
  tau_prev = tau_prev2 = np.zeros(n)
  rest_anchor = None
  rest_liftoffs = 0
  track_acc: dict[tuple, list] = {}
  steps = int(scen.duration / PHYS_DT)
  pushes = {int(round(t / PHYS_DT)): (dvx, dvy) for t, dvx, dvy in scen.pushes}

  view = None
  if viewer:
    from mujoco import viewer as mj_viewer

    view = mj_viewer.launch_passive(m, d)
  wall0 = time.time()

  for k in range(steps):
    t = k * PHYS_DT
    cmd = scen.command(t)
    if scen.walk_at is not None and t >= scen.walk_at and policy is stand_policy:
      policy = walk
    if k % DECIM == 0:
      gyro, grav = robot.imu()
      terms = [gyro, grav, robot.q() - default, robot.qd(), last_action, cmd]
      obs = policy.build(terms)
      if scen.walk_at is not None and policy is stand_policy:
        walk.build(terms)  # history kept warm for the switch
      action = policy(obs)
      last_action = action
      new_target = default + policy.action_scale * action
      if prev_target is not None and t >= SETTLE_S and policy is stand_policy:
        jump = policy.kp * np.abs(new_target - prev_target) / peak
        j = int(np.argmax(jump))
        if jump[j] > r["target_step_max"]:
          r["target_step_max"] = float(jump[j])
          r["target_step_max_at"] = f"{names[j]} t={t:.2f}"
      prev_target = new_target
      queue.append((k + lat_steps, new_target))
    while queue and queue[0][0] <= k:
      target = queue.pop(0)[1]
    if k in pushes:
      dvx, dvy = pushes[k]
      d.qvel[0] += dvx
      d.qvel[1] += dvy

    if hook_xyz is not None:
      R = d.xmat[torso].reshape(3, 3)
      attach = d.xpos[torso] + R[:, 2] * CRANE_ATTACH
      hook_xyz[2] = hook_base + scen.hook(t)
      if scen.walk_at is not None and t >= scen.walk_at:
        hook_xyz[:2] = attach[:2]  # the gantry follows the walking robot
      hook_vz = (scen.hook(t + PHYS_DT) - scen.hook(t)) / PHYS_DT
      mujoco.mj_jac(m, d, jacp, None, attach, torso)
      v_attach = jacp @ d.qvel
      dvec = hook_xyz - attach
      dist = float(np.linalg.norm(dvec))
      u = dvec / max(dist, 1e-6)
      stretch = dist - CRANE_REST
      rate = hook_vz * u[2] - float(v_attach @ u)
      tension = max(CRANE_K * stretch + crane_c * rate, 0.0) if stretch > 0 else 0.0
      f = u * tension
      support_now = tension / robot.bw
      d.xfrc_applied[torso, :3] = f
      d.xfrc_applied[torso, 3:] = np.cross(attach - d.xipos[torso], f)
      if t >= SETTLE_S:
        r["crane_support_max"] = max(r["crane_support_max"], tension / robot.bw)

    q, qd = robot.q(), robot.qd()
    if t >= SETTLE_S and policy is stand_policy:
      j = int(np.argmax(np.abs(qd)))
      if abs(qd[j]) > r["joint_speed_max"]:
        r["joint_speed_max"] = float(abs(qd[j]))
        r["joint_speed_max_joint"] = names[j]
      dev = np.degrees(np.abs(q - default))
      j = int(np.argmax(dev))
      if dev[j] > r["hold_dev_max_deg"] and policy is stand_policy:
        r["hold_dev_max_deg"] = float(dev[j])
        r["hold_dev_max_joint"] = names[j]
    tau_cmd = policy.kp * (target - q) - policy.kd * qd
    tau = robot.drive(tau_cmd, qd)
    d.ctrl[:] = tau
    mujoco.mj_step(m, d)

    # Statistics skip the first second: the robot is dropped onto the floor.
    settled = t >= SETTLE_S
    # Torques and limits.
    if settled:
      tau_ratio_max = np.maximum(tau_ratio_max, np.abs(tau) / peak)
      near = (q - robot.lo < 0.01) | (robot.hi - q < 0.01)
      lim_steps += near
    jitter.append(float(np.mean(np.abs(tau - 2 * tau_prev + tau_prev2))))
    tau_prev2, tau_prev = tau_prev, tau
    if settled and float(robot.t_over.max()) > r["time_above_continuous_max_s"]:
      r["time_above_continuous_max_s"] = float(robot.t_over.max())
      r["time_above_continuous_joint"] = names[int(np.argmax(robot.t_over))]

    # Contacts.
    sole = {"left": 0.0, "right": 0.0}
    f6 = np.zeros(6)
    for ci in range(d.ncon):
      c = d.contact[ci]
      g1, g2 = c.geom1, c.geom2
      if robot.floor in (g1, g2):
        other = g2 if g1 == robot.floor else g1
        body = m.geom_bodyid[other]
        mujoco.mj_contactForce(m, d, ci, f6)
        if body == robot.foot_body["left"]:
          sole["left"] += f6[0]
        elif body == robot.foot_body["right"]:
          sole["right"] += f6[0]
        elif f6[0] > 1.0:
          gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other)
          if gname not in r["ground_contact_other"]:
            r["ground_contact_other"].append(gname)
      elif g1 in robot.robot_geoms and g2 in robot.robot_geoms:
        mujoco.mj_contactForce(m, d, ci, f6)
        r["self_collision_steps"] += 1
        r["self_collision_max_n"] = max(r["self_collision_max_n"], float(f6[0]))
    for s in ("left", "right"):
      f_hist[s].append(sole[s])
      f_hist[s].pop(0)
      f_avg[s].append(sole[s])
      if len(f_avg[s]) > 20:
        f_avg[s].pop(0)
      if settled:
        r["sole_force_max_bw"] = max(r["sole_force_max_bw"], sole[s] / robot.bw)
        r["sole_force_20ms_max_bw"] = max(
          r["sole_force_20ms_max_bw"], float(np.mean(f_avg[s])) / robot.bw
        )
        rate = (f_hist[s][-1] - f_hist[s][0]) / 0.01 / robot.bw
        r["loading_rate_max_bw_s"] = max(r["loading_rate_max_bw_s"], rate)
      v = np.zeros(6)
      mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, robot.foot_site[s], v, 0)
      # The faster of the foot site and the fastest sole point moving down
      # (heel strikes, forefoot slaps).
      sole_down = robot.sole_down_speed(s)
      speed = max(float(np.linalg.norm(v[3:])), sole_down)
      now = sole[s] > CONTACT_ON
      if now and in_contact[s] and settled:
        r["slap_speed_max"] = max(r["slap_speed_max"], sole_down)
        slap_speeds.append(sole_down)
      if not now and in_contact[s]:
        liftoff_t[s] = t
      if now and not in_contact[s] and settled and liftoff_t[s] is not None:
        swings.append(t - liftoff_t[s])
      if now and not in_contact[s] and settled:
        td_speeds.append(prev_speed[s])
        pelvis_vz_td.append(float(-d.qvel[2]))
        if np.allclose(cmd, 0) and rest_anchor is not None:
          rest_liftoffs += 1
        if still_t0 is not None:
          still_steps += 1
      in_contact[s] = now
      prev_speed[s] = speed

    if settled and not np.allclose(cmd, 0):
      moving_steps += 1
      if not any(in_contact.values()):
        flight_steps += 1

    # Rest: drift and steps after 2 s at zero command.
    base_xy = d.qpos[0:2].copy()
    zero_since = max((t0 for t0, *c in scen.commands if t0 <= t), default=0.0)
    at_rest = (
      np.allclose(cmd, 0)
      and t - zero_since > 2.0
      and not any(abs(t - tp) < 3.0 for tp, *_ in scen.pushes)
    )
    if at_rest:
      dev = np.degrees(np.abs(q - default))
      r["rest_torso_dev_deg"] = max(r["rest_torso_dev_deg"], float(dev[torso_i]))
      r["rest_leg_dev_max_deg"] = max(
        r["rest_leg_dev_max_deg"], float(dev[leg_i].max())
      )
      if rest_anchor is None:
        rest_anchor = base_xy
      r["rest_drift_m"] = max(
        r["rest_drift_m"], float(np.linalg.norm(base_xy - rest_anchor))
      )
    else:
      rest_anchor = None
    # Strict stillness: on the floor (no rope support), at rest for 3 s.
    if still and at_rest:
      if still_t0 is None and support_now < 0.02 and t - zero_since > 3.0:
        if scen.crane is None or t > scen.crane[-2][0] + 3.0:
          still_t0 = t
          still_anchor = base_xy
      if still_t0 is not None:
        qq = q.copy()
        still_q = (
          (qq, qq.copy())
          if still_q is None
          else (np.minimum(still_q[0], qq), np.maximum(still_q[1], qq))
        )
        tz = d.xmat[torso].reshape(3, 3)[2, 2]
        still_tilt.append(math.degrees(math.acos(min(1.0, float(tz)))))
        for s_ in ("left", "right"):
          xy = d.site_xpos[robot.foot_site[s_], :2].copy()
          if not in_contact[s_]:
            foot_anchor[s_] = None
          elif foot_anchor[s_] is None:
            foot_anchor[s_] = xy
          else:
            still_slip = max(still_slip, float(np.linalg.norm(xy - foot_anchor[s_])))

    # Tracking: heading-frame base velocity, after 2 s under a command.
    if not np.allclose(cmd, 0) and t - zero_since > 2.0:
      quat = d.qpos[3:7]
      yaw = math.atan2(
        2 * (quat[0] * quat[3] + quat[1] * quat[2]),
        1 - 2 * (quat[2] ** 2 + quat[3] ** 2),
      )
      vx, vy = d.qvel[0], d.qvel[1]
      v_h = (
        math.cos(yaw) * vx + math.sin(yaw) * vy,
        -math.sin(yaw) * vx + math.cos(yaw) * vy,
      )
      track_acc.setdefault(tuple(cmd), []).append((v_h[0], v_h[1], d.qvel[5]))

    # Falls.
    z = d.xpos[robot.pelvis, 2]
    up_z = d.xmat[robot.pelvis].reshape(3, 3)[2, 2]
    if z < FALL_HEIGHT or up_z < 0.5:
      r["fell"] = True
      r["fall_time"] = round(t, 3)
      break

    if view is not None:
      if not view.is_running():
        break
      view.sync()
      lag = (k + 1) * PHYS_DT - (time.time() - wall0)
      if lag > 0:
        time.sleep(lag)

  if view is not None:
    view.close()

  r["touchdowns"] = len(td_speeds)
  if td_speeds:
    r["touchdown_speed_max"] = float(np.max(td_speeds))
    r["touchdown_speed_mean"] = float(np.mean(td_speeds))
    r["touchdown_speed_p95"] = float(np.percentile(td_speeds, 95))
  r["rest_liftoffs"] = rest_liftoffs
  if still:
    if still_t0 is None or still_q is None:
      r["still"] = None
    else:
      r["still"] = {
        "window_s": round(scen.duration - still_t0, 1),
        "still_steps": still_steps,
        "still_drift_m": float(np.linalg.norm(d.qpos[0:2] - still_anchor)),
        "still_foot_slip_m": still_slip,
        "still_tilt_deg": float(np.max(still_tilt)),
        "still_tilt_ptp_deg": float(np.ptp(still_tilt)),
        "still_joint_ptp_deg": float(np.degrees(np.max(still_q[1] - still_q[0]))),
        "still_joint_ptp_joint": names[int(np.argmax(still_q[1] - still_q[0]))],
      }
  r["slap_speed_p99"] = float(np.percentile(slap_speeds, 99)) if slap_speeds else 0.0
  r["swing_time_mean"] = float(np.mean(swings)) if swings else 0.0
  r["swing_time_max"] = float(np.max(swings)) if swings else 0.0
  r["flight_fraction"] = flight_steps / max(moving_steps, 1)
  r["pelvis_fall_speed_td_mean"] = float(np.mean(pelvis_vz_td)) if pelvis_vz_td else 0.0
  r["pelvis_fall_speed_td_max"] = float(np.max(pelvis_vz_td)) if pelvis_vz_td else 0.0
  r["torque_jitter"] = float(np.mean(jitter)) if jitter else 0.0
  r["torque_peak_ratio_max"] = {
    names[i]: round(float(tau_ratio_max[i]), 3) for i in np.argsort(-tau_ratio_max)[:6]
  }
  r["joint_limit_steps"] = {
    names[i]: int(lim_steps[i]) for i in np.where(lim_steps > 0)[0]
  }
  for c, vals in track_acc.items():
    v = np.mean(np.array(vals), axis=0)
    cmd_norm = max(abs(c[0]), abs(c[1]), abs(c[2]))
    axis = int(np.argmax(np.abs(c)))
    r["tracking"].append(
      {
        "cmd": list(c),
        "achieved": [round(float(x), 3) for x in v],
        "ratio": round(float(v[axis] / c[axis]), 2) if cmd_norm > 0 else None,
      }
    )
  r["standing_checks"] = standing_checks
  r["verdict"], r["issues"] = verdict(r)
  return r


def verdict(r: dict) -> tuple[str, list[str]]:
  issues: list[tuple[str, str]] = []

  def check(key: str, value: float, higher_is_worse: bool = True):
    warn, fail = CRIT[key]
    bad = (lambda a, b: a > b) if higher_is_worse else (lambda a, b: a < b)
    if bad(value, fail):
      issues.append(("FAIL", f"{key}={value:.2f}"))
    elif bad(value, warn):
      issues.append(("WARN", f"{key}={value:.2f}"))

  if r["fell"]:
    issues.append(("FAIL", f"fall at {r['fall_time']} s"))
  if r["ground_contact_other"]:
    issues.append(("FAIL", f"ground contact: {','.join(r['ground_contact_other'])}"))
  if r["self_collision_max_n"] > 10:
    issues.append(("FAIL", f"self collision {r['self_collision_max_n']:.0f} N"))
  check("sole_force_bw", r["sole_force_max_bw"])
  check("loading_rate_bw_s", r["loading_rate_max_bw_s"])
  check("touchdown_speed", r.get("touchdown_speed_p95", 0.0))
  check("slap_speed", r.get("slap_speed_p99", 0.0))
  check("time_above_continuous_s", r["time_above_continuous_max_s"])
  if r.get("standing_checks"):
    check("joint_speed_max", r["joint_speed_max"])
    check("target_step_max", r["target_step_max"])
    check("hold_dev_max_deg", r["hold_dev_max_deg"])
  for tr in r["tracking"]:
    if tr["ratio"] is not None:
      check("tracking_ratio", tr["ratio"], higher_is_worse=False)
  if "still" in r:
    st = r["still"]
    if st is None:
      issues.append(("FAIL", "never at rest on the floor"))
    else:
      for key, (warn, fail) in STILL.items():
        v = st[key]
        if v > fail:
          issues.append(("FAIL", f"{key}={v:.3g}"))
        elif v > warn:
          issues.append(("WARN", f"{key}={v:.3g}"))
  if r["flight_fraction"] > 0.02:
    issues.append(
      ("FAIL", f"both feet in the air {100 * r['flight_fraction']:.0f}% of the walk")
    )
  if r["swing_time_mean"] > 0.5:
    issues.append(("WARN", f"long swings {r['swing_time_mean']:.2f} s"))
  if r["rest_liftoffs"] > 2:
    issues.append(("WARN", f"{r['rest_liftoffs']} steps at rest"))
  if r["rest_torso_dev_deg"] > 5.0:
    issues.append(("WARN", f"torso twisted {r['rest_torso_dev_deg']:.0f} deg at rest"))
  if r["rest_drift_m"] > 0.3:
    issues.append(("WARN", f"rest drift {r['rest_drift_m']:.2f} m"))
  if r["joint_limit_steps"]:
    worst = max(r["joint_limit_steps"].items(), key=lambda x: x[1])
    issues.append(("WARN", f"joint limit {worst[0]} {worst[1]} ms"))
  level = (
    "FAIL" if any(i[0] == "FAIL" for i in issues) else ("WARN" if issues else "PASS")
  )
  return level, [f"{a}: {b}" for a, b in issues]


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("onnx", nargs="?")
  p.add_argument("--zero-policy", action="store_true")
  p.add_argument("--suite", choices=list(SUITES), default="quick")
  p.add_argument("--scenario", choices=list(SCENARIOS))
  p.add_argument("--latency-ms", type=float)
  p.add_argument("--friction", type=float)
  p.add_argument("--contact-timeconst", type=float)
  p.add_argument("--noslip", type=int, help="MuJoCo noslip iterations")
  p.add_argument(
    "--masses",
    choices=list(MASSES),
    help="link masses: unitree2025 (59.3 kg, default), lab (62.6 kg), model (51.7 kg)",
  )
  p.add_argument("--viewer", action="store_true")
  p.add_argument("--out", help="JSON report path")
  p.add_argument("--walk", help="walking policy ONNX for crane_to_walk")
  a = p.parse_args()
  assert a.onnx or a.zero_policy, "give an ONNX file or --zero-policy"
  policy = ZeroPolicy() if a.zero_policy else OnnxPolicy(a.onnx)
  walk = OnnxPolicy(a.walk) if a.walk else None

  overrides = {
    k: v
    for k, v in (
      ("latency_ms", a.latency_ms),
      ("friction", a.friction),
      ("contact_timeconst", a.contact_timeconst),
      ("noslip", a.noslip),
      ("masses", a.masses),
    )
    if v is not None
  }
  runs = [(a.scenario, {})] if a.scenario else SUITES[a.suite]
  report = []
  worst = "PASS"
  for name, cond_kw in runs:
    cond = Conditions(**{**cond_kw, **overrides})
    t0 = time.time()
    scen = SCENARIOS[name]
    if scen.walk_at is not None and walk is None:
      print(f"skip {name}: needs --walk")
      continue
    r = run(
      policy,
      scen,
      cond,
      viewer=a.viewer,
      walk=walk,
      standing_checks=a.suite == "stand" or name.startswith("crane"),
    )
    r.update(scenario=name, conditions=asdict(cond), wall_s=round(time.time() - t0, 1))
    report.append(r)
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    worst = max(worst, r["verdict"], key=order.__getitem__)
    track = " ".join(f"{t['ratio']}" for t in r["tracking"] if t["ratio"] is not None)
    print(
      f"{r['verdict']:4s} {name:11s} {cond.label():26s} "
      f"sole {r['sole_force_max_bw']:.2f}BW (20ms {r['sole_force_20ms_max_bw']:.2f})  rate {r['loading_rate_max_bw_s']:.0f}BW/s  "
      f"td {r.get('touchdown_speed_p95', 0):.2f}m/s slap {r.get('slap_speed_p99', 0):.2f}  swing {r['swing_time_mean']:.2f}s pelvis↓ {r['pelvis_fall_speed_td_mean']:.2f}m/s flight {100 * r['flight_fraction']:.0f}%  "
      f">rated {r['time_above_continuous_max_s']:.2f}s  track {track or '-'}"
    )
    if r["standing_checks"]:
      print(
        f"       hold: dev {r['hold_dev_max_deg']:.1f}deg ({r['hold_dev_max_joint']})  "
        f"qd {r['joint_speed_max']:.2f}rad/s ({r['joint_speed_max_joint']})  "
        f"target step {100 * r['target_step_max']:.0f}% peak ({r.get('target_step_max_at', '')})  crane max {r['crane_support_max']:.2f}W"
      )
    if r.get("still"):
      st = r["still"]
      print(
        f"       still ({st['window_s']} s): steps {st['still_steps']}  drift {100 * st['still_drift_m']:.1f} cm  "
        f"foot slip {1000 * st['still_foot_slip_m']:.1f} mm  torso tilt {st['still_tilt_deg']:.1f} deg "
        f"(ptp {st['still_tilt_ptp_deg']:.2f})  joints ptp {st['still_joint_ptp_deg']:.2f} deg ({st['still_joint_ptp_joint']})"
      )
    for issue in r["issues"]:
      print(f"       {issue}")
  print(f"\nOverall: {worst}")
  if a.out:
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"report: {a.out}")


if __name__ == "__main__":
  main()
