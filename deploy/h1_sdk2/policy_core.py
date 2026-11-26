"""H1 locomotion policy core: ONNX inference and observation bookkeeping.

Pure numpy + onnxruntime: the unitree_sdk2 controller wraps it, and it can be
tested on its own. It reproduces exactly what the policy saw in training (mjlab)
and on the deployment bench (scripts/h1/deploy_bench.py):

  observation, per policy step (50 Hz), each term kept as a history of the last
  10 steps (oldest first, flattened per term), backfilled with the first frame
  after a (re)start:
    base_ang_vel       torso IMU gyroscope, IMU frame [rad/s]
    projected_gravity  gravity direction in the IMU frame (unit vector)
    joint_pos          joint positions - default_joint_pos [rad]
    joint_vel          joint velocities [rad/s]
    actions            previous raw policy output
    command            (vx, vy, wz)
  action -> joint position targets: default_joint_pos + action_scale * action

Joint vectors are in the ONNX metadata `joint_names` order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

EXPECTED_TERMS = [
  "base_ang_vel",
  "projected_gravity",
  "joint_pos",
  "joint_vel",
  "actions",
  "command",
]


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
  """World gravity direction (0, 0, -1) expressed in the IMU frame, from the
  IMU orientation (IMU frame -> world, quaternion w, x, y, z)."""
  w, x, y, z = quat_wxyz / np.linalg.norm(quat_wxyz)
  # Third row of the rotation matrix (world z in IMU coordinates), negated.
  return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


@dataclass
class PolicyMetadata:
  joint_names: list[str]
  default_joint_pos: np.ndarray
  action_scale: np.ndarray
  kp: np.ndarray
  kd: np.ndarray
  history: list[int]


class LocomotionPolicy:
  """ONNX policy with the observation history of training."""

  def __init__(self, onnx_path: str, num_threads: int = 1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    self.session = ort.InferenceSession(
      onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    self.input_name = self.session.get_inputs()[0].name
    meta = self.session.get_modelmeta().custom_metadata_map

    def floats(key: str) -> np.ndarray:
      return np.array([float(v) for v in meta[key].split(",")], dtype=np.float64)

    names = meta["observation_names"].split(",")
    if names != EXPECTED_TERMS:
      raise ValueError(
        f"unexpected observation terms {names}, expected {EXPECTED_TERMS}"
      )
    hist = meta.get("observation_terms_history_length", "")
    history = [max(int(h), 1) for h in hist.split(",")] if hist else [1] * len(names)
    self.meta = PolicyMetadata(
      joint_names=meta["joint_names"].split(","),
      default_joint_pos=floats("default_joint_pos"),
      action_scale=floats("action_scale"),
      kp=floats("joint_stiffness"),
      kd=floats("joint_damping"),
      history=history,
    )
    n = len(self.meta.joint_names)
    for key in ("default_joint_pos", "action_scale", "kp", "kd"):
      if len(getattr(self.meta, key)) != n:
        raise ValueError(f"metadata {key} has the wrong length")
    self.num_joints = n
    self.obs_dim = int(self.session.get_inputs()[0].shape[-1])
    expected = sum(h * d for h, d in zip(history, (3, 3, n, n, n, 3), strict=True))
    if expected != self.obs_dim:
      raise ValueError(f"observation size {expected} != ONNX input {self.obs_dim}")
    self.reset()

  def reset(self) -> None:
    """Call at (re)start: the next step backfills the history with its frame and
    the previous action is zero."""
    self._buffers: list[list[np.ndarray]] | None = None
    self.last_action = np.zeros(self.num_joints)

  def observe(
    self,
    gyro: np.ndarray,
    gravity: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    command: np.ndarray,
    last_action: np.ndarray | None = None,
  ) -> np.ndarray:
    """Push one frame into the history and return the observation, without
    running the network: keeps an inactive policy ready to take over (its
    history then holds what the robot did). `last_action`: the action actually
    applied (the active policy's), default this policy's own."""
    if last_action is not None:
      self.last_action = np.asarray(last_action, dtype=np.float64).copy()
    terms = [
      np.asarray(gyro, dtype=np.float64),
      np.asarray(gravity, dtype=np.float64),
      np.asarray(joint_pos, dtype=np.float64) - self.meta.default_joint_pos,
      np.asarray(joint_vel, dtype=np.float64),
      self.last_action,
      np.asarray(command, dtype=np.float64),
    ]
    if self._buffers is None:
      self._buffers = [
        [t.copy()] * h for t, h in zip(terms, self.meta.history, strict=True)
      ]
    else:
      for buf, t in zip(self._buffers, terms, strict=True):
        buf.pop(0)
        buf.append(t.copy())
    return np.concatenate([x for buf in self._buffers for x in buf]).astype(np.float32)

  def step(
    self,
    gyro: np.ndarray,
    gravity: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    command: np.ndarray,
    last_action: np.ndarray | None = None,
  ) -> np.ndarray:
    """One policy step (call at 50 Hz). Joint vectors in metadata order. Returns the joint position targets."""
    obs = self.observe(gyro, gravity, joint_pos, joint_vel, command, last_action)
    action = self.session.run(None, {self.input_name: obs[None]})[0][0].astype(
      np.float64
    )
    if not np.all(np.isfinite(action)):
      raise FloatingPointError("non-finite policy output")
    self.last_action = action
    return self.meta.default_joint_pos + self.meta.action_scale * action

  def same_robot_as(self, other: LocomotionPolicy) -> str | None:
    """None if both policies share joints, default pose, scales and gains (so
    one can take over from the other), else what differs."""
    a, b = self.meta, other.meta
    if a.joint_names != b.joint_names:
      return "joint names"
    for key in ("default_joint_pos", "action_scale", "kp", "kd"):
      if not np.allclose(getattr(a, key), getattr(b, key)):
        return key
    if a.history != b.history:
      return "history"
    return None
