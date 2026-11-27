"""Run an H1 walking policy on the robot through unitree_sdk2 (DDS), or on a local
MuJoCo replica to rehearse the exact same code path.

  # robot (network interface of the robot link), see README.md first
  python h1_deploy.py --policy walk.onnx --stand stand.onnx --net enp3s0
  # simulation: MuJoCo viewer; PlayStation pad and/or terminal commands
  python h1_deploy.py --policy walk.onnx --stand stand.onnx --sim

States (Unitree remote; in simulation the pad buttons in brackets, terminal
commands in quotes):
  PASSIVE   damping only (kp 0): the start state and the state after any fault
  RAMP      3 s PD ramp to the default pose (Unitree's FixStand gains); without
            --stand it then holds the pose with the PD (gantry only)
  STAND     the standing policy (--stand), at 50 Hz: holds the pose hanging,
            being lowered and on the floor
  WALK      the walking policy at 50 Hz
  X [Cross]                 policies on / off: PASSIVE -> RAMP -> STAND, or
                            any state -> PASSIVE (damping)
  Start [Options] "start"   PASSIVE -> RAMP -> STAND
  A [Square] "walk"         STAND -> WALK (sticks released)
  B [Circle] "stand"        WALK -> STAND
  Select [Share] "passive"  -> PASSIVE (any state)
  Y [Triangle] "kill"       EMERGENCY STOP: every motor off (mode 0, kp = kd =
                            tau = 0), the controller exits; relaunch to restart
  L1 held + sticks          velocity command (left: vx, vy; right: yaw rate);
  "v VX VY WZ" / "stop"     in simulation, same from the terminal
  [R1] "gantry"             simulation only: gantry hanging -> feet on the floor
                            (still held) -> released -> hanging
Both policies get every observation, the inactive one with the applied action
and a zero command, so either can take over at any time.

Gains: --kp-scale / --kd-scale GROUP=S (groups: all, legs, hips, knees, ankles,
torso, arms) scale the gains in STAND and WALK; at run time type in the terminal
`kp legs 0.3`, `kd all 0.5`, `gains` (print) or `help`. Every change is ramped
over 1 s and logged. PASSIVE damping is never scaled.

Faults (-> PASSIVE): tilt over 35 deg, a joint 0.1 rad beyond its limit, robot
state older than 50 ms, a non-finite policy output.

Everything is logged (500 Hz state and commands, 50 Hz observations and actions)
to logs/h1_<date>.npz; analyse with analyze_log.py.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from policy_core import LocomotionPolicy, projected_gravity

CONTROL_DT = 0.002  # LowCmd rate, 500 Hz
DECIM = 10  # policy at 50 Hz
NUM_MOTORS = 20

# unitree_sdk2 motor index of each joint (H1, from Unitree's H1 example).
SDK_INDEX = {
  "right_hip_roll_joint": 0,
  "right_hip_pitch_joint": 1,
  "right_knee_joint": 2,
  "left_hip_roll_joint": 3,
  "left_hip_pitch_joint": 4,
  "left_knee_joint": 5,
  "torso_joint": 6,
  "left_hip_yaw_joint": 7,
  "right_hip_yaw_joint": 8,
  # 9: not used
  "left_ankle_joint": 10,
  "right_ankle_joint": 11,
  "right_shoulder_pitch_joint": 12,
  "right_shoulder_roll_joint": 13,
  "right_shoulder_yaw_joint": 14,
  "right_elbow_joint": 15,
  "left_shoulder_pitch_joint": 16,
  "left_shoulder_roll_joint": 17,
  "left_shoulder_yaw_joint": 18,
  "left_elbow_joint": 19,
}
# Go2-type motors (mode 0x01); the M107 (hips, knees, torso) use 0x0A.
WEAK = ("ankle", "shoulder", "elbow")

# URDF joint limits [rad].
LIMITS = {
  ".*_hip_yaw_joint": (-0.43, 0.43),
  ".*_hip_roll_joint": (-0.43, 0.43),
  ".*_hip_pitch_joint": (-3.14, 2.53),
  ".*_knee_joint": (-0.26, 2.05),
  ".*_ankle_joint": (-0.87, 0.52),
  "torso_joint": (-2.35, 2.35),
  ".*_shoulder_pitch_joint": (-2.87, 2.87),
  "left_shoulder_roll_joint": (-0.34, 3.11),
  "right_shoulder_roll_joint": (-3.11, 0.34),
  "left_shoulder_yaw_joint": (-1.3, 4.45),
  "right_shoulder_yaw_joint": (-4.45, 1.3),
  ".*_elbow_joint": (-1.25, 2.61),
}
# Unitree's FixStand gains for the H1 (unitree_rl_lab deploy config).
STAND_GAINS = {
  ".*_hip_.*_joint": (200.0, 5.0),
  ".*_knee_joint": (300.0, 6.0),
  "torso_joint": (200.0, 5.0),
  ".*_ankle_joint": (40.0, 2.0),
  ".*_shoulder_pitch_joint": (100.0, 2.0),
  ".*_shoulder_.*_joint": (50.0, 2.0),
  ".*_elbow_joint": (50.0, 2.0),
}
MAX_TILT_DEG = 35.0
LIMIT_MARGIN = 0.1
STATE_TIMEOUT = 0.05
RAMP_S = 3.0
GAIN_SLEW_S = 1.0  # a gain-scale change is ramped over this time

GAIN_GROUPS = {
  "all": ".*",
  "legs": ".*_(hip_.*|knee|ankle)_joint",
  "hips": ".*_hip_.*_joint",
  "knees": ".*_knee_joint",
  "ankles": ".*_ankle_joint",
  "torso": "torso_joint",
  "arms": ".*_(shoulder_.*|elbow)_joint",
}


def _lookup(table: dict, name: str):
  import re

  for pat, v in table.items():
    if re.fullmatch(pat, name):
      return v
  raise KeyError(name)


class GainScale:
  """Per-joint kp and kd scales, set by group from the command line or typed in
  the terminal while running; the applied scales follow the set ones at
  1 / GAIN_SLEW_S per second."""

  def __init__(self, names: list[str]):
    import re

    self.names = names
    self.groups = {
      g: np.array([re.fullmatch(p, n) is not None for n in names])
      for g, p in GAIN_GROUPS.items()
    }
    n = len(names)
    self.goal = {"kp": np.ones(n), "kd": np.ones(n)}
    self.now = {"kp": np.ones(n), "kd": np.ones(n)}
    self.lock = threading.Lock()
    self.changes: list[str] = []

  def set(self, which: str, group: str, value: float, ramp: bool = True) -> str:
    if which not in ("kp", "kd"):
      return f"unknown gain {which!r} (kp or kd)"
    if group not in self.groups:
      return f"unknown group {group!r} ({', '.join(self.groups)})"
    if not 0.0 <= value <= 1.5:
      return "scale must be in [0, 1.5]"
    with self.lock:
      self.goal[which][self.groups[group]] = value
      if not ramp:
        self.now[which][:] = self.goal[which]
      self.changes.append(f"{which} {group} {value:g}")
    return f"{which} {group} -> {value:g} (ramped over {GAIN_SLEW_S:g} s)"

  def parse(self, specs: list[str], which: str) -> None:
    for spec in specs:
      group, _, v = spec.rpartition("=")
      msg = self.set(which, group or "all", float(v), ramp=False)
      if "->" not in msg:
        raise SystemExit(f"--{which}-scale {spec}: {msg}")

  def step(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
    with self.lock:
      for k in ("kp", "kd"):
        d = np.clip(self.goal[k] - self.now[k], -dt / GAIN_SLEW_S, dt / GAIN_SLEW_S)
        self.now[k] += d
      return self.now["kp"].copy(), self.now["kd"].copy()

  def table(self) -> str:
    rows = []
    for g, mask in self.groups.items():
      if g == "all":
        continue
      kp, kd = self.goal["kp"][mask], self.goal["kd"][mask]
      if np.ptp(kp) == 0 and np.ptp(kd) == 0:
        rows.append(f"  {g:7s} kp x{kp[0]:.2f}  kd x{kd[0]:.2f}")
      else:
        rows.append(
          f"  {g:7s} kp x{kp.min():.2f}-{kp.max():.2f}  kd x{kd.min():.2f}-{kd.max():.2f}"
        )
    return "\n".join(rows)


@dataclass
class Remote:
  lx: float = 0.0
  ly: float = 0.0
  rx: float = 0.0
  ry: float = 0.0
  L1: bool = False
  L2: bool = False
  R1: bool = False
  R2: bool = False
  A: bool = False
  B: bool = False
  X: bool = False
  Y: bool = False
  start: bool = False
  select: bool = False

  @classmethod
  def from_bytes(cls, data) -> Remote:
    """Unitree wireless remote bytes (LowState.wireless_remote)."""
    data = bytes(data)
    b1, b2 = data[2], data[3]
    f = lambda o: struct.unpack("<f", data[o : o + 4])[0]  # noqa: E731
    return cls(
      lx=f(4), rx=f(8), ry=f(12), ly=f(20),
      R1=bool(b1 & 1), L1=bool(b1 >> 1 & 1), start=bool(b1 >> 2 & 1),
      select=bool(b1 >> 3 & 1), R2=bool(b1 >> 4 & 1), L2=bool(b1 >> 5 & 1),
      A=bool(b2 & 1), B=bool(b2 >> 1 & 1), X=bool(b2 >> 2 & 1), Y=bool(b2 >> 3 & 1),
    )  # fmt: skip


@dataclass
class RobotState:
  stamp: float  # local receive time [s]
  q: np.ndarray  # [20] SDK order
  dq: np.ndarray
  tau: np.ndarray
  quat: np.ndarray  # IMU, w x y z (IMU -> world)
  gyro: np.ndarray  # IMU frame
  remote: Remote


##
# Backends.
##


class Sdk2Robot:
  """The real robot over DDS (unitree_sdk2py)."""

  def __init__(self, net: str | None, control: bool = True, pad: str | None = None):
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
      MotionSwitcherClient,
    )
    from unitree_sdk2py.core.channel import (
      ChannelFactoryInitialize,
      ChannelPublisher,
      ChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    # A PlayStation pad on this laptop replaces the Unitree remote when present.
    self.pad = None
    if pad and Path(pad).exists():
      self.pad = _Pad(pad)
      print(f"PlayStation pad {pad}: used as the remote (Unitree remote ignored)")
    else:
      print(f"no pad at {pad}: using the Unitree remote")
    ChannelFactoryInitialize(0, net) if net else ChannelFactoryInitialize(0)
    self.crc = CRC()
    self.cmd = unitree_go_msg_dds__LowCmd_()
    self.cmd.head[0], self.cmd.head[1] = 0xFE, 0xEF
    self.cmd.level_flag = 0xFF
    self.lock = threading.Lock()
    self.state: RobotState | None = None
    self.sub = ChannelSubscriber("rt/lowstate", LowState_)
    self.sub.Init(self._on_state, 10)
    if not control:  # --check: listen only, Unitree's controller stays in charge
      return
    self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    self.pub.Init()
    # Take the low-level control: release the sport mode.
    msc = MotionSwitcherClient()
    msc.SetTimeout(5.0)
    msc.Init()

    def mode() -> str:
      code, result = msc.CheckMode()
      if code != 0 or result is None:
        raise SystemExit(
          f"no answer from the robot motion switcher (code {code}): network "
          "(laptop address on 192.168.123.x, only one address on the interface), "
          "or robot still booting? Nothing was sent to the motors."
        )
      return result["name"]

    for _ in range(5):
      name = mode()
      if not name:
        break
      print(f"releasing mode {name}")
      msc.ReleaseMode()
      time.sleep(1)
    else:
      raise SystemExit(
        f"the robot stays in mode {mode()!r}; nothing was sent to the motors."
      )

  def _on_state(self, msg) -> None:
    ms = msg.motor_state
    s = RobotState(
      stamp=time.monotonic(),
      q=np.array([ms[i].q for i in range(NUM_MOTORS)]),
      dq=np.array([ms[i].dq for i in range(NUM_MOTORS)]),
      tau=np.array([ms[i].tau_est for i in range(NUM_MOTORS)]),
      quat=np.array(msg.imu_state.quaternion, dtype=np.float64),
      gyro=np.array(msg.imu_state.gyroscope, dtype=np.float64),
      remote=Remote.from_bytes(msg.wireless_remote),
    )
    with self.lock:
      self.state = s
      self.remote_raw = bytes(msg.wireless_remote)

  def read(self) -> RobotState | None:
    with self.lock:
      st = self.state
    if st is not None and self.pad is not None:
      from dataclasses import replace

      st = replace(st, remote=self.pad.remote())
    return st

  @property
  def pad_lost(self) -> bool:
    return self.pad is not None and self.pad.lost

  def write(self, q, kp, kd, mode) -> None:
    for i in range(NUM_MOTORS):
      m = self.cmd.motor_cmd[i]
      m.mode, m.q, m.dq, m.kp, m.kd, m.tau = int(mode[i]), q[i], 0.0, kp[i], kd[i], 0.0
    self.cmd.crc = self.crc.Crc(self.cmd)
    self.pub.Write(self.cmd)

  def step(self) -> None:
    pass


class SimRobot:
  """MuJoCo replica: motor PD at 1 kHz with the commanded gains (as the motor
  drivers do), Unitree's measured torque-speed curves, the torso IMU, a gantry
  holding the robot until lowered, a PlayStation pad as the remote."""

  # (pattern, peak motoring, knee speed, no-load speed, braking limit)
  MOTORS = (
    ((".*_hip_.*_joint", "torso_joint"), 200.0, 14.0, 25.6, 243.7),
    ((".*_knee_joint",), 300.0, 8.8, 16.0, 365.6),
    ((".*_ankle_joint", ".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"), 40.0, 6.75, 15.0, 46.3),
    ((".*_shoulder_yaw_joint", ".*_elbow_joint"), 18.0, 13.5, 30.0, 20.9),
  )  # fmt: skip

  def __init__(self, xml: str, joint_names: list[str], viewer: bool, pad: str):
    import re

    import mujoco

    self.mj = mujoco
    # The mjlab robot config: the XML plus collisions, armatures (reflected
    # rotor inertias) and joint settings, as in training and on the bench.
    from mjlab.asset_zoo.robots import get_h1_robot_cfg
    from mjlab.entity import Entity

    del xml
    spec = Entity(get_h1_robot_cfg()).spec
    for act in list(spec.actuators):
      spec.delete(act)
    spec.option.timestep = 0.001
    # Without it MuJoCo's soft contacts let the soles creep apart while
    # standing (mm/s at 10 % side load), which a real sole does not do.
    spec.option.noslip_iterations = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    floor.priority = 2
    floor.friction = [0.8, 0.005, 0.0001]
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    for n in SDK_INDEX:
      spec.add_actuator(
        name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT, gainprm=[1] + [0] * 9
      )
    self.m = spec.compile()
    self.d = mujoco.MjData(self.m)
    m = self.m
    self.names = list(SDK_INDEX)
    self.sdk = np.array([SDK_INDEX[n] for n in self.names])
    jid = [m.joint(n).id for n in self.names]
    self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
    self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
    curve = [
      next(c for c in self.MOTORS if any(re.fullmatch(p, n) for p in c[0]))
      for n in self.names
    ]
    self.peak, self.x1, self.x2, self.brake = (
      np.array([c[k] for c in curve]) for k in (1, 2, 3, 4)
    )
    self.imu = m.site("imu_in_torso").id
    self.gyro_adr = m.sensor("imu_ang_vel").adr[0]
    self.torso = m.body("torso_link").id
    mujoco.mj_resetData(m, self.d)
    self.d.qpos[2] = 1.15
    self.d.qpos[3] = 1.0
    mujoco.mj_forward(m, self.d)
    self.gantry_z = 1.15  # pelvis height held by the gantry
    self.gantry_goal = self.gantry_z
    self.gantry_on = True
    self.cmd = (np.zeros(NUM_MOTORS), np.zeros(NUM_MOTORS), np.ones(NUM_MOTORS) * 2.0)
    self.view = None
    if viewer:
      from mujoco import viewer as mj_viewer

      self.view = mj_viewer.launch_passive(m, self.d)
    self.pad = _Pad(pad)
    self.k = 0
    self.mouse = np.zeros_like(self.d.xfrc_applied)

  def read(self) -> RobotState:
    d = self.d
    q = np.zeros(NUM_MOTORS)
    dq = np.zeros(NUM_MOTORS)
    tau = np.zeros(NUM_MOTORS)
    q[self.sdk] = d.qpos[self.qadr]
    dq[self.sdk] = d.qvel[self.vadr]
    tau[self.sdk] = d.qfrc_actuator[self.vadr]
    quat = np.zeros(4)
    self.mj.mju_mat2Quat(quat, d.site_xmat[self.imu])
    gyro = d.sensordata[self.gyro_adr : self.gyro_adr + 3].copy()
    remote = self.pad.remote()
    if remote.R1 and not getattr(self, "_r1", False):
      self.cycle_gantry()
    self._r1 = remote.R1
    return RobotState(time.monotonic(), q, dq, tau, quat, gyro, remote)

  @property
  def pad_lost(self) -> bool:
    return self.pad.lost

  def cycle_gantry(self) -> None:
    """Hanging -> feet on the floor, still held -> released -> hanging."""
    stages = {
      1.15: (1.04, "feet on the floor, still held"),
      1.04: (0.5, "released"),
      0.5: (1.15, "raising"),
    }
    self.gantry_goal, what = stages[self.gantry_goal]
    print("gantry:", what)

  def write(self, q, kp, kd, mode) -> None:
    del mode
    self.cmd = (
      np.asarray(q)[self.sdk],
      np.asarray(kp)[self.sdk],
      np.asarray(kd)[self.sdk],
    )

  def step(self) -> None:
    """Advance by one control period (2 physics steps)."""
    m, d = self.m, self.d
    qt, kp, kd = self.cmd
    for _ in range(2):
      q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
      tau = kp * (qt - q) - kd * dq
      line = self.peak * np.clip((self.x2 - np.abs(dq)) / (self.x2 - self.x1), 0, 1)
      lim = np.where(tau * dq > 0, line, self.brake)
      d.ctrl[:] = np.clip(tau, -lim, lim)
      # Gantry: a stiff vertical spring hooked on top of the torso (harness at
      # the shoulders), pull only, so the robot hangs upright.
      self.gantry_z += np.clip(self.gantry_goal - self.gantry_z, -0.1e-3, 0.1e-3)
      R = d.xmat[self.torso].reshape(3, 3)
      attach = d.xpos[self.torso] + R[:, 2] * 0.55
      jac = np.zeros((3, m.nv))
      self.mj.mj_jac(m, d, jac, None, attach, self.torso)
      vz = float(jac[2] @ d.qvel)
      dz = self.gantry_z - d.qpos[2]
      fz = max(0.0, 8000.0 * dz - 800.0 * vz)
      f = np.array([0.0, 0.0, fz])
      d.xfrc_applied[:] = self.mouse
      d.xfrc_applied[self.torso, :3] += f
      d.xfrc_applied[self.torso, 3:] += np.cross(attach - d.xipos[self.torso], f)
      self.mj.mj_step(m, d)
    self.k += 1
    if self.view is not None and self.k % 8 == 0:
      # The viewer adds the mouse perturbation (Ctrl + right drag) to
      # xfrc_applied on sync: read it back, applied on top of the gantry.
      d.xfrc_applied[:] = 0
      self.view.sync()
      self.mouse = d.xfrc_applied.copy()


class _Pad:
  """PlayStation pad (Linux joystick device) mapped onto the Unitree remote."""

  def __init__(self, device: str):
    self.axes = [0.0] * 8
    self.btn = [False] * 16
    self.lost = False  # was open, then disconnected (unplugged, Bluetooth lost)
    try:
      import os

      self.fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
      print(f"no pad at {device}: the remote is idle")
      self.fd = None

  def remote(self) -> Remote:
    import os

    while self.fd is not None:
      try:
        ev = os.read(self.fd, 8)
      except BlockingIOError:
        break
      except OSError:  # ENODEV: the pad is gone
        self.lost = True
        os.close(self.fd)
        self.fd = None
        return Remote()
      if len(ev) < 8:
        self.lost = True
        self.fd = None
        return Remote()
      _, value, kind, num = struct.unpack("IhBB", ev)
      kind &= 0x7F
      if kind == 2 and num < 8:
        self.axes[num] = value / 32767.0
      elif kind == 1 and num < 16:
        self.btn[num] = bool(value)
    a, b = self.axes, self.btn
    return Remote(
      lx=a[0], ly=-a[1], rx=a[3], ry=-a[4],
      # Cross = X (policies on/off), Square = A (walk), Circle = B, Triangle = Y
      X=b[0], B=b[1], Y=b[2], A=b[3], L1=b[4], R1=b[5], L2=b[6], R2=b[7],
      select=b[8], start=b[9],
    )  # fmt: skip


##
# Controller.
##


class Controller:
  def __init__(self, robot, policy: LocomotionPolicy, args, stand=None):
    self.robot = robot
    self.policy = policy
    self.stand = stand
    if stand is not None:
      for key in ("default_joint_pos", "action_scale"):
        assert np.allclose(getattr(stand.meta, key), getattr(policy.meta, key)), key
      assert stand.meta.joint_names == policy.meta.joint_names
    meta = policy.meta
    self.names = meta.joint_names
    missing = set(self.names) ^ set(SDK_INDEX)
    assert not missing, f"joint names differ from the SDK map: {missing}"
    # Policy order <-> SDK order.
    self.sdk = np.array([SDK_INDEX[n] for n in self.names])
    self.mode = np.full(NUM_MOTORS, 0x0A)
    for n, i in SDK_INDEX.items():
      if any(w in n for w in WEAK):
        self.mode[i] = 0x01
    self.lo = np.array([_lookup(LIMITS, n)[0] for n in self.names])
    self.hi = np.array([_lookup(LIMITS, n)[1] for n in self.names])
    self.stand_kp = np.array([_lookup(STAND_GAINS, n)[0] for n in self.names])
    self.stand_kd = np.array([_lookup(STAND_GAINS, n)[1] for n in self.names])
    self.args = args
    self.state = "PASSIVE"
    self.fault = ""
    self.t_state = 0.0
    self.ramp_from = meta.default_joint_pos.copy()
    self.target = meta.default_joint_pos.copy()
    self.last_action = np.zeros(len(self.names))
    self.pd_action = np.zeros(len(self.names))
    self.prev_remote = Remote()
    self.log = _Log(args.log_dir, policy, args.policy, getattr(args, "stand", None))
    self.gains = GainScale(self.names)
    self.gains.parse(getattr(args, "kp_scale", None) or [], "kp")
    self.gains.parse(getattr(args, "kd_scale", None) or [], "kd")
    print("gain scales:\n" + self.gains.table())
    self.sim = getattr(args, "sim", False)
    self.virtual: list[str] = []  # buttons pressed from the terminal
    self.virtual_cmd = np.zeros(3)
    self.vlock = threading.Lock()
    self.kill = False  # terminal "kill"
    self.killed = False
    if getattr(args, "console", False):
      threading.Thread(target=self.console, daemon=True).start()

  CONSOLE_HELP = (
    "terminal commands: kp GROUP SCALE | kd GROUP SCALE | gains | passive | kill | help"
    "\n  simulation also: start | walk | stand | gantry | v VX VY WZ | stop"
    "\n  groups: " + ", ".join(GAIN_GROUPS)
  )

  def console(self) -> None:
    """Terminal commands (a thread reading stdin)."""
    import sys

    buttons = {"start": "start", "walk": "A", "stand": "B", "passive": "select"}
    print(self.CONSOLE_HELP)
    for line in sys.stdin:
      w = line.split()
      if not w:
        continue
      try:
        if w[0] == "gains":
          print(self.gains.table())
        elif w[0] in ("kp", "kd") and len(w) == 3:
          print(self.gains.set(w[0], w[1], float(w[2])))
          if float(w[2]) < 1 and self.state in ("STAND", "WALK"):
            print("  reduced gains: only with the gantry carrying the robot")
        elif w[0] == "kill":
          with self.vlock:
            self.virtual.append("kill")
        elif w[0] == "passive" or (self.sim and w[0] in buttons):
          with self.vlock:
            self.virtual.append(buttons[w[0]])
        elif self.sim and w[0] == "gantry":
          with self.vlock:
            self.virtual.append("gantry")
        elif self.sim and w[0] == "v" and len(w) == 4:
          v = np.array([float(x) for x in w[1:]])
          lim = np.array([self.args.max_vx, self.args.max_vy, self.args.max_wz])
          v = np.clip(v, [-self.args.max_back, -lim[1], -lim[2]], lim)
          with self.vlock:
            self.virtual_cmd = v
          print(f"command vx {v[0]:+.2f} vy {v[1]:+.2f} wz {v[2]:+.2f}")
        elif self.sim and w[0] == "stop":
          with self.vlock:
            self.virtual_cmd = np.zeros(3)
          print("command zero")
        else:
          print(self.CONSOLE_HELP)
      except ValueError:
        print(self.CONSOLE_HELP)

  def _merge_virtual(self, r: Remote) -> Remote:
    """Terminal presses as one-tick button presses on top of the remote."""
    with self.vlock:
      pressed, self.virtual = self.virtual, []
    if not pressed:
      return r
    from dataclasses import replace

    if "kill" in pressed:
      self.kill = True
      pressed = [b for b in pressed if b != "kill"]
    if "gantry" in pressed and hasattr(self.robot, "cycle_gantry"):
      self.robot.cycle_gantry()
    pressed = [b for b in pressed if b != "gantry"]

    return replace(r, **{b: True for b in pressed})

  def to_policy(self, x: np.ndarray) -> np.ndarray:
    return x[self.sdk]

  def to_sdk(self, x: np.ndarray, fill: float = 0.0) -> np.ndarray:
    out = np.full(NUM_MOTORS, fill)
    out[self.sdk] = x
    return out

  def command(self, r: Remote) -> np.ndarray:
    if not r.L1:
      with self.vlock:
        return self.virtual_cmd.copy() if self.sim else np.zeros(3)
    dz = lambda v: 0.0 if abs(v) < 0.1 else (abs(v) - 0.1) / 0.9 * np.sign(v)  # noqa: E731
    vx = dz(r.ly) * (self.args.max_vx if r.ly > 0 else self.args.max_back)
    return np.array([vx, -dz(r.lx) * self.args.max_vy, -dz(r.rx) * self.args.max_wz])

  def set_state(self, s: str, why: str = "") -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {self.state} -> {s} {why}")
    self.state, self.t_state = s, 0.0
    self.log.event(s, why)

  def check(self, st: RobotState, q: np.ndarray, grav: np.ndarray) -> str:
    if time.monotonic() - st.stamp > STATE_TIMEOUT:
      return f"robot state {1000 * (time.monotonic() - st.stamp):.0f} ms old"
    tilt = np.degrees(np.arccos(np.clip(-grav[2], -1, 1)))
    if tilt > MAX_TILT_DEG and self.state != "PASSIVE":
      return f"tilt {tilt:.0f} deg"
    bad = (q < self.lo - LIMIT_MARGIN) | (q > self.hi + LIMIT_MARGIN)
    if bad.any() and self.state != "PASSIVE":
      return f"joint limit {self.names[int(np.argmax(bad))]}"
    return ""

  def emergency_stop(self, q: np.ndarray, why: str) -> None:
    """Every motor off (mode 0, no gains, no torque), latched: the controller
    stops; relaunch the script to control the robot again."""
    self.killed = True
    print(f"\n!!! EMERGENCY STOP ({why}): motors off, controller stopped")
    self.set_state("PASSIVE", f"EMERGENCY STOP {why}")
    off = np.zeros(NUM_MOTORS)
    for _ in range(250):  # 0.5 s of motors-off commands, then nothing
      self.robot.write(self.to_sdk(q), off, off, off.astype(int))
      self.robot.step()
      time.sleep(CONTROL_DT)

  def run(self) -> None:
    meta = self.policy.meta
    k = 0
    t_next = time.perf_counter()
    try:
      while True:
        st = self.robot.read()
        if st is None:
          time.sleep(0.01)
          t_next = time.perf_counter()
          continue
        q, dq = self.to_policy(st.q), self.to_policy(st.dq)
        grav = projected_gravity(st.quat)
        sensors = (st.gyro, grav, q, dq)
        r = self._merge_virtual(st.remote)
        pressed = lambda b: getattr(r, b) and not getattr(self.prev_remote, b)  # noqa: E731, B023
        cmd = self.command(r)
        if getattr(self.robot, "pad_lost", False):
          self.emergency_stop(q, "pad disconnected")
          return
        if r.Y or self.kill:
          self.emergency_stop(q, "Y / Triangle" if r.Y else "terminal kill")
          return
        fault = self.check(st, q, grav)
        if fault and self.state != "PASSIVE":
          self.set_state("PASSIVE", f"FAULT: {fault}")
        elif r.select:
          if self.state != "PASSIVE":
            self.set_state("PASSIVE", "select")
        elif pressed("X") and self.state != "PASSIVE":
          self.set_state("PASSIVE", "X")
        elif self.state == "PASSIVE" and (pressed("start") or pressed("X")):
          self.ramp_from = q.copy()
          self.set_state("RAMP")
        elif self.state == "RAMP" and self.stand is not None and self.t_state > RAMP_S:
          self.stand.observe(*sensors, np.zeros(3), self.pd_action)
          self.set_state("STAND", "standing policy")
        elif pressed("A") and (
          self.state == "STAND" or (self.state == "RAMP" and self.t_state > RAMP_S)
        ):
          if np.any(cmd != 0):
            print("release the sticks (L1) to start walking")
          else:
            self.last_action = np.zeros(len(self.names))
            self.set_state("WALK")
            if (self.gains.goal["kp"] < 1).any() or (self.gains.goal["kd"] < 1).any():
              print(
                "WARNING: reduced gains in WALK: the policy does not balance the robot "
                "on the floor below 100 % (tests hanging only)\n" + self.gains.table()
              )
        elif self.state == "WALK" and pressed("B"):
          if self.stand is not None:
            self.set_state("STAND")
          else:
            self.ramp_from = self.target.copy()
            self.set_state("RAMP", "PD hold (no standing policy)")
        self.prev_remote = r

        # Targets and gains.
        policy_tick = k % DECIM == 0
        action = None
        if self.state == "PASSIVE":
          self.target = q.copy()
          kp, kd = np.zeros(len(q)), self.stand_kd
        elif self.state == "RAMP":
          a = min(self.t_state / RAMP_S, 1.0)
          self.target = (1 - a) * self.ramp_from + a * meta.default_joint_pos
          kp, kd = self.stand_kp, self.stand_kd
          # The PD target as an action, for the policies' histories.
          self.pd_action = (self.target - meta.default_joint_pos) / meta.action_scale
          if policy_tick:
            for pol in (self.policy, self.stand):
              if pol is not None:
                pol.observe(*sensors, np.zeros(3), self.pd_action)
        else:
          if self.state == "STAND":
            active, idle, c = self.stand, self.policy, np.zeros(3)
          else:
            active, idle, c = self.policy, self.stand, cmd
          assert active is not None
          if policy_tick:
            applied = active.last_action.copy()
            try:
              self.target = active.step(*sensors, c)
              action = active.last_action.copy()
              if idle is not None:
                idle.observe(*sensors, np.zeros(3), applied)
            except FloatingPointError as e:
              self.set_state("PASSIVE", f"FAULT: {e}")
              self.target = q.copy()
          kp, kd = active.meta.kp, active.meta.kd
          if self.state == "PASSIVE":
            kp = np.zeros(len(q))
        skp, skd = self.gains.step(CONTROL_DT)
        with self.gains.lock:
          for change in self.gains.changes:
            self.log.event(self.state, f"gains {change}")
          self.gains.changes.clear()
        if self.state != "PASSIVE":
          kp, kd = kp * skp, kd * skd
        self.robot.write(
          self.to_sdk(self.target), self.to_sdk(kp), self.to_sdk(kd), self.mode
        )
        self.log.tick(
          st,
          self.state,
          q,
          dq,
          self.to_policy(st.tau),
          self.target,
          kp,
          kd,
          grav,
          cmd,
          action,
        )
        self.robot.step()
        k += 1
        self.t_state += CONTROL_DT
        if k % 500 == 0:
          self.log.flush()
        t_next += CONTROL_DT
        sleep = t_next - time.perf_counter()
        if sleep > 0:
          time.sleep(sleep)
        elif sleep < -0.05:
          t_next = time.perf_counter()  # far behind: do not burst
    except KeyboardInterrupt:
      if self.killed:
        return
      print("stopping: damping")
      for _ in range(50):
        self.robot.write(
          self.to_sdk(q), np.zeros(NUM_MOTORS), self.to_sdk(self.stand_kd), self.mode
        )
        time.sleep(CONTROL_DT)
    finally:
      print(f"log: {self.log.close()}")


class _Log:
  """500 Hz rows (state, targets, gains) and 50 Hz policy rows. Written in parts
  by a background thread (logs/h1_<date>.parts/), merged into logs/h1_<date>.npz
  when the controller stops; after a crash, merge with analyze_log.py on the
  .parts directory."""

  def __init__(
    self, log_dir: str, policy: LocomotionPolicy, onnx: str, stand: str | None = None
  ):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    self.path = Path(log_dir) / f"h1_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    self.meta = {
      "joint_names": np.array(policy.meta.joint_names),
      "default_joint_pos": policy.meta.default_joint_pos,
      "policy_kp": policy.meta.kp,
      "policy_kd": policy.meta.kd,
      "action_scale": policy.meta.action_scale,
      "policy_path": np.array(str(onnx)),
      "policy_sha256": np.array(hashlib.sha256(Path(onnx).read_bytes()).hexdigest()),
      "stand_path": np.array(str(stand or "")),
      "stand_sha256": np.array(
        hashlib.sha256(Path(stand).read_bytes()).hexdigest() if stand else ""
      ),
    }
    self.rows: dict[str, list] = {}
    self.events: list[tuple[float, str, str]] = []
    self.t0 = time.monotonic()
    import queue

    self.parts = self.path.with_suffix(".parts")
    self.parts.mkdir()
    self.n_parts = 0
    self.queue: queue.Queue = queue.Queue()
    self.thread = threading.Thread(target=self._writer, daemon=True)
    self.thread.start()

  def _add(self, **kw) -> None:
    for key, v in kw.items():
      self.rows.setdefault(key, []).append(v)

  def tick(self, st, state, q, dq, tau, target, kp, kd, grav, cmd, action) -> None:
    t = time.monotonic() - self.t0
    self._add(
      t=t, state=state, q=q, dq=dq, tau_est=tau, target=target, kp=np.asarray(kp),
      kd=np.asarray(kd), quat=st.quat, gyro=st.gyro, gravity=grav, cmd=cmd,
      state_age=time.monotonic() - st.stamp,
    )  # fmt: skip
    if action is not None:
      self._add(policy_t=t, action=action)

  def event(self, state: str, why: str) -> None:
    self.events.append((time.monotonic() - self.t0, state, why))

  def flush(self) -> None:
    """Hand the rows since the last flush to the writer thread (one small part
    file each): the control loop never waits on the disk."""
    rows, self.rows = self.rows, {}
    self.queue.put((rows, list(self.events)))

  def _writer(self) -> None:
    while True:
      item = self.queue.get()
      if item is None:
        return
      rows, events = item
      if rows:
        arrays = {k: np.array(v) for k, v in rows.items()}
        np.savez(self.parts / f"part_{self.n_parts:05d}.npz", **arrays)
        self.n_parts += 1
      # Events and metadata of the run so far, for a run that never closes.
      ev = np.array(events, dtype=object) if events else np.zeros(0)
      np.savez(self.parts / "meta.npz", events=ev, **self.meta, allow_pickle=True)

  def close(self) -> Path:
    """Write the remaining rows and merge the parts into one .npz."""
    self.flush()
    self.queue.put(None)
    self.thread.join()
    merge_parts(self.parts, self.path)
    return self.path


def merge_parts(parts: Path, out: Path) -> None:
  """Merge a run's part files (and meta.npz) into one .npz, then delete them."""
  import shutil

  files = sorted(parts.glob("part_*.npz"))
  cols: dict[str, list] = {}
  for f in files:
    with np.load(f, allow_pickle=True) as z:
      for k in z.files:
        cols.setdefault(k, []).append(z[k])
  arrays = {k: np.concatenate(v) for k, v in cols.items()}
  with np.load(parts / "meta.npz", allow_pickle=True) as z:
    meta = {k: z[k] for k in z.files}
  np.savez(out, **arrays, **meta, allow_pickle=True)
  shutil.rmtree(parts)


def check(robot: Sdk2Robot, policy: LocomotionPolicy) -> None:
  """Read the robot only (no command sent): IMU, joints, remote, once a second."""
  import re

  default = dict(
    zip(policy.meta.joint_names, policy.meta.default_joint_pos, strict=True)
  )
  while robot.read() is None:
    print("waiting for rt/lowstate (cable, interface, IP 192.168.123.x?)")
    time.sleep(1)
  while True:
    st = robot.read()
    g = projected_gravity(st.quat)
    age = 1000 * (time.monotonic() - st.stamp)
    print(
      f"\n--- state age {age:.0f} ms   gravity (IMU) {np.round(g, 3)}  "
      f"(upright: about 0 0 -1)   gyro {np.round(st.gyro, 2)}"
    )
    for n, i in SDK_INDEX.items():
      lo, hi = next(v for k, v in LIMITS.items() if re.fullmatch(k, n))
      q = st.q[i]
      flag = "  OUT OF LIMITS" if not lo - 0.05 <= q <= hi + 0.05 else ""
      print(
        f"  {n:28s} q {q:+.3f}  default {default[n]:+.3f}  "
        f"limits [{lo:+.2f} {hi:+.2f}]  tau {st.tau[i]:+6.1f}{flag}"
      )
    r = st.remote
    pressed = [k for k in ("L1", "L2", "R1", "R2", "A", "B", "X", "Y", "start", "select")
               if getattr(r, k)]  # fmt: skip
    if robot.pad_lost:
      print("  PAD DISCONNECTED")
    raw = getattr(robot, "remote_raw", b"")
    print(f"  remote raw {raw[:24].hex(' ')}  (turn the remote off: does it change?)")
    print(
      f"  remote sticks lx {r.lx:+.2f} ly {r.ly:+.2f} rx {r.rx:+.2f} ry {r.ry:+.2f}  "
      f"buttons {pressed}"
    )
    time.sleep(1.0)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--policy", required=True, help="walking policy ONNX")
  p.add_argument(
    "--stand", help="standing policy ONNX (STAND state); without it the PD holds"
  )
  p.add_argument("--net", help="network interface to the robot (DDS)")
  p.add_argument(
    "--sim", action="store_true", help="MuJoCo replica instead of the robot"
  )
  p.add_argument(
    "--xml",
    default=str(
      Path(__file__).resolve().parents[2]
      / "src/mjlab/asset_zoo/robots/unitree_h1/xmls/h1.xml"
    ),
  )
  p.add_argument(
    "--check",
    action="store_true",
    help="robot: read and print IMU, joints, remote; send nothing",
  )
  p.add_argument("--no-viewer", action="store_true")
  p.add_argument("--pad", default="/dev/input/js0")
  p.add_argument("--log-dir", default="logs")
  p.add_argument("--max-vx", type=float, default=0.5)
  p.add_argument("--max-back", type=float, default=0.3)
  p.add_argument("--max-vy", type=float, default=0.3)
  p.add_argument("--max-wz", type=float, default=0.5)
  p.add_argument(
    "--kp-scale",
    nargs="+",
    default=[],
    metavar="[GROUP=]S",
    help=f"scale kp in STAND and WALK, e.g. 0.01 or legs=0.3 arms=1 (groups: {', '.join(GAIN_GROUPS)})",
  )
  p.add_argument("--kd-scale", nargs="+", default=[], metavar="[GROUP=]S")
  p.add_argument(
    "--no-console",
    dest="console",
    action="store_false",
    help="do not read gain commands from the terminal",
  )
  a = p.parse_args()
  policy = LocomotionPolicy(a.policy)
  stand = LocomotionPolicy(a.stand) if a.stand else None
  for n, kp, kd, s in zip(
    policy.meta.joint_names,
    policy.meta.kp,
    policy.meta.kd,
    policy.meta.action_scale,
    strict=True,
  ):
    print(f"{n:28s} kp {kp:6.1f} kd {kd:4.1f} scale {s:.3f}")
  if a.sim:
    robot = SimRobot(a.xml, policy.meta.joint_names, not a.no_viewer, a.pad)
  elif a.check:
    check(Sdk2Robot(a.net, control=False, pad=a.pad), policy)
    return
  else:
    input("Robot on the gantry, feet off the ground, e-stop at hand? Enter to start ")
    robot = Sdk2Robot(a.net, pad=a.pad)
  Controller(robot, policy, a, stand).run()


if __name__ == "__main__":
  main()
