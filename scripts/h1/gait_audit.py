"""Measure the gait of a checkpoint in the training simulation, with pass levels.

  uv run python scripts/h1/gait_audit.py <model.pt> [--task <task>] [--num-envs 128]

The robots follow a script of commands: rest, walk at 0.3 and 0.5 m/s, turn, walk
sideways, rest, then a push of 0.5 m/s sideways at rest and while walking. The checks
look for a policy that gets the rewards of the human-like gait without the gait: arms
that shake, a foot said to land on the heel that lands flat, hops, sliding.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import torch
import tyro

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.unitree_h1.h1_constants import H1_RATED_TORQUE
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.config.h1.rewards import sole_down_speed
from mjlab.utils.lab_api.math import quat_apply
from mjlab.utils.lab_api.string import resolve_matching_names_values

SCRIPT = {  # duration [s], command (vx, vy, wz)
  "start": (3.0, (0.0, 0.0, 0.0)),
  "walk 0.3": (7.0, (0.3, 0.0, 0.0)),
  "walk 0.5": (7.0, (0.5, 0.0, 0.0)),
  "turn": (4.0, (0.2, 0.0, 0.5)),
  "sideways": (4.0, (0.0, 0.2, 0.0)),
  "rest": (4.0, (0.0, 0.0, 0.0)),
  "push at rest": (6.0, (0.0, 0.0, 0.0)),
  "push while walking": (6.0, (0.3, 0.0, 0.0)),
}
PUSHES = {"push at rest": 2.0, "push while walking": 3.0}  # s after the start
PUSH_SPEED = 0.5  # m/s
HEEL, TOE = (-0.1, 0.0, -0.07), (0.2, 0.0, -0.07)  # foot frame [m]
ON_FLOOR = 0.005  # m
FEET = ("left_ankle_link", "right_ankle_link")


@dataclass
class Args:
  checkpoint: tyro.conf.Positional[str]
  task: str = "Mjlab-Velocity-Flat-Unitree-H1-Human"
  num_envs: int = 128
  device: str = "cuda:0"


class Recording:
  """What the robots did along the script, as arrays [step, robot, ...]."""

  def __init__(self, env: ManagerBasedRlEnv):
    self.env, self.dt = env, env.step_dt
    self.robot = env.scene["robot"]
    self.feet = self.robot.find_bodies(FEET, preserve_order=True)[0]
    sites = ("left_foot", "right_foot")
    self.sites = self.robot.find_sites(sites, preserve_order=True)[0]
    self.steps: dict[str, list[np.ndarray]] = defaultdict(list)
    self.data: dict[str, np.ndarray] = {}
    self.spans: dict[str, tuple[int, int]] = {}
    self.alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

  def add(self, action: torch.Tensor, failed: torch.Tensor) -> None:
    self.alive &= ~failed
    data, scene = self.robot.data, self.env.scene
    quat = data.body_link_quat_w[:, self.feet]

    def height(point: tuple[float, float, float]) -> torch.Tensor:
      offset = quat_apply(quat, quat.new_tensor(point).expand(*quat.shape[:2], 3))
      return data.body_link_pos_w[:, self.feet, 2] + offset[..., 2]

    pitch = torch.asin((height(HEEL) - height(TOE)).div(TOE[0] - HEEL[0]).clamp(-1, 1))
    low, high = data.joint_pos_limits.unbind(-1)
    margin = 0.05 * (high - low)
    near_limit = (data.joint_pos < low + margin) | (data.joint_pos > high - margin)
    values = {
      "alive": self.alive,
      "touching": scene["feet_ground_contact"].data.found[:, :2] > 0,
      "heel": height(HEEL) < ON_FLOOR,
      "toe": height(TOE) < ON_FLOOR,
      "pitch": torch.rad2deg(pitch),
      "foot_height": data.site_pos_w[:, self.sites, 2],
      "foot_speed": data.site_lin_vel_w[:, self.sites, :2].norm(dim=-1),
      "sole_speed": sole_down_speed(self.robot, self.feet),
      "velocity": data.root_link_lin_vel_b[:, :2],
      "yaw_rate": data.root_link_ang_vel_b[:, 2],
      "joint_pos": data.joint_pos,
      "joint_vel": data.joint_vel,
      "torque": data.qfrc_actuator,
      "near_limit": near_limit,
      "self_collision": (scene["self_collision"].data.found > 0).flatten(1).any(1),
      "action": action,
    }
    for name, value in values.items():
      self.steps[name].append(value.cpu().numpy().copy())

  def finish(self) -> None:
    self.data = {name: np.stack(steps) for name, steps in self.steps.items()}

  def last(self, part: str, seconds: float) -> dict[str, np.ndarray]:
    """End of a part of the script, for the robots still up."""
    end = self.spans[part][1]
    start, up = end - int(seconds / self.dt), self.data["alive"][end - 1]
    return {name: value[start:end, up] for name, value in self.data.items()}

  def fall_share(self, part: str) -> float:
    start, end = self.spans[part]
    before, after = self.data["alive"][start - 1], self.data["alive"][end - 1]
    return float((before & ~after).sum() / max(before.sum(), 1))

  def joints(self, *names: str) -> list[int]:
    return self.robot.find_joints(names, preserve_order=True)[0]


def record(args: Args) -> Recording:
  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = 3
  cfg.episode_length_s = 1000.0
  cfg.events.pop("push_robot", None)
  cfg.curriculum.pop("push_scale", None)
  twist = cfg.commands["twist"]
  for share in ("standing", "heading", "forward", "turn", "world"):
    setattr(twist, f"rel_{share}_envs", 0.0)
  setattr(twist, "init_velocity_prob", 0.0)  # noqa: B010
  setattr(twist, "heading_command", False)  # noqa: B010
  setattr(twist.ranges, "heading", None)  # noqa: B010
  twist.resampling_time_range = (1e9, 1e9)
  env = ManagerBasedRlEnv(cfg, device=args.device)
  agent = load_rl_cfg(args.task)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent), device=args.device)
  runner.load(args.checkpoint, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  env.common_step_counter = 10**9  # end of the curriculum
  obs, _ = wrapped.reset()

  recording, step = Recording(env), 0
  robot, term = recording.robot, env.command_manager.get_term("twist")
  for part, (duration, command) in SCRIPT.items():
    steps = int(duration / env.step_dt)
    push = int(PUSHES[part] / env.step_dt) if part in PUSHES else None
    for i in range(steps):
      term.vel_command_b[:] = torch.tensor(command, device=args.device)
      if i == push:
        velocity = torch.cat(
          [robot.data.root_link_lin_vel_w, robot.data.root_link_ang_vel_w], dim=1
        )
        velocity[:, 1] += PUSH_SPEED
        robot.write_root_link_velocity_to_sim(velocity)
      action = policy(obs)
      obs, _, done, _ = wrapped.step(action)
      recording.add(action, done.bool())
    recording.spans[part] = (step, step + steps)
    step += steps
  recording.finish()
  return recording


def phases(touching: np.ndarray, state: bool) -> list[tuple[int, int, int, int]]:
  """Complete stances or swings: first step, step after the last, robot, foot."""
  found = []
  for robot, foot in np.ndindex(touching.shape[1:]):
    contact = touching[:, robot, foot]
    changes = np.flatnonzero(np.diff(contact.astype(int))) + 1
    for start, end in zip(changes[:-1], changes[1:], strict=True):
      if contact[start] == state:
        found.append((start, end, robot, foot))
  return found


def power_above(signal: np.ndarray, frequency: float, dt: float) -> float:
  """Share of the power of a signal above a frequency [Hz]."""
  power = np.abs(np.fft.rfft(signal - signal.mean(0), axis=0)) ** 2
  frequencies = np.fft.rfftfreq(len(signal), dt)
  total = power[frequencies > 0.3].sum()
  return float(power[frequencies > frequency].sum() / max(total, 1e-12))


def mean(values: list[float] | np.ndarray) -> float:
  return float(np.mean(values)) if len(values) else 0.0


def gait(recording: Recording, part: str) -> dict[str, float]:
  """Averages over the last 4 s of a part walked straight ahead."""
  r, dt = recording.last(part, 4.0), recording.dt
  touching = r["touching"]
  landing, leaving = ~touching[:-1] & touching[1:], touching[:-1] & ~touching[1:]
  stances, swings = phases(touching, True), phases(touching, False)
  stance_height = np.median(r["foot_height"][touching])
  lifts = [r["foot_height"][a:b, n, f].max() - stance_height for a, b, n, f in swings]
  lengths = [[(b - a) * dt for a, b, _, f in swings if f == foot] for foot in (0, 1)]
  heel, toe = r["heel"], r["toe"]
  heel_first = [heel[a, n, f] and not toe[a, n, f] for a, _, n, f in stances]
  toe_last = [toe[b - 1, n, f] and not heel[b - 1, n, f] for _, b, n, f in stances]
  on_toe = [(toe[a:b, n, f] & ~heel[a:b, n, f]).mean() for a, b, n, f in stances]
  slaps = [
    r["sole_speed"][a + 2 : b, n, f].max() for a, b, n, f in stances if b - a > 3
  ]
  impacts = r["sole_speed"][:-1][landing]
  landing_pitch, leaving_pitch = r["pitch"][1:][landing], r["pitch"][1:][leaving]

  hips, shoulders = (
    r["joint_pos"][..., recording.joints(f"left_{name}", f"right_{name}")]
    for name in ("hip_pitch_joint", "shoulder_pitch_joint")
  )
  legs, arms = (np.ravel(x[..., 0] - x[..., 1]) for x in (hips, shoulders))
  vx, vy = r["velocity"][..., 0], r["velocity"][..., 1]
  cadence = landing.sum() / touching.shape[1] / (4.0 - dt)
  return {
    "speed over command": vx.mean() / SCRIPT[part][1][0],
    "steps per second": cadence,
    "distance per step [m]": vx.mean() / max(cadence, 1e-6),
    "swing [s]": mean(lengths[0] + lengths[1]),
    "swing, left over right": mean(lengths[0]) / max(mean(lengths[1]), 1e-6),
    "both feet down [%]": 100 * touching.all(-1).mean(),
    "both feet up [%]": 100 * (~touching).all(-1).mean(),
    "foot lift [cm]": 100 * mean(lifts),
    "foot lift, lowest 5 % [cm]": 100 * np.percentile(lifts, 5) if lifts else 0.0,
    "foot pitch at landing [deg]": np.median(landing_pitch),
    "landings with the toe up [%]": 100 * mean(landing_pitch < -3),
    "landings on the heel [%]": 100 * mean(heel_first),
    "foot pitch at lift-off [deg]": np.median(leaving_pitch),
    "lift-offs from the toe [%]": 100 * mean(toe_last),
    "stance on the toe [%]": 100 * mean(on_toe),
    "arm swing [deg]": np.degrees(shoulders.std(0).mean()),
    "arms against the legs": -np.corrcoef(arms, legs)[0, 1],
    "arm motion above 4 Hz": power_above(shoulders, 4.0, dt),
    "sole speed at landing [m/s]": mean(impacts),
    "sole speed at landing, 90 % [m/s]": np.percentile(impacts, 90),
    "slap of the forefoot [m/s]": mean(slaps),
    "slip of the stance foot [m/s]": r["foot_speed"][touching].mean(),
    "sideways drift [m/s]": np.abs(vy.mean(0)).mean(),
    "yaw drift [rad/s]": np.abs(r["yaw_rate"].mean(0)).mean(),
  }


def effort(recording: Recording) -> dict[str, float]:
  r, robot = recording.last("walk 0.5", 4.0), recording.robot
  _, _, rated = resolve_matching_names_values(H1_RATED_TORQUE, robot.joint_names)
  torque = np.abs(r["torque"])
  ankles = recording.joints("left_ankle_joint", "right_ankle_joint")
  power = np.abs(r["torque"] * r["joint_vel"]).sum(-1).mean()
  model = recording.env.sim.mj_model
  weight = 9.81 * model.body_subtreemass[model.body("robot/pelvis").id]
  return {
    "joints above their rated torque [%]": 100 * (torque > rated).mean(),
    "ankle torque, 99 % [N m]": np.percentile(torque[..., ankles], 99),
    "action power above 5 Hz": power_above(r["action"], 5.0, recording.dt),
    "cost of transport": power / (weight * max(r["velocity"][..., 0].mean(), 1e-3)),
  }


def rest(recording: Recording) -> dict[str, float]:
  r = recording.last("rest", 2.0)
  touching = r["touching"]
  steps = (~touching[:-1] & touching[1:]).sum() / touching.shape[1]
  return {
    "steps per second at rest": steps / (2.0 - recording.dt),
    "drift at rest [m/s]": np.linalg.norm(r["velocity"].mean((0, 1))),
  }


def checks(recording: Recording, slow: dict, fast: dict) -> list[tuple]:
  """Name, value, lowest and highest value accepted."""
  turn, side = recording.last("turn", 2.0), recording.last("sideways", 2.0)
  up = recording.data["alive"][-1]
  near_limit = 100 * recording.data["near_limit"][:, up].mean((0, 1))
  joint = int(near_limit.argmax())
  used, still = effort(recording), rest(recording)
  heel_landings = fast["landings with the toe up [%]"]
  lifts_heel = fast["foot pitch at lift-off [deg]"] > 3
  levels = {
    "arm swing [deg]": (4.0, None),
    "arms against the legs": (0.5, None),
    "arm motion above 4 Hz": (None, 0.3),
    "landings on the heel [%]": (
      0.7 * heel_landings if heel_landings >= 10 else None,
      None,
    ),
    "lift-offs from the toe [%]": (50.0 if lifts_heel else None, None),
    "stance on the toe [%]": (None, 30.0),
    "both feet up [%]": (None, 2.0),
    "foot lift, lowest 5 % [cm]": (1.0, None),
    "slip of the stance foot [m/s]": (None, 0.05),
    "speed over command": (0.75, 1.15),
    "sideways drift [m/s]": (None, 0.05),
    "yaw drift [rad/s]": (None, 0.05),
    "swing, left over right": (0.85, 1.15),
    "sole speed at landing [m/s]": (None, 0.25),
    "sole speed at landing, 90 % [m/s]": (None, 0.6),
    "slap of the forefoot [m/s]": (None, 0.1),
  }
  turn_ratio = turn["yaw_rate"].mean() / SCRIPT["turn"][1][2]
  side_ratio = side["velocity"][..., 1].mean() / SCRIPT["sideways"][1][1]
  collisions = 100 * recording.data["self_collision"][:, up].mean()
  return [
    *((name, fast[name], *level) for name, level in levels.items()),
    ("speed over command at 0.3 m/s", slow["speed over command"], 0.75, 1.15),
    ("turn over command", turn_ratio, 0.7, 1.2),
    ("sideways speed over command", side_ratio, 0.6, 1.3),
    ("steps per second at rest", still["steps per second at rest"], None, 0.2),
    ("drift at rest [m/s]", still["drift at rest [m/s]"], None, 0.02),
    *(
      (name, used[name], None, highest)
      for name, highest in (
        ("joints above their rated torque [%]", 2.0),
        ("ankle torque, 99 % [N m]", 35.0),
        ("action power above 5 Hz", 0.2),
        ("cost of transport", 1.5),
      )
    ),
    ("self-collision [% of the time]", collisions, None, 0.5),
    (
      f"near a limit [% of the time], {recording.robot.joint_names[joint]}",
      near_limit[joint],
      None,
      5.0,
    ),
    *(
      (f"falls after the {part} [%]", 100 * recording.fall_share(part), None, 5.0)
      for part in PUSHES
    ),
  ]


def main(args: Args) -> None:
  with torch.no_grad():
    recording = record(args)
  before_pushes = recording.data["alive"][recording.spans["rest"][1] - 1]
  print(f"falls before the pushes: {100 * (1 - before_pushes.mean()):.0f} %\n")
  slow, fast = gait(recording, "walk 0.3"), gait(recording, "walk 0.5")
  print(f"{'':38s}{'0.3 m/s':>8s}{'0.5 m/s':>9s}")
  for name, value in slow.items():
    print(f"{name:38s}{value:8.2f}{fast[name]:9.2f}")
  print("\nChecks at 0.5 m/s, except where another case is named")
  results = checks(recording, slow, fast)
  failed = 0
  for name, value, low, high in results:
    good = (low is None or value >= low) and (high is None or value <= high)
    failed += not good
    wanted = " to ".join(f"{x:g}" for x in (low, high) if x is not None)
    side = "" if None not in (low, high) else ">= " if high is None else "<= "
    level = side + wanted if wanted else "no level"
    print(f"{'ok  ' if good else 'FAIL'} {name:52s}{value:8.2f}  ({level})")
  print(f"{failed} of {len(results)} checks failed")


if __name__ == "__main__":
  main(tyro.cli(Args))
