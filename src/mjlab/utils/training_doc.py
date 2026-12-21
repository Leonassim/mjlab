"""Training sheet: describes a run in docs/trainings/ on origin/main, at launch and at the end.

Called by scripts/train.py. The files are committed through git plumbing on top of
origin/main, so the working tree, the index and the local branch are never touched.
MJLAB_TRAIN_DOC: 0 = off, dry = write the files next to the run only. Runs below
MIN_ENVS envs (smoke tests) are skipped.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
DOCS = "docs/trainings"
MIN_ENVS = 1000

# Plain-language meaning of each reward; a term missing here shows its docstring.
MEANING = {
  "action_rate_l2": "commands changing too fast from one step to the next",
  "joint_limit": "joint close to its limit",
  "self_collisions": "the robot touches itself",
  "slip_speed": "foot sliding on the ground",
  "ankle_vibration": "ankle vibration",
  "leg_vibration": "leg vibration",
  "torso_vibration": "pelvis vibration",
  "roll_rate": "pelvis rocking quickly from side to side",
  "crotch_proximity": "legs too close (hips)",
  "leg_proximity": "legs too close",
  "knee_proximity": "knees too close",
  "arm_torso_proximity": "arm too close to the torso",
  "shoulder_chest_proximity": "shoulder too close to the chest",
  "shoulder_body_proximity": "shoulder too close to the body",
  "wrist_thigh_proximity": "wrist too close to the thigh",
  "stairs_progress": "getting closer to the goal (each distance gained is paid once)",
  "stairs_stop": "stopping cleanly when the command is zero",
  "stairs_stall": "standing still while asked to move",
  "stairs_overspeed": "going faster than asked",
  "stairs_fall_cost": "fall (paid once)",
  "stairs_bwc_jvel": "joints faster than in the reference walk",
  "stairs_bwc_ankle": "ankle outside the range of the reference walk",
  "stairs_bwc_swing_foot": "foot in the air tilted too much",
  "stairs_air": "taking real steps (each foot in the air for a normal time)",
  "stairs_cadence": "taking enough time between two steps",
  "stairs_long_swing": "foot staying in the air too long",
  "stairs_stance": "distance between the feet different from the default posture",
  "stairs_touchdown": "foot landing too fast",
  "stairs_impact": "landing force too high",
  "stairs_trunk": "leaning trunk",
  "stairs_vz": "pelvis moving up or down abruptly (hopping)",
  "stairs_trq": "motor torque close to the maximum",
  "stairs_fclear": "foot in the air too close to the ground",
  "stairs_tread": "putting a foot on a new step",
  "stairs_vinst": "jerky pelvis speed",
  "stairs_knee": "knee bent too much under load",
  "stairs_sametread": "when stopped, both feet on the same step",
  "stairs_headerr": "not facing the stairs (large angle error)",
  "stairs_heading": "facing the stairs",
  "stairs_roll": "trunk leaning sideways",
  "stairs_stoppose": "when stopped, going back to the rest posture",
  "stairs_stillslip": "feet sliding while stopped",
  "stairs_otrack": "on flat ground, following the commanded velocity",
  "stairs_oprog": "on flat ground, moving in the commanded direction",
  "stairs_hike": "pelvis dropping towards the lifted foot",
  "stairs_inpl": "stepping in place while asked to move",
  "stairs_swingk": "bending the knee of the leg in the air",
  "stairs_pdrift": "legs slowly drifting away from the default posture",
  "stairs_soleflat": "sole not flat under load",
  "stairs_retr": "foot moving backwards just before landing",
  "stairs_alive": "staying up",
  "stairs_arrival": "reaching the end of the stairs (paid once)",
  "stairs_riser_kick": "foot hitting the vertical face of a step",
  "stairs_leg_contact": "leg touching the stairs",
  "stairs_foot_tip": "stance foot tipping",
  "stairs_swing_clearance": "lifting the foot high enough above the step",
  "stairs_foothold": "foot placed with more than half of the sole over the void",
  "stairs_overhang": "sole sticking out over the edge of the step",
}
TERMINATIONS = {
  "time_out": "normal end of the episode",
  "stairs_fall": "fall",
  "stairs_one_leg": "too long on one leg",
  "stairs_saturation": "motors saturated for too long",
}
ROBUST = {
  "obs": "sensor noise",
  "bias": "sensor bias",
  "gains": "motor gains",
  "friction": "ground friction",
  "com": "center of mass",
  "push": "pushes",
}


BENCH_MARK, BENCH_END = "<!-- bench -->", "<!-- /bench -->"
EVERY = 1000  # iterations between two progress updates
# Progress table: column -> logged metric. Falls are a share of the ended episodes.
PROGRESS = {
  "Up (cm)": "Curriculum/stairs_levels/level_climb",
  "Down (cm)": "Curriculum/stairs_levels/level_descend",
  "Reaches the top": "Curriculum/stairs_levels/arrival_climb",
  "Reaches the bottom": "Curriculum/stairs_levels/arrival_descend",
}
END = "Episode_Termination/"


def _git(
  *args: str, env: dict[str, str] | None = None, stdin: str | None = None
) -> str:
  return subprocess.run(
    ["git", *args],
    cwd=REPO,
    env={**os.environ, "GIT_SSH_COMMAND": "ssh -o BatchMode=yes", **(env or {})},
    input=stdin,
    capture_output=True,
    text=True,
    check=True,
    timeout=120,
  ).stdout.strip()


def _show(path: str) -> str:
  try:
    return _git("show", f"origin/main:{path}")
  except subprocess.CalledProcessError:
    return ""


def _meaning(name: str, func: Any) -> str:
  if name in MEANING:
    return MEANING[name]
  doc = (inspect.getdoc(func) or "").split("\n")[0].replace("|", "/")
  return doc[:120] or "(no description)"


def _schedules() -> dict[str, str]:
  """Reward name -> ramp, from WSCHED ("names:start_it:ramp_it;...")."""
  out = {}
  for block in os.environ.get("RHPS1_STAIRS_WSCHED", "").split(";"):
    if block.count(":") == 2:
      names, start, ramp = block.split(":")
      for n in names.split(","):
        out[n] = f"0 to 100 % from iteration {int(start)} to {int(start) + int(ramp)}"
  return out


def _recipe_changes() -> tuple[str, list[str], dict[str, str]]:
  """Name, header comment and own settings of the recipe file (RHPS1_RECIPE)."""
  path = os.environ.get("RHPS1_RECIPE", "")
  if not path or not Path(path).is_file():
    return "", [], {}
  head, sets = [], {}
  for line in Path(path).read_text().splitlines():
    if line.startswith("#") and not sets:
      head.append(line.lstrip("# ").strip())
    elif m := re.match(r"(?:export )?((?:RHPS1|MJLAB)_\w+)=", line):
      sets[m[1]] = os.environ.get(m[1], "")
    elif m := re.search(r'/(\w+)\.env"?$', line):
      head.append(f"Builds on recipe `{m[1]}`.")
  return Path(path).stem, head, sets


def _short(name: str) -> str:
  return name.removeprefix("RHPS1_").removeprefix("STAIRS_")


def snapshot(rewards: dict[str, tuple[float, Any]]) -> dict[str, dict[str, Any]]:
  sets = {k: v for k, v in os.environ.items() if k.startswith(("RHPS1_", "MJLAB_"))}
  for k in ("RHPS1_RECIPE", "RHPS1_STAIRS_LVL_FILE", "MJLAB_TRAIN_DOC"):
    sets.pop(k, None)
  return {"poids": {n: w for n, (w, _) in rewards.items()}, "reglages": sets}


def _diff(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
  rows = []
  for part in ("poids", "reglages"):
    a, b = old.get(part, {}), new[part]
    for k in sorted(a.keys() | b.keys()):
      if part == "reglages" and re.search(r"(^|_)W(_|$)", k):
        continue  # already shown as a weight
      if a.get(k) != b.get(k):
        rows.append(f"| {_short(k)} | {a.get(k, '—')} | {b.get(k, '—')} |")
  return rows


def _curriculum() -> list[str]:
  e = lambda k, d="": os.environ.get(f"RHPS1_STAIRS_{k}", d)  # noqa: E731
  if os.environ.get("RHPS1_STAIRS") != "1":
    return []
  out = []
  if h := e("H"):
    lo, hi = (float(x) for x in h.split(","))
    rows = int(e("ROWS", "10"))
    top = int(e("LVL_MAX", "-1"))
    top = rows - 1 if top < 0 else top
    cm = lambda k: 100 * (lo + (hi - lo) * k / (rows - 1))  # noqa: E731
    first = int(e("INIT_LEVEL", "2"))
    out += [
      f"- **Step height**: {cm(0):.1f} to {cm(top):.1f} cm (levels 0 to {top}, "
      f"about {cm(1) - cm(0):.1f} cm per level). Starts between levels 0 and {first}, "
      "or at the previous run's levels on a resume.",
      "- A robot goes up one level when it reaches the end without falling, and down one "
      "level when it covers less than half of the way.",
    ]
  treads = ", ".join(
    f"{100 * float(x):.0f}" for x in e("TREADS", "0.27,0.30").split(",")
  )
  out.append(f"- **Step depth**: {treads} cm.")
  if gap := e("GAP"):
    out.append(
      f"- **Start**: {gap.replace(',', ' - ')} m from the stairs, turned by up to ±{e('YAW_SPAWN', '0')}°."
    )
  if e("FRAC"):
    out.append(
      f"- **Terrain**: {100 * float(e('FRAC')):.0f} % stairs, the rest is flat."
    )
  return out


def render(
  cfg: Any,
  rewards: dict[str, tuple[float, Any]],
  run: str,
  status: str,
  resume: str,
  old: dict[str, Any],
  progress: list[str],
) -> str:
  env, agent = cfg.env, cfg.agent
  snap = snapshot(rewards)
  sched = _schedules()
  recipe, head, own = _recipe_changes()
  it0 = int(m[1]) if (m := re.search(r"model_(\d+)", resume)) else 0
  lines = [
    f"# {run}",
    "",
    f"**Status: {status}**",
    "",
    f"- Starts from: {f'`{resume}`' if resume else 'scratch'}",
    f"- Iterations: {it0} → {it0 + agent.max_iterations}, {env.scene.num_envs} robots in parallel",
    f"- Code: `{_git('rev-parse', '--short', 'HEAD')}`, recipe: `{recipe or 'not given'}`",
    "",
    *progress,
    BENCH_MARK,
    BENCH_END,
    "",
    "## What changes",
    "",
  ]
  lines += [*head, ""]
  if own:
    lines += ["| Recipe setting | Value |", "|---|---|"]
    lines += [f"| {_short(k)} | {v.replace('|', '/')} |" for k, v in own.items()] + [""]
  rows = _diff(old, snap) if old else []
  title = f"Differences from the previous run (`{old.get('run', '?')}`)"
  if rows:
    lines += [f"<details><summary>{title}: {len(rows)}</summary>", ""]
    lines += [
      "| Name | Before | Now |",
      "|---|---|---|",
      *rows,
      "",
      "</details>",
      "",
    ]
  elif old:
    lines += [f"{title}: none.", ""]

  active = sorted((x for x in rewards.items() if x[1][0]), key=lambda x: -abs(x[1][0]))
  for title, sign in (("Rewards (what to do)", 1), ("Penalties (what to avoid)", -1)):
    lines += [
      f"## {title}",
      "",
      "| Weight | What | Name | Ramp |",
      "|---:|---|---|---|",
    ]
    lines += [
      f"| {w:g} | {_meaning(n, func)} | `{n}` | {sched.get(n, 'fixed')} |"
      for n, (w, func) in active
      if w * sign > 0
    ] + [""]
  if w := os.environ.get("RHPS1_TGT_VIB_W"):
    hz = os.environ.get("RHPS1_TGT_VIB_HZ", "?").replace(",", "-")
    lines += [
      f"On top of the rewards: direct penalty on trembling commands ({hz} Hz), weight {w}.",
      "",
    ]

  lines += ["## Curriculum", "", *_curriculum()]
  other = [n for n in env.curriculum if n not in ("stairs_levels", "w_sched")]
  lines += [f"- `{n}`" for n in other if env.curriculum[n] is not None]
  if sched:
    lines.append(
      "- **Weights that increase gradually**: "
      + "; ".join(f"`{n}` {s}" for n, s in sched.items())
      + "."
    )
  g = os.environ.get
  lines += ["", "## Randomised", ""]
  if g("RHPS1_ROBUST"):
    names = [ROBUST.get(x, x) for x in g("RHPS1_ROBUST", "").split(",")]
    lines.append(f"- {', '.join(names)}")
  for key, text in (
    ("PUSH_SCALE", "push strength (1 = normal)"),
    ("ACTION_DELAY_MS", "command delay, up to (ms)"),
    ("CHEST_MASS_ADD", "mass added to the chest (kg)"),
    ("FRICTION_RANGE", "friction"),
    ("SERIES_K_CROTCH_R", "hip roll stiffness (N·m/rad)"),
    ("STAIRS_SCAN_FIELD", "height map error (m)"),
    ("STAIRS_SCAN_NOISE", "height map noise (m)"),
    ("POSTURE_K", "posture task stiffness"),
  ):
    if g(f"RHPS1_{key}"):
      lines.append(f"- {text}: {g(f'RHPS1_{key}', '').replace(',', ' to ')}")
  lines += ["", "## An episode ends on", ""]
  lines += [
    f"- {TERMINATIONS.get(n, n)}" for n, t in env.terminations.items() if t is not None
  ]
  algo = agent.algorithm
  lines += [
    "",
    "<details><summary>All settings</summary>",
    "",
    f"Learning: gamma {algo.gamma}, lambda {algo.lam}, entropy {algo.entropy_coef}, "
    f"seed {agent.seed}, {env.episode_length_s:g} s episodes.",
    "",
    "```",
    *(f"{k}={v}" for k, v in sorted(snap["reglages"].items())),
    "```",
    "",
    "</details>",
    "",
    "*Written automatically by `src/mjlab/utils/training_doc.py`.*",
  ]
  return "\n".join(lines) + "\n"


def _push(files: dict[str, str], message: str) -> None:
  """Commit files on top of origin/main and push, without the working tree."""
  for attempt in range(4):
    _git("fetch", "-q", "origin", "main")
    with tempfile.TemporaryDirectory() as tmp:
      idx = {"GIT_INDEX_FILE": f"{tmp}/index"}
      _git("read-tree", "origin/main", env=idx)
      for path, text in files.items():
        blob = _git("hash-object", "-w", "--stdin", stdin=text)
        _git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=idx)
      tree = _git("write-tree", env=idx)
    commit = _git("commit-tree", tree, "-p", "origin/main", "-m", message)
    try:
      _git("push", "-q", "origin", f"{commit}:refs/heads/main")
      return
    except subprocess.CalledProcessError:
      if attempt == 3:
        raise


def _index(run: str, status: str, recipe: str) -> str:
  head = (
    "# Trainings\n\nLatest: [CURRENT.md](CURRENT.md). Bench results: [bench.md](bench.md). "
    "Written automatically at launch, every 1000 iterations and at the end.\n\n"
    "| Run | Recipe | Status |\n|---|---|---|\n"
  )
  rows = [r for r in _show(f"{DOCS}/README.md").splitlines() if r.startswith("| [")]
  rows = [r for r in rows if f"[{run}]" not in r]
  return (
    head + "\n".join([f"| [{run}]({run}.md) | {recipe} | {status} |", *rows]) + "\n"
  )


def _with_bench(text: str, bench: dict[str, list[str]]) -> str:
  """Fill the bench block of a run page with the last policies tested."""
  if BENCH_MARK not in text or not bench:
    return text
  block = "\n".join(["", *_bench_table(dict(list(bench.items())[-6:])), ""])
  head, rest = text.split(BENCH_MARK, 1)
  return head + BENCH_MARK + block + BENCH_END + rest.split(BENCH_END, 1)[1]


def _bench_table(bench: dict[str, list[str]]) -> list[str]:
  return [
    "## Bench in mc_mujoco (realistic robot, 5 starts per height)",
    "",
    "| Policy | Date | Steps | Reaches the top | Then the bottom | No fall |",
    "|---|---|---:|---:|---:|---:|",
    *(row for rows in reversed(list(bench.values())) for row in rows),
    "",
  ]


def publish_bench(result: Path) -> None:
  """Add a stairctl.sh result file to bench.md and to the current run page."""
  cells: dict[str, list[str]] = {}
  label = ""
  for line in result.read_text().splitlines():
    if m := re.match(r"(\S+) h([\d.]+) gap.*fall", line):
      label = m[1]
      cells.setdefault(m[2], []).append(line)
  if not cells:
    raise SystemExit(f"no bench result in {result}")
  day = datetime.fromtimestamp(result.stat().st_mtime).strftime("%Y-%m-%d")
  rows = []
  for h, runs in sorted(cells.items()):
    n = [sum(k in x for x in runs) for k in ("platform 1", "down 1", "fall none")]
    score = " | ".join(f"{k}/{len(runs)}" for k in n)
    rows.append(f"| {label} | {day} | {100 * float(h):.0f} cm | {score} |")
  _git("fetch", "-q", "origin", "main")
  bench = json.loads(_show(f"{DOCS}/bench.json") or "{}")
  bench.pop(label, None)
  bench[label] = rows
  files = {
    f"{DOCS}/bench.json": json.dumps(bench, indent=1, ensure_ascii=False) + "\n",
    f"{DOCS}/bench.md": "\n".join(_bench_table(bench)),
  }
  run = json.loads(_show(f"{DOCS}/last.json") or "{}").get("run", "")
  for name in ("CURRENT", run):
    if name and (page := _show(f"{DOCS}/{name}.md")):
      files[f"{DOCS}/{name}.md"] = _with_bench(page + "\n", bench)
  _push(files, f"Bench results: {label}")


class TrainingDoc:
  """Publishes the sheet in a thread; any failure only prints a warning."""

  def __init__(self, cfg: Any, log_dir: Path):
    # Built before the env: the curriculum changes the weights in place.
    self.cfg, self.log_dir, self.resume = cfg, log_dir, ""
    self.rewards = {
      n: (t.weight, t.func) for n, t in cfg.env.rewards.items() if t is not None
    }
    self.on = (
      os.environ.get("MJLAB_TRAIN_DOC") != "0" and cfg.env.scene.num_envs >= MIN_ENVS
    )
    self.old: dict[str, Any] = {}
    self.since = datetime.now().strftime("%Y-%m-%d %H:%M")
    self.thread: threading.Thread | None = None
    self.sums: dict[str, list[float]] = {}
    self.rows: list[str] = []

  def _publish(self, status: str) -> None:
    run, done = self.log_dir.name, status.startswith("finished")
    text = render(
      self.cfg, self.rewards, run, status, self.resume, self.old, self._progress()
    )
    (self.log_dir / "training_sheet.md").write_text(text)
    if os.environ.get("MJLAB_TRAIN_DOC") == "dry":
      return
    _git("fetch", "-q", "origin", "main")
    text = _with_bench(text, json.loads(_show(f"{DOCS}/bench.json") or "{}"))
    files = {
      f"{DOCS}/{run}.md": text,
      f"{DOCS}/README.md": _index(run, status, _recipe_changes()[0]),
    }
    current = json.loads(_show(f"{DOCS}/last.json") or "{}").get("run", "")
    if not done or current in ("", run):
      last = {"run": run, **snapshot(self.rewards)}
      files[f"{DOCS}/CURRENT.md"] = text
      files[f"{DOCS}/last.json"] = json.dumps(last, indent=1, sort_keys=True) + "\n"
    _push(files, f"Training sheet: {run}, {status.split(',')[0].split(' (')[0]}")

  def _progress(self) -> list[str]:
    if not self.rows:
      return []
    cols = ["Iteration", *PROGRESS, "Falls", "Mean reward"]
    head = "| " + " | ".join(cols) + " |"
    return ["## Progress", "", head, "|" + "---:|" * len(cols), *self.rows, ""]

  def track(self, runner: Any) -> None:
    """Average the logged metrics and update the page every EVERY iterations."""
    if not self.on:
      return
    logger, log = runner.logger, runner.logger.log

    def wrapped(it: int, *args: Any, **kwargs: Any) -> Any:
      try:
        self._collect(it, logger)
      except Exception as e:
        print(f"[WARN] Training sheet progress: {e}")
      return log(it, *args, **kwargs)

    logger.log = wrapped

  def _collect(self, it: int, logger: Any) -> None:
    if it % EVERY >= EVERY - 100:  # mean over the last 100 iterations
      for info in logger.ep_extras:
        for k, v in info.items():
          if k in PROGRESS.values() or k.startswith(END):
            self.sums.setdefault(k, []).append(float(v))
      if logger.rewbuffer:
        mean = sum(logger.rewbuffer) / len(logger.rewbuffer)
        self.sums.setdefault("reward", []).append(mean)
    if it % EVERY != 0 or not self.sums:
      return
    mean = {k: sum(v) / len(v) for k, v in self.sums.items()}
    self.sums = {}
    lo, hi = (float(x) for x in os.environ.get("RHPS1_STAIRS_H", "0,0").split(","))
    step = (hi - lo) / max(int(os.environ.get("RHPS1_STAIRS_ROWS", "10")) - 1, 1)
    cells = [str(it)]
    for name, key in PROGRESS.items():
      v = mean.get(key)
      if v is None:
        cells.append("—")
      else:
        cells.append(
          f"{100 * (lo + step * v):.1f}" if "cm" in name else f"{100 * v:.0f} %"
        )
    ends = {k: v for k, v in mean.items() if k.startswith(END)}
    falls = sum(v for k, v in ends.items() if "fall" in k or "fell" in k)
    cells.append(
      f"{100 * falls / sum(ends.values()):.0f} %" if sum(ends.values()) else "—"
    )
    cells.append(f"{mean.get('reward', 0):.1f}")
    self.rows.append("| " + " | ".join(cells) + " |")
    if self.thread and self.thread.is_alive():
      return  # the next update shows this row too
    args = (f"running, iteration {it}, launched {self.since}", False)
    self.thread = threading.Thread(target=self._run, args=args, daemon=True)
    self.thread.start()

  def _run(self, status: str, first: bool) -> None:
    try:
      if first:
        _git("fetch", "-q", "origin", "main")
        self.old = json.loads(_show(f"{DOCS}/last.json") or "{}")
      self._publish(status)
      print("[INFO] Training sheet published in docs/trainings/.")
    except Exception as e:  # never stop a training for its documentation
      err = getattr(e, "stderr", "") or ""
      print(f"[WARN] Training sheet not published: {e} {err}")

  def start(self, resume_path: Path | None) -> None:
    if resume_path is not None:
      self.resume = f"{resume_path.parent.name}/{resume_path.name}"
    if self.on:
      args = (f"running, launched {self.since}", True)
      self.thread = threading.Thread(target=self._run, args=args, daemon=True)
      self.thread.start()

  def finish(self, iteration: int) -> None:
    if self.on:
      if self.thread:
        self.thread.join(timeout=300)
      now = datetime.now().strftime("%Y-%m-%d %H:%M")
      self._run(
        f"finished at iteration {iteration} (launched {self.since}, ended {now})",
        False,
      )


if __name__ == "__main__":  # python -m mjlab.utils.training_doc <stairctl result file>
  publish_bench(Path(sys.argv[1]))
