"""Training sheet: describes any run of any task in docs/trainings/ on origin/main.

  docs/trainings/README.md                 every run, all robots and tasks, latest first
  docs/trainings/CURRENT.md                the last run launched
  docs/trainings/<robot>/<task>/<run>.md   one page per run, plus CURRENT.md and bench.md

Called by scripts/train.py at launch, every EVERY iterations and at the end. Robot and task
come from the experiment name (g1_velocity -> g1/velocity). The files are committed through
git plumbing on top of origin/main: the working tree, the index and the local branch are
never touched. Smoke tests (under MIN_ITERS iterations or MIN_ENVS envs) are skipped.

MJLAB_TRAIN_DOC: 0 = off, dry = write the page next to the run only.
MJLAB_TRAIN_NOTE: free text shown under "What changes" (what this run tries, and why).
MJLAB_RECIPE (or RHPS1_RECIPE): .env file of the run; its comment and settings are shown.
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
import time
from dataclasses import fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
DOCS = "docs/trainings"
MIN_ENVS, MIN_ITERS = 64, 200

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
  "stairs_deep": "first foot placed deep on a higher step (paid once per step)",
  "stairs_steep": "foot still travelling forward during the last 2 cm of its descent onto another level",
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
# Progress table: column -> logged metric. Stairs only.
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
  return doc[:120] or name.replace("_", " ")


def _folder(cfg: Any) -> str:
  """<robot>/<task> of a run."""
  robot, _, task = cfg.agent.experiment_name.lower().partition("_")
  if os.environ.get("RHPS1_STAIRS") == "1" and robot == "rhps1":
    task = "stairs"
  return re.sub(r"[^a-z0-9_/-]", "-", f"{robot}/{task or 'main'}")


def _flat(prefix: str, x: Any) -> dict[str, Any]:
  """Numbers, strings and short lists of a config, by dotted name."""
  if is_dataclass(x) and not isinstance(x, type):
    x = {f.name: getattr(x, f.name) for f in fields(x)}
  if isinstance(x, dict):
    out: dict[str, Any] = {}
    for k, v in x.items():
      if k not in ("asset_cfg", "func", "viz", "debug_vis"):
        out |= _flat(f"{prefix}.{k}" if prefix else str(k), v)
    return out
  if isinstance(x, float):
    return {prefix: round(x, 6)}
  if isinstance(x, (bool, int, str)):
    return {prefix: x}
  if isinstance(x, (list, tuple)) and len(x) <= 8:
    if all(isinstance(v, (bool, int, float, str)) for v in x):
      return {prefix: [round(v, 6) if isinstance(v, float) else v for v in x]}
    out = {}
    for i, v in enumerate(x):
      out |= _flat(f"{prefix}.{i}", v)
    return out
  return {}


def _settings(cfg: Any) -> dict[str, Any]:
  """Everything a run can change besides the weights: used for the differences."""
  env, out = cfg.env, {}
  for part in ("rewards", "events", "curriculum", "terminations"):
    for n, t in getattr(env, part).items():
      if t is not None:
        out |= _flat(f"{part}.{n}", t.params)
  out |= _flat("commands", env.commands) | _flat("actions", env.actions)
  out |= _flat("agent", cfg.agent)
  out |= {"envs": env.scene.num_envs, "decimation": env.decimation}
  for k in (
    "agent.load_run",
    "agent.load_checkpoint",
    "agent.run_name",
    "agent.resume",
  ):
    out.pop(k, None)
  return out


def _values(x: Any) -> str:
  items = _flat("", x)
  text = ", ".join(f"{k} {v}" for k, v in list(items.items())[:12])
  return text.replace("|", "/") or "—"


def _schedules() -> dict[str, str]:
  """Reward name -> ramp, from WSCHED ("names:start_it:ramp_it;...")."""
  out = {}
  for block in os.environ.get("RHPS1_STAIRS_WSCHED", "").split(";"):
    if block.count(":") == 2:
      names, start, ramp = block.split(":")
      for n in names.split(","):
        out[n] = f"0 to 100 % from iteration {int(start)} to {int(start) + int(ramp)}"
  for block in os.environ.get("RHPS1_STAIRS_AUTO", "").split(";"):  # automatic curriculum: marks on one progress instead of iterations
    if block.count(":") == 2:
      names, a, b = block.split(":")
      for n in names.split(","):
        out[n] = f"0 to 100 % between {100 * float(a):.0f} and {100 * float(b):.0f} % of the progress"
  return out


def _recipe_changes() -> tuple[str, list[str], dict[str, str]]:
  """Name, header comment and own settings of the recipe file."""
  path = os.environ.get("MJLAB_RECIPE") or os.environ.get("RHPS1_RECIPE", "")
  if not path or not Path(path).is_file():
    return "", [], {}
  head, sets = [], {}
  for line in Path(path).read_text().splitlines():
    if line.startswith("#") and not sets:
      head.append(line.lstrip("# ").strip())
    elif m := re.match(r"(?:export )?([A-Z]\w*)=", line):
      sets[m[1]] = os.environ.get(m[1], "")
    elif m := re.search(r'/(\w+)\.env"?$', line):
      head.append(f"Builds on recipe `{m[1]}`.")
  return Path(path).stem, head, sets


def _short(name: str) -> str:
  return name.removeprefix("RHPS1_").removeprefix("STAIRS_")


def snapshot(cfg: Any) -> dict[str, dict[str, Any]]:
  weights = {n: t.weight for n, t in cfg.env.rewards.items() if t is not None}
  robot = _folder(cfg).split("/")[0].upper() + "_"
  sets = {k: v for k, v in os.environ.items() if k.startswith((robot, "MJLAB_"))}
  for k in (
    "RHPS1_RECIPE",
    "RHPS1_STAIRS_LVL_FILE",
    "MJLAB_TRAIN_DOC",
    "MJLAB_TRAIN_NOTE",
    "MJLAB_RECIPE",
  ):
    sets.pop(k, None)
  return {"weights": weights, "settings": sets, "config": _settings(cfg)}


def _diff(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
  rows = []
  for part in ("weights", "settings", "config"):
    if part not in old:
      continue
    a, b = json.loads(json.dumps([old[part], new[part]]))
    for k in sorted(a.keys() | b.keys()):
      if part == "settings" and re.search(r"(^|_)W(_|$)", k):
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
      f"- A robot goes up one level when it reaches the end without falling{', ' + n + ' times in a row' if (n := e('PROMOTE_N', '1')) != '1' else ''}, and down one "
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
  snap: dict[str, dict[str, Any]],
) -> str:
  env, agent = cfg.env, cfg.agent
  sched = _schedules()
  recipe, head, own = _recipe_changes()
  it0 = int(m[1]) if (m := re.search(r"model_(\d+)", resume)) else 0
  lines = [
    f"# {_folder(cfg)}: {run}",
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
  if note := os.environ.get("MJLAB_TRAIN_NOTE"):
    lines += [note, ""]
  if not note and not head:
    lines.append(
      "No note given for this run (MJLAB_TRAIN_NOTE or the comment of the recipe)."
    )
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
  for n, t in env.curriculum.items():
    if t is not None and n not in ("stairs_levels", "w_sched"):
      lines.append(f"- **{_meaning(n, t.func)}** (`{n}`): {_values(t.params)}")
  if os.environ.get("RHPS1_STAIRS_AUTO"):
    a = lambda k, d: float(os.environ.get(f"RHPS1_STAIRS_AUTO_{k}", d))  # noqa: E731
    lines.append(
      f"- **One automatic progress, from 0 to 100 %**, moved by the robots themselves: up by at most {100 / a('IT', '2000'):.2f} % per iteration while"
      f" {100 * a('UP', '0.65'):.0f} % of the episodes reach their end and {100 * a('TRK', '0.5'):.0f} % of the commanded speed is followed, down under"
      f" {100 * a('DOWN', '0.5'):.0f} %, still in between. Logged as `Curriculum/w_sched/auto_progress`."
    )
  if len(lines) and lines[-1] == "" and not sched:
    lines.append("None: the task is the same from start to end.")
  if sched:
    lines.append(
      "- **Weights that increase gradually**: "
      + "; ".join(f"`{n}` {s}" for n, s in sched.items())
      + "."
    )
  g = os.environ.get
  lines += ["", "## Commands", ""]
  for n, c in env.commands.items():
    if c is not None:
      ranges = {k: v for k, v in _flat("", c).items() if isinstance(v, list)}
      lines.append(f"- `{n}`: {_values(ranges)}")
  lines += ["", "## Randomised", ""]
  if g("RHPS1_ROBUST"):
    names = [ROBUST.get(x, x) for x in g("RHPS1_ROBUST", "").split(",")]
    lines.append(f"- {', '.join(names)}")
  for key, text in (
    ("PUSH_SCALE", "push strength (1 = normal)"),
    ("ACTION_DELAY_MIN_MS", "command delay, at least (ms)"),
    ("ACTION_DELAY_MS", "command delay, up to (ms)"),
    ("LEAN_N", "slow leaning pushes on the pelvis for 1 to 3 s, up to (N)"),
    ("CHEST_MASS_ADD", "mass added to the chest (kg)"),
    ("FRICTION_RANGE", "friction"),
    ("SERIES_K_CROTCH_R", "hip roll stiffness (N·m/rad)"),
    ("STAIRS_SCAN_FIELD", "height map error (m)"),
    ("STAIRS_SCAN_NOISE", "height map noise (m)"),
    ("STAIRS_SCAN_JIT", "height map moving with time: slow (m), fast (m), tilt (deg), delay (steps)"),
    ("STAIRS_WRONG_P", "share of the episodes whose height map turns wrong"),
    ("STAIRS_EDGES", "height map reduced to two straight edges at most, counted from the support foot"),
    ("POSTURE_K", "posture task stiffness"),
  ):
    if g(f"RHPS1_{key}"):
      lines.append(f"- {text}: {g(f'RHPS1_{key}', '').replace(',', ' to ')}")
  lines += ["", "| What | When | Name | Values |", "|---|---|---|---|"]
  lines += [
    f"| {_meaning(n, t.func)} | {t.mode} | `{n}` | {_values(t.params)} |"
    for n, t in env.events.items()
    if t is not None
  ]
  lines += ["", "## An episode ends on", ""]
  lines += [
    f"- {TERMINATIONS.get(n, n.replace('_', ' '))}"
    for n, t in env.terminations.items()
    if t is not None
  ]
  algo = agent.algorithm
  lines += [
    "",
    "<details><summary>All settings</summary>",
    "",
    f"Learning: gamma {algo.gamma}, lambda {algo.lam}, entropy {algo.entropy_coef}, "
    f"seed {agent.seed}, {env.episode_length_s:g} s episodes.",
    *(f"- {text}" for key, val, text in (
      ("RHPS1_CRITIC_STATE", "1", "the critic also sees the tilt, the feet, the reward timers and the hidden joint deflections"),
      ("RHPS1_VALUE_CLIP", "0", "no clip on the critic's correction"),
      ("RHPS1_LEGS_ONLY", "1", "the policy acts on the twelve leg joints; arms, trunk and head keep their rest posture"),
      ("RHPS1_SYM_AUG", "1", "every sample is also learnt mirrored left-right"),
      ("RHPS1_FULL_HISTORY", "10", "the policy sees the last 10 instants (0.2 s) of every body sensor"),
    ) if os.environ.get(key) == val),
    *([f"- running reward never below {os.environ['RHPS1_REWARD_FLOOR']} per second, the fall cost apart"] if os.environ.get("RHPS1_REWARD_FLOOR") else []),
    *([f"- learning rate moved to keep each update near a KL of {os.environ['RHPS1_LR_KL'].split(',')[0]}"] if os.environ.get("RHPS1_LR_KL") else []),
    "",
    "```",
    *(f"{k}={v}" for k, v in sorted(snap["settings"].items())),
    *(f"{k}: {v}" for k, v in sorted(snap["config"].items())),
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
      tree = _git("write-tree", "--missing-ok", env=idx)  # partial clone
    commit = _git("commit-tree", tree, "-p", "origin/main", "-m", message)
    try:
      _git("push", "-q", "origin", f"{commit}:refs/heads/main")
      return
    except subprocess.CalledProcessError:
      if attempt == 3:
        raise


def _index(folder: str, run: str, status: str, recipe: str) -> str:
  head = (
    "# Trainings\n\nLast launched, any robot and task: [CURRENT.md](CURRENT.md). "
    "Each folder `<robot>/<task>/` has its own CURRENT.md. Written automatically at "
    f"launch, every {EVERY} iterations and at the end.\n\n"
    "| Robot / task | Run | Recipe | Status |\n|---|---|---|---|\n"
  )
  rows = [
    r for r in _show(f"{DOCS}/README.md").splitlines() if "](" in r and r[0] == "|"
  ]
  new = f"| [{folder}]({folder}/CURRENT.md) | [{run}]({folder}/{run}.md) | {recipe or '—'} | {status} |"
  for i, row in enumerate(rows):
    if f"[{run}]" in row:
      rows[i] = new
      break
  else:
    rows.insert(0, new)
  return head + "\n".join(rows) + "\n"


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
    "All policies tested: `bench.md` in this folder.",
    "",
  ]


def publish_bench(result: Path, folder: str = "rhps1/stairs") -> None:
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
  base = f"{DOCS}/{folder}"
  _git("fetch", "-q", "origin", "main")
  bench = json.loads(_show(f"{base}/bench.json") or "{}")
  bench.pop(label, None)
  bench[label] = rows
  files = {
    f"{base}/bench.json": json.dumps(bench, indent=1, ensure_ascii=False) + "\n",
    f"{base}/bench.md": "\n".join(_bench_table(bench)),
  }
  run = json.loads(_show(f"{base}/last.json") or "{}").get("run", "")
  for name in ("CURRENT", run):
    if name and (page := _show(f"{base}/{name}.md")):
      files[f"{base}/{name}.md"] = _with_bench(page + "\n", bench)
  top = json.loads(_show(f"{DOCS}/last.json") or "{}")
  if run and top.get("run") == run:
    files[f"{DOCS}/CURRENT.md"] = files.get(f"{base}/{run}.md", "") or _show(
      f"{DOCS}/CURRENT.md"
    )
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
    self.on &= cfg.agent.max_iterations >= MIN_ITERS
    self.folder, self.snap = _folder(cfg), snapshot(cfg)
    self.columns: dict[str, str] = PROGRESS if self.folder == "rhps1/stairs" else {}
    self.old: dict[str, Any] = {}
    self.since = datetime.now().strftime("%Y-%m-%d %H:%M")
    self.thread: threading.Thread | None = None
    self.sums: dict[str, list[float]] = {}
    self.rows: list[str] = []

  def _publish(self, status: str, first: bool) -> None:
    run, base = self.log_dir.name, f"{DOCS}/{self.folder}"
    text = render(
      self.cfg,
      self.rewards,
      run,
      status,
      self.resume,
      self.old,
      self._progress(),
      self.snap,
    )
    (self.log_dir / "training_sheet.md").write_text(text)
    if os.environ.get("MJLAB_TRAIN_DOC") == "dry":
      return
    _git("fetch", "-q", "origin", "main")
    text = _with_bench(text, json.loads(_show(f"{base}/bench.json") or "{}"))
    recipe = _recipe_changes()[0]
    files = {
      f"{base}/{run}.md": text,
      f"{DOCS}/README.md": _index(self.folder, run, status, recipe),
    }
    # CURRENT.md follows the last run launched, in the folder and at the top.
    for d, last in ((base, {"run": run, **self.snap}), (DOCS, {"run": run})):
      if first or json.loads(_show(f"{d}/last.json") or "{}").get("run") == run:
        files[f"{d}/CURRENT.md"] = text
        files[f"{d}/last.json"] = json.dumps(last, indent=1, sort_keys=True) + "\n"
    what = status.split(",")[0].split(" (")[0]
    _push(files, f"Training sheet: {self.folder} {run}, {what}")

  def _progress(self) -> list[str]:
    if not self.rows:
      return []
    cols = ["Iteration", *self.columns, "Early end", "Mean reward"]
    head = "| " + " | ".join(cols) + " |"
    note = (
      "Early end: share of the episodes that did not last until the end, mostly falls."
    )
    return [
      "## Progress",
      "",
      head,
      "|" + "---:|" * len(cols),
      *self.rows,
      "",
      note,
      "",
    ]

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
          if k.startswith((END, "Curriculum/", "Metrics/")):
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
    if not self.columns:  # any other task: its curriculum first, then its metrics
      keys = [k for k in sorted(mean) if k.startswith(("Curriculum/", "Metrics/"))]
      self.columns = {k.split("/", 1)[1].replace("_", " "): k for k in keys[:7]}
    stairs = self.folder == "rhps1/stairs"
    cells = [str(it)]
    for name, key in self.columns.items():
      v = mean.get(key)
      if v is None:
        cells.append("—")
      elif not stairs:
        cells.append(f"{v:.3g}")
      else:
        cells.append(
          f"{100 * (lo + step * v):.1f}" if "cm" in name else f"{100 * v:.0f} %"
        )
    ends = {k: v for k, v in mean.items() if k.startswith(END)}
    early = sum(v for k, v in ends.items() if not k.endswith("time_out"))
    cells.append(
      f"{100 * early / sum(ends.values()):.0f} %" if sum(ends.values()) else "—"
    )
    cells.append(f"{mean.get('reward', 0):.1f}")
    self.rows.append("| " + " | ".join(cells) + " |")
    if self.thread and self.thread.is_alive():
      return  # the next update shows this row too
    args = (f"running, iteration {it}, launched {self.since}", False)
    self.thread = threading.Thread(target=self._run, args=args, daemon=True)
    self.thread.start()

  def _run(self, status: str, first: bool) -> None:
    for wait in (60, 300, 0):  # git server or network down for a moment
      try:
        if first:
          _git("fetch", "-q", "origin", "main")
          old = _show(f"{DOCS}/{self.folder}/last.json")
          self.old = json.loads(old or "{}")
        self._publish(status, first)
        print(f"[INFO] Training sheet published in {DOCS}/{self.folder}/.")
        return
      except Exception as e:  # never stop a training for its documentation
        err = (getattr(e, "stderr", "") or "").strip().splitlines()[:1]
        print(f"[WARN] Training sheet not published: {e} {err}")
      time.sleep(wait)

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
        self.thread.join(timeout=600)
      now = datetime.now().strftime("%Y-%m-%d %H:%M")
      self._run(
        f"finished at iteration {iteration} (launched {self.since}, ended {now})",
        False,
      )


if (
  __name__ == "__main__"
):  # python -m mjlab.utils.training_doc <stairctl result file> [folder]
  publish_bench(Path(sys.argv[1]), *sys.argv[2:3])
