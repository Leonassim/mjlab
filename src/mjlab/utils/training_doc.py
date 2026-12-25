"""Training sheets: one page per run in docs/trainings/<robot>/<task>/.

A page gives the rewards, the curriculum, the randomization, all the settings, what
changed since the previous run and the progress. scripts/train.py publishes it at the
start, every UPDATE_PERIOD iterations and at the end. The pages are committed on top of
the remote branch: the working tree, the index and the local branch are not touched.

  MJLAB_TRAIN_NOTE  what the run tries and why, shown under "What changes"
  MJLAB_TRAIN_DOC   0: no page, dry: only written in the log directory of the run
"""

from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
DOCS = "docs/trainings"
REMOTE, BRANCH = "origin", "h1"
URL = "git@github.com:Leonassim/mjlab.git"
AUTHOR = ("lmoussafir", "leonassim@hotmail.fr")

MIN_ENVS, MIN_ITERATIONS = 64, 200  # shorter runs are tests
UPDATE_PERIOD = 1000
AVERAGING_WINDOW = 100
PROGRESS_COLUMNS = 7


def _git(*args: str, stdin: str | None = None, **env: str) -> str:
  name, email = AUTHOR
  identity = {
    f"GIT_{role}_{key}": value
    for role in ("AUTHOR", "COMMITTER")
    for key, value in (("NAME", name), ("EMAIL", email))
  }
  return subprocess.run(
    ["git", *args],
    cwd=REPO,
    env={**os.environ, "GIT_SSH_COMMAND": "ssh -o BatchMode=yes", **identity, **env},
    input=stdin,
    text=True,
    capture_output=True,
    check=True,
    timeout=120,
  ).stdout.strip()


def _published(path: str) -> str:
  """Content of a published file, empty if there is none."""
  try:
    return _git("show", f"{REMOTE}/{BRANCH}:{DOCS}/{path}")
  except subprocess.CalledProcessError:
    return ""


def _published_json(path: str) -> dict[str, Any]:
  return json.loads(_published(path) or "{}")


def _push(files: dict[str, str], message: str) -> None:
  if _git("remote", "get-url", REMOTE) != URL:
    raise RuntimeError(f"the remote {REMOTE} is not {URL}")
  parent = f"{REMOTE}/{BRANCH}"
  for attempts_left in (3, 2, 1, 0):
    _git("fetch", "-q", REMOTE, BRANCH)
    with tempfile.TemporaryDirectory() as tmp:
      index = {"GIT_INDEX_FILE": f"{tmp}/index"}
      _git("read-tree", parent, **index)
      for path, text in files.items():
        blob = _git("hash-object", "-w", "--stdin", stdin=text)
        entry = f"100644,{blob},{DOCS}/{path}"
        _git("update-index", "--add", "--cacheinfo", entry, **index)
      tree = _git("write-tree", **index)
    commit = _git("commit-tree", tree, "-p", parent, "-m", message)
    try:
      _git("push", "-q", URL, f"{commit}:refs/heads/{BRANCH}")
      return
    except subprocess.CalledProcessError:
      if not attempts_left:
        raise


def _folder(cfg: Any) -> str:
  """<robot>/<task>, from the experiment name (g1_velocity gives g1/velocity)."""
  robot, _, task = cfg.agent.experiment_name.lower().partition("_")
  return re.sub(r"[^a-z0-9_/-]", "-", f"{robot}/{task or 'main'}")


def _meaning(name: str, func: Any) -> str:
  """First sentence of the docstring of a term, or its name."""
  doc = (inspect.getdoc(func) or "").split("\n\n")[0]
  sentence = re.split(r"(?<=\.)\s", " ".join(doc.split()))[0]
  return sentence.replace("|", "/").rstrip(".")[:150] or name.replace("_", " ")


def _flatten(prefix: str, value: Any) -> dict[str, Any]:
  """Numbers, strings and short lists of a configuration, by dotted name."""
  if is_dataclass(value) and not isinstance(value, type):
    value = {f.name: getattr(value, f.name) for f in fields(value)}
  if isinstance(value, dict):
    out: dict[str, Any] = {}
    for key, item in value.items():
      if key not in ("asset_cfg", "func", "viz", "debug_vis"):
        out |= _flatten(f"{prefix}.{key}" if prefix else str(key), item)
    return out
  if isinstance(value, float):
    return {prefix: round(value, 6)}
  if isinstance(value, (bool, int, str)):
    return {prefix: value}
  if isinstance(value, (list, tuple)) and len(value) <= 8:
    if all(isinstance(v, (bool, int, float, str)) for v in value):
      return {prefix: [round(v, 6) if isinstance(v, float) else v for v in value]}
    out = {}
    for i, item in enumerate(value):
      out |= _flatten(f"{prefix}.{i}", item)
    return out
  return {}


def _values(value: Any) -> str:
  items = list(_flatten("", value).items())[:12]
  return ", ".join(f"{k} {v}" for k, v in items).replace("|", "/") or "—"


def _terms(terms: dict[str, Any]) -> dict[str, Any]:
  return {name: term for name, term in terms.items() if term is not None}


def _settings(cfg: Any) -> dict[str, Any]:
  """All that can differ between two runs."""
  env, out = cfg.env, {}
  for name, term in _terms(env.rewards).items():
    out[f"rewards.{name}.weight"] = term.weight
  for part in ("rewards", "events", "curriculum", "terminations"):
    for name, term in _terms(getattr(env, part)).items():
      out |= _flatten(f"{part}.{name}", term.params)
  out |= _flatten("commands", env.commands) | _flatten("actions", env.actions)
  out |= {"envs": env.scene.num_envs, "decimation": env.decimation}
  agent = _flatten("agent", cfg.agent)
  for key in ("load_run", "load_checkpoint", "run_name", "resume"):
    agent.pop(f"agent.{key}", None)
  return out | agent


def _weight_stages(cfg: Any) -> dict[str, list[tuple[int, float]]]:
  """Iteration and weight of each stage of the rewards that change during the run."""
  stages = {}
  for term in _terms(cfg.env.curriculum).values():
    name, steps = term.params.get("reward_name"), term.params.get("stages")
    if name and steps:
      stages[name] = [
        (stage["step"] // cfg.agent.num_steps_per_env, stage["weight"])
        for stage in steps
        if "weight" in stage
      ]
  return stages


def _table(header: tuple[str, ...], rows: list[tuple[Any, ...]]) -> list[str]:
  lines = [header, ("---",) * len(header), *rows]
  return [f"| {' | '.join(map(str, line))} |" for line in lines] + [""]


def _details(title: str, body: list[str]) -> list[str]:
  return [f"<details><summary>{title}</summary>", "", *body, "</details>", ""]


def _rewards(cfg: Any) -> list[str]:
  stages, rows = _weight_stages(cfg), []
  for name, term in _terms(cfg.env.rewards).items():
    steps = stages.get(name, [])
    weight = steps[-1][1] if steps else term.weight
    schedule = ", ".join(f"{w:g} from {it}" for it, w in steps) or "fixed"
    if weight:
      rows.append((weight, _meaning(name, term.func), f"`{name}`", schedule))
  rows.sort(key=lambda row: -abs(row[0]))
  header = ("Final weight", "What", "Name", "Weight by iteration")
  return [
    *("## Rewards (what to do)", ""),
    *_table(header, [row for row in rows if row[0] > 0]),
    *("## Penalties (what to avoid)", ""),
    *_table(header, [row for row in rows if row[0] < 0]),
  ]


def _differences(settings: dict[str, Any], previous: dict[str, Any]) -> list[str]:
  if "config" not in previous:
    return []
  title = f"Differences from the previous run (`{previous['run']}`)"
  old, new = previous["config"], json.loads(json.dumps(settings))
  rows = [
    (name, old.get(name, "—"), new.get(name, "—"))
    for name in sorted(old.keys() | new.keys())
    if old.get(name) != new.get(name)
  ]
  if not rows:
    return [f"{title}: none.", ""]
  return _details(f"{title}: {len(rows)}", _table(("Name", "Before", "Now"), rows))


def _task(cfg: Any) -> list[str]:
  """Curriculum, commands, randomization and ends of the episodes."""
  env = cfg.env
  curriculum = [
    f"- **{_meaning(name, term.func)}** (`{name}`): {_values(term.params)}"
    for name, term in _terms(env.curriculum).items()
    if "reward_name" not in term.params
  ]
  commands = []
  for name, command in _terms(env.commands).items():
    ranges = {k: v for k, v in _flatten("", command).items() if isinstance(v, list)}
    commands.append(f"- `{name}`: {_values(ranges)}")
  events = [
    (_meaning(name, term.func), term.mode, f"`{name}`", _values(term.params))
    for name, term in _terms(env.events).items()
  ]
  ends = [f"- {name.replace('_', ' ')}" for name in _terms(env.terminations)]
  return [
    *("## Curriculum", "", *(curriculum or ["None besides the weights above."]), ""),
    *("## Commands", "", *commands, ""),
    *("## Randomization and disturbances", ""),
    *_table(("What", "When", "Name", "Values"), events),
    *("## An episode ends on", "", *ends, ""),
  ]


class _Page:
  """Page of a run. Built before the environment, whose curriculum edits the config."""

  def __init__(self, cfg: Any, run: str):
    self.run, self.folder, self.settings = run, _folder(cfg), _settings(cfg)
    self.iterations = cfg.agent.max_iterations
    self.robots, self.episode = cfg.env.scene.num_envs, cfg.env.episode_length_s
    self.task = [*_rewards(cfg), *_task(cfg)]

  def render(
    self, status: str, resumed_from: str, previous: dict[str, Any], progress: list[str]
  ) -> str:
    first = int(m[1]) if (m := re.search(r"model_(\d+)", resumed_from)) else 0
    note = os.environ.get("MJLAB_TRAIN_NOTE", "No note given (MJLAB_TRAIN_NOTE).")
    settings = [f"{key}: {value}" for key, value in sorted(self.settings.items())]
    lines = [
      *(f"# {self.folder}: {self.run}", "", f"**Status: {status}**", ""),
      f"- Starts from: {f'`{resumed_from}`' if resumed_from else 'scratch'}",
      f"- Iterations: {first} to {first + self.iterations}",
      f"- {self.robots} robots in parallel, {self.episode:g} s episodes",
      f"- Code: `{_git('rev-parse', '--short', 'HEAD')}`",
      "",
      *progress,
      *("## What changes", "", note, ""),
      *_differences(self.settings, previous),
      *self.task,
      *_details("All settings", ["```", *settings, "```", ""]),
      "*Written by `src/mjlab/utils/training_doc.py`.*",
    ]
    return "\n".join(lines) + "\n"


def _index(folder: str, run: str, status: str) -> str:
  """List of all the runs, latest first."""
  rows = [line for line in _published("README.md").splitlines() if "](" in line]
  rows = [line for line in rows if line.startswith("|")]
  row = f"| [{folder}]({folder}/CURRENT.md) | [{run}]({folder}/{run}.md) | {status} |"
  known = [i for i, line in enumerate(rows) if f"[{run}]" in line]
  if known:
    rows[known[0]] = row
  else:
    rows.insert(0, row)
  return "\n".join(
    [
      "# Trainings",
      "",
      "Last run: [CURRENT.md](CURRENT.md), also in each folder `<robot>/<task>/`.",
      "",
      *_table(("Robot / task", "Run", "Status"), [])[:2],
      *rows,
      "",
    ]
  )


class TrainingDoc:
  """Publishes the page of a run from a thread. A failure only prints a warning."""

  def __init__(self, cfg: Any, log_dir: Path):
    self.log_dir = log_dir
    self.mode = os.environ.get("MJLAB_TRAIN_DOC", "")
    self.enabled = (
      self.mode != "0"
      and cfg.env.scene.num_envs >= MIN_ENVS
      and cfg.agent.max_iterations >= MIN_ITERATIONS
    )
    self.page = _Page(cfg, log_dir.name)
    self.launched = datetime.now().strftime("%Y-%m-%d %H:%M")
    self.resumed_from = ""
    self.previous: dict[str, Any] = {}
    self.samples: dict[str, list[float]] = defaultdict(list)
    self.columns: list[str] = []
    self.rows: list[tuple[str, ...]] = []
    self.thread: threading.Thread | None = None

  def start(self, resume_path: Path | None) -> None:
    if resume_path is not None:
      self.resumed_from = f"{resume_path.parent.name}/{resume_path.name}"
    if self.enabled:
      self._publish_in_background(f"running, launched {self.launched}", first=True)

  def track(self, runner: Any) -> None:
    """Record the metrics each time the runner logs them."""
    if not self.enabled:
      return
    log = runner.logger.log

    def log_and_record(it: int, *args: Any, **kwargs: Any) -> Any:
      try:
        self._record(it, runner.logger)
      except Exception as error:
        print(f"[WARN] Training sheet, progress not recorded: {error}")
      return log(it, *args, **kwargs)

    runner.logger.log = log_and_record

  def finish(self, iteration: int) -> None:
    if not self.enabled:
      return
    if self.thread:
      self.thread.join(timeout=600)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    status = f"finished at iteration {iteration}, launched {self.launched}, ended {now}"
    self._publish(status, first=False)

  def _record(self, it: int, logger: Any) -> None:
    if it % UPDATE_PERIOD >= UPDATE_PERIOD - AVERAGING_WINDOW:
      for info in logger.ep_extras:
        for key, value in info.items():
          if key.startswith(("Episode_Termination/", "Curriculum/", "Metrics/")):
            self.samples[key].append(float(value))
      if logger.rewbuffer:
        reward = sum(logger.rewbuffer) / len(logger.rewbuffer)
        self.samples["reward"].append(reward)
    if it % UPDATE_PERIOD != 0 or not self.samples:
      return
    mean = {key: sum(values) / len(values) for key, values in self.samples.items()}
    self.samples.clear()
    shown = [k for k in sorted(mean) if k.startswith(("Curriculum/", "Metrics/"))]
    self.columns = self.columns or shown[:PROGRESS_COLUMNS]
    ends = {k: v for k, v in mean.items() if k.startswith("Episode_Termination/")}
    total = sum(ends.values())
    early = total - ends.get("Episode_Termination/time_out", 0.0)
    self.rows.append(
      (
        str(it),
        *(f"{mean[k]:.3g}" if k in mean else "—" for k in self.columns),
        f"{100 * early / total:.0f} %" if total else "—",
        f"{mean.get('reward', 0.0):.1f}",
      )
    )
    if not (self.thread and self.thread.is_alive()):
      status = f"running, iteration {it}, launched {self.launched}"
      self._publish_in_background(status, first=False)

  def _progress(self) -> list[str]:
    if not self.rows:
      return []
    names = (key.split("/", 1)[1].replace("_", " ") for key in self.columns)
    header = ("Iteration", *names, "Early end", "Mean reward")
    note = "Early end: share of the episodes that stop before the end, mostly falls."
    return ["## Progress", "", *_table(header, self.rows), note, ""]

  def _publish_in_background(self, status: str, first: bool) -> None:
    self.thread = threading.Thread(
      target=self._publish, args=(status, first), daemon=True
    )
    self.thread.start()

  def _publish(self, status: str, first: bool) -> None:
    for retry_in in (60, 300, None):
      try:
        self._write_and_push(status, first)
        return
      except Exception as error:
        reason = (getattr(error, "stderr", "") or "").strip().splitlines()[:1]
        print(f"[WARN] Training sheet not published: {error} {reason}")
      if retry_in is not None:
        time.sleep(retry_in)

  def _write_and_push(self, status: str, first: bool) -> None:
    dry, run, folder = self.mode == "dry", self.page.run, self.page.folder
    if not dry:
      _git("fetch", "-q", REMOTE, BRANCH)
    if first:
      self.previous = _published_json(f"{folder}/last.json")
    page = self.page.render(status, self.resumed_from, self.previous, self._progress())
    (self.log_dir / "training_sheet.md").write_text(page)
    if dry:
      return
    files = {
      f"{folder}/{run}.md": page,
      "README.md": _index(folder, run, status),
    }
    # CURRENT.md shows the last run launched, in the folder and at the top.
    for prefix, content in (
      (f"{folder}/", {"run": run, "config": self.page.settings}),
      ("", {"run": run}),
    ):
      if first or _published_json(f"{prefix}last.json").get("run") == run:
        files[f"{prefix}CURRENT.md"] = page
        files[f"{prefix}last.json"] = json.dumps(content, indent=1, sort_keys=True)
    _push(files, f"Training sheet: {folder} {run}, {status.split(',')[0]}")
    print(f"[INFO] Training sheet published in {DOCS}/{folder}/.")
