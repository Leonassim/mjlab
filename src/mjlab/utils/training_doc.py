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
  "action_rate_l2": "commandes qui changent trop vite d'un pas à l'autre",
  "joint_limit": "articulation près de sa butée",
  "self_collisions": "le robot se touche lui-même",
  "slip_speed": "pied au sol qui glisse",
  "ankle_vibration": "vibration des chevilles",
  "leg_vibration": "vibration des jambes",
  "torso_vibration": "vibration du bassin",
  "roll_rate": "bassin qui tangue vite de gauche à droite",
  "crotch_proximity": "jambes trop proches (hanches)",
  "leg_proximity": "jambes trop proches",
  "knee_proximity": "genoux trop proches",
  "arm_torso_proximity": "bras trop près du torse",
  "shoulder_chest_proximity": "épaule trop près de la poitrine",
  "shoulder_body_proximity": "épaule trop près du corps",
  "wrist_thigh_proximity": "poignet trop près de la cuisse",
  "stairs_progress": "se rapprocher du but (payé une seule fois par distance gagnée)",
  "stairs_stop": "s'arrêter proprement quand la commande est nulle",
  "stairs_stall": "rester bloqué alors qu'on demande d'avancer",
  "stairs_overspeed": "aller plus vite que demandé",
  "stairs_fall_cost": "chute (payée une fois)",
  "stairs_bwc_jvel": "articulations plus rapides que la marche de référence",
  "stairs_bwc_ankle": "cheville hors de la plage de la marche de référence",
  "stairs_bwc_swing_foot": "pied en l'air trop incliné",
  "stairs_air": "faire de vrais pas (un pied en l'air un temps normal)",
  "stairs_cadence": "prendre assez de temps entre deux pas",
  "stairs_long_swing": "pied qui reste en l'air trop longtemps",
  "stairs_stance": "écart entre les pieds différent de la posture de base",
  "stairs_touchdown": "pied qui arrive trop vite au sol",
  "stairs_impact": "choc trop fort à l'atterrissage du pied",
  "stairs_trunk": "tronc penché",
  "stairs_vz": "bassin qui monte ou descend brusquement (sauts)",
  "stairs_trq": "couple moteur proche du maximum",
  "stairs_fclear": "pied en l'air qui rase le sol",
  "stairs_tread": "poser le pied sur une nouvelle marche",
  "stairs_vinst": "à-coups de vitesse du bassin",
  "stairs_knee": "genou trop plié sous la charge",
  "stairs_sametread": "à l'arrêt, les deux pieds sur la même marche",
  "stairs_headerr": "pas en face de l'escalier (gros écart d'angle)",
  "stairs_heading": "rester en face de l'escalier",
  "stairs_roll": "tronc penché sur le côté",
  "stairs_stoppose": "à l'arrêt, reprendre la posture de repos",
  "stairs_stillslip": "pieds qui glissent à l'arrêt",
  "stairs_otrack": "sur le plat, suivre la vitesse demandée",
  "stairs_oprog": "sur le plat, avancer dans la direction demandée",
  "stairs_hike": "bassin qui tombe du côté du pied levé",
  "stairs_inpl": "piétiner sur place alors qu'on demande d'avancer",
  "stairs_swingk": "plier le genou de la jambe en l'air",
  "stairs_pdrift": "jambes qui s'éloignent lentement de la posture de base",
  "stairs_soleflat": "semelle qui n'est pas à plat sous la charge",
  "stairs_retr": "pied qui revient en arrière au moment de se poser",
  "stairs_alive": "rester debout",
  "stairs_arrival": "arriver au bout de l'escalier (payé une fois)",
  "stairs_riser_kick": "pied qui tape dans la contremarche",
  "stairs_leg_contact": "jambe qui touche l'escalier",
  "stairs_foot_tip": "pied d'appui qui bascule",
  "stairs_swing_clearance": "lever le pied assez haut au-dessus de la marche",
  "stairs_foothold": "pied posé avec plus de la moitié dans le vide",
  "stairs_overhang": "semelle qui dépasse du bord de la marche",
}
TERMINATIONS = {
  "time_out": "fin normale de l'épisode",
  "stairs_fall": "chute",
  "stairs_one_leg": "trop longtemps sur une jambe",
  "stairs_saturation": "moteurs saturés trop longtemps",
}
ROBUST = {
  "obs": "bruit des capteurs",
  "bias": "biais des capteurs",
  "gains": "gains moteurs",
  "friction": "frottement du sol",
  "com": "centre de masse",
  "push": "poussées",
}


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
  return doc[:120] or "(pas de description)"


def _schedules() -> dict[str, str]:
  """Reward name -> ramp, from WSCHED ("names:start_it:ramp_it;...")."""
  out = {}
  for block in os.environ.get("RHPS1_STAIRS_WSCHED", "").split(";"):
    if block.count(":") == 2:
      names, start, ramp = block.split(":")
      for n in names.split(","):
        out[n] = f"de 0 à 100 % entre {int(start)} et {int(start) + int(ramp)}"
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
      head.append(f"Part de la recette `{m[1]}`.")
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
      f"- **Hauteur des marches** : de {cm(0):.1f} à {cm(top):.1f} cm (niveaux 0 à {top}, "
      f"environ {cm(1) - cm(0):.1f} cm par niveau). Départ entre les niveaux 0 et {first}, "
      "ou au niveau du run précédent si on reprend.",
      "- Un robot monte d'un niveau quand il arrive au bout sans tomber, et descend d'un "
      "niveau s'il fait moins de la moitié du chemin.",
    ]
  treads = ", ".join(
    f"{100 * float(x):.0f}" for x in e("TREADS", "0.27,0.30").split(",")
  )
  out.append(f"- **Profondeur des marches** : {treads} cm.")
  if gap := e("GAP"):
    out.append(
      f"- **Départ** : à {gap.replace(',', ' - ')} m de l'escalier, tourné de ±{e('YAW_SPAWN', '0')}°."
    )
  if e("FRAC"):
    out.append(
      f"- **Répartition** : {100 * float(e('FRAC')):.0f} % des terrains sont des escaliers, le reste est plat."
    )
  return out


def render(
  cfg: Any,
  rewards: dict[str, tuple[float, Any]],
  run: str,
  status: str,
  resume: str,
  old: dict[str, Any],
) -> str:
  env, agent = cfg.env, cfg.agent
  snap = snapshot(rewards)
  sched = _schedules()
  recipe, head, own = _recipe_changes()
  it0 = int(m[1]) if (m := re.search(r"model_(\d+)", resume)) else 0
  lines = [
    f"# {run}",
    "",
    f"**État : {status}**",
    "",
    f"- Point de départ : {f'`{resume}`' if resume else 'depuis zéro'}",
    f"- Itérations : {it0} → {it0 + agent.max_iterations}, {env.scene.num_envs} robots",
    f"- Code : `{_git('rev-parse', '--short', 'HEAD')}`, recette : `{recipe or 'non précisée'}`",
    "",
    "## Ce qui change",
    "",
  ]
  lines += [*head, ""]
  if own:
    lines += ["| Réglage de la recette | Valeur |", "|---|---|"]
    lines += [f"| {_short(k)} | {v.replace('|', '/')} |" for k, v in own.items()] + [""]
  rows = _diff(old, snap) if old else []
  title = f"Différences avec le run précédent (`{old.get('run', '?')}`)"
  if rows:
    lines += [f"<details><summary>{title} : {len(rows)}</summary>", ""]
    lines += [
      "| Nom | Avant | Maintenant |",
      "|---|---|---|",
      *rows,
      "",
      "</details>",
      "",
    ]
  elif old:
    lines += [f"{title} : aucune.", ""]

  active = sorted((x for x in rewards.items() if x[1][0]), key=lambda x: -abs(x[1][0]))
  for title, sign in (("Récompenses (à faire)", 1), ("Pénalités (à éviter)", -1)):
    lines += [
      f"## {title}",
      "",
      "| Poids | Quoi | Nom | Montée du poids |",
      "|---:|---|---|---|",
    ]
    lines += [
      f"| {w:g} | {_meaning(n, func)} | `{n}` | {sched.get(n, 'fixe')} |"
      for n, (w, func) in active
      if w * sign > 0
    ] + [""]
  if w := os.environ.get("RHPS1_TGT_VIB_W"):
    hz = os.environ.get("RHPS1_TGT_VIB_HZ", "?").replace(",", "-")
    lines += [
      f"En plus des récompenses : pénalité directe sur le tremblement des commandes ({hz} Hz), poids {w}.",
      "",
    ]

  lines += ["## Curriculum", "", *_curriculum()]
  other = [n for n in env.curriculum if n not in ("stairs_levels", "w_sched")]
  lines += [f"- `{n}`" for n in other if env.curriculum[n] is not None]
  if sched:
    lines.append(
      "- **Poids qui montent petit à petit** : "
      + "; ".join(f"`{n}` {s}" for n, s in sched.items())
      + "."
    )
  g = os.environ.get
  lines += ["", "## Ce qui est tiré au hasard", ""]
  if g("RHPS1_ROBUST"):
    names = [ROBUST.get(x, x) for x in g("RHPS1_ROBUST", "").split(",")]
    lines.append(f"- {', '.join(names)}")
  for key, text in (
    ("PUSH_SCALE", "force des poussées (1 = normal)"),
    ("ACTION_DELAY_MS", "retard des commandes jusqu'à (ms)"),
    ("CHEST_MASS_ADD", "masse ajoutée à la poitrine (kg)"),
    ("FRICTION_RANGE", "frottement"),
    ("SERIES_K_CROTCH_R", "souplesse des hanches, roulis (N·m/rad)"),
    ("STAIRS_SCAN_FIELD", "erreur de la carte (m)"),
    ("STAIRS_SCAN_NOISE", "bruit de la carte (m)"),
    ("POSTURE_K", "raideur de la tâche de posture"),
  ):
    if g(f"RHPS1_{key}"):
      lines.append(f"- {text} : {g(f'RHPS1_{key}', '').replace(',', ' à ')}")
  lines += ["", "## Fin d'un essai", ""]
  lines += [
    f"- {TERMINATIONS.get(n, n)}" for n, t in env.terminations.items() if t is not None
  ]
  algo = agent.algorithm
  lines += [
    "",
    "<details><summary>Tous les réglages</summary>",
    "",
    f"Apprentissage : gamma {algo.gamma}, lambda {algo.lam}, entropie {algo.entropy_coef}, "
    f"graine {agent.seed}, épisodes de {env.episode_length_s:g} s.",
    "",
    "```",
    *(f"{k}={v}" for k, v in sorted(snap["reglages"].items())),
    "```",
    "",
    "</details>",
    "",
    "*Page écrite automatiquement par `src/mjlab/utils/training_doc.py`.*",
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
    "# Entraînements\n\nLe dernier lancé : [CURRENT.md](CURRENT.md). "
    "Pages écrites automatiquement au lancement et à la fin.\n\n"
    "| Run | Recette | État |\n|---|---|---|\n"
  )
  rows = [r for r in _show(f"{DOCS}/README.md").splitlines() if r.startswith("| [")]
  rows = [r for r in rows if f"[{run}]" not in r]
  return (
    head + "\n".join([f"| [{run}]({run}.md) | {recipe} | {status} |", *rows]) + "\n"
  )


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

  def _publish(self, status: str) -> None:
    run, done = self.log_dir.name, status.startswith("terminé")
    text = render(self.cfg, self.rewards, run, status, self.resume, self.old)
    (self.log_dir / "training_sheet.md").write_text(text)
    if os.environ.get("MJLAB_TRAIN_DOC") == "dry":
      return
    _git("fetch", "-q", "origin", "main")
    files = {
      f"{DOCS}/{run}.md": text,
      f"{DOCS}/README.md": _index(run, status, _recipe_changes()[0]),
    }
    current = json.loads(_show(f"{DOCS}/last.json") or "{}").get("run", "")
    if not done or current in ("", run):
      last = {"run": run, **snapshot(self.rewards)}
      files[f"{DOCS}/CURRENT.md"] = text
      files[f"{DOCS}/last.json"] = json.dumps(last, indent=1, sort_keys=True) + "\n"
    _push(files, f"Training sheet: {run}, {'finished' if done else 'launched'}")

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
      args = (f"en cours, lancé le {self.since}", True)
      self.thread = threading.Thread(target=self._run, args=args, daemon=True)
      self.thread.start()

  def finish(self, iteration: int) -> None:
    if self.on:
      if self.thread:
        self.thread.join(timeout=300)
      now = datetime.now().strftime("%Y-%m-%d %H:%M")
      self._run(
        f"terminé à l'itération {iteration} (lancé le {self.since}, fini le {now})",
        False,
      )
