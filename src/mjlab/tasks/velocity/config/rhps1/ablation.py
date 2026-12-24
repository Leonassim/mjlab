"""Ablation ladder from policy 0.

Policy 0 is run 2026-07-10_20-59-17 -- the ONNX on hardware matches its
checkpoint byte for byte. Branch `policy0-reference` reproduces it with an empty
recursive diff on env.yaml and agent.yaml, and it walks: track_linear_velocity
2.60 and stance_contacts_mean 2.81 at iteration 600, settling at 3.0 / 2.89.
Runs that fail sit at 1.95 and 3.6-3.8, so one hour separates the two.

  RHPS1_ABLATION=p0            policy 0's configuration on today's code
  RHPS1_ABLATION=p0+rand       ... plus one rung
  RHPS1_ABLATION=p0+rand+obs   ... cumulative, in ladder order

Unset leaves the configuration untouched. Applying every rung in LADDER order
must land back on the untouched configuration -- asserted by
scripts/tools/check_ablation_ladder.py, which is what keeps the ladder honest:
a deviation missing from every rung would otherwise never be tested.

`p0` here is not the reference tree: nine reward functions were rewritten since
July. They turn out to be reachable anyway -- each grew parameters with a
neutral setting, and the baseline uses them (see flat_support and
standing_single_support below). Comparing effective parameters rather than the
dumped yaml is what found them: the yaml records only what a RewardTermCfg sets
explicitly, so a signature default that changed is invisible there. Anything
still not reachable is listed in check_ablation_ladder.py with its reason.
"""

from __future__ import annotations

import copy
import os
import pathlib
from typing import TYPE_CHECKING

import torch

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

ENV_VAR = "RHPS1_ABLATION"

# Cumulative order. Value first: the two rungs the real robot cannot do without
# come before the ones that only shape the gait, so an interrupted ladder still
# answers the questions that matter. `static` is last because it is both the
# most suspect single item -- 0.4 standing envs against policy 0's 0.1 -- and
# the cheapest to act on.
LADDER = ("rand", "obs", "knee", "feet", "prox", "pose", "mirror", "static")


def selection() -> list[str] | None:
  """Steps requested, or None when the variable is unset."""
  raw = os.environ.get(ENV_VAR, "").strip()
  if not raw:
    # Repli sur un fichier a la racine du depot, pour qu'un `uv run play` nu
    # reconstruise la bonne configuration. Sans ca il faut reciter dix variables
    # d'environnement sur la ligne de commande, et en oublier une ne donne pas
    # une erreur claire : l'environnement se batit a 246 dims et le chargement
    # casse sur la taille du normaliseur.
    #
    # Une ligne "cle=valeur" par variable, les commentaires en '#' ignores.
    cfg = pathlib.Path(__file__).resolve().parents[6] / ".rhps1_ablation"
    if cfg.is_file():
      for line in cfg.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
          continue
        k, v = (x.strip() for x in line.split("=", 1))
        os.environ.setdefault(k, v)
      raw = os.environ.get(ENV_VAR, "").strip()
  if not raw:
    return None
  steps = [s for s in raw.split("+") if s]
  if not steps or steps[0] != "p0":
    raise ValueError(f"{ENV_VAR} must start with 'p0', got {raw!r}")
  # `fs@-3.24` runs the fs rung with flat_support at that weight, so a sweep is
  # one string per point and the results table names its own weight.
  _INLINE_WEIGHTS.clear()
  bare = []
  for s in steps[1:]:
    if "@" in s:
      name, _, w = s.partition("@")
      if name not in RUNG_TERM:
        raise ValueError(f"{ENV_VAR}: '{name}' owns no reward weight")
      _INLINE_WEIGHTS[RUNG_TERM[name]] = float(w)
      bare.append(name)
    else:
      bare.append(s)
  steps = [steps[0]] + bare
  unknown = set(steps[1:]) - set(DELTAS)
  if unknown:
    raise ValueError(
      f"{ENV_VAR}: unknown steps {sorted(unknown)}, have {sorted(DELTAS)}"
    )
  return steps


def mirror_enabled() -> bool:
  """Symmetry augmentation is a deviation: policy 0 trained without it."""
  steps = selection()
  return True if steps is None else "mirror" in steps


##
# Curriculum functions policy 0 used and that were deleted since. Kept local so
# reverting the config does not reach into shared mdp code.
##


def air_time_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str,
  param_name: str,
  stages: list[dict],
) -> torch.Tensor:
  del env_ids
  current = stages[0]["value"]
  for stage in stages:
    if env.common_step_counter > stage["step"]:
      current = stage["value"]
  env.reward_manager.get_term_cfg(reward_name).params[param_name] = current
  return torch.tensor([current])


def standing_envs_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  stages: list[dict],
) -> torch.Tensor:
  del env_ids
  value = stages[0]["value"]
  for stage in stages:
    if env.common_step_counter > stage["step"]:
      value = stage["value"]
  env.command_manager.get_term(command_name).cfg.rel_standing_envs = value
  return torch.tensor([value])


##
# Baseline
##

EXTRA_EVENTS = ("actuator_gains", "link_com", "link_inertia", "sensor_bias")

PROXIMITY_TERMS = (
  "arm_torso_proximity",
  "crotch_proximity",
  "knee_proximity",
  "leg_proximity",
  "shoulder_body_proximity",
  "shoulder_chest_proximity",
  "wrist_thigh_proximity",
)

PROXIMITY_SENSORS = (
  "knee_proximity",
  "arm_torso_proximity",
  "shoulder_chest_proximity",
  "shoulder_body_proximity",
  "wrist_thigh_proximity",
)

# Policy 0's gap: the three leg links at 12 mm, not the eight QP-pair links at
# 25 mm. Widening it changes contact detection, so it belongs to `prox`.
_P0_GAP = {r"^rhps1_collision_[LR]_(CROTCH_P|KNEE_P|ANKLE_R)_LINK$": 0.012}

_P0_POSE_STD = {
  r".*CROTCH_P.*": 0.85,
  r".*CROTCH_R.*": 0.45,
  r".*CROTCH_Y.*": 0.45,
  r".*KNEE.*": 0.95,
  r".*ANKLE_P.*": 0.6,
  r".*ANKLE_R.*": 0.05,
  r".*CHEST.*": 0.18,
  r".*SHOULDER_P.*": 0.08,
  r".*SHOULDER_R.*": 0.08,
  r".*SHOULDER_Y.*": 0.06,
  r".*ELBOW.*": 0.08,
  r".*WRIST.*": 0.05,
  r".*HEAD.*": 0.03,
}


def _revert_to_policy0(cfg: ManagerBasedRlEnvCfg) -> None:
  r = cfg.rewards

  # -- rewards -------------------------------------------------------------
  r["angular_momentum"].weight = -0.2
  # flat_support_penalty is a class now, but every extension it grew has a
  # neutral setting, so July's body is reachable after all -- the first p0 rung
  # ran with corner_tolerance 0.001 and measured something else entirely.
  #   corner_tolerance 0  -> contacts = (found > 0), the solver's own detection,
  #                          instead of corner height within a 1 mm band
  #   change_gain      0  -> drops the corner-loss/gain term
  #   standing_thresh -1  -> `standing` is never true, so an unloaded foot is
  #                          not charged a full deficit at zero command
  #   load_threshold   0  -> `loaded` collapses to `in_contact`
  # What is left is sum(square(deficit) * in_contact): July's line for line.
  # -2.4 par defaut (valeur de la policy 0), surchargeable. La marche sur la
  # POINTE, reperee par Leo sur les videos le 2026-09-07 et confirmee par la
  # mesure, s'aggrave le long de la lignee : contact talon 0.60 sur la 6/6,
  # 0.42 sur l'index 11, 0.23 sur P1b, et l'inclinaison de semelle a la pose
  # passe de 0.024 a 0.103 rad. Aucun critere ne la voyait.
  #
  # La cause est un rapport de forces, deja ecrit dans env_cfgs : mettre le pied
  # a plat coute plus en couple de cheville que ce terme ne paie.
  #
  #   flat_support        -0.61      ankle_pitch_torque  -0.85
  #                                  ankle_roll_torque   -1.07
  #
  # flat_touchdown ne peut PAS servir de levier : son brut vaut 2.0 -- il voit
  # tres bien le probleme -- mais son poids de -0.018 l'annule, et le monter
  # tombe sous C7, cout attache a l'atterrissage, cinq effondrements au journal.
  # flat_support se paie EN APPUI : planer ne l'evite pas, l'aplatissement si.
  r["flat_support"].weight = float(os.environ.get("RHPS1_W_FLATSUP", "-2.4"))
  r["flat_support"].params["corner_tolerance"] = 0.0
  r["flat_support"].params["change_gain"] = 0.0
  r["flat_support"].params["standing_threshold"] = -1.0
  r["flat_support"].params["load_threshold"] = 0.0
  r["foot_clearance"].weight = -4.0
  r["foot_slip"].weight = -0.3
  r["impact_vel"].weight = -0.5
  r["impact_vel"].params["limit"] = 0.1
  # grace_period 0 makes this exactly July's
  # cost = (one_foot + 4*no_feet) * standing. At 1.5 s the penalty simply does
  # not apply for the first 1.5 s of every standing episode.
  # Poids pilotable : etait -4.0 en dur, donc RHPS1_W_STANDSS et toute autre
  # variable etaient mortes -- _revert_to_policy0 tourne APRES la construction
  # de la config et ecrasait la valeur en silence. Trois heures de GPU perdues
  # le 2026-09-10 a croire tester -24 alors que le run tournait a -4.
  # RHPS1_W_standing_single_support, ou `sss@<poids>`.
  _w(cfg, "standing_single_support", -4.0)
  r["standing_single_support"].params["grace_period"] = 0.0
  # air_time weight and threshold_max are driven by curriculum below; these are
  # the step-0 values it starts from.
  r["air_time"].weight = 2.0
  r["air_time"].params["power"] = 2.0
  r["air_time"].params["touchdown_cost"] = 0.15
  r["air_time"].params["threshold_max"] = 0.2

  r["leg_proximity"].weight = -1.0
  r["leg_proximity"].params["min_dist"] = 0.01

  r["pose"].params["std_walking"] = dict(_P0_POSE_STD)

  r["ankle_pitch_torque"] = RewardTermCfg(
    func=mdp.joint_effort_l2,
    weight=-0.0002,
    params={
      "actuator_pattern": r"^[LR]_ANKLE_P$",
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  r["ankle_roll_torque"] = RewardTermCfg(
    func=mdp.joint_effort_l2,
    # -0.0008 par defaut au lieu de -0.002. env_cfgs porte deja l'avertissement,
    # mais il ne visait que le coefficient ANKLE_R de joint_torques_l2 : "tenir
    # la semelle a plat contre l'affaissement de cheville demande du couple de
    # roulis soutenu, et le taxer est ce qui a bloque flat_support". Le vrai
    # cout est ici, dans le terme dedie.
    #
    # Mesure du 2026-09-07, apres avoir porte flat_support de -2.4 a -10 :
    #
    #   flat_support        -3.592      mettre le pied a plat
    #   ankle_roll_torque   -2.672      le couple de roulis que ca demande
    #   ankle_pitch_torque  -0.835
    #                       ------
    #   cheville, total     -3.507   contre  -3.592
    #
    # Egalite : la politique paie exactement ce qu'elle gagne a aplatir, donc
    # elle ne le fait pas. Monter encore flat_support ne ferait que deplacer le
    # point d'equilibre, puisque le cout de roulis monte AVEC l'aplatissement.
    # Il faut relacher l'autre moitie.
    weight=float(os.environ.get("RHPS1_W_ANKLE_ROLL", "-0.0008")),
    params={
      "actuator_pattern": r"^[LR]_ANKLE_R$",
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )

  # Terms policy 0 carried that were dropped since. min_foot_height paid zero
  # for standing and punished a short lift -- restored anyway: the baseline is
  # policy 0, defects included, because that is what walked.
  r["min_foot_height"] = RewardTermCfg(
    func=mdp.swing_foot_height,
    weight=-5.0,
    params={
      "min_height": 0.08,
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
    },
  )
  # -0.018, pas -1.8. Le poids de policy 0 etait -1.8 quand flat_touchdown_penalty
  # renvoyait `cost` ; le commit 52ee92dd du 2026-08-22 l'a passe a
  # `cost / env.step_dt`, ce qui est homogene mais multiplie le terme par ~200 a
  # poids constant. Mesure a l'iteration 533, meme configuration nominale :
  #
  #   19 aout (repro policy 0)   flat_touchdown -0.032   ratio couple 0.347
  #   21 aout (run deployee)     flat_touchdown -0.026   ratio couple 0.345
  #   --- 52ee92dd ---
  #   27 aout (config identique) flat_touchdown -2.512   ratio couple 0.675
  #
  # Le terme etait devenu le premier poste de depense du budget, et TOUTES les
  # runs depuis le 22 aout ont tourne avec. -0.018 restaure le budget des deux
  # runs de reference, dont celle dont l'ONNX a tourne sur le robot.
  r["flat_touchdown"] = RewardTermCfg(
    func=mdp.flat_touchdown_penalty,
    weight=float(os.environ.get("RHPS1_W_FLATTD", "-0.018")),
    params={
      "sensor_name": "feet_ground_contact_split",
      "required_contacts_per_foot": 4,
      "command_name": "twist",
      "command_threshold": 0.05,
    },
  )
  # Zero weight, inert, but it keeps the diff against policy 0 empty.
  r["action_acc_l2"] = RewardTermCfg(func=mdp.action_acc_l2, weight=0.0)

  for name in PROXIMITY_TERMS:
    if name != "leg_proximity":  # policy 0 carried this one, at -1.0
      r.pop(name, None)

  # -- events --------------------------------------------------------------
  for name in EXTRA_EVENTS:
    cfg.events.pop(name, None)
  cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)

  # -- observations --------------------------------------------------------
  actor = cfg.observations["actor"].terms
  actor["actions"].func = mdp.last_action
  actor["actions"].history_length = 0
  actor["base_lin_vel"].func = mdp.base_lin_vel
  actor["base_lin_vel"].noise = None
  actor["joint_pos"].params.pop("biased", None)
  actor["joint_vel"].func = mdp.joint_vel_rel
  actor["joint_vel"].noise = Unoise(n_min=-1.5, n_max=1.5)
  actor["joint_vel"].params.pop("encoder_noise", None)
  actor["projected_gravity"].func = mdp.projected_gravity

  critic = cfg.observations["critic"].terms
  critic.pop("foot_height_scan", None)
  critic.pop("joint_torques", None)
  critic["joint_pos"].noise = Unoise(n_min=-0.01, n_max=0.01)
  critic["joint_vel"].noise = Unoise(n_min=-1.5, n_max=1.5)
  critic["projected_gravity"].func = mdp.projected_gravity

  # -- commands and curriculum --------------------------------------------
  # 0.2 falling to 0.1, not 0.4 held: policy 0 steady-state had a quarter of
  # today's standing envs.
  cfg.commands["twist"].rel_standing_envs = 0.2
  cfg.curriculum["standing_envs"] = CurriculumTermCfg(
    func=standing_envs_curriculum,
    params={
      "command_name": "twist",
      "stages": [{"step": 0, "value": 0.2}, {"step": 24000, "value": 0.1}],
    },
  )
  cfg.curriculum["air_time"] = CurriculumTermCfg(
    func=air_time_curriculum,
    params={
      "reward_name": "air_time",
      "param_name": "threshold_max",
      "stages": [
        {"step": 0, "value": 0.1},
        {"step": 24000, "value": 0.3},
        {"step": 96000, "value": 0.5},
      ],
    },
  )
  cfg.curriculum["air_time_weight"] = CurriculumTermCfg(
    func=mdp.reward_weight,
    params={
      "reward_name": "air_time",
      "weight_stages": [
        {"step": 0, "weight": 2.0},
        {"step": 24000, "weight": 5.0},
      ],
    },
  )
  cfg.curriculum["velocity_damper"] = CurriculumTermCfg(
    func=mdp.velocity_damper_progress,
    params={"start_step": 360000, "end_step": 612000},
  )

  # -- scene ---------------------------------------------------------------
  ent = cfg.scene.entities["robot"]
  ent.collisions[0].gap = dict(_P0_GAP)
  cfg.scene.sensors = tuple(
    s for s in cfg.scene.sensors if getattr(s, "name", None) not in PROXIMITY_SENSORS
  )

  # Knee effort limit 100 N.m, and the action scale that encodes it. The L/R
  # split is representation only -- policy 0 had one `.*_KNEE_P` group, same
  # velocity limits.
  # 108.0 = la valeur URDF (RHPS1main.urdf), pas les 100 de policy 0 ni les 70 du
  # fichier de constantes. Leo, 2026-08-26 : "les limites urdf sont les bonnes".
  # Le genou etait le seul ecart notable -- 70 contre 108, soit 35 % sous la
  # valeur de reference -- sur l articulation qui porte le lever de pied.
  # Pilotable par RHPS1_KNEE_EFFORT pour pouvoir revenir en arriere.
  _knee_eff = float(os.environ.get("RHPS1_KNEE_EFFORT", "108.0"))
  for act in ent.articulation.actuators:
    if any("KNEE_P" in e for e in act.target_names_expr):
      act.effort_limit = _knee_eff
  scale = cfg.actions["joint_pos"].scale
  for j in ("L_KNEE_P", "R_KNEE_P"):
    scale.pop(j, None)
  # 0.0075 = 1.5 * 100/20000, soit le multiplicateur de jambe applique a la
  # limite de couple du genou. Ecrit en dur, il court-circuitait
  # RHPS1_LEG_SCALE : les cinq autres articulations de jambe suivaient le
  # multiplicateur et le genou restait seul en arriere, ce qui deforme la
  # coordination au lieu de changer l amplitude.
  scale[r".*_KNEE_P"] = (float(os.environ.get("RHPS1_LEG_SCALE", "1.5"))
                         * _knee_eff / 20000.0)


##
# Rungs. Cumulative, one deviation each, so the cost of a change is read
# directly rather than inferred from a run carrying all of them.
##


def _rand(cfg, full) -> None:
  """Domain randomisation and the sensor models it goes with.

  Load-bearing for transfer, not just robustness margin: restoring these ranges
  is what closed the train/play gap. First rung for that reason.
  """
  for name in EXTRA_EVENTS:
    if name in full["events"]:
      cfg.events[name] = full["events"][name]
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)

  actor = cfg.observations["actor"].terms
  actor["base_lin_vel"].func = mdp.base_lin_vel_biased
  actor["base_lin_vel"].noise = full["actor"]["base_lin_vel"].noise
  actor["joint_pos"].params["biased"] = True
  actor["joint_vel"].func = mdp.joint_vel_encoder_finite_difference
  actor["joint_vel"].noise = None
  actor["joint_vel"].params["encoder_noise"] = 5e-05
  actor["projected_gravity"].func = mdp.projected_gravity_biased

  critic = cfg.observations["critic"].terms
  critic["joint_pos"].noise = None
  critic["projected_gravity"].func = mdp.projected_gravity_biased


def _obs(cfg, full) -> None:
  """executed_action plus 5 frames of history: observation 126 -> 246.

  The actuator carries hidden state (EMA, finite-difference qd*) and nothing in
  policy 0's observation did. Required for the deployed stack to see what
  training saw.
  """
  actor = cfg.observations["actor"].terms
  actor["actions"].func = mdp.executed_action
  actor["actions"].history_length = 5
  critic = cfg.observations["critic"].terms
  if "joint_torques" in full["critic"]:
    critic["joint_torques"] = full["critic"]["joint_torques"]
  if "foot_height_scan" in full["critic"]:
    critic["foot_height_scan"] = full["critic"]["foot_height_scan"]


def _knee(cfg, full) -> None:
  """Knee effort limit 100 -> 70 N.m, with the matching action scale.

  The real knee cannot do 100. Known suspect: at 70 the projection saturated at
  91% and the policy traded advancing for cadence. Late in the ladder so
  everything below it is already banked.
  """
  ent = cfg.scene.entities["robot"]
  for act in ent.articulation.actuators:
    if any("KNEE_P" in e for e in act.target_names_expr):
      act.effort_limit = 70.0
  scale = cfg.actions["joint_pos"].scale
  scale.pop(r".*_KNEE_P", None)
  for j in ("L_KNEE_P", "R_KNEE_P"):
    scale[j] = 0.00525


def _feet(cfg, full) -> None:
  """Foot shaping, recalibrated as one block because it was tuned as one.

  Drops min_foot_height -- the term that paid zero for standing and punished a
  short lift -- and flat_touchdown, whose job the rewritten flat_support does.
  """
  r = cfg.rewards
  r["flat_support"].weight = -11.0
  # The extensions the baseline neutralises, back as the config really had them.
  # Restore by deleting when the config left them implicit, so the dumped yaml
  # matches too -- setting the signature default would still show as a new key.
  for term, keys in (
    ("flat_support",
     ("corner_tolerance", "change_gain", "standing_threshold", "load_threshold")),
    ("standing_single_support", ("grace_period",)),
  ):
    for p in keys:
      if p in full["rewards"][term].params:
        r[term].params[p] = full["rewards"][term].params[p]
      else:
        r[term].params.pop(p, None)
  r["foot_clearance"].weight = -10.0
  r["foot_slip"].weight = -0.5
  r["impact_vel"].weight = -2.0
  r["impact_vel"].params["limit"] = 0.15
  r["standing_single_support"].weight = -6.0
  r["air_time"].params["power"] = 1.0
  r["air_time"].params["touchdown_cost"] = 0.0
  r.pop("min_foot_height", None)
  r.pop("flat_touchdown", None)


##
# Decomposition rungs. `feet` and `obs` each bundle several changes and each
# broke walking as a block, so these split them into one change per run.
#
# Weights are overridable from the environment -- RHPS1_W_flat_support=-12.4 --
# because a measurement change rescales a penalty and the weight that goes with
# it has to be found rather than assumed. See docs/archive/reward_tuning.md.
##


# Which reward term a decomposition rung owns, for the `rung@weight` syntax.
RUNG_TERM = {
  "fs": "flat_support",
  "fsct": "flat_support",
  "fscg": "flat_support",
  "fsload": "flat_support",
  "air": "air_time",
  "sss": "standing_single_support",
  "imp": "impact_vel", "tq": "joint_torques_l2",
  "swt": "foot_swing_height", "mfhr": "min_foot_height",
  "airtc": "air_time", "airT": "air_time",
  "sjv": "standing_joint_vel",
}

_INLINE_WEIGHTS: dict[str, float] = {}


def _w(cfg, term: str, default: float) -> None:
  """Set a reward weight. `rung@weight` wins, then RHPS1_W_<term>, then default."""
  if term in _INLINE_WEIGHTS:
    cfg.rewards[term].weight = _INLINE_WEIGHTS[term]
    return
  raw = os.environ.get(f"RHPS1_W_{term}")
  cfg.rewards[term].weight = float(raw) if raw else default


def _fs(cfg, full) -> None:
  """flat_support: the corrected corner measurement, weight tunable.

  corner_tolerance counts corners by height inside a 1 mm band instead of by the
  solver's contact detection -- the better measurement, since the sole is
  parallel to within 16 um yet only 2.15 of 4 corners registered. It shrinks the
  penalty, so -2.4 no longer means what it did; -11 is roughly parity by
  realized value, which is why this rung is weight-tunable rather than fixed.
  """
  for p in ("corner_tolerance", "change_gain", "standing_threshold", "load_threshold"):
    if p in full["rewards"]["flat_support"].params:
      cfg.rewards["flat_support"].params[p] = full["rewards"]["flat_support"].params[p]
    else:
      cfg.rewards["flat_support"].params.pop(p, None)
  _w(cfg, "flat_support", -11.0)


def _fsct(cfg, full) -> None:
  """flat_support: corner_tolerance only, the measurement fix on its own.

  The one Leo asked about. Counts corners by height inside a 1 mm band instead
  of by solver detection -- the sole is parallel to within 16 um in the default
  pose yet only 2.15 of 4 corners registered. Weight tunable.
  """
  cfg.rewards["flat_support"].params["corner_tolerance"] = 0.001
  _w(cfg, "flat_support", -2.4)


def _fscg(cfg, full) -> None:
  """flat_support: change_gain only -- a new penalty, not a measurement fix.

  Charges corners lost between two steps and credits corners gained, on feet
  loaded in both. Nothing in July did this, so it cannot be calibrated against
  a July value; it is a design choice to accept or drop.
  """
  cfg.rewards["flat_support"].params["change_gain"] = 1.0
  _w(cfg, "flat_support", -2.4)


def _fsload(cfg, full) -> None:
  """flat_support: the load and standing thresholds only.

  `loaded` becomes force > 140 N instead of any corner in contact, and a foot
  that is unloaded at zero command is charged the full deficit rather than
  nothing.
  """
  cfg.rewards["flat_support"].params["load_threshold"] = 140.0
  cfg.rewards["flat_support"].params["standing_threshold"] = 0.1
  _w(cfg, "flat_support", -2.4)


def _air(cfg, full) -> None:
  """air_time: power 2 -> 1 and touchdown_cost 0.15 -> 0, weight tunable.

  Largest realized shift of the block after min_foot_height: the landing bonus
  pays 6.4x more per unit. A linear payout with no touchdown cost makes a short
  hop profitable, which is the mechanism behind "the foot lifts and never lands".
  """
  cfg.rewards["air_time"].params["power"] = 1.0
  cfg.rewards["air_time"].params["touchdown_cost"] = 0.0
  _w(cfg, "air_time", 2.0)


def _mfh(cfg, full) -> None:
  """Drop min_foot_height, as the feet block does.

  Worth its own run: it is the single biggest realized change in the block
  (-0.303 per step removed). It was called a trap -- zero for standing, a
  penalty for a short lift -- but it is also the only strong pressure to clear
  8 cm, and the block that removes it lifts 65% less.
  """
  cfg.rewards.pop("min_foot_height", None)


def _sss(cfg, full) -> None:
  """standing_single_support: grace_period back, weight tunable.

  1.5 s of grace plus -6 leaves a realized -0.011 against -0.065: the penalty
  all but disappears.
  """
  if "grace_period" in full["rewards"]["standing_single_support"].params:
    cfg.rewards["standing_single_support"].params["grace_period"] = full["rewards"][
      "standing_single_support"
    ].params["grace_period"]
  else:
    cfg.rewards["standing_single_support"].params.pop("grace_period", None)
  _w(cfg, "standing_single_support", -6.0)


def _imp(cfg, full) -> None:
  """impact_vel: limit 0.1 -> 0.15, weight tunable."""
  cfg.rewards["impact_vel"].params["limit"] = 0.15
  _w(cfg, "impact_vel", -2.0)


def _hist(cfg, full) -> None:
  """Action history 0 -> 5 frames, nothing else. Observation 126 -> 246."""
  cfg.observations["actor"].terms["actions"].history_length = 5


def _hist5(cfg, full) -> None:
  """History 5 on every observation term, actor and critic. 126 -> 510 dims.

  Policy 0 carries history only on base_lin_vel and command; the joints, their
  velocities and the actions are single snapshots. Leo's call is to give all of
  them five frames.

  DEPLOYMENT: 510 dims is not the V3 126-dim format wired into rl_controller
  (utils.cpp builds the vector, obsFormat_ selects it). A new format has to be
  written there before any export from this lineage reaches the robot.
  """
  # Actor only. The critic carries height_scan and the contact-force terms, and
  # five frames of those ran the 4096-env config out of CUDA memory outright.
  # The actor's history is the one that matters -- it is the policy's memory and
  # the thing that gets deployed; the critic already sees privileged state.
  groups = ("actor", "critic") if os.environ.get("RHPS1_HIST5_CRITIC") else ("actor",)
  for group in groups:
    g = cfg.observations.get(group)
    if g is None:
      continue
    for term in g.terms.values():
      term.history_length = 5


def _cbal(cfg, full) -> None:
  """REJETE a poids 0.5 (2026-08-28). Garde comme contre-exemple.

  Phase 1 de la nuit, en reprise de Base0 model_2100, une seule deviation.
  Mesure sur 600 iterations, contre le point de reprise :

    track_linear_velocity   2.996 -> 1.198    plafonne, ne remonte pas
    fell_down               0.000 -> 0.222    pic a 0.846 a l'iteration 2500
    double_support_frac     0.135 -> 0.939    fige en 100 iterations
    contact_evenness        0.488 -> 0.180    EMPIRE

  Le dernier chiffre est le point important : la grandeur que le terme PAIE se
  degrade. Ce n'est donc pas un arbitrage marche/proprete mal dose, c'est un
  minimum local. La recompense somme (evenness * charge) sur les deux pieds,
  donc le double appui rapporte jusqu'au double du simple appui ; la politique
  a trouve qu'immobile sur deux pieds elle encaisse plus longtemps, s'y est
  enfermee en 100 iterations, et une fois figee elle n'a plus de gradient pour
  reequilibrer la charge -- elle tombe une fois sur cinq au lieu de marcher.

  0.5 avait ete choisi POUR eviter ca : l'ecart double/simple appui plafonnait
  a 0.5/s contre track_linear_velocity a 3.03/s, marcher devait rester
  largement gagnant. L'arithmetique du budget etait juste et la conclusion
  fausse -- ce qui compte n'est pas le rapport des poids mais l'existence d'un
  bassin ou la politique tombe et dont elle ne ressort pas.

  A retenter, s'il le faut, sous 0.1 ET avec une porte sur la commande, pour
  que l'immobilite ne soit payee que lorsqu'elle est demandee. Ne pas relancer
  a 0.5.

  ---
  Intention d'origine : contact_balance in place of flat_support.

  One measure for three of Leo's requirements: no heel bias, clean contacts,
  and standing still on two flat feet. See mdp.contact_balance for why it is a
  per-second bonus with no command gate.

  Weight is provisional and MUST be read in /s after one iteration before the
  run is left alone -- flat_touchdown_bonus was declared at 1.0 and turned out
  to be worth 0.013/s, then 2.6/s once the step was divided out. Two probes were
  spent measuring an inert term because that check was skipped.
  """
  r = cfg.rewards
  r.pop("flat_support", None)
  r["contact_balance"] = RewardTermCfg(
    func=mdp.contact_balance,
    weight=float(os.environ.get("RHPS1_W_CBAL", "0.5")),
    params={
      "sensor_name": "feet_ground_contact_split",
      "min_force": float(os.environ.get("RHPS1_CBAL_MINF", "20.0")),
    },
  )


def _comshift(cfg, full) -> None:
  """Payer le transfert de poids lateral, mesure sur la trajectoire du BWC.

  Log 2026-08-27-17-47-32 -- celui que Leo designe comme "deux marches
  nickel", genou a 82 N.m, et non les deux runs suivants ou il a ecrete a 45 :

    appui simple      0.765 s        lignee RL : cycle ENTIER a 0.204 s
    double appui      0.135 s
    clearance pied    6.3 cm         lignee RL : 0.84 cm
    CoM lateral       11.4 cm
    offset CoM-pied   7.0 a 7.7 cm   politique non entrainee : 13.4 cm
    hauteur CoM       0.96 m

  Ces nombres sont UN phenomene, pas trois. Un transfert lateral de 11 cm a
  0.96 m de hauteur est un pendule inverse de pulsation 3.20 rad/s, donc de
  demi-periode 0.98 s ; l'appui simple du BWC en fait 78%. Un cycle a 0.204 s
  est cinq fois plus rapide que le pendule, donc le transfert ne PEUT pas
  avoir lieu -- et sans transfert la jambe de vol reste chargee, donc elle ne
  peut pas se lever. La clearance est une consequence de la periode, ce qui
  explique que swt et fclr aient achete 4 mm la ou il en faut 30 a 50 : ils
  payaient le symptome.

  Rien dans cette tache n'a jamais paye le transfert. Cible 0.07 m et non 0 :
  le BWC ne met jamais le CoM au-dessus du pied d'appui, la masse de la jambe
  de vol est de l'autre cote et c'est le ZMP qui doit etre dans le pied.

  Paye par seconde d'appui SIMPLE, et le double appui est laisse tranquille --
  contact_balance payait la duree d'appui tous pieds confondus et la politique
  s'est figee a 94% de double appui. A surveiller ici : la DUREE absolue du
  double appui, pas sa fraction, qui baisse mecaniquement si la periode monte.
  """
  r = cfg.rewards
  sites = r["foot_swing_height"].params["asset_cfg"].site_names
  r["com_shift"] = RewardTermCfg(
    func=mdp.com_over_stance,
    weight=float(os.environ.get("RHPS1_W_COMSHIFT", "2.0")),
    params={
      "sensor_name": "feet_ground_contact_split",
      "target_offset": float(os.environ.get("RHPS1_COMSHIFT_TARGET", "0.07")),
      "std": float(os.environ.get("RHPS1_COMSHIFT_STD", "0.04")),
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=sites),
    },
  )


def _comprof(cfg, full) -> None:
  """Profil de deport lateral indexe sur la phase, a la place de la cible fixe.

  com_over_stance vise une valeur fixe de 7 cm. Le BWC fait une cloche :
  1.6 cm au debut de l'appui simple, 4.7 cm a mi-appui, 1.8 cm a la fin
  (16 pas du log 2026-08-27-17-47-32, ecart-type 0.6 a 1.1 cm).

  Le profil est indexe sur target_duration, donc il porte aussi la cadence : la
  lignee RL passe 0.075 s en appui simple et ne verrait que le debut de la
  cloche. Demander le profil, c'est demander le temps de le faire.

  Amplitude constante en premiere approche, decision de Leo ; l'adaptation a la
  vitesse commandee viendra une fois celui-ci acquis.
  """
  r = cfg.rewards
  r.pop("com_shift", None)
  sites = r["foot_swing_height"].params["asset_cfg"].site_names
  r["com_prof"] = RewardTermCfg(
    func=mdp.com_shift_profile,
    weight=float(os.environ.get("RHPS1_W_COMPROF", "2.0")),
    params={
      "sensor_name": "feet_ground_contact_split",
      "target_duration": float(os.environ.get("RHPS1_COMPROF_T", "0.40")),
      "std": float(os.environ.get("RHPS1_COMPROF_STD", "0.25")),
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=sites),
    },
  )


def _capture(cfg, full) -> None:
  """Penalite de placement du pied sur le point de capture, en sagittal.

  Heuristique et non imitation : le robot la satisfait comme il veut. Mesure du
  BWC (log 2026-08-27-17-47-32) contre la politique comshift (353 poses) :

                  BWC     RL      demi-pied
    avant-arriere 1.5 cm  5.8 cm    5.25 cm
    lateral       7.2 cm  7.6 cm    2.75 cm

  Le lateral n'est PAS note : la politique y est deja au niveau du BWC, et
  l'ecart lateral n'est pas une erreur mais le decalage qui entretient
  l'oscillation. Le corriger reviendrait a demander d'arreter de marcher.

  PENALITE, deliberement : RewardManager divise par step_dt, donc un terme paye
  a l'evenement devient un tarif proportionnel au nombre d'evenements. Un bonus
  par pose recompense d'en faire plus -- c'est ce qui a fait echouer slowstep.
  Un cout par pose pousse a en faire moins, soit la cadence lente cherchee, et
  le meme cout pousse aussi a poser juste.
  """
  r = cfg.rewards
  sites = r["foot_swing_height"].params["asset_cfg"].site_names
  r["capture"] = RewardTermCfg(
    func=mdp.capture_point_placement,
    weight=float(os.environ.get("RHPS1_W_CAPTURE", "-2.0")),
    params={
      "sensor_name": "feet_ground_contact_split",
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=sites),
    },
  )


def _clock(cfg, full) -> None:
  """Horloge de demarche explicite (Siekmann et al.), reprise de la config
  complete : elle PRESCRIT le rythme au lieu de le recompenser apres coup.

  Toute la journee du 2026-08-29/30 a essaye de faire ralentir la demarche par
  des recompenses reactives, et les cinq ont echoue : slowstep accelerait,
  freevel ne changeait rien, comprof deportait en accelerant, capture figeait
  le robot debout, un poids plus fort saturait. La docstring de
  gait_phase_tracking decrivait deja ce mur -- "elles ne recompensent qu'une
  demarche deja decouverte, elles ne disent pas a la politique quel rythme
  essayer".

  Reglages de la config complete, qui sont exactement la cible de Leo :
  swing_duration 0.4 s, periode 2.0 s a l'arret et 1.1 s a pleine vitesse, donc
  tout le temps de cycle en trop passe en DOUBLE APPUI et non en equilibre sur
  une jambe.

  L'observation de phase est indispensable : sans elle la politique ne voit pas
  l'horloge et ne peut que subir la penalite. Elle ajoute 4 canaux par pas
  d'historique (sin/cos des deux pieds), donc l'espace d'observation change et
  cette configuration ne peut PAS reprendre un checkpoint existant.
  """
  # Construit ici et non copie de `full` : la config plate dont derive cette
  # lignee ne porte pas gait_phase, il ne vit que dans rhps1_rough_env_cfg.
  # Valeurs reprises de la, telles quelles.
  r = cfg.rewards
  sites = r["foot_swing_height"].params["asset_cfg"].site_names
  r["gait_phase"] = RewardTermCfg(
    func=mdp.gait_phase_tracking,
    weight=float(os.environ.get("RHPS1_W_CLOCK", "2.0")),
    params={
      "sensor_name": "feet_ground_contact_split",
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot", site_names=sites),
      "period_slow": float(os.environ.get("RHPS1_CLOCK_SLOW", "2.0")),
      "period_fast": float(os.environ.get("RHPS1_CLOCK_FAST", "1.1")),
      "swing_duration": float(os.environ.get("RHPS1_CLOCK_SWING", "0.4")),
      "command_ref": 0.7,
      "force_std": 12.0,
      "vel_std": 0.15,
      "command_threshold": 0.1,
    },
  )
  hist = 5 if "hist5" in selection() else 1
  obs_cfg = ObservationTermCfg(
    func=mdp.gait_phase_obs, params={"reward_name": "gait_phase"}
  )
  if hist > 1:
    obs_cfg.history_length = hist
    obs_cfg.flatten_history_dim = True
  for grp in ("actor", "critic"):
    cfg.observations[grp].terms["gait_phase"] = copy.deepcopy(obs_cfg)


def _swingbonus(cfg, full) -> None:
  """Bonus de hauteur PAR SECONDE DE VOL. Vise D1, echappe a C7.

  Cinq fois de suite, une demande faite a l'atterrissage a ete satisfaite en
  n'atterrissant plus -- la derniere, foot_swing_height a -3.0, MALGRE une
  horloge de demarche a 3.16/s : air_time 0.49 -> 1.55 s, chutes 0.008 -> 0.83,
  couple 0.41 -> 0.46. La politique prefere payer l'horloge.

  Ici il n'y a rien a esquiver : le bonus se percoit pendant le vol, et ne pas
  se poser ne rapporte pas plus puisque le paiement est deja par seconde. Lever
  plus haut est la seule facon d'augmenter le gain.

  Poids 2.0 : a 15 mm mesures pour 50 vises le terme vaut ~0.54/s, et 1.8/s si
  la cible est atteinte -- donc 1.26/s a gagner, du meme ordre que
  com_step_progress qui vaut 1.04/s et contre lequel il est en concurrence.
  """
  r = cfg.rewards
  sites = r["foot_swing_height"].params["asset_cfg"].site_names
  r["swing_bonus"] = RewardTermCfg(
    func=mdp.swing_height_bonus_dense,
    weight=float(os.environ.get("RHPS1_W_SWINGBONUS", "2.0")),
    params={
      "sensor_name": "feet_ground_contact_split",
      "target_height": float(os.environ.get("RHPS1_SWINGBONUS_H", "0.05")),
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=sites),
    },
  )


def _descent(cfg, full) -> None:
  """Cout sur la vitesse de DESCENTE pendant le vol. Vise O2, echappe a C7.

  Le plafond de impact_vel ramene de 0.45 a 0.20 a fait passer l'air time de
  0.49 a 1.51 s et divise la clearance par huit -- sixieme declenchement de C7,
  et le seul que j'avais explicitement annonce comme impossible. La regle est
  desormais sans exception : aucun cout attache a l'atterrissage ne peut etre
  augmente, ni par le poids, ni par le plafond, ni par le seuil.

  Ce terme se paie pendant la descente, par seconde, sur la composante
  verticale descendante seule. Rester en l'air ne l'evite pas : un pied qui
  plane descend lentement mais longtemps. Ce qui l'evite est de descendre
  lentement, ce qu'on veut. Symetrique de swing_height_bonus_dense.

  impact_vel garde son plafond de 0.45, inchange.
  """
  from mjlab.tasks.velocity.mdp import rewards as _r  # noqa: F401
  vs = tuple(
    f"robot/{side}_foot_{part}_lin_vel"
    for side in ("left", "right")
    for part in ("toes", "heel", "inner", "outer")
  )
  cfg.rewards["descent"] = RewardTermCfg(
    func=mdp.descent_speed_cost,
    weight=float(os.environ.get("RHPS1_W_DESCENT", "-1.0")),
    params={
      "sensor_name": "feet_ground_contact_split",
      "vel_sensor_names": vs,
      "limit": float(os.environ.get("RHPS1_DESCENT_LIMIT", "0.20")),
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )


def _instr(cfg, full) -> None:
  """Measurement without training effect: the metric terms at weight 1e-9.

  The policy 0 calibration read nan on clearance, period and both tilts -- those
  metrics are emitted by reward terms that only later rungs add, so a run from
  the p0 config is blind on exactly the three things this campaign wants to
  improve. The sweep then printed "ECHEC lever de pied +100%" on a policy whose
  foot lift was never measured.

  Weight 1e-9, not 0: RewardManager skips a zero-weight term entirely
  (reward_manager.py, `if term_cfg.weight == 0.0: continue`), so it never runs
  and never logs. At 1e-9 against terms worth 1 to 5 the contribution is 1e-9
  of the budget -- instrumentation, not a reward.
  """
  eps = 1e-9
  r = cfg.rewards
  asset_cfg = r["min_foot_height"].params["asset_cfg"]
  # Honest clearance + sole_tilt_loaded/_swing. The sole-lowest-point measure,
  # not the centre-site one a foot can game by pitching.
  r["metrics_clearance"] = RewardTermCfg(
    func=mdp.swing_sole_clearance_bonus,
    weight=eps,
    params={
      "target_height": 0.03,
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.1,
      "power": 1.0,
      "asset_cfg": asset_cfg,
    },
  )
  # step_period_mean and step_length_mean.
  r["metrics_step"] = RewardTermCfg(
    func=mdp.com_step_progress,
    weight=eps,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "target_distance": 0.05,
      "target_period": 0.25,
      "power": 2.0,
      "command_threshold": 0.1,
    },
  )
  # Double appui, simple appui, vol, et mouvement du haut du corps.
  r["metrics_gait"] = RewardTermCfg(
    func=mdp.gait_metrics,
    weight=eps,
    params={"sensor_name": "feet_ground_contact"},
  )
  # Repartition de force sur les 4 boites : le biais talon, journalise sans
  # peser sur l'entrainement.
  r["metrics_contact"] = RewardTermCfg(
    func=mdp.contact_balance,
    weight=eps,
    params={"sensor_name": "feet_ground_contact_split", "min_force": 20.0},
  )
  # sole_tilt_touchdown.
  r["metrics_flat"] = RewardTermCfg(
    func=mdp.sole_flat_touchdown_bonus,
    weight=eps,
    params={
      "sensor_name": "feet_ground_contact",
      "scale": 0.12,
      "command_name": "twist",
      "command_threshold": 0.05,
    },
  )


def _exec(cfg, full) -> None:
  """last_action -> executed_action, nothing else.

  Only meaningful with the torque projection: it reports what the projection
  executed, and torque_feasibility_ratio is None here, so pair it with `proj`.
  """
  cfg.observations["actor"].terms["actions"].func = mdp.executed_action


def _proj(cfg, full) -> None:
  """Torque feasibility projection at ratio 1.0, the way `exec` was validated."""
  for act in cfg.scene.entities["robot"].articulation.actuators:
    act.torque_feasibility_ratio = 1.0


def _ctorque(cfg, full) -> None:
  """Critic sees joint torques."""
  if "joint_torques" in full["critic"]:
    cfg.observations["critic"].terms["joint_torques"] = full["critic"]["joint_torques"]



def _demand(cfg, full) -> None:
  """Payer la demande de couple AVANT ecretage. Vise O1.

  Le barreau existe parce qu'AUCUNE metrique du bareme ne voyait un depassement.
  joint_torque_limit_margin_penalty lit data.actuator_force, la force APPLIQUEE
  par MuJoCo -- ratio <= 1.0 par construction, et Metrics/torque_limit_ratio_max
  vaut exactement 1.0000 a chaque iteration de la run 6/6. torque_saturated_frac
  compte la frequence de l'ecretage, pas son amplitude. Les six criteres ont donc
  ete valides sur une politique qui demande jusqu'a 12.5 fois la limite.

  CE QUE CE BARREAU NE FAIT PAS. Il ne traite pas les ~150 N.m que Leo mesure au
  genou en mc_mujoco. Mesure sur le checkpoint 6/6, en conditions
  d'entrainement, le depassement est entierement dans le HAUT du corps :

    L_ELBOW_Y  47.2%  ratio max 12.53      R_KNEE_P  0.0%  ratio max 1.21
    L_WRIST_R  39.2%  ratio max 11.00      L_KNEE_P  0.0%  ratio max 1.01

  Le genou ne depasse jamais. Le pic du deploiement vient d'ailleurs : sous QP la
  cible passe par une PostureTask que le QP resout, et c'est sa sortie qui entre
  dans un PD a kp=20000 -- 150 N.m y valent 0.0075 rad d'erreur, soit 0.43 deg.
  C'est un servo raide qui encaisse un impact, pas une commande agressive. Le
  levier est la durete de l'atterrissage, et la divergence a expliquer est
  vitesse d'impact 0.18 en mjlab contre 0.35 en mc_mujoco.

  Poids -0.04 : la valeur brute mesuree vaut 1.105 par pas et Episode_Reward
  vaut poids x 20 x brut, ce qui place le terme a -0.88 -- la famille des
  penalites de couple existantes (torque_limit_margin -1.11, joint_torques_l2
  -0.40), sans ecraser le suivi (1.41 + 2.78).
  """
  cfg.rewards["torque_demand"] = RewardTermCfg(
    func=mdp.torque_demand_overshoot,
    weight=float(os.environ.get("RHPS1_W_DEMAND", "-0.04")),
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "power": float(os.environ.get("RHPS1_DEMAND_POWER", "1.0")),
      "cap": float(os.environ.get("RHPS1_DEMAND_CAP", "4.0")),
    },
  )



_BWC_LEGS = (
  "L_CROTCH_Y","L_CROTCH_R","L_CROTCH_P","L_KNEE_P","L_ANKLE_R","L_ANKLE_P",
  "R_CROTCH_Y","R_CROTCH_R","R_CROTCH_P","R_KNEE_P","R_ANKLE_R","R_ANKLE_P",
)


def _bwcref(cfg, full) -> None:
  """P1 : suivre le profil du BWC, indexe par phase, avec cadence calee dessus.

  Mesures qui fixent les valeurs (log mc_mujoco du 2026-09-04, 20 cycles) :

                                BWC     index 11
    periode/pied             0.887 s      1.705 s
    appui, part du cycle        55 %         50 %
    lever de pied             7.1 cm       4.4 cm
    |v| a la pose          0.047-0.185  0.226-0.284
    couple genou max          81 N.m   150-155 N.m
    genou : amplitude en appui   8.6 deg   24.5 deg

  La periode passe a 0.9 s des DEUX cotes de l'interpolation : la reference est
  un seul profil, elle n'a pas de version lente. swing_duration reste a 0.4, qui
  donne 45 % de vol sur 0.9 s -- le rapport mesure sur le BWC.
  """
  _clock(cfg, full)
  r = cfg.rewards
  r["gait_phase"].params["period_slow"] = float(os.environ.get("RHPS1_CLOCK_SLOW", "0.9"))
  r["gait_phase"].params["period_fast"] = float(os.environ.get("RHPS1_CLOCK_FAST", "0.9"))
  r["bwc_ref"] = RewardTermCfg(
    func=mdp.bwc_reference_tracking,
    # 12.0, CALIBRE SUR MESURE et non sur une formule extrapolee.
    #
    # Episode_Reward vaut exactement `moyenne du brut x poids` : le gestionnaire
    # divise la somme d'episode par max_episode_length_s, ce qui annule le dt et
    # la duree (reward_manager.py:108). Le facteur 20 que j'appliquais venait
    # d'une calibration empruntee a un autre terme et etait faux.
    #
    # Mesure a 360 iterations du premier essai : poids 0.5 donnait 0.0338, soit
    # un brut de 0.0676 -- 70 fois moins que upright (2.94) ou gait_phase (2.58).
    # Le terme etait INERTE, et `refErr` n'avait pas bouge d'un iota en 360
    # iterations. Meme panne que torque_demand a -0.003.
    #
    # Le brut plafonne a active_frac (0.21) quand le suivi est parfait, donc
    # 12.0 donne ~2.5 a convergence, le niveau de gait_phase, et deja 0.81
    # maintenant -- assez pour avoir un gradient des le depart.
    weight=float(os.environ.get("RHPS1_W_BWCREF", "12.0")),
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=_BWC_LEGS),
      "joint_names": _BWC_LEGS,
      "profile_path": os.environ.get(
        "RHPS1_BWC_PROFILE", "docs/bwc_gait_profile.json"),
      "reward_name": "gait_phase",
      # std 0.03 rad, resserre apres P1. A 0.06 le suivi s'installe a 0.061 rad
      # d'erreur RMS -- 3.5 deg sur des amplitudes de 14-18 -- et le terme vaut
      # 36 % de son maximum, donc il se contente d'un suivi approximatif.
      #
      # Or la hauteur du pied est une petite difference de grands mouvements
      # articulaires : un suivi a 3.5 deg l'ecrase. Mesure sur P1 : le profil
      # porte 3.2 cm de lever, la politique qui le suit a 0.061 en produit 1.3.
      # Pire, AJOUTER la reference a divise le lever par trois par rapport au
      # bonus de vol seul (0.043-0.046 sans elle) -- a cette fidelite elle
      # combat le bonus au lieu de l'aider.
      #
      # A 0.03, l'erreur actuelle ne rapporte plus que 1.6 % du maximum : la
      # pression est forte la ou il faut, pres de zero.
      "std": float(os.environ.get("RHPS1_BWCREF_STD", "0.03")),
      "command_name": "twist",
      "command_threshold": 0.05,
      "lateral_std": float(os.environ.get("RHPS1_BWCREF_LAT_STD", "0.15")),
      # 0.5 : decalage d'un demi-cycle, MESURE par check_phase_align.py et non
      # deduit -- la reference demandait a la jambe gauche le mouvement de la
      # droite. Erreur 0.0947 sans, 0.0654 avec.
      "phase_offset": float(os.environ.get("RHPS1_BWCREF_PHASE", "0.5")),
    },
  )


def _cscan(cfg, full) -> None:
  """Critic sees the per-foot height scan."""
  if "foot_height_scan" in full["critic"]:
    cfg.observations["critic"].terms["foot_height_scan"] = full["critic"][
      "foot_height_scan"
    ]


def _prox(cfg, full) -> None:
  """Five proximity sensors and their penalties, plus the wider collision gap.

  Hardware protection, matched to the QP's collision margins. The gap widening
  goes here because it is what the sensors measure against.
  """
  # Restored whole rather than appended: the proximity sensors are interleaved
  # with the scans and the manager keys observations by index.
  cfg.scene.sensors = copy.deepcopy(full["sensors"])
  for name in PROXIMITY_TERMS:
    if name in full["rewards"]:
      cfg.rewards[name] = full["rewards"][name]  # leg_proximity goes to -2.0
  cfg.scene.entities["robot"].collisions[0].gap = copy.deepcopy(full["gap"])


def _pose(cfg, full) -> None:
  """Looser pose targets, and the two objective softenings that came with them."""
  cfg.rewards["pose"].params["std_walking"] = copy.deepcopy(
    full["rewards"]["pose"].params["std_walking"]
  )
  cfg.rewards["angular_momentum"].weight = -0.3
  cfg.rewards.pop("ankle_roll_torque", None)
  cfg.rewards.pop("ankle_pitch_torque", None)


def _mirror(cfg, full) -> None:
  """Symmetry augmentation. Agent-side, via mirror_enabled(); no env change."""


def _static(cfg, full) -> None:
  """Drop policy 0's four curricula and hold rel_standing_envs at 0.4.

  Last and most suspect: policy 0 walked with a tenth of the envs standing,
  today's config holds four tenths, and air_time's weight and threshold reach
  their end values at step 0 instead of ramping.
  """
  for name in ("standing_envs", "air_time", "air_time_weight", "velocity_damper"):
    cfg.curriculum.pop(name, None)
  cfg.commands["twist"].rel_standing_envs = 0.4
  r = cfg.rewards
  r["air_time"].weight = 5.0
  r.pop("action_acc_l2", None)


# Decomposition rungs are outside LADDER: they split blocks that LADDER already
# covers, so including them would double-apply and break the completeness check.
##
# Repair rungs. Everything above restores or isolates what policy 0 already had;
# these change the objective on purpose, on the diagnosis in docs/archive/reward_map.md.
# Untested by anyone -- judged on the same four criteria as the rest.
##


def _swt(cfg, full) -> None:
  """foot_swing_height: bring the target down to where the policy lives.

  Right shape already -- peak per swing, charged once at landing -- but the
  0.15 m target sits two orders above the operating point, which pins the
  squared relative error near 1.0 whatever the gait does. A term stuck at its
  ceiling is a per-landing tax, and the only way to lower a tax on landing is to
  land less.
  """
  t = float(os.environ.get("RHPS1_SWT_TARGET", "0.05"))
  cfg.rewards["foot_swing_height"].params["target_height"] = t
  _w(cfg, "foot_swing_height", float(os.environ.get("RHPS1_W_SWING", "-1.0")))


def _mfhr(cfg, full) -> None:
  """min_foot_height: fade the charge in over the first 60 ms of flight.

  Removes the liftoff discontinuity without removing the term. See
  swing_foot_height's docstring for the barrier this dissolves.
  """
  r = cfg.rewards.get("min_foot_height")
  if r is not None:
    r.params["ramp_s"] = float(os.environ.get("RHPS1_MFH_RAMP", "0.06"))
    _w(cfg, "min_foot_height", -5.0)


def _fclr(cfg, full) -> None:
  """Drop foot_clearance: it charges |z - 0.15| * horizontal foot speed.

  The foot is never near 0.15 m, so the first factor is a near-constant ~0.10
  and what the term actually taxes is swinging the foot forward. Named for
  clearance, priced as a penalty on stepping.
  """
  cfg.rewards.pop("foot_clearance", None)


def _airtc(cfg, full) -> None:
  """air_time: drop touchdown_cost, keep the square.

  touchdown_cost puts break-even at t = threshold_max * sqrt(0.15), so landing
  short of that is punished. Removing it makes the payout non-negative
  everywhere while the square keeps paying long flights disproportionately --
  the amplitude incentive that linearising (`air`) threw away.
  """
  cfg.rewards["air_time"].params["touchdown_cost"] = 0.0
  _w(cfg, "air_time", 2.0)


def _airT(cfg, full) -> None:
  """air_time: stop the curriculum walking threshold_max away from the gait.

  The stages take it 0.1 -> 0.3 -> 0.5, moving break-even 0.039 -> 0.116 ->
  0.194 s while nothing pulls the flight time after it. Pin it instead.
  """
  cfg.curriculum.pop("air_time", None)
  cfg.rewards["air_time"].params["threshold_max"] = float(
    os.environ.get("RHPS1_AIR_TMAX", "0.15"))
  _w(cfg, "air_time", 2.0)


def _lift(cfg, full) -> None:
  """Raise the swing foot and lengthen the flight, on measured numbers.

  reward_audit on policy 0's own checkpoint: swing foot z p50 5.6 mm, p90 8.7,
  max 16.6; landing flight time p50 0.178 s, p90 0.238 s.

  Both height terms sit at their ceiling at that operating point, so neither
  carries gradient:
    min_foot_height   cost 0.063 of a 0.069 maximum -- 92%, a flat tax on being
                      airborne, which is also a tax on the air time we want.
                      min_height 0.08 -> 0.02 restores range (cost 0.063 ->
                      0.012 across the same gait) and ramp_s dissolves the
                      liftoff cliff.
    foot_swing_height squared *relative* error saturates at 1.0 for any target
                      well above the peak: dropping 0.15 -> 0.02 moves the cost
                      only 11%. Set 0.03 anyway -- it is free gradient -- but do
                      not expect it to carry the change.

  air_time is worse than idle: the curriculum walks threshold_max 0.1 -> 0.3 ->
  0.5, and break-even is threshold_max*sqrt(touchdown_cost). At 0.5 that is
  0.194 s, above policy 0's median landing, so the median landing is paid
  -0.024. Pinned at 0.25 the median pays +0.354 and the p90 +0.752, both on the
  rising part of the curve. touchdown_cost stays at 0.15: with break-even down
  at 0.097 s it no longer punishes normal landings, and it is what stops the
  cadence exploit that linearising the payout produced.

  Knee stays at 100 N.m and torque_limit_margin is untouched: the point is to
  lift the foot without spending the property policy 0 was kept for.
  """
  r = cfg.rewards
  mfh = r.get("min_foot_height")
  if mfh is not None:
    mfh.params["min_height"] = float(os.environ.get("RHPS1_MFH_MIN", "0.02"))
    mfh.params["ramp_s"] = float(os.environ.get("RHPS1_MFH_RAMP", "0.06"))
  r["foot_swing_height"].params["target_height"] = float(
    os.environ.get("RHPS1_SWT_TARGET", "0.03"))
  cfg.curriculum.pop("air_time", None)
  r["air_time"].params["threshold_max"] = float(
    os.environ.get("RHPS1_AIR_TMAX", "0.25"))


def _stride(cfg, full) -> None:
  """Longer steps, by paying for a slower cycle rather than a faster foot.

  Measured on policy 0: flight 0.178 s, per-foot air fraction 0.43, speed
  0.136 m/s -- a 0.414 s cycle, so a 2.8 cm step at 2.4 Hz. Step length is
  speed / (2 * cycle frequency) and the speed is commanded, so the policy is
  free to meet it with a short fast step or a long slow one. Nothing in the
  objective pays for the stride, and four action-rate terms plus foot_clearance
  tax it, so it picks the shuffle. Correctly.

  The one term that pays for cycle time is air_time, capped at threshold_max:
  0.25 buys a 3.9 cm step, 0.5 buys 7.9 cm. The curriculum already aimed at 0.5
  and could not get there because touchdown_cost put break-even at
  0.387*threshold_max = 0.194 s, above the gait. Remove the forfeit instead of
  lowering the cap.

  No cadence exploit: with power 2, two 0.1 s flights pay 2*(0.2)^2 = 0.08 and
  one 0.2 s flight pays (0.4)^2 = 0.16, so amplitude wins by construction. That
  is what `air` broke by linearising -- at power 1 both pay 0.40 and the policy
  goes indifferent. The square was the guard, not the forfeit.

  feet_distance rides along: both policy 0 (0.1944) and the current run (0.2003)
  sit on max_distance = 0.20, and while the penalty there is small enough not to
  bind today, an 8 cm step would put the mean well past it.
  """
  _lift(cfg, full)
  r = cfg.rewards
  r["air_time"].params["threshold_max"] = float(
    os.environ.get("RHPS1_AIR_TMAX", "0.5"))
  r["air_time"].params["touchdown_cost"] = 0.0
  r["feet_distance"].params["max_distance"] = 0.30


def _tq(cfg, full) -> None:
  """Hold the torque down while the stride grows, by widening the barrier.

  torque_limit_margin is clamp((|tau|/limit - soft_ratio)/(1 - soft_ratio), 0)^2
  summed over joints, so it charges nothing below 80% of the limit. Its raw cost
  is 3.06 against a mean ratio of 0.357: roughly three joints ride at the limit
  while the other thirty cruise at a third of it. The load is concentrated.

  That rules out raising its weight. A joint pinned at the limit has normalized
  capped at 1.0 and excess capped at 1.0, so more weight buys a bigger constant
  with no gradient -- the same saturation pathology as foot_swing_height at an
  unreachable target. Lower soft_ratio instead: at 0.6 a joint at 0.8 goes from
  paying nothing to paying 0.25, while a joint at 1.0 still pays exactly 1.0.
  Gradient appears below the cap and nothing escalates at it.

  joint_torques_l2 doubles as the global counterpart. It is the literal
  "minimise the torque" term, and at 4.7% of the penalty budget it is small
  enough that doubling it is the modest change it looks like.
  """
  cfg.rewards["torque_limit_margin"].params["soft_ratio"] = float(
    os.environ.get("RHPS1_SOFT_RATIO", "0.6"))
  _w(cfg, "joint_torques_l2", -2e-5)


def _nodamp(cfg, full) -> None:
  """Drop the velocity damper entirely. Leo's call, 2026-08-21.

  The curriculum ramps velocity_damper_progress 0 -> 1 between iterations 7500
  and 12750, and progress 0 is a no-op, so a three-hour run never reaches it
  anyway -- removing it changes nothing about what comes out of one. What it
  changes is the intent: the damper is a projection of the position target that
  matches the mc_rtc KinematicsConstraint, so this makes it explicit that we
  train on a different plant than the robot runs.

  The QP applies it at deployment regardless, and the mismatch is largest
  exactly where `stride` aims: di is 0.4 of the joint *range*, so a longer step
  walks further into the damped zone than the 2.8 cm shuffle ever did. Recorded
  as a rung rather than by deleting the curriculum, so it reads as a choice.
  """
  cfg.curriculum.pop("velocity_damper", None)


def _steplen(cfg, full) -> None:
  """Add com_step_progress: pay for ground covered per step, not per second.

  Leo's idea, sharpened. Velocity tracking cannot separate a short fast step
  from a long slow one -- both average the commanded speed -- so the policy
  takes whichever is cheaper elsewhere. Rewarding CoM displacement does not
  separate them either: displacement per unit time is the velocity again. Paying
  at touchdown with power 2 does: two half-steps collect 2*(0.5)^2 = 0.5 against
  1.0 for one full step over the same distance and time.

  It asks nothing of single-support balance, which is what blocked the cadence
  lever: air_time's reward went from -0.21 to +0.03 while air_time_mean stayed
  flat at 0.128 for six hundred iterations. The plant would not give a slower
  cycle; this does not ask for one.

  target_distance 0.10 m against a measured ~3 cm step: reachable in three
  strides' worth of growth, and the clamp means overshooting pays nothing extra.
  """
  cfg.rewards["com_step_progress"] = RewardTermCfg(
    func=mdp.com_step_progress,
    # Size the CEILING, not the starting pull. weight * step_rate is what the
    # term is worth once the target is reached, and that is what keeps pulling
    # as the policy improves. The run that drove torque to 0.47 started at a
    # perfectly reasonable 0.79 but had a ceiling of 3.6/s -- 37% of the budget,
    # still pulling hard at the point where the gait had already stopped being
    # feasible. 0.3 * 5.94 measured landings/s = 1.78/s, 18% of budget.
    weight=float(os.environ.get("RHPS1_W_STEPLEN", "0.3")),
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      # 0.05 against a debounced 2.9 cm: reachable, and worth 72% more stride
      # if reached. A target the policy can actually hit is the point -- the
      # clamp then stops the pull instead of dragging it into the torque wall.
      # Raise it only after Metrics/step_length_mean saturates.
      "target_distance": float(os.environ.get("RHPS1_STEP_TARGET", "0.05")),
      "power": 2.0,
      "command_threshold": 0.1,
      # Leo wants ~0.8 s per step against a measured 0.18. Both targets are
      # walked by the curriculum; these are stage 0.
      "target_period": 0.25,
    },
  )
  # 4.5x slower and 4x longer is not a nudge, so it gets a ladder rather than a
  # target. `step` is common_step_counter, which counts environment steps at
  # ~24 per iteration -- the same scale the standing_envs and air_time ladders
  # already use. The first version read it as env-instances and set 15e6, which
  # is ~300x too far: the run sat on stage 0 for 1930 iterations and plateaued
  # at 91% of it. Stages here land ~500 iterations apart.
  cfg.curriculum["step_target"] = CurriculumTermCfg(
    func=mdp.step_target_curriculum,
    params={
      "reward_name": "com_step_progress",
      "stages": [
        {"step": 0, "target_distance": 0.05, "target_period": 0.25},
        {"step": 12_000, "target_distance": 0.08, "target_period": 0.35},
        {"step": 24_000, "target_distance": 0.11, "target_period": 0.50},
        {"step": 36_000, "target_distance": 0.14, "target_period": 0.65},
        {"step": 48_000, "target_distance": 0.16, "target_period": 0.80},
      ],
    },
  )


_UPPER_BODY = (
  "CHEST_P", "CHEST_Y", "HEAD_P", "HEAD_Y",
  "L_SHOULDER_P", "L_SHOULDER_R", "L_SHOULDER_Y", "L_ELBOW_P", "L_ELBOW_Y",
  "L_WRIST_R", "L_WRIST_Y",
  "R_SHOULDER_P", "R_SHOULDER_R", "R_SHOULDER_Y", "R_ELBOW_P", "R_ELBOW_Y",
  "R_WRIST_R", "R_WRIST_Y",
)


def _stable(cfg, full) -> None:
  """Leo's five deployment criteria, the three the budget was not serving.

  1. Falls were free. termination_penalty realized -0.004 against a -2000
     weight: is_terminated is an impulse and takes the dt scaling. As a rate it
     is worth ~-0.5, which is what an 8% fall rate should cost.

  2. standing_single_support_rate reads 0.986 -- the robot stands on ONE FOOT
     98.6% of the time it is given no command, against 0.019 for policy 0 and
     0.153 for lift. The penalty exists and is paid; it is simply cheaper than
     whatever the policy gets from it. Weight up 4x.

  3. error_vel_xy 0.53: an operator has almost no authority over speed, which
     is freevel's counterpart. The slow regime is consolidated now, so
     track_linear_velocity can come back up without buying the shuffle again.

  track_angular_velocity sits at 92% realized and 32% of the positive budget --
  a saturated term is a constant that steers nothing and dilutes everything
  that does. Trimmed so the terms still carrying gradient have more of the
  budget.
  """
  # termination_penalty left alone. I read its Episode_Reward of -0.004 as
  # "falls are free" and converted it to a rate -- but for a terminal penalty
  # the time-average measures nothing: it fires once and PPO propagates it
  # through the value function. The per-step spike is what matters, and the
  # original -2000 impulse already delivers -40 on the terminating step against
  # per-step rewards of order 0.2. As a rate at -500 the spike became -500 and
  # fell_down climbed 0.00 -> 0.17 -> 0.44 -> 0.79 within sixty iterations.
  _w(cfg, "standing_single_support",
     -float(os.environ.get("RHPS1_W_SSS", "16.0")))
  _w(cfg, "track_linear_velocity", float(os.environ.get("RHPS1_W_TLV", "1.2")))
  _w(cfg, "track_angular_velocity", float(os.environ.get("RHPS1_W_TAV", "2.2")))


def _calm(cfg, full) -> None:
  """Quiet the arms and head. They do not help the gait and they clip the most.

  Measured: arms 23.2% of joint-samples clipped at 0.512 mean torque, head
  17.2% at 0.513 -- the head works as hard as the arms -- against legs at 14.9%
  and 0.394, which is policy 0's level exactly. The excess torque is entirely
  above the waist.

  upper_body_action_acc_l2 was supposed to cover this and does not. Its joint
  set holds all twelve leg joints and six arm joints, with no head, no chest,
  no shoulder P/R and no left wrist -- so it mostly penalises the legs while
  the two worst-clipping joints in the robot (L_WRIST_R/Y, ~42%) pay nothing.
  Rescoped to the real upper body and weighted up.

  Action acceleration alone permits a large slow sweep, which is what the video
  shows, so joint velocity is penalised over the same set.

  Both weights are set from measured raw values, not guessed. The first pass
  guessed and was wrong in both directions at once: action_acc came out at
  -578.5 against a total negative budget of 7.6, and vel at -0.0023, inert.
  The raw action acceleration over the arms is ~390x the legs' at equal weight,
  which is the flailing itself, quantified. Both now land near -0.5, alongside
  the torque penalties.
  """
  ub = SceneEntityCfg("robot", joint_names=_UPPER_BODY)
  cfg.rewards["upper_body_action_acc_l2"].params["asset_cfg"] = ub
  _w(cfg, "upper_body_action_acc_l2", -float(os.environ.get("RHPS1_W_UBACC", "0.00026")))
  # Penalising motion backfired: upper_body_action_acc_l2 fell -0.50 -> -0.011,
  # i.e. the policy cut arm action acceleration 45x, and arm clipping rose
  # anyway, 0.239 -> 0.288. Moving less, it held the arms in strained static
  # postures instead, which clip just as hard. Torque is the thing to charge
  # for, not movement. torque_limit_margin is the only term that prices the
  # zone clipping comes from -- above soft_ratio 0.8 -- and it sat at -0.16.
  _w(cfg, "torque_limit_margin", -float(os.environ.get("RHPS1_W_TQMARGIN", "0.40")))
  # The head still moves visibly at 0.108 clipping, so it gets its own weight
  # rather than being averaged into eighteen joints.
  cfg.rewards["head_vel_l2"] = RewardTermCfg(
    func=mdp.joint_vel_l2,
    weight=-float(os.environ.get("RHPS1_W_HEADVEL", "20.0")),
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=("HEAD_P", "HEAD_Y"))},
  )
  cfg.rewards["upper_body_vel_l2"] = RewardTermCfg(
    func=mdp.joint_vel_l2,
    weight=-float(os.environ.get("RHPS1_W_UBVEL", "0.43")),
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_UPPER_BODY)},
  )


def _dense(cfg, full) -> None:
  """Leo's call: pay air time and foot height densely, and lift the ceilings.

  air_time's threshold_max is 0.25 s against a flight time already at ~0.20 --
  the bonus caps almost where the gait sits, so most of what is being asked for
  is past its ceiling. Raise it to 0.60 and switch to the potential-based dense
  form: same total over a swing, credited every step instead of at touchdown,
  which is what a term this slow to pay off needs.

  Height gets a positive term for the first time. foot_swing_height,
  min_foot_height and foot_clearance are all penalties against 30, 20 and
  150 mm targets while the peak is 3.7 mm -- constants, not goals. Linear, so
  the gradient does not vanish where the gait actually is.

  Both are affordable now in a way they were not: velocity tracking no longer
  pays for a constant velocity vector, so taking longer over a step costs
  almost nothing elsewhere.
  """
  r = cfg.rewards
  air = r["air_time"]
  air.func = mdp.split_feet_air_time_dense
  # air_time_mean reached 0.759 against a 0.793 s step period: the foot is
  # airborne nearly the whole cycle, which is the hover Leo sees -- lift, wait,
  # then put it down. Cap the bonus at 0.40 so nothing is paid past it, and set
  # the overflow guard just above, at 0.45. It was 2.0 and could never fire.
  #
  # touchdown_cost stays 0: it charges for landing *often*, which is the
  # opposite lever. What has to be expensive is staying up, not coming down.
  air.params["threshold_max"] = float(os.environ.get("RHPS1_AIR_MAX", "0.40"))
  air.params["overflow_threshold"] = float(os.environ.get("RHPS1_AIR_OVF", "0.45"))
  air.params.pop("ramp_s", None)
  # touchdown_cost set a break-even for the sparse form. Kept here it charged
  # ~0.15 per landing at 2.5 landings/s against weight 6, which is why the term
  # netted -0.024: the whole flight bonus was going straight back out.
  air.params["touchdown_cost"] = 0.0
  # The key is air_time_weight, not air_time: the curriculum overrides the
  # weight at runtime and would put it straight back to 5.0.
  cfg.curriculum.pop("air_time_weight", None)
  _w(cfg, "air_time", float(os.environ.get("RHPS1_W_AIR", "6.0")))

  r["swing_height_bonus"] = RewardTermCfg(
    func=mdp.swing_foot_height_bonus,
    weight=float(os.environ.get("RHPS1_W_HEIGHT", "2.0")),
    params={
      "target_height": float(os.environ.get("RHPS1_HEIGHT_TARGET", "0.04")),
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.1,
      "power": 1.0,
      "asset_cfg": r["min_foot_height"].params["asset_cfg"],
    },
  )
  # The height ladder walked its target to 30 mm on a schedule while the foot
  # stayed at 3.7 -- stages advanced on time, not on achievement. Drop it; the
  # bonus is what should move the foot now.
  cfg.curriculum.pop("swing_height_target", None)
  cfg.curriculum.pop("min_foot_height_target", None)

  # flat_touchdown was -0.012 because it is an impulse crushed by the dt
  # scaling, not because the landing is good. It is now a rate, so the weight
  # has to come down by roughly that factor to land near the other mid-sized
  # penalties. Measured 2.887 of 4 corners at touchdown against 2.418 in
  # support: the foot lands nearly flat and rolls onto an edge afterwards, so
  # flat_support is where the remaining deficit is -- raised with it.
  _w(cfg, "flat_touchdown", -float(os.environ.get("RHPS1_W_FLATTD", "0.6")))
  _w(cfg, "flat_support", -float(os.environ.get("RHPS1_W_FLATSUP", "4.0")))


def _footladder(cfg, full) -> None:
  """Ladder the foot-height targets up from where the gait actually is.

  Measured peak height 3.1 mm against foot_swing_height's 30 mm target and
  min_foot_height's 20 mm. Ten times out is not a goal, it is a constant cost
  the policy pays without learning which way is cheaper -- the same mistake the
  first step-length target made at 0.10 m against a 2.3 cm step.

  Start just above the current peak and walk up, ~500 iterations a stage, same
  cadence as step_target.
  """
  cfg.curriculum["swing_height_target"] = CurriculumTermCfg(
    func=mdp.reward_param_curriculum,
    params={
      "reward_name": "foot_swing_height",
      "param": "target_height",
      "relative": True,
      "stages": [
        {"step": 0, "value": 0.006},
        {"step": 24_000, "value": 0.010},
        {"step": 48_000, "value": 0.016},
        {"step": 72_000, "value": 0.022},
        {"step": 96_000, "value": 0.030},
      ],
    },
  )
  if "min_foot_height" in cfg.rewards:
    cfg.curriculum["min_foot_height_target"] = CurriculumTermCfg(
      func=mdp.reward_param_curriculum,
      params={
        "reward_name": "min_foot_height",
        "param": "min_height",
        "relative": True,
        "stages": [
          {"step": 0, "value": 0.004},
          {"step": 24_000, "value": 0.007},
          {"step": 48_000, "value": 0.011},
          {"step": 72_000, "value": 0.015},
          {"step": 96_000, "value": 0.020},
        ],
      },
    )


def _freevel(cfg, full) -> None:
  """Stop paying for the command's exact velocity vector; pay for its direction.

  Leo\'s framing: given a forward command, the robot should move that way at
  whatever speed suits it, free to spend the step on a real weight transfer.

  track_linear_velocity scores exp(-|c - v|^2 / 0.20^2) on the *instantaneous*
  velocity. A long step is oscillatory by construction -- decelerate at heel
  strike, accelerate at push-off, CoM rises and falls, weight swings onto the
  stance hip. Under a kernel that narrow every excursion is error: the measured
  error_vel_xy of ~0.17 already costs half the term at weight 3.5. The shuffle
  is not what the policy settled for, it is what the kernel selects.

  direction_progress low-passes velocity over a gait cycle first, then scores
  it anisotropically -- saturating ramp along the command, wide kernel across
  it, nothing on vertical. Most of the weight moves there; a widened
  track_linear_velocity keeps the speed command meaningful for deployment, so
  the operator can still slow the robot down.
  """
  tlv = cfg.rewards["track_linear_velocity"]
  w = tlv.weight
  share = float(os.environ.get("RHPS1_FREEVEL_SHARE", "0.9"))
  cfg.rewards["direction_progress"] = RewardTermCfg(
    func=mdp.direction_progress,
    weight=w * share,
    params={
      "command_name": "twist",
      "tau": float(os.environ.get("RHPS1_FREEVEL_TAU", "0.4")),
      "lateral_std": 0.35,
      "standing_std": float(os.environ.get("RHPS1_STANDING_STD", "0.15")),
      "command_threshold": 0.1,
    },
  )
  tlv.weight = w * (1.0 - share)
  tlv.params["std"] = float(os.environ.get("RHPS1_FREEVEL_STD", "0.70"))


def _freeroll(cfg, full) -> None:
  """Widen the roll/pitch kernel of track_angular_velocity, leave yaw alone.

  Same pathology as _freevel on the angular side: one std covers both the
  tracked yaw command and the untracked roll/pitch, which for a walking
  humanoid is the lateral weight transfer. At 0.35 a 0.3 rad/s roll excursion
  costs ~52% of a weight-3.5 term -- the hip swing Leo wants is priced like a
  tracking failure. Yaw keeps its 0.35.
  """
  cfg.rewards["track_angular_velocity"].params["std_xy"] = float(
    os.environ.get("RHPS1_FREEROLL_STD", "0.8")
  )


def _soleclear(cfg, full) -> None:
  """Score the lowest point of the sole instead of its centre.

  Requires the dense rung, which is what declares swing_height_bonus.\n\n  Real-robot verdict on it13200: good measured foot height, trips quickly,
  because the foot swings pitched and its front edge stays near the floor.
  swing_foot_height_bonus watches one site at the middle of the sole, so
  pitching pays: the site rises while the toe does not. 6.3 cm of logged lift
  bought a robot that still catches its toe.

  The clearance that matters is the minimum over the whole sole, and it is now
  measured exactly -- min over the four contact boxes, minus each box's own
  orientation-dependent overhang, which is 27 mm at 20 degrees of pitch against
  10 mm flat. Nothing else changes: same weight, same target, same gating, so
  the run isolates the measurement.

  No orientation target on purpose. Forcing the foot flat through swing also
  forbids toe-off and heel-strike, which are how a real gait keeps impact
  velocity low -- the one criterion this lineage already meets. Pay for
  clearance, leave the policy free on how to get it.
  """
  r = cfg.rewards
  if "swing_height_bonus" not in r:
    raise RuntimeError("soleclear needs the dense rung: it replaces swing_height_bonus")
  r["swing_height_bonus"].func = mdp.swing_sole_clearance_bonus
  # Target back to what the honest measure can reach. it13200 logged 6.3 cm of
  # centre lift; the true clearance under it is unknown and certainly smaller,
  # so asking for the same number again would restore the constant-target trap.
  r["swing_height_bonus"].params["target_height"] = float(
    os.environ.get("RHPS1_CLEAR_TARGET", "0.03")
  )



def _encnoise(cfg, full) -> None:
  """Joint-position observation noise to +/- 0.005 rad, from +/- 0.01.

  The encoders are precise, so 0.01 rad (0.57 deg) of per-step uniform noise
  asks the policy to filter something the robot does not do. Calibration offset,
  the error that IS real, is already modelled separately and unchanged by this
  rung: the encoder_bias event holds +/- 0.015 rad of persistent per-joint bias.

  Kept as its own rung on purpose. Policy 0's randomisation ranges are
  load-bearing for transfer -- restoring them exactly is what closed the
  train/play gap -- so a change to any of them is a variable in its own right,
  not a free improvement to fold into another run.
  """
  lim = float(os.environ.get("RHPS1_ENC_NOISE", "0.005"))
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    t = terms.get("joint_pos")
    n = getattr(t, "noise", None) if t is not None else None
    if n is not None:
      n.n_min, n.n_max = -lim, lim
    # One encoder, one noise. joint_vel is a finite difference of the SAME
    # encoder, so its noise is derived rather than declared: encoder_noise sat
    # at 5e-05 against a position noise of 0.005, a hundredfold disagreement
    # about one sensor. Differencing lim over the policy step amplifies it --
    # 0.005 rad at 200 Hz gives ~1.4 rad/s, which is what policy 0's flat
    # +/-1.5 was approximating, minus the correlation.
    jv = terms.get("joint_vel")
    if jv is not None and "encoder_noise" in getattr(jv, "params", {}):
      jv.params["encoder_noise"] = lim



def _slowstep(cfg, full) -> None:
  """Walk the step-period ladder up from what it13200 actually does.

  Two problems, one cause. it13200 measures step_period 0.530 s and
  air_time 0.497 s: the foot is off the ground 94% of its own cycle, so there
  is almost no double support left and the robot has nothing to stand on
  between steps. That is the instability seen on hardware, and it is the same
  hover this file already recorded at 0.759 against 0.793.

  Slowing the step fixes the ratio without touching the air-time cap: hold air
  at 0.40 and take the period to 0.8 and the swing fraction falls from 94% to
  50%. It also makes real clearance affordable -- lifting 3 cm within a 0.53 s
  cycle demands vertical velocity the torque budget does not have, which is
  exactly the corner a policy escapes by pitching the foot instead of lifting
  it. Slower swing and honest clearance are the same fix.

  The ladder had to be rebased, not just extended. Its stages are relative to
  the resume point, so restarting at 0.25 against a gait already at 0.530 puts
  p_ratio at its saturation cap: the term is a constant, paying nothing for
  slowing down, for the ~1500 iterations it takes to climb back past the
  measured value. Stage 0 now sits just above the measurement, where a ladder
  has to start.
  """
  c = cfg.curriculum.get("step_target")
  if c is None:
    raise RuntimeError("slowstep needs the steplen rung: it rebases step_target")
  # Period held, distance climbing: speed = distance / period, and the previous
  # ladder walked both together so the quotient never moved -- measured stride
  # +7.6% and period +7.4% over 450 iterations for 0.166 m/s throughout. Its
  # own rungs only ever asked 0.155 to 0.189 m/s, because it was written for
  # the slow-step goal and not for a speed target.
  #
  # 0.58 is already a slower cycle than the 0.43 measured, so the swing keeps
  # the room it needs; every further rung buys speed by lengthening the stride
  # instead. Final rung 0.174/0.58 is exactly 0.30 m/s. Stage 0 at 0.10 against
  # a measured 0.071 is a stretch but the right kind: just far enough ahead to
  # pull, which is where a rung belongs.
  # Frozen, deliberately. Every run of this campaign was an escalating demand on
  # a policy that never got to converge -- the longest lasted 600 iterations and
  # each one ended against the leg-clipping wall while the ladder kept asking
  # for more. A rung that keeps climbing past what the plant can deliver stops
  # being a curriculum and becomes a constant pull into saturation.
  #
  # 0.095 sits just above the 0.082 achieved, so there is still a gradient, and
  # the run can consolidate instead of chasing. Escalation resumes only once a
  # deterministic command sweep can say whether a checkpoint is actually better,
  # which training metrics demonstrably cannot: they reported 3.3% falls on a
  # policy that fell in mc_mujoco above 0.16 m/s.
  d0 = float(os.environ.get("RHPS1_STEP_DIST", "0.095"))
  # La periode etait figee a 0.58, calibree contre une demarche mesuree a 0.43 s.
  # La lignee Base0 marche a 0.204 s : 0.58 vaut 2.8x la mesure, et ce fichier
  # enregistre deja qu'une cible trop loin de la demarche est une constante et
  # non un objectif. Reglable, meme regle que d0 -- l'echelon 0 se pose juste
  # au-dessus de ce qui est mesure, la ou un barreau d'echelle commence.
  # Nom distinct de RHPS1_STEP_PERIOD, que _periodlive lit deja : deux paliers
  # sur la meme variable est un piege, meme quand l'un des deux est rejete.
  p0 = float(os.environ.get("RHPS1_SLOW_PERIOD", "0.58"))
  c.params["stages"] = [{"step": 0, "target_distance": d0, "target_period": p0}]
  r = cfg.rewards.get("com_step_progress")
  if r is not None:
    # FAUX, mesure le 2026-08-28 : voir le bloc ci-dessous. La consigne
    # d'origine suit.
    #
    # target_distance BELOW what is measured, on purpose. com_step_progress
    # blends distance and period 50/50, and the two halves are not equally
    # cheap: lengthening a stride is one bigger push, lengthening a cycle is
    # stance time the policy has to find. Raising the weight to 2.0 amplified
    # both, and the gait spent all of it on the cheap half -- step_length
    # 0.062 -> 0.078 in 280 iterations while the period sat at 0.475, taking
    # the torque barrier to -3.4, clipping to 0.276 and falls to 9%.
    #
    # Below the measurement the distance half saturates at 1.0 and stops
    # pulling, so the whole weight lands on the period, which is the half that
    # was never moving. Distance is not lost: at constant speed a longer cycle
    # lengthens the stride on its own.
    # DEMENTI PAR LA MESURE (2026-08-28, run 2026-08-28_10-44-15). Saturer la
    # moitie distance ne fait pas tomber tout le poids sur la periode : le
    # melange est ADDITIF et paye A LA POSE DU PIED, donc la moitie saturee
    # devient une prime constante PAR PAS, et une prime par pas recompense
    # d'avoir PLUS de pas. Taux de paiement resultant, T = periode :
    #     0.5/T + 0.5*T/T_cible^2
    # minimal exactement a T_cible et croissant quand T raccourcit. Mesure :
    # periode 0.204 -> 0.164 (-20%), double appui 0.130 -> 0.050, impact
    # 0.125 -> 0.161, couple 0.350 -> 0.381, pendant que le terme payait
    # 1.92/s. La politique a fait exactement ce qui rapportait.
    #
    # Au-dessus de la mesure les deux moities tirent ensemble : a vitesse
    # commandee constante un cycle plus long donne une foulee plus longue,
    # donc le paiement croit en T. C'est la regle generale de ce fichier --
    # une cible clampee se pose AU-DESSUS de ce que la demarche atteint -- et
    # slowstep etait la seule exception, a tort.
    r.params["target_distance"] = float(os.environ.get("RHPS1_STEP_DIST", "0.10"))
    # La periode etait figee ici alors que RHPS1_SLOW_PERIOD ne touchait que
    # l'echelon du curriculum vingt lignes plus haut. Un lancement a tourne avec
    # 0.58 dans la recompense et 0.30 dans le curriculum -- soit 2.8x la
    # demarche mesuree, donc une constante, exactement ce que la variable
    # servait a eviter. Meme source pour les deux, maintenant.
    r.params["target_period"] = p0
  # Weight, measured not guessed. At 0.30 the term was worth 0.139/s against a
  # clearance bonus at 1.03 and a torque barrier at -3.06: nothing in the budget
  # paid for a longer cycle, so the policy bought clearance the only other way
  # available, by lifting harder inside the same 0.475 s. Over 850 iterations
  # that read as clearance +20% and clipping +36%, impact +25%, jerk +23%,
  # period flat. Cheap violence beats expensive time whenever time is free.
  #
  # 2.0 puts it level with swing_height_bonus and still far under the torque
  # barrier, so slowing is now a way to earn rather than a way to spend.
  _w(cfg, "com_step_progress", float(os.environ.get("RHPS1_W_STEP", "2.0")))


def _softland(cfg, full) -> None:
  """Make the impact ceiling a live constraint instead of a constant.

  pre_contact_limit sits at 0.45 m/s while the gait lands at 0.165 -- 2.7x
  above anything measured, so that channel pays a constant and lifting the foot
  higher costs nothing on the way down. Impact drifted 0.131 -> 0.165 unopposed
  in under 900 iterations while every other criterion was being watched.

  0.20 is just above the measurement, where a ceiling has to sit, and just above
  policy 0's 0.158 -- the gait that landed softly enough on hardware.
  """
  r = cfg.rewards.get("impact_vel")
  if r is None:
    raise RuntimeError("softland needs impact_vel")
  r.params["pre_contact_limit"] = float(os.environ.get("RHPS1_IMPACT_LIMIT", "0.20"))



def _landtime(cfg, full) -> None:
  """Cap the flight so the cycle has to grow on the ground instead.

  The half-cycle sat at 0.449-0.479 across three different weightings of
  com_step_progress (0.30, then 2.0, then 2.0 with the distance half
  saturated). A quantity that will not move for its own incentive is not
  incentive-limited, it is structurally pinned, and the numbers say by what:
  air_time reads 0.465 against its own 0.45 overflow, and the half-cycle equals
  it. One foot is down at a time and flight fills the whole half-cycle, so
  there is no double support anywhere in the gait to lengthen.

  Nothing pays for time on the ground and flat_support charges -1.1/s for it,
  so the ground is where the budget says not to be. The period term asks for a
  longer cycle, the air term caps the only part of the cycle that exists, and
  the policy sits exactly at the cap.

  Dropping the flight cap to 0.30 closes the escape: the period term still asks
  for 0.58, flight is paid only to 0.30, and the arithmetic leaves double
  support as the only way to satisfy both. That is also the swing fraction a
  real gait has -- 0.30 of flight in a 0.58 half-cycle is 52%, against today's
  100% -- so this buys a long swing, not a short one. Today's "long" air time
  is not a long swing, it is a robot that never lands.
  """
  a = cfg.rewards.get("air_time")
  if a is None:
    raise RuntimeError("landtime needs the dense rung's air_time")
  a.params["threshold_max"] = float(os.environ.get("RHPS1_AIR_MAX", "0.30"))
  a.params["overflow_threshold"] = float(os.environ.get("RHPS1_AIR_OVF", "0.35"))



def _groundtax(cfg, full) -> None:
  """Stop charging per second for faults that happen once per step.

  Measured budget while the gait refused to slow down, per second:

      ground -4.95     flat_support -1.06, flat_touchdown -0.89,
                       stance_action_acc -1.09, ankle torques -1.67,
                       impact -0.24
      air    +0.89     swing_height +1.03, com_step_progress +1.02,
                       air_time -0.73, standing_single_support -0.41

  A 5.8/s spread against a period term worth 1.0. Three successive weightings
  of that term, and then landtime capping the flight, all failed against it --
  they were never the binding thing. The policy avoids the ground because the
  budget tells it to, and it is right.

  The design fault is in the units, not the levels. flat_support and
  flat_touchdown score a per-EVENT property -- did this foot land flat, is it
  flat now -- but they are charged per second, so the identical fault costs
  five times more in a 0.5 s stance than in a 0.1 s one. That hands the policy
  a way to pay less for landing badly: land for less time. It is the same
  dt-scaling error this file already records on com_step_progress and
  flat_touchdown, in the other direction.

  Halved here rather than re-normalised per landing. Per-landing is the correct
  fix and it is a change to the terms themselves; this is the reversible step
  that tests whether the spread is really what pins the period, before anyone
  rewrites two reward terms on a theory.
  """
  _w(cfg, "flat_support", -float(os.environ.get("RHPS1_W_FLATSUP", "2.0")))
  _w(cfg, "flat_touchdown", -float(os.environ.get("RHPS1_W_FLATTD", "0.3")))
  _w(cfg, "stance_action_acc_l2", -float(os.environ.get("RHPS1_W_STANCEACC", "0.0")))



def _freearms(cfg, full) -> None:
  """Let the arms swing while walking; keep them still at rest.

  The stride stopped at 7-8 cm with the knee at 0.57 of its torque limit and
  plenty of margin left, while CROTCH_Y sat at 0.78 -- the hip yaw was the wall,
  not leg power. A leg swinging forward torques the body about the vertical
  axis, a natural gait cancels that with the arms in counter-phase, and
  upper_body_vel_l2 forbade it at every instant, command or no command. So the
  hip yaw absorbed all of it and error_vel_yaw sat at 0.29.

  It also explains the clipping: two thirds of it is upper body, because holding
  the arms still against that momentum is a static strain. This file already
  records the same lesson once -- cutting arm action acceleration 45x raised arm
  clipping anyway.

  Gating on the command keeps what was actually asked for, a robot that does not
  fidget at rest, and returns the mechanism the walk needs. Leo's call,
  2026-08-25, told the arms will visibly swing again while walking.
  """
  for name in ("upper_body_vel_l2", "head_vel_l2"):
    t = cfg.rewards.get(name)
    if t is None:
      continue
    t.func = mdp.joint_vel_l2_standing
    t.params["command_name"] = "twist"
    t.params["command_threshold"] = 0.05



def _softland2(cfg, full) -> None:
  """Charge the landing properly. The sweep says it is the only real failure.

  Deterministic sweep of it15600, per command: falls under 0.8% everywhere, leg
  clipping 0.07 at worst against a 0.25 criterion, clearance 0.030-0.037. Two
  things fail: pre-contact speed reaches 0.272 against the 0.16 wanted, rising
  with commanded speed, and only 2.0 of 4 foot corners carry load.

  Both are the landing, and both were under-priced. impact_vel at -0.50 was
  already violated -- measured 0.27 against its own 0.20 limit -- so the term
  was paying and simply too cheap to change the gait. flat_touchdown was halved
  to -0.3 by groundtax, which was right when the period was pinned and is wrong
  now that it sits at 0.35-0.49.

  Not touching flat_support: it prices stance flatness, raising it is recorded
  here as driving the standing-on-one-leg regression, and the sweep shows stance
  is not where the deficit is.
  """
  # impact_vel only. Raising flat_touchdown with it, tried at -0.8, put 89% of
  # episodes into a fall in under a hundred iterations: the term became the
  # second largest in the budget at -1.49, flight went 0.45 -> 0.58, air_time's
  # overflow penalty exploded behind it, and the robot stopped landing at all.
  #
  # The two are not the same kind of penalty. impact_vel charges for landing
  # FAST, which a policy fixes by decelerating the foot -- it can satisfy it.
  # flat_touchdown charges for landing CROOKED, which at 2.0 of 4 corners it
  # does not know how to fix -- so it escapes by not landing. A penalty that can
  # be satisfied shapes behaviour; one that cannot is simply avoided.
  #
  # Flat landing needs a term that pays for improvement rather than one that
  # prices failure, and that is its own iteration.
  # Ask for a softer landing WITHOUT multiplying the price. Weight stays at the
  # 0.50 that has always worked; only the threshold moves, from 0.20 to the
  # 0.16 the criterion actually wants.
  #
  # Tripling the weight instead put 45-89% of episodes into a fall, twice in a
  # row -- once via flat_touchdown, once via impact_vel. Both times the policy
  # answered the same way: stop landing. Flight went 0.46 -> 0.55, air_time's
  # overflow penalty took over the budget at -1.53, and the robot fell rather
  # than pay. Not landing is always available, and it was cheaper than either
  # penalty.
  #
  # The tell is worth remembering: impact_vel did not appear in the reward
  # ranking at all, because a penalty successfully escaped costs nothing and so
  # reads as small. The culprit is not among the large terms; it is among the
  # small ones that ought to be large.
  cfg.rewards["impact_vel"].params["pre_contact_limit"] = float(
    os.environ.get("RHPS1_IMPACT_LIMIT", "0.16")
  )



def _impactladder(cfg, full) -> None:
  """Walk the impact ceiling down one notch at a time, on measured success.

  Leo's framing, and it explains three failures: a curriculum on the hard
  rewards, not a step change. Tripling the landing penalty, and moving its
  threshold 0.20 -> 0.16 in one go, were both answered by the policy refusing
  to land -- falls 0.86 to 1.27 against 0.05 without the change. The escape
  becomes profitable the instant a demand appears that the gait cannot meet.

  0.01 at a time, and only once the gait already holds the current notch for
  twenty consecutive iterations, is never a jump worth escaping. 0.20 is where
  it sits today; 0.15 is under the 0.16 criterion.
  """
  c = cfg.curriculum
  c["impact_ladder"] = CurriculumTermCfg(
    func=mdp.metric_gated_param_curriculum,
    params={
      "reward_name": "impact_vel",
      "param": "pre_contact_limit",
      "metric": "Metrics/pre_contact_peak_vel_mean",
      "values": [0.20, 0.19, 0.18, 0.17, 0.16, 0.15],
      "hold": int(os.environ.get("RHPS1_IMPACT_HOLD", "20")),
      "lower_is_better": True,
    },
  )



def _stepladder(cfg, full) -> None:
  """Ladder both step targets on measured achievement, and free the stride.

  com_step_progress scores two clamped ratios, averaged: distance / target and
  elapsed / target_period. Clamped means each one stops paying the instant the
  gait reaches it, so a target below the measurement is genuinely inert.

  DO NOT USE AS WRITTEN. The reasoning below was wrong on both halves and is
  kept only so the mistake is not made a third time.

  target_distance is saturated at 1.0 -- frozen at 0.095 against 0.1168
  measured -- but that is DELIBERATE, not a dead term. _steplen records the
  measurement: the two halves are not equally cheap, lengthening a stride is
  one bigger push while lengthening a cycle is stance time the policy has to
  find, so freeing the distance half sent the whole weight to it. step_length
  0.062 -> 0.078 in 280 iterations, period flat at 0.475, torque barrier -3.4,
  clipping 0.276, falls 9%. Saturating it on purpose is what forces the weight
  onto the half that never moves.

  And the period ladder here starts at the value P3 already rejected: +60%
  falls for +14% period. Both ladders would climb into measured failures.

  So both climb, and only on evidence: metric_gated_param_curriculum advances a
  notch when the gait has already held the current one for `hold` iterations.
  step_target goes away rather than being left to fight the ladders for the same
  two params -- it rewrites them from a step counter on every call, and which
  wins would come down to dict ordering.
  """
  c = cfg.curriculum
  if "step_target" not in c:
    raise RuntimeError("stepladder needs the steplen rung: it replaces step_target")
  c.pop("step_target")
  hold = int(os.environ.get("RHPS1_STEP_HOLD", "20"))
  c["period_ladder"] = CurriculumTermCfg(
    func=mdp.metric_gated_param_curriculum,
    params={
      "reward_name": "com_step_progress",
      "param": "target_period",
      "metric": "Metrics/step_period_mean",
      "values": [0.30, 0.33, 0.36, 0.39, 0.42],
      "hold": hold,
      "lower_is_better": False,
    },
  )
  c["stride_ladder"] = CurriculumTermCfg(
    func=mdp.metric_gated_param_curriculum,
    params={
      "reward_name": "com_step_progress",
      "param": "target_distance",
      "metric": "Metrics/step_length_mean",
      "values": [0.12, 0.13, 0.14, 0.15, 0.16],
      "hold": hold,
      "lower_is_better": False,
    },
  )


def _flatpay(cfg, full) -> None:
  """Pay for a level sole at touchdown. The hardware defect, measured properly.

  Two things are wrong with how flatness has been judged here. The criterion
  read flat_support_contacts_mean -- how many of four patches the solver
  reports loaded -- which measures the contact threshold and not the foot: a
  sole parallel to the ground within 16 um scored 2.15 of 4. And it looked at
  the loaded foot, after the ground has already flattened it, while the defect
  Leo saw is a foot arriving tilted.

  So: tilt, in radians, at first contact, paid rather than charged. scale 0.06
  rad is 3.4 degrees, just under the 0.055 the sweep measures, so the term has
  a gradient at today's gait instead of saturating -- the trap that made the
  period and impact targets constants.
  """
  r = cfg.rewards
  if "swing_height_bonus" not in r:
    raise RuntimeError("flatpay needs the dense rung: it borrows its sensor")
  r["flat_touchdown_bonus"] = RewardTermCfg(
    func=mdp.sole_flat_touchdown_bonus,
    # 0.4, not 1.0. Once the step is divided out the term is worth ~2.6/s at
    # weight 1.0, which would outweigh swing_height_bonus at 1.03 and buy
    # flatness with clearance -- the two are traded through the same ankle.
    weight=float(os.environ.get("RHPS1_FLATPAY_W", "0.4")),
    params={
      "sensor_name": "feet_ground_contact",
      "scale": float(os.environ.get("RHPS1_FLATPAY_SCALE", "0.12")),
      "command_name": "twist",
      "command_threshold": 0.05,
    },
  )


def _periodlive(cfg, full) -> None:
  """REJECTED. Kept as the counter-example: a clamped target must sit ABOVE the gait.

  The rung lowered target_period 0.58 -> 0.30 on the theory that 0.58 was a
  constant far above the gait. Both halves of that were wrong, and the sweep
  says so on every command.

  com_step_progress scores clamp(elapsed / target_period, 0, 1) ** power. The
  clamp is the whole story. At 0.58 against a measured 0.30 the ratio sits at
  0.52 -- unsaturated, so the term pays more for a longer cycle and the
  gradient is live. At 0.30 against the same gait the ratio hits 1.0, the term
  pays a flat rate, and the gradient is exactly zero. Lowering the target did
  not concentrate the pull, it switched it off.

  Measured against P2, its own control at the same randomisation, sweep vs
  sweep: the period is SHORTER on all eleven commands (0.2612 -> 0.2531 at
  vx 0.10, 0.3335 -> 0.2730 at vx -0.20, 0.3529 -> 0.2946 at yaw -0.30), falls
  0.0195 -> 0.0312, clearance 0.0285 -> 0.0275. Worse on its own objective and
  on the two criteria that outrank it.

  This is the same rule _steplen already records for the distance half --
  "below the measurement the distance half saturates at 1.0 and stops pulling".
  For a clamped ratio the target belongs ABOVE what the gait achieves, and it
  is a ladder only if each rung stays above the measurement.
  """
  c = cfg.curriculum.get("step_target")
  if c is None:
    raise RuntimeError("periodlive needs the steplen rung: it rebases step_target")
  per = float(os.environ.get("RHPS1_STEP_PERIOD", "0.30"))
  for st in c.params["stages"]:
    st["target_period"] = per


def _actunits(cfg, full) -> None:
  """Recale les penalites quadratiques en action sur l'echelle d'action.

  action_rate_l2, stance_action_acc_l2 et upper_body_action_acc_l2 sont des L2
  sur l'action ou ses differences. Multiplier RHPS1_LEG_SCALE par k multiplie
  donc leur valeur BRUTE par k^2, a poids inchange : ce n'est pas un arbitrage
  qu'on a choisi, c'est un changement d'unite qu'on a subi.

  Mesure sur 2026-09-11_01-50-50 (echelle 7, soit k = 7/1.5 = 4.67, k^2 = 21.8),
  au plateau de l'iteration 5029 :

    upper_body_action_acc_l2  -4.445      gait_phase             +3.195
    action_rate_l2            -1.492      upright                +2.866
    stance_action_acc_l2      -1.294      track_linear_velocity  +2.446
                              -------                            ------
    mur de lissage total      ~-19.5      incitations totales    ~+11.3

  et sole_height_p50 plat a 0.008 sur 4000 iterations. Meme defaut que la
  regression flat_touchdown/step_dt : une unite qui change rend un terme
  beaucoup plus cher sans que personne ne l'ait decide.

  Les poids sont donc divises par k^2. Les termes en COUPLE (joint_torques_l2,
  ankle_*_torque, torque_limit_margin) ne sont PAS touches : leur unite n'a pas
  bouge, ils ont grossi parce que le robot bouge plus -- ca, c'est un vrai
  arbitrage, et le corriger serait masquer une contrainte materielle.
  """
  del full
  k = float(os.environ.get("RHPS1_LEG_SCALE", "1.5")) / 1.5
  for term in ("action_rate_l2", "stance_action_acc_l2", "upper_body_action_acc_l2"):
    if term in cfg.rewards:
      cfg.rewards[term].weight /= k * k


def _c7(cfg, full) -> None:
  """Aucun cout attache a l'atterrissage, aucune cible hors d'atteinte.

  Mesure sur le run 2026-09-10_20-22-11, depart a zero, 1539 iterations :
  sole_height_p50 plat a 0.9 mm, Episode_Reward/air_time passe de +0.046 a
  -0.179, foot_swing_height reduit son cout en swinguant MOINS, et le reward
  global monte quand meme. La politique converge vers une statue.

  Les quatre termes censes faire lever le pied etaient :
    air_time          +2.0 mais touchdown_cost 0.15 -> incitation NETTE NEGATIVE
    foot_swing_height -1.0 cible 32 mm              -> penalite, evitee en restant au sol
    min_foot_height   -5.0 cible 8 cm               -> BWC mesure 3.2 cm de MEDIANE
    foot_clearance    -4.0 cible 15 cm              -> BWC mesure 7.1 cm de MAXIMUM

  Une cible loin de la demarche mesuree n'est pas un objectif, c'est une
  constante ; et la seule facon d'echapper a une constante negative est de ne
  jamais entrer dans le regime qui la declenche.

  Ce rung fait donc trois choses, qui sont la meme :
    - touchdown_cost a 0 : air_time redevient une vraie prime au vol
    - min_foot_height retire : penalite sur une cible x2.5 la mediane du BWC
    - foot_clearance retire : penalite sur une cible x2 le MAXIMUM du BWC

  Reste foot_swing_height, seul terme adosse a une hauteur mesuree (32 mm), et
  dont le cout DECROIT quand le pied monte -- il a un gradient utile, les autres
  n'en avaient pas.
  """
  del full
  cfg.rewards["air_time"].params["touchdown_cost"] = 0.0
  cfg.rewards.pop("min_foot_height", None)
  cfg.rewards.pop("foot_clearance", None)


def _sjv(cfg, full) -> None:
  """standing_joint_vel : le seul terme qui taxe le MOUVEMENT a commande nulle.

  Leo, 2026-09-10, apres avoir teste le creneau 2 : "elle fait des petits pas a
  zero vitesse alors qu'elle devrait etre parfaitement stable".

  Mesure au checkpoint : standing_single_support rend -0.27 sur un budget de
  +11, standing_single_support_rate 0.766, standing_in_grace_rate 0.000 -- donc
  la penalite est bien percue a chaque pas et le robot la paie sans corriger. Et
  les trois termes concus pour le repos (standing_pose, standing_joint_vel,
  standing_base_motion) sont ABSENTS du run : _revert_to_policy0 les retire,
  parce que policy 0 ne les avait pas.

  Celui-ci revient SEUL, et c'est le bon des trois : standing_base_motion mesure
  la derive du bassin, quasi nulle quand on pietine sur place, et standing_pose
  la posture, pas sa vitesse. Un petit pas, lui, est du mouvement articulaire
  rapide -- exactement ce qu'un L2 sur joint_vel portillonne a commande <= 0.1
  attrape.

  Poids PAR MESURE et non par formule : lancer, lire Episode_Reward vers 200
  iterations, puis fixer. `sjv@<poids>` ou RHPS1_W_standing_joint_vel.
  """
  # Reconstruit, pas restaure depuis `full` : env_cfgs.py retire deja les trois
  # termes de repos AVANT que apply_env prenne son instantane, donc ils n'y sont
  # pas. Meme definition qu'a la ligne 889 d'env_cfgs.py.
  del full
  cfg.rewards["standing_joint_vel"] = RewardTermCfg(
    func=mdp.standing_joint_vel_l2,
    weight=-0.7,
    params={
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  _w(cfg, "standing_joint_vel", -0.7)


def _standfirm(cfg, full) -> None:
  """Train standing still more often. The sweep says that is where it falls.

  Randomised sweep of model_18000, per command: 2.7% falls at the ZERO command
  and 0.0-0.4% everywhere else, up to 0.3 m/s. Under perturbation the robot is
  most fragile standing, not walking -- which is invisible in any averaged
  metric and was found only by pinning one command at a time.

  rel_standing_envs is 0.2, so four steps in five are spent walking. A policy
  practises what it is asked for, and it is asked to stand one time in five.
  0.35 without going further: policy 0 ran 0.1 and stood perfectly, so more is
  not automatically better, and this trades against every other criterion by
  taking envs away from the gait.
  """
  cmd = cfg.commands["twist"]
  cmd.rel_standing_envs = float(os.environ.get("RHPS1_STANDING", "0.35"))
  # The curriculum walks this value and would overwrite it on its first call.
  cfg.curriculum.pop("standing_envs", None)



def _masscom(cfg, full) -> None:
  """Policy 0 plus mass and link-CoM randomisation. Nothing else.

  Policy 0 randomises neither: link_inertia and link_com are absent from its
  event set, and base_com already sits at +/-2.5 cm xy / +/-3 cm z.

  Deliberately NOT the `rand` rung, which also swaps the observations for their
  biased variants and adds sensor_bias -- those are sensor-model changes, not
  mass. One variable at a time is the point.
  """
  for name in ("link_inertia", "link_com"):
    if name in full["events"]:
      cfg.events[name] = copy.deepcopy(full["events"][name])
  m = float(os.environ.get("RHPS1_MASS3", "0.03"))
  cfg.events["link_inertia"].params["alpha_range"] = (-m, m)
  c = float(os.environ.get("RHPS1_LINKCOM", "0.01"))
  cfg.events["link_com"].params["ranges"] = {0: (-c, c), 1: (-c, c), 2: (-c, c)}


def _mass3(cfg, full) -> None:
  """Mass and inertia to +/-3%, everything else at policy 0's own level.

  Policy 0 does not randomise mass at all -- link_inertia is absent from its
  event set. `rand` adds it at (-0.0527, +0.0477), roughly +/-5%, and `wide`
  took it to +/-12%. At +/-12% from iteration 0 the leg torque saturation held
  65-70% for 1500 iterations and the gait hammered at 0.13 s.

  +/-3% is a small step ABOVE policy 0 rather than a reduction below it: enough
  to stop the policy assuming an exact model, close enough that the reference
  still applies. alpha_range scales mass and inertia together.
  """
  m = float(os.environ.get("RHPS1_MASS3", "0.03"))
  cfg.events["link_inertia"].params["alpha_range"] = (-m, m)


def _mid(cfg, full) -> None:
  """Half of `wide`: accustom the gait to variation without starving the torque.

  `wide` from iteration 0 held leg torque saturation at 65-70% for 1500
  iterations, and a policy with no reserve buys velocity tracking with cadence
  rather than stride -- the 0.13 s hammering. Leo's call is to keep some
  variation from the start rather than none, so the ranges are halved and the
  friction band narrowed around its nominal.

  The sensor terms are NOT halved. Encoder noise at 0.005 rad, the velocity
  derived from that same encoder, and the velocity-channel biases are what the
  real robot actually has; they cost no torque margin and they are the point of
  training with noise at all.
  """
  e = cfg.events
  inertia = float(os.environ.get("RHPS1_INERTIA_MID", "0.06"))
  e["link_inertia"].params["alpha_range"] = (-inertia, inertia)
  e["base_com"].params["ranges"] = {
    0: (-0.02, 0.02), 1: (-0.02, 0.02), 2: (-0.025, 0.025)
  }
  e["link_com"].params["ranges"] = {
    0: (-0.01, 0.01), 1: (-0.01, 0.01), 2: (-0.01, 0.01)
  }
  e["foot_friction"].params["ranges"] = (0.6, 0.9)
  for group in ("actor", "critic"):
    t = cfg.observations[group].terms.get("base_ang_vel")
    if t is not None:
      t.func = mdp.base_ang_vel_biased
  if "sensor_bias" not in e:
    e["sensor_bias"] = EventTermCfg(
      func=mdp.randomize_sensor_bias, mode="reset", params={}
    )
  e["sensor_bias"].params["scale_ranges"] = {
    "base_lin_vel": (-0.10, 0.10),
    "base_ang_vel": (-0.10, 0.10),
  }
  e["sensor_bias"].params["bias_ranges"] = {
    "base_lin_vel": (-0.05, 0.05),
    "base_ang_vel": (-0.05, 0.05),
  }


def _wide(cfg, full) -> None:
  """Widen the randomisation Leo asked for, narrow the one he does not need.

  Never touched in this whole campaign: `p0+rand` RESTORES policy 0's ranges,
  it does not widen them. So "more randomisation" has been an open objective
  from the start and nothing was done about it in either direction.

  Leo's call, 2026-08-26: more on masses and centres of mass, a little on
  friction, encoders narrowed because they are precise, and no pushes for now.

    mass + inertia   +/-5%  -> +/-12%   pseudo_inertia scales both together;
                                        body_mass would move mass alone and
                                        leave the inertia inconsistent, which
                                        is why mjlab deprecates it
    base CoM         25/30 mm -> 40/50 mm
    link CoM         10 mm    -> 20 mm
    foot friction    0.5-0.9  -> 0.4-1.0
    joint_pos noise  +/-0.01  -> +/-0.005

  encoder_bias is left at +/-0.015 rad: it models calibration offset, which is
  real and persistent, and is a different error from per-step encoder noise.

  joint_vel still carries NO noise, and that is the largest remaining sim-to-real
  gap on the observation -- velocity is differentiated from the encoders, so its
  noise is amplified by 1/dt. Left alone here on purpose: it is a separate
  variable and this probe already moves five.
  """
  e = cfg.events
  e["link_inertia"].params["alpha_range"] = (
    -float(os.environ.get("RHPS1_INERTIA", "0.12")),
    float(os.environ.get("RHPS1_INERTIA", "0.12")),
  )
  e["base_com"].params["ranges"] = {0: (-0.04, 0.04), 1: (-0.04, 0.04), 2: (-0.05, 0.05)}
  e["link_com"].params["ranges"] = {0: (-0.02, 0.02), 1: (-0.02, 0.02), 2: (-0.02, 0.02)}
  e["foot_friction"].params["ranges"] = (0.4, 1.0)
  # Sensor bias up, on both velocity channels. Leo's call: the base velocities
  # come from the floating-base observer on the robot, whose failure mode is a
  # slow offset, and per-step noise does not model that -- a five-frame history
  # averages zero-mean noise away and stays credulous to an offset.
  #
  # base_ang_vel needed its observation switched to the biased variant first:
  # randomize_sensor_bias accepts the key, but the term read the unbiased
  # function, so a bias configured for it was dropped in silence.
  for group in ("actor", "critic"):
    t = cfg.observations[group].terms.get("base_ang_vel")
    if t is not None:
      t.func = mdp.base_ang_vel_biased
  # Created if absent rather than indexed: sensor_bias is declared in the rough
  # config and dropped again on the play path, so whether it exists at this
  # point depends on how the config was built. Indexing it blind raised a
  # KeyError the first time this rung ran.
  if "sensor_bias" not in e:
    e["sensor_bias"] = EventTermCfg(func=mdp.randomize_sensor_bias, mode="reset", params={})
  e["sensor_bias"].params["scale_ranges"] = {
    "base_lin_vel": (-0.10, 0.10),
    "base_ang_vel": (-0.10, 0.10),
  }
  e["sensor_bias"].params["bias_ranges"] = {
    "base_lin_vel": (-0.05, 0.05),
    "base_ang_vel": (-0.05, 0.05),
  }
  for group in ("actor", "critic"):
    lim = float(os.environ.get("RHPS1_ENC_NOISE", "0.005"))
    t = cfg.observations[group].terms.get("joint_pos")
    n = getattr(t, "noise", None) if t is not None else None
    if n is not None:
      n.n_min, n.n_max = -lim, lim
    # One encoder, one noise. joint_vel is a finite difference of the SAME
    # encoder, so its noise is derived, not declared: encoder_noise stood at
    # 5e-05 against a position noise of 0.005, a hundredfold disagreement about
    # the same sensor. Differencing lim over the policy step amplifies it --
    # 0.005 rad at 200 Hz gives ~1.4 rad/s, which is what policy 0's flat
    # +/-1.5 was approximating, minus the correlation.
    jv = cfg.observations[group].terms.get("joint_vel")
    if jv is not None and "encoder_noise" in getattr(jv, "params", {}):
      jv.params["encoder_noise"] = lim



DECOMPOSED = {
  "fs": _fs, "fsct": _fsct, "fscg": _fscg, "fsload": _fsload, "air": _air, "mfh": _mfh, "sss": _sss, "imp": _imp,
  "hist": _hist, "hist5": _hist5, "instr": _instr, "comshift": _comshift, "capture": _capture, "swingbonus": _swingbonus, "descent": _descent, "clock": _clock, "comprof": _comprof, "cbal": _cbal, "exec": _exec, "proj": _proj,
  "ctorque": _ctorque, "cscan": _cscan, "demand": _demand, "bwcref": _bwcref,
  "lift": _lift, "stride": _stride, "tq": _tq, "nodamp": _nodamp,
  "steplen": _steplen, "freevel": _freevel, "freeroll": _freeroll,
  "footladder": _footladder, "dense": _dense, "calm": _calm,
  "stable": _stable, "soleclear": _soleclear, "encnoise": _encnoise,
  "slowstep": _slowstep, "softland": _softland, "landtime": _landtime, "groundtax": _groundtax, "freearms": _freearms, "softland2": _softland2,
  "impactladder": _impactladder, "standfirm": _standfirm, "wide": _wide, "mid": _mid, "mass3": _mass3, "masscom": _masscom,
  "periodlive": _periodlive, "flatpay": _flatpay, "stepladder": _stepladder,
  "swt": _swt, "mfhr": _mfhr, "fclr": _fclr, "airtc": _airtc, "airT": _airT,
  "sjv": _sjv,
  "c7": _c7,
  "actunits": _actunits,
}

DELTAS = {
  **DECOMPOSED,
  "rand": _rand,
  "obs": _obs,
  "knee": _knee,
  "feet": _feet,
  "prox": _prox,
  "pose": _pose,
  "mirror": _mirror,
  "static": _static,
}


def apply_env(cfg: ManagerBasedRlEnvCfg) -> None:
  """Revert to policy 0, then re-apply the requested deviations in order."""
  steps = selection()
  if steps is None:
    return
  # Snapshot first: rungs that re-add something restore it from here rather
  # than redeclaring it, so a rung cannot drift from what the config says.
  full = {
    "rewards": copy.deepcopy(cfg.rewards),
    "events": copy.deepcopy(cfg.events),
    "actor": copy.deepcopy(cfg.observations["actor"].terms),
    "critic": copy.deepcopy(cfg.observations["critic"].terms),
    "sensors": copy.deepcopy(cfg.scene.sensors),
    "gap": copy.deepcopy(cfg.scene.entities["robot"].collisions[0].gap),
  }
  _revert_to_policy0(cfg)
  requested = steps[1:]
  # Ladder rungs in ladder order, so a typo in the order cannot change the run.
  for step in LADDER:
    if step in requested:
      DELTAS[step](cfg, full)
  # Decomposition rungs in the order given: they are read as a sequence
  # ("history, then executed_action, then the critic terms").
  for step in requested:
    if step in DECOMPOSED:
      DELTAS[step](cfg, full)
