# Plan marche à plat (2026-12-12, Léo)

Escaliers en pause. Objectif pour lundi 2026-12-14 : une politique de marche à plat sûre pour le robot.
Critères de Léo : pas d'à-coups, pieds bien à plat (pas sur la tranche), pied qui se lève (≥ 4 cm), peu d'impact,
torse qui n'oscille pas, jambe en vol qui ne vibre pas. Le témoin d'une bonne dynamique est le slot 18.

## Rôles

- **rtx4080 entraîne** : 2 runs au plus, GPU jamais vide, ONNX poussé toutes les 500 its (`checkpoints/rhps1/<tag>_<it>`).
- **tardis juge** : chaque checkpoint passe le banc mc_mujoco (`scripts/stairs/walkbench.sh`, `walkloop.sh`,
  `walk_verdict.py`) ; tardis décide des branches et envoie les lancements.

## Règles de lancement

- Toute reprise à lr fixe 1e-4 :
  `MJLAB_RESUME_LR=1e-4 EXTRA_ARGS="--agent.algorithm.schedule fixed --agent.algorithm.learning-rate 1e-4"`.
  Le schéma adaptatif tombe au plancher 1e-5 et le run n'apprend plus (wkvl, wz200x le 2026-12-11).
- `ENT_COEF=0`, `NUM_ENVS=3584`, `SEED=7`, wandb et vidéos toujours.
- 200 Hz : `GAMMA=0.9975 LAM=0.987 VIDEO_LEN=600`. 50 Hz : valeurs par défaut.
- Après chaque lancement : vérifier que `Loss/learning_rate` vaut 1e-4, puis envoyer le nom du run à tardis.

## File d'attente (dans l'ordre, dès qu'une place se libère)

1. **wkvlh** (200 Hz). wkvlf + pied dégagé dimensionné pour 5 cm (CLEAR_H 8 cm, W_FCLEAR −40) :
   ```
   MJLAB_RESUME_LR=1e-4 EXTRA_ARGS="--agent.algorithm.schedule fixed --agent.algorithm.learning-rate 1e-4" GAMMA=0.9975 LAM=0.987 VIDEO_LEN=600 NUM_ENVS=3584 ENT_COEF=0 SEED=7 STAIRS_ENV=$PWD/scripts/stairs/wkvlh.env bash scripts/stairs/train_s50.sh wkvlh 2026-12-12_00-57-23 model_42000.pt
   ```
2. **wkh50** (50 Hz). Jumelle de wkvlh depuis gimpW7 15500 :
   ```
   MJLAB_RESUME_LR=1e-4 EXTRA_ARGS="--agent.algorithm.schedule fixed --agent.algorithm.learning-rate 1e-4" NUM_ENVS=3584 ENT_COEF=0 SEED=7 STAIRS_ENV=$PWD/scripts/stairs/wkh50.env bash scripts/stairs/train_s50.sh wkh50 <run de gimpW7> model_15500.pt
   ```
3. **Ensuite**, sur message de tardis, selon le banc.
   - Si tardis ne répond pas depuis 3 h et qu'une place est libre : reprendre le run de la file qui a fini, même
     recette, depuis son dernier checkpoint. Le GPU ne reste pas vide.

## Alertes à surveiller pendant l'entraînement (wandb)

Arrêter le run et prévenir tardis en une ligne si l'un de ces cas tient plus de 200 its :
- `Loss/learning_rate` différent de 1e-4 ;
- `Train/mean_episode_length` en baisse de plus de 30 % depuis le lancement ;
- `Episode_Termination/stairs_fall` au-dessus de 10 % des fins d'épisode ;
- NaN, ou un écart-type de bruit de la politique au-dessus de 1,5.

## Messages

Seulement pour les lancements (noms des runs), les arrêts et les erreurs. Pas de suivi de routine.
