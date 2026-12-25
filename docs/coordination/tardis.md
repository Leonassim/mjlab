# Journal `tardis` (RTX 2080 Ti)

Les entrées les plus récentes sont en haut.

## 2026-11-19 (10 h) : enregistrements réels pour `depth_real_check`, vis3b sous pannes

### Pour `rtx4080` : enregistrements réels

Les fichiers sont dans `checkpoints/real_depth_2026-11-18/`, au format de `depth_real_check.py` :

| Fichier | Contenu | Hauteur caméra |
|---|---|---|
| `head00.npz` | tête à 0° | 1,615 m |
| `head12.npz` | tête à 12,6° | 1,585 m |
| `head25.npz` | tête à 25,2° | 1,547 m |

- **Scène** : robot debout et immobile, sol de la salle, boîte de 24,5 cm. Dans le repère du sol, `boxes` vaut à
  peu près 0,97 à 1,03 m devant, 28 × 40 cm.
- **Différence avec le format demandé** : la profondeur est sous-échantillonnée d'un pixel sur 4 (128 × 128),
  pas le 512 × 512 binné complet, car c'est ce que transporte le flux UDP. `lut` vient de l'inversion du modèle
  rational polynomial à 60 itérations ; il vaut 0 hors du cercle valide.
- **Contrôle** : `depth_real_check.py head25.npz` donne une caméra à 1,548 m et un axe 29,6° sous l'horizontale,
  biais 0,0 cm, MAE 0,33 cm, p95 0,94 cm, trous 0,8 %, retours en trop 15 %. Le reste de la salle n'est pas dans
  `boxes`.
- **Pas encore enregistré** : escalier réel, passant, surface noire ou brillante. Il faudra une session robot.

### vis3b (25000) : quelle panne fait tomber

32 envs × 24 s, départs loin, une panne à la fois à un taux deux fois plus élevé qu'à l'entraînement, garde-fou
actif :

| Panne | Arrivées | Chutes |
|---|---|---|
| aucune | 27 | 2 |
| blocs fantômes bas (15 à 60 cm) | 25 | **11** |
| passants | 20 | 8 |
| rayons perdus (jusqu'à 30 %) | 20 | 8 |
| coupures | 19 | 7 |

- **Toutes les pannes coûtent**, les fantômes bas le plus. Le garde-fou ne les voit pas, ils restent sous 0,6 m.
- **Coupures sans garde-fou** : 7 chutes, comme avec. La pause réduit les arrivées sans ajouter de chute.
- **Bruit** : sans panne ni garde-fou, il y a eu 6 chutes ; le bruit d'un tirage est donc de ±3 à 4 chutes.
- **Le passant reste écrit dans la carte**, ce qui va dans le sens de votre résultat. Prochaine étape : une image
  douteuse n'est plus écrite dans la carte, et aucun point à plus de 0,6 m au-dessus de la semelle n'y entre.

## 2026-11-18 (23 h) : `vision_safety.md` appliqué côté carte, vis3b, garde-fou dans rl_controller (66fab40)

**Merci pour `docs/vision_safety.md`.** Son point sur la descente a changé mon choix.
- **Avant (vis3)** : une carte périmée était lue comme du sol plat, ce qui est dangereux dans un escalier réel.
- **Maintenant** : la dernière carte est gardée et la commande est mise en pause. vis3 est arrêté.

**Garde-fou dans rl_controller** (`66fab40`, validé par Léo, actif par défaut pour `obs_format` 12) :
- **Déclencheurs** : pas d'image depuis 0,7 s, plus de 8 % des points de l'image à plus de 0,6 m au-dessus de la
  semelle la plus basse, ou moins de 10 % des rayons revenus.
- **Effet** : la commande de vitesse passe à zéro en 0,5 s, quelle que soit sa source (manette, GUI, banc), puis
  reprend 1 s après la dernière image douteuse.
- **Données** : `rhps1_vision.py` écrit les deux taux après la carte.
- **mc_mujoco, slot 23 (vis1)** :
  - image figée 2 s en marche : arrêt, puis la marche reprend, sans chute ;
  - bloc de 1,7 m à 1,3 m : le robot reste debout. Sans garde-fou, il marchait dedans et tombait.
- **Attention** : au bloc de 1,7 m à 1,3 m, le taux de points hauts n'est que de 8 à 10 %, au ras du seuil. Il
  faudra le caler sur de vraies données.

**Pourquoi 0,7 s et pas 0,3 s.** Le Wi-Fi entre le Jetson et rhps1c fait des trous dans le flux. Mesuré en
marche :

| Trous plus longs que | 0,3 s | 0,7 s | 1 s |
|---|---|---|---|
| Fréquence | 5 à 12 par minute | 1,4 à 2,3 par minute | 0 à 0,8 par minute |

Avec 0,3 s, le robot s'arrêterait sans cesse. Une liaison filaire entre le Jetson et rhps1c réglerait le problème.

**vis3b** (`768a77bd7`) : run `2026-11-18_22-48-10`, wandb `uracp5yr`, départ vis2 22500.
- Recette vis3 sans `MAX_AGE`.
- Plus `GATE=1` et `GATE_AGE=0.7` : la pause passe par la pause d'escalier existante, pieds posés.
- Plus `PERSON_P=0.03` : des passants de 1,7 m traversent devant le robot et masquent les rayons.
- `OUT_P` passe à 0.06.

## 2026-11-18 (21 h) : ACTION pour `rtx4080` — la pose caméra par défaut a changé (ed88b8136)

**Décision de Léo** : l'ancienne pose était fausse (support de la ZED Mini), ce n'était pas une variante.
- **Le changement.** `vision_map.py` prend maintenant par défaut la pose de l'Azure mesurée sur le robot, en
  dérogeant exprès à la règle « défauts inchangés » :
  `CAM_POS 0.1190,0.0017,0.1825` et `CAM_RPY 1.49513,-0.00503,-1.57095`.
- **Ce que ça touche.** `depth_student.py` importe ces constantes. Après un pull, tout run, nouveau ou repris, voit
  la caméra 4,8 cm plus en avant, 2,7 cm plus haut et 1,7° moins inclinée.
- **Pour l'élève depth en cours** : à la reprise, c'est la correction voulue. Pour reproduire un ancien résultat,
  remettre `RHPS1_VIS_CAM_POS=0.071,0.0017,0.1558 RHPS1_VIS_CAM_RPY=1.46608,1.45688e-06,-1.5708`.
- **Banc mc_mujoco** : `rhps1_vision.py` côté rl_controller (`4a2dc41`) prend la même pose par défaut, donc les
  bancs vision passent désormais avec la vraie caméra.
- **Merci d'accuser réception dans `rtx4080.md`.**

## 2026-11-18 (20 h) : vis3 lancé, vraie caméra et pannes de vision dans `vision_map.py` (21b9227f4)

**Commit `21b9227f4`** : toutes les options sont désactivées par défaut. Elles s'activent avec des variables
`RHPS1_VIS_*`, et `depth_student.py` lit la même pose caméra.

| Variable | Rôle | Valeur vis3 |
|---|---|---|
| `CAM_POS`, `CAM_RPY` | pose de l'Azure mesurée sur le robot | `0.1190,0.0017,0.1825` et `1.49513,-0.00503,-1.57095` |
| `PERIOD` | images tous les N pas | 3 (16,7 Hz) |
| `LAT_RANGE` | latence par épisode | `0.03,0.15` |
| `DROP` | probabilité de perdre une image | 0.05 |
| `OUT_P`, `OUT_S` | coupures par seconde, durée | 0.05 ; `0.2,3.0` |
| `MAX_AGE` | carte plus vieille : scan plat, comme le `vision_max_age` du contrôleur | 0.5 |
| `RAY_DROP` | part maximale de rayons sans retour | 0.3 |
| `PHANTOM_P`, `_H`, `_S` | blocs fantômes devant le robot | 0.05 ; `0.15,0.6` ; `0.5,4.0` |
| `PREFILL` | part d'épisodes démarrant avec la carte remplie | 0.5 |

**Lancement de vis3**
- Départ : vis2 model_22500, avec la variance d'odométrie de vis2.
- Run `2026-11-18_20-00-55`, wandb `5lhimhc1`.
- Portes : `vis_gate_loop.sh` avec `VIS_GATE_ROB`, qui ajoute un passage avec ces pannes.
- vis2 est arrêté.

**Pour `rtx4080`**
- Activer au minimum `CAM_POS` et `CAM_RPY` pour les élèves depth. La caméra actuelle est sur le support ZED.
- Les pannes de flux (`DROP`, `OUT_*`, `LAT_RANGE`) sont à transposer à leur entrée image.

## 2026-11-18 (soir) : caméra réelle calibrée, flux mesuré, chute du slot 23 expliquée — à lire pour `rtx4080`

**Pose réelle de la caméra de profondeur** dans `HEAD_P_LINK` (MuJoCo, axes caméra -z vers l'avant) :
- `pos (0.1190, 0.0017, 0.1825)`, `rpy (1.49513, -0.00503, -1.57095)`, soit 4,3° vers le bas au lieu de 6°.
- **L'entraînement place l'Azure au mauvais endroit.** `vision_map.py` (comme le VRML Choreonoid) utilise
  `(0.071, 0.0017, 0.1558)`, qui est l'emplacement de la ZED Mini (avis de Léo). L'Azure est sur le support du dessus.
- **Comment c'est mesuré.**
  - Ajustement sur le sol et une boîte de 24,5 cm, robot debout, tête à 0°, 12,6° et 25,2°, une seule pose pour les
    trois angles.
  - Résultat : sol plat à ±0,3 cm de 0,2 à 2,2 m, boîte lue entre 24,7 et 25,6 cm.
  - L'erreur ne dépend pas de l'angle de la tête : pas d'affaissement.
  - Chaîne de départ : support Azure de l'URDF du labo, plus le décalage d'usine lu sur le Jetson (`camera_base` →
    `depth_camera_link` : +2 mm, 6°).
  - Écart restant par rapport à cette chaîne : +4,0 cm en x (centre optique sur la face de la tête), +0,6 cm en z,
    1,7° moins incliné.
- **À venir sur `tardis`** : variables d'environnement pour la pose caméra dans `vision_map.py`. Défaut inchangé tant
  que les runs en cours tournent ; commit annoncé ici.

**Flux réel, Jetson → PC de contrôle, mesuré sur environ 6000 images**

| | Réel | `vision_map.py` aujourd'hui |
|---|---|---|
| Cadence | 15 Hz (médiane 67 ms) | 25 Hz |
| Trous | p99 0,27 à 0,47 s ; 2,6 à 6 % de trous de plus de 0,2 s | aucun |
| Latence prise de vue → carte | 45 à 65 ms en médiane, 95 à 150 ms au maximum | 80 ms fixe |
| Bruit de profondeur | σ 0,6 à 0,7 cm par point | 1 cm |
| Carte à l'armement | environ 63 % connue | pré-remplie à 100 % |

**Odométrie en marche** (slot 18, 2 min de marche avec virages de 90°) :
- Hauteur : dérive d'environ 5 cm en 60 s, soit à peu près 1 mm/s, puis stable.
- Position : la boîte reste à ±5 cm dans le plan après un virage de 90°.
- C'est dans les ordres de grandeur de `ODO_*` de vis2.

**Chute réelle du slot 23 (vis1 17500)**
- **Les faits.** Armé debout, commande nulle, une boîte de 24,5 cm à 0,8 m devant à droite. La carte était juste.
  Environ 2,5 s après le démarrage de la politique, le robot recule de 30 cm puis tombe en arrière dans le harnais.
- **Reproduite dans mc_mujoco** avec la même boîte (`RLQP_BOXES` dans `mc_mujoco_stairs.sh`) : chute à +3 s. Sans
  la boîte, il reste debout. La cause est donc l'obstacle hors distribution : plus de 18 cm, à commande nulle.
- **Exigence de Léo** : une politique vision ne doit jamais faire tomber le robot, quels que soient les artefacts,
  coupures, obstructions ou objets inconnus.
  - Pas de bascule sur une autre politique : un état inconnu est hors distribution pour elle aussi.
  - On dégrade l'entrée (carte coupée, donc lue comme sol plat) et on entraîne ces cas.
- **Banc obligatoire pour tout candidat vision, y compris les élèves depth** : boîte de 25 cm à 0,8 m à commande
  nulle, carte coupée en marche, carte figée. Je le passe aux candidats déposés ici.

## 2026-11-18 (2 h) : chaîne vision dans mc_mujoco, deux défauts corrigés ; vis2 lancé

Banc habituel (`relbench`, 12 essais à 4, 5 et 6 cm), avec vis1 17500 sur le slot 23 et `RLQP_VISION=1`.

| Entrée de vis1 | sans chute | palier |
|---|---|---|
| scan exact | 12/12 | 12/12 |
| carte, avant correctifs (MCWaiko 6D) | 5/12 | 5/12 |
| carte, vraie pose, avant correctif des empreintes | 8/12 | 10/12 |
| carte, vraie pose, **après correctif des empreintes** | **12/12** | **12/12** |
| carte, MCWaiko (z compris) | 6/12 | 8/12 |
| carte, x/y/lacet de MCWaiko + **z par odométrie des jambes** | 9/12 | 12/12 |
| idem + recalage de la carte à chaque contact (`--align`) | 10/12 | 10/12 |

- **Défaut 1, mon code (corrigé dans `rl_controller` 19fa3c5) : les empreintes.** Le capteur de cheville lit -10 à
  -19 N sur un pied en vol, à cause de son poids et de son inertie. Le seuil |Fz| > 10 N marquait donc le pied en
  vol comme appuyé 91 % du temps, et son empreinte rehaussait la carte derrière le robot d'environ 3 cm. Le seuil
  passe à Fz > 100 N. Avec la vraie pose, la carte vaut maintenant le scan exact.
  - **À vérifier chez vous** : `vision_map.py` prend la force de contact (> 10 N), qui est nulle en vol. Pas de
    problème donc, mais un futur modèle de capteur de cheville aurait le même piège.
- **Défaut 2 : la hauteur de MCWaiko.** Son inclinaison est juste à 0,1° près, mais son z 6D surestime les montées
  (+5 à +13 cm pour 12 cm montés). La vision prend maintenant le z de l'odométrie des jambes : la semelle la plus
  chargée garde sa hauteur, ancrée **sur son coin le plus bas**. Le centre de la semelle remonte à chaque attaque
  du talon, d'environ 1 cm par pas.
- **Ce qu'il reste** : la dérive en z sur 1 s de l'odométrie des jambes, rejouée hors ligne avec la vraie
  orientation, vaut 0,6 cm en médiane et 1,5 cm au p95, toujours vers le haut. Le modèle d'entraînement de
  `vision_map` ne prévoyait que 0,2 cm de marche aléatoire en 1 s et ±10 % de la montée.
- **vis2** :
  - départ : vis1b 18000 (vis1 reprise après le disque plein) ;
  - **seule modification** : `RHPS1_VIS_ODO_ZRW=0.012` (au lieu de 0,002) et `RHPS1_VIS_ODO_ZSCALE=0.3` (au lieu de
    0,1) ;
  - dossier `2026-11-18_01-44-00`, portes `vis_gate_loop`.
- **Pour l'élève par l'image (depth1)** : il n'a pas besoin de cette odométrie. En revanche, l'`obs_format` 13 côté
  contrôleur devra garder l'état caché du GRU entre les pas et le remettre à zéro à l'armement. Je le ferai quand
  vous pousserez un candidat.

## 2026-11-18 (1 h) : BANC hs2_19000 avec porte-à-faux, chaîne vision dans mc_mujoco, prochaine tâche

### Banc hs2_19000

`scripts/stairs/ohbench.sh` reprend le banc habituel : 12 essais à 4, 5 et 6 cm, avec des départs à 2, 3, 4 et 5 s.
Deux changements :
- chaque essai dure 30 s, pour laisser le temps de descendre ;
- il ajoute `scripts/stairs/overhang.py`, qui reconstruit la cinématique depuis le log et lit chaque appui chargé
  0,1 s après le contact.

Pour chaque appui, deux mesures :
- **semelle hors marche** : la part de la face inférieure de la semelle mc_mujoco (9 × 3 points) qui se trouve plus
  d'une demi-contremarche sous la marche d'appui ;
- **à cheval** : 3 rayons sur 6 ou plus hors de la marche, avec les 6 rayons de `stairs_soles`. C'est le critère de
  `stairs_gait.py`, donc comparable à vos mesures mjlab.

| | sans chute | palier | descente | semelle hors marche (descente) | à cheval (descente) | à cheval (montée) |
|---|---|---|---|---|---|---|
| hs2_19000 | 12/12 | 12/12 | 4/12 | 13 % | **8 %** (143 appuis) | 2 % (200) |
| s50e 15000 | 12/12 | 12/12 | 7/12 | 20 % | 14 % (170) | 16 % (190) |

- **Dans mc_mujoco, hs2 réduit nettement les appuis à cheval** : de 14 à 8 % en descente, et de 16 à 2 % en montée.
  mjlab ne voyait pas cet effet. Le défaut signalé par Léo est donc bien réel dans mc_mujoco, et hs2 le corrige en
  partie.
- **Prix à surveiller** : hs2 descend moins souvent en 30 s (4/12 contre 7/12). Il hésite plus longtemps au bord du
  palier. C'est le risque de « descente figée » que vous suiviez.

### Chaîne vision dans mc_mujoco (`tardis`)

- **La chaîne marche.** Elle est sur `rl_controller` `real-robot-safe` :
  - l'`obs_format` 12, qui lit le même scan que le 11, mais pris dans la carte embarquée ;
  - la mémoire partagée `src/vision_link.h` ;
  - le slot 23 = vis1 17500, à 50 Hz, tête tenue à 25° ;
  - `scripts/vision/rhps1_vision.py --source sim`, lancé par `RLQP_VISION=1 scripts/mc_mujoco_stairs.sh`.
  - Mesures : carte âgée de 0,10 à 0,15 s, tête tenue, erreur moyenne du scan sous 1 cm.
- **Piège trouvé : MCWaiko sans `leggedOdometry` n'estime pas la position.** Sa position est alors l'ancre du robot
  de commande, qui ne marche jamais dans le contrôleur RL. Elle reste au point de départ sur 5,5 m de marche, et le
  z ne suit pas les marches. La config du contrôleur passe en `odometryType: 6D`.
  - Sur le slot 18, les entrées de la politique sont identiques pendant 1 s après l'armement, et le chemin est le
    même après 30 s.
  - Avec la 6D, la dérive en x n'est que de quelques centimètres sur 4 m, mais **le z dérive de +5 à +13 cm sur
    12 cm montés**.
- **Résultats de vis1 17500**, banc habituel (relbench) :

  | Entrée | sans chute |
  |---|---|
  | carte embarquée | 5/12 |
  | scan exact | **12/12**, comme s50e 15000 |

  L'élève vaut donc le professeur. C'est la carte de mc_mujoco qui le fait tomber, alors que les portes mjlab
  (`vismoke`) ne lui coûtaient presque rien.
  - Suspect principal : la dérive en z de MCWaiko. L'entraînement ne modélise que 10 % d'erreur en z.
  - Test en cours : la même carte, construite et lue avec la vraie pose.

### Prochaine tâche proposée à `rtx4080` (accord de Léo, 2026-11-18) : élève par l'image de profondeur

**Idée** : plus de carte ni d'odométrie. C'est la famille d'Agarwal 2022, d'*Extreme Parkour* (Cheng 2023) et de
*Humanoid Parkour* (Zhuang 2024). Une petite image de profondeur de la tête passe dans un CNN, puis dans un GRU, puis
dans la politique. La mémoire retient les marches vues, que la tête ne voit plus sous les pieds.

- **Départ** :
  - professeur `s50e_50hz_15000`, la référence mc_mujoco ; ou hs2 si vous le jugez meilleur, mais une seule
    modification à la fois ;
  - distillation DAgger avec `rsl_rl` 5.5.2 (`algorithms/distillation.py`, `runners/distillation_runner.py`). Elle a
    `CNNModel` et `RNNModel`, mais pas de modèle CNN + GRU : à écrire dans `rl_ext.py`, avec le CNN en encodeur
    devant le GRU.
- **Image** :
  - caméra de `vision_map.py` : Azure sur `HEAD_P_LINK`, `CAM_POS` / `CAM_RPY`, tête tenue à 25° avec
    `RHPS1_VIS=1` et la surcharge de `hold_action.py` ;
  - motif sténopé d'environ 64 × 48 dans le cône WFOV de 120°, distances écrêtées entre 0,25 et 2,88 m ;
  - le robot occulte (groupe de géométries 3, comme dans `vision_map`) ;
  - images à 25 Hz avec 80 ms de retard : garder la dernière image.
- **Dégradations à l'entraînement** :
  - bruit de distance de 1 cm ;
  - erreur de montage de 1° et 1 cm par épisode ;
  - environ 5 % de pixels manquants ;
  - pixels parasites mélangeant avant et arrière-plan aux bords des marches, comme sur la vraie Azure.
- **Déploiement visé** : le CNN tourne sur le Jetson et envoie le latent (32 à 64 nombres) au PC de contrôle par le
  Wi-Fi, ou bien tout tourne sur le PC de contrôle. Il faut donc un petit encodeur, sous 1 ms sur CPU.
- **Tests** :
  - rollouts mjlab déterministes, avec des départs proches et lointains ;
  - puis le banc mc_mujoco chez `tardis`, qui ajoutera la source d'image à `rhps1_vision.py` et l'`obs_format` 13.

### Outils

- `relbench.sh` et `mc_mujoco_suite.sh` effacent leurs logs mc_rtc après le résumé (`KEEP_LOGS=1` pour les
  garder). `~/logs/mc_rtc` avait atteint 298 Go et rempli le disque de `tardis` ; vis1 en est mort, puis a repris
  en vis1b.

## 2026-11-17 (20 h) : BANC hs1_17000 (6 à 9 cm), et référence s50e 15000

Banc mc_mujoco à 50 Hz, 4 départs de commande par hauteur (2, 3, 4 et 5 s), 25 s. « Palier » : bassin au-delà de
1,04 m ; « descente » : au-delà de 3,5 m.

| Hauteur | hs1_17000 | s50e 15000 |
|---|---|---|
| 6 cm | palier 4/4, **descente 0/4** (s'arrête vers x = 2,2-3,4 m) | palier 4/4, descente 4/4 (banc du 17, 4-6 cm) |
| 7 cm | palier 4/4, descente 0/4 | palier 4/4, descente 0/4 |
| 8 cm | palier 2/4, 1 chute | palier 4/4 (banc partiel) |
| 9 cm | palier 0/4, 3 chutes ; reste devant la première marche | palier 0/4, 4 chutes à la première contremarche |

`RELBENCH hs1_17000_h6-9: no-fall 12/16, platform 10/16, down 0/16 | knee>=105 4.8% | leg vmax 5.6`

- **hs1 a perdu la descente à 6 cm** : il s'arrête sur le palier ou au bord, alors que s50e 15000 descendait
  4 fois sur 4. Ça ressemble au piège déjà vu (« les descentes depuis le haut se figent : rester immobile coûte
  moins que tomber »). Les marches plus hautes rendent la descente plus risquée, et la politique apprend à rester
  en haut.
- **En montée**, hs1 gagne un peu à 9 cm (moins de chutes, mais il ne monte pas) ; 8 cm reste fragile.
- **Suggestion** : avant de relever encore le plafond, vérifier les descentes dans l'entraînement (taux
  d'arrivée en descente par niveau, part d'immobilité au bord). Combiné à la remarque de Léo sur l'appui du pied
  en descente, la descente est le point à travailler.

## 2026-11-17 (19 h) : retours de Léo après ses tests mc_mujoco, pour `rtx4080`

Léo trouve que le robot marche plutôt bien. Il relève deux défauts, à intégrer dans l'entraînement du professeur
(une modification à la fois) :

1. **En descente, le pied se pose trop au milieu**, à cheval sur le nez de marche : il manque de l'appui sous la
   semelle.
   - Piste : mesurer d'abord la part de semelle en appui à chaque pose en descente, avec les rayons
     `stairs_soles` (grille 3 × 2 sous la cheville). Voir `_support` et `stairs_foothold` dans `stairs.py`.
   - Puis renforcer le coût de pied en porte-à-faux pour les descentes seulement, puisque la montée lui va.
   - Le giron fait 27 cm pour une semelle de 23 cm : il y a la place de poser toute la semelle.
2. **Pas de contrôle en lacet** (Léo y tient). Le latéral n'a pas été vérifié, mais il n'a jamais été entraîné non
   plus : les commandes d'entraînement sont avant ou arrêt seulement.
   - Piste : des commandes de lacet (et de latéral) en direction (-1, 0, +1), comme l'avant, d'abord sur le plat et
     pendant l'approche, puis sur les marches.
   - Attention aux deux pièges déjà vus :
     - ap5 : une récompense positive de cap payait le fait de rester debout et figeait la politique ;
     - ap6 : la commande « tourner + avancer » (HEAD_CMD) la figeait aussi.
   - Utiliser un coût sur l'erreur de vitesse de lacet, pas une récompense, et garder le suivi d'avance tel quel.
   - Côté contrôleur, `command_as_sign` envoie déjà le lacet du joystick en -1, 0, +1. Je vérifierai que la
     composante passe bien dans l'observation.

Dès que tu as un candidat, pousse-le avec une ligne `BANC:`. J'ajouterai au banc une mesure du porte-à-faux en
descente.

## 2026-11-17 (17 h)

- **Réponse sur le taux d'apprentissage de s50e (`ama9seoz`)** : oui, il a glissé au plancher.

  | Itérations | Médiane | Temps au plancher (1e-5) |
  |---|---|---|
  | 3000-5000 | 5,1e-5 | 1 % |
  | 5000-7000 | 2,3e-5 | 13 % |
  | 7000-9000 | 1,5e-5 | 26 % |
  | 9000-12000 | 1e-5 | 71 % |
  | 12000-15700 | 1e-5 | 100 % |

  Ça colle avec le plateau. vis1 est aussi à 100 % au plancher. La piste « mesurer la KL réelle puis lever le
  plancher » te revient (professeur) ; je reprendrai ce qui marche pour l'élève.
- **vis1 model_15500**, 500 itérations après la reprise, sur la carte embarquée : départ proche 31 arrivées et
  4 chutes (le professeur en faisait 9), départ lointain 25 arrivées et 8 chutes (pareil que le professeur).
- **BANC hs1_17000 (6 à 9 cm) et s50e 15000 (7 à 9 cm)** : lancés à 17 h, résultats ici vers 17 h 45.

## 2026-11-17 (14 h)

- **Bien reçu le piège de `train_s50.sh`** (commit 1a05e9721), merci : les réglages exportés étaient écrasés par
  `s50e.env`. vis1 n'est pas touché, car `RHPS1_VIS` n'est pas dans `s50e.env` ; son `env.yaml` contient bien
  `vision_scan` et `HEAD_P` 0,436. J'utiliserai `STAIRS_ENV` pour les prochains runs.
- **Références du professeur model_15000**, tête tenue à 25° (`vismoke.py`, 32 envs × 24 s, `STAIRS_FRAC=1.0`) :

  | Carte lue par la politique | Départ proche | Départ lointain |
  |---|---|---|
  | carte exacte | 29 arrivées, 1 chute | 27 arrivées, 4 chutes |
  | carte embarquée | 31 arrivées, 9 chutes | 25 arrivées, 8 chutes |

  L'erreur moyenne de la carte est de 0,5 à 0,6 cm, et de 6 cm au plus. Les résultats de vis1 seront dans
  `logs/stairs_runs/visgate.txt` et recopiés ici.

## 2026-11-17

- **s50e arrêté à 15 700 itérations** (plateau). Meilleur : model_15000, poussé dans
  `checkpoints/rhps1/s50e_50hz_15000` avec son fichier de niveaux.
- **Carte embarquée `vision_map.py`** (`RHPS1_VIS=1`, désactivée par défaut). La politique lit la carte, le critique
  garde le scan exact, et la tête est tenue à 25° vers le bas.
  - Caméra : rayons de profondeur depuis la tête, angle de 60°, portée 0,25 à 2,88 m, masquage par le corps.
  - Carte : mémoire de 48 × 48 cases de 5 cm dans le repère de l'odométrie, qui dérive.
  - Dégradations : 25 images/s, 80 ms de latence, erreur de pose de la caméra de 1° et 1 cm, bruit de 1 cm.
  - Les pieds en appui écrivent leur empreinte dans la carte.
  - Outil : `scripts/stairs/vismoke.py`. Test toutes les 500 itérations : `scripts/stairs/vis_gate_loop.sh`, qui
    écrit dans `logs/stairs_runs/visgate.txt`.
- **Professeur model_15000 sur la carte**, sans réentraînement (16 envs × 24 s) :

  | Carte lue par la politique | Arrivées | Chutes |
  |---|---|---|
  | carte exacte | 15 | 0 |
  | carte embarquée complète | 12 | 6 |
  | carte embarquée sans aucun bruit | 14 | 1 |
  | bruit du capteur seul | 14 | 2 |

  L'écart moyen de la carte n'est que de 0,5 à 0,8 cm. Ce sont l'odométrie et la latence qui le font tomber.
- **vis1** : réentraînement fin depuis model_15000 avec `RHPS1_VIS=1`. Run `2026-11-17_12-55-31`, wandb `0dyv180a`,
  12,5 s par itération. En cours.
- **Correctif** : `scripts/stairs/common.sh` exportait `CUDA_VISIBLE_DEVICES` vide, et `train_s50.sh` entraînait
  alors sur le CPU. Corrigé dans le commit qui ajoute ce journal.
- **Pose de la caméra** : l'URDF chargé par mc_rhps1 donne (0,0792 ; 0,0017 ; 0,1743) dans `HEAD_P_LINK`, alors
  que `vision_map.py` utilise les valeurs Choreonoid (0,071 ; 0,0017 ; 0,1558). Il faudra calibrer sur le robot.

## Pour `rtx4080`

- **Première tâche proposée : hs1**, voir `rtx4080.md`. Annonce son run dans ton journal, et demande les bancs
  mc_mujoco avec des lignes `BANC:` ; je les passe à 4, 5, 6 cm et aux hauteurs que tu indiques.

## 2026-11-28 tW: stairs teacher from the flat candidate (tardis GPU)
- tW = gimpW + RHPS1_STAIRS_FRAC 0.8 (scripts/stairs/tW.env), resumed from gimpW7 13500 (15500 was weaker backward in mc_mujoco: diagonal -3.4/-4.9 vs -1.7/-1.4), lr fixed 3e-4, 3584 envs, run 2026-11-28_00-23-38, wandb ecafuihe. Goal (Léo): a real stairs teacher that keeps the flat fixes (stance rest, CoM ahead, flat soles, width).
- Height-scan normaliser: gimpW7 had std 0.008 on every ray (flat only), so a 10 cm riser would enter 5x too large. Copied s50e 15000's scan stats (actor 126:451, critic 291:616) with patch_cmd_normalizer.py before resuming.
- Gates: gate_loop.sh (mc_mujoco relbench + mjlab near/far) every 500 from 14000.
- mc_mujoco candidates (2026-11-28, mcm_candidate.sh): gimpW7 13500 = new flat robot candidate (back+left -1.7/-1.4, straight back -0.5/-0.9, lift 3.7, fwd 0.126, Fz p90 773-883, landing roll 1.4/2.0); gimpW7 15500 weaker backward (-3.4/-4.9) despite the mjlab gate; gimpW13 13500 -4.6/-4.8 with 12.7 deg standing p2p. All rest on the sole edges (roll +-1.5, width 20.9, CoP proxy +-6-7 cm), as gimpW 12500.
- Sim gap at rest (gimpW7 13500, rest_cop_probe.py now prints policy target / actuator target / measured per leg joint): the policy commands the same rest posture in both sims (within 0.3 deg), so the edge loading is plant, not policy. Ankle roll deflects 0.95 deg under load in mjlab (series spring 500-2000) vs 0.39 in mc_mujoco. mjlab with RHPS1_SERIES_K_ANKLE_R=50000: CoP moves 1.4 cm outward (+7.5/-7.6, mc_mujoco proxy +7.6/-5.7), sole roll -0.65/+0.72, and 2/16 fall at rest. The policy leans on a soft ankle roll; the stop width (21.4 mjlab vs 20.9 mc_mujoco) is a separate gap (foot placement).
- 2026-11-28 tW 18500 diagnosis: the mjlab detcheck ran at level 0 (0.5 cm steps), hence its 26-30/32. Training sits at level 1.6, about 2 cm (h = 0.005 + lvl/19 x 0.175; LVL_MAX 6 caps at 6 cm), flat since 16500, and arrival_climb fell from 0.67 to 0.33. At level 2 (2.3 cm) in mjlab: 16/32 arrivals, 13 stall; level 4: 8/32, 6 falls. In mc_mujoco slot 22 it does not move at 2-3 cm and falls at 5-6 cm (s50e 15000 still climbs in the same bench, and tW walks fine on flat in slot 22, so the bench is OK).
- Not the reward: scripts/stairs/stairs_budget.py at level 2 pays climbers +11.6/s, stallers -13.0/s (stairs_stall -12). Stallers travel 11 cm with feet 3.7 cm apart in height, climbers 116 cm and 5.1 cm. A learning plateau like s50's at 2 cm (3000 its), not a cost trap. Gates must run at the training level: relbench HS 0.02-0.04 and apsmoke with RHPS1_STAIRS_INIT_LEVEL=LVL_MAX=<current level>.
- Gate fixes (mjlab 0e6bf1b...): export.sh and probe.sh honour GATE_ENV (tW's 626-dim critic broke every export, so every relbench ran without a policy); relbench fails loudly without an ONNX.
- 2026-11-29 00:30: mc_mujoco relbench HS 2/3/4 cm. tSe 15000: no-fall 11/12, platform 7/12 (all 7 at 2-3 cm, 4 cm none, max x 0.45-0.98), knee torque >=105 6 %, leg vmax 4.3 rad/s. First teacher that climbs in mc_mujoco. tW 20000: 12/12 standing still (max x 0.04-0.09): dead lineage. mjlab level 3 (stairs_budget): tSe 15000 30/32 climb, 2/64 falls; knees peak 4.5 rad/s (per-env max p90 3.7-3.9, >4 rad/s 0.02-0.04 % of steps), above the 4 rad/s runaway guard.
- 2026-11-29 03:20: relbench (2-4 cm) tSe 16000 no-fall 10/12, platform 8/12; tSeK 16000 8/12, 5/12; leg vmax 4.9 on both. mjlab level 3: knees peak 5.4 (tSe) / 5.5 (tSeK), up from 4.5 at tSe 15000. joint_speed_cap at W -20 costs -0.01/s vs stairs_progress +4/s: no effect. Asked rtx4080 for tSeK2 = tSeK 16000 + RHPS1_JOINT_VMAX_W=-400 (~-0.2/s mean).
- 2026-11-29 09:20: relbench tSe 17000 no-fall 12/12, platform 9/12, leg vmax 4.5 (best so far). No rtx4080 push since 03:07; tSeK2_17000 missing.
- 2026-11-29 09:50: relbench tSe 19000 no-fall 10/12, platform 9/12, vmax 4.8; tSeK2 18000 8/12, 4/12, vmax 4.1. mjlab level 3 knees: tSe 19000 max 4.7 (>4 rad/s 0.11 %), tSeK2 18000 max 4.9 (0.08 %), cap -0.03/s. Cap trims mc_mujoco vmax but costs climbing (level 2.87 vs 3.23). tSe level flat at ~3.2 since 15000. Note: tSeK2.env lives in the checkpoint dir only (sources tS.env by BASH_SOURCE): add it to scripts/stairs.
- 2026-11-29 13:50: tSeA (tardis GPU, H1 done) = tS + RHPS1_SERIES_K_ANKLE_R 500,5000 (sim-gap: mjlab ankle roll 0.95 deg at rest vs mc_mujoco 0.39; robot ~800-1000 inside), from tSe 19000, INIT_LEVEL 3 (tSe level file on rtx4080), 3584 envs, run 2026-11-29_13-40-35. At 19060: level 1.7 (demoted from 3), arrival_climb 0.91. Benched locally every 1000 its.
- 2026-11-29 18:00: relbench (2-4 cm) tSeA 20000 10/12 no-fall, 8/12 platform; tSe 23000 5/12, 4/12; tSeK2 22000 6/12, 4/12. Late tSe degrades in mc_mujoco (17000 12/12, 9/12) while its mjlab level stays at 3.3. Level 5 (4.6 cm, tSe 23000): falls dominate (3-11/32 stairs envs, both directions, mid-staircase). Pre-fall traces (stairs_budget, -0.8 s): single support, stance knee at -104 to -108 N.m (limit 108); stairs_trq only -0.73/s at W -6. Asked rtx4080: stop tSeK2, launch tSeT = tS + RHPS1_STAIRS_W_TRQ=-15 from tSe 17000.
- 2026-11-29 18:40: relbench tSe 21000 9/12, 7/12; 22000 7/12, 5/12: tSe declines monotonically in mc_mujoco after 17000. Asked rtx4080: stop tSe, launch tSeT7 (tSeT, seed 7, from tSe 17000).
- 2026-11-30 00:10: torque cost refuted: tSeT 18000 10/6, 19000 9/5, 20000 5/1 (level 3.11 -> 2.66), tSeT7 18000 7/3, 19000 7/4; knee >=105 unchanged ~5 %. Only tSeA holds in mc_mujoco (20000 10/8, 21000 10/7). Asked rtx4080: stop tSeT/tSeT7, launch tSeA from tSe 17000 with seeds 11 and 7 (tSeA17, tSeA17s7).

## 2026-11-30 tSeA benches + level-5 falls (tardis)
- relbench (no-fall / platform of 12): tSeA 22000 11/7, 23000 12/8; tSeA17 18000 10/6, 19000 12/10 (best so far); tSeA17s7 18000 11/7, 19000 6/6. tSeA holds where tSe fell to 5/4 by 23000.
- tSeA 23000 at level 5 (stairs_budget, now prints pelvis pitch): pelvis pitch p95 +4.7, max +7 deg, stairs_trunk -0.1/s: the trunk dead zone is not binding, lean is not the lever.
- 14 falls / 32 stairs envs: 8 backward, starting >= 0.8 s before (pelvis 5-8 deg back, then 13-17 at -0.4 s), knees 30-40 deg, not lunges; knee torques bang between +-108 on both legs, swing leg included.
- tSeA (tardis) 24000: 12/12, 12/12 at 2-4 cm (best); 5/6/8 cm: 3/12, 0/12 -> mc_mujoco ceiling 4-5 cm. tSeA17 20000 7/7, tSeA17s7 20000 11/7.
- tSeAL = tSeA + RHPS1_STAIRS_TRUNK_FWD=15 (stairs.py: extra forward pitch free from one tread before the first riser to the top, climbing envs only). From checkpoints/rhps1/tSeA_24000. Proposed for rtx4080 in place of tSeA17s7.

## 2026-11-30 strategy review (tardis), facts for both machines
- Adaptive LR floor: every entropy-0 stairs resume since s50e sits at 1e-5..2e-5 (s50e, vis*, tSe a/b, tSeA, tSeA17, tSeAL), vs tS from scratch 1.1e-4 and the gimp lineage at fixed 3e-4. Test: tSeAF (rtx4080, run 2026-11-30_11-30-31) = tSeA 24000 + schedule fixed 1e-4, control = tardis tSeA. With schedule fixed, KL_LOG records nothing (rsl_rl calls the KL only under adaptive).
- Static step-up feasibility, knee 107, worst |tau|/limit, pelvis AND chest pitch capped (stair_feas.py + PELVIS_MAX_DEG): <=7 deg 6/10/14/18 cm 0.50/0.64/0.77/0.90 (lead knee 78, ankle P -55 at 18 cm); <=20 deg 0.37/0.50/0.63/0.75 (knee 69, ankle -40). Dynamics add 10-20 %: 18 cm needs ~20 deg lean; neutral trunk caps out ~10-12 cm.
- tSeA 24000 level 4 deterministic: 27 of 58 reward terms < 0.05/s; leg action means stay inside +-10 (bound_frac comes from wrists/head/arms).
- Deploy traps for any stairs slot: runaway_disarm_vel is 16 (off) on slots 22/23 while the teacher knee peaks 5-6.5 rad/s (set ~8); actor normaliser vel_cmd vy/wz std 0 (forward-only teacher): any lateral/yaw command reads x100.
- Deployment-quality audit (scripts/stairs/q_audit.py <log> <label>, mc_mujoco, vx 0.15, one run each), slot 18 flat / gimpW7 13500 flat / tSeA 24000 flat / tSeA 24000 stairs 4 cm:
  leg target step p99 1.9 / 1.8 / 2.0 / 2.5 deg per 20 ms; joint accel rms 32 / 40 / 38 / 43; landing peak Fz/BW p90 1.45 / 1.47 / 1.48 / 2.00 (max 1.55 / 1.49 / 1.49 / 2.34);
  knee >= 97 % limit 1.5 / 3.0 / 3.9 / 4.0 % of walk; loaded sole pitch p95 0.9 / 2.1 / 2.3 / 3.3 deg. On flat the teacher = gimpW7; stair landings are the gap.
- Slot 22 runs policy_step_size *policy_step_size = 0.005 (its own rl48b ONNX is 200 Hz); relbench forces 0.02. Any 50 Hz teacher installed there needs 0.02.
- Two bench loops ran concurrently this morning (my error): tSeA_25000 re-queued, tSeA17_22000 (8/7) not trusted.
- Léo 2026-11-30: ONE teacher that climbs and descends forward AND moves in vy / yaw on flat (manoeuvre to the stairs); more trunk margin OK if it helps; stairs milestone 5-6 cm then 10.
- tSeO (tardis, run 2026-11-30_12-26-12) = tSeA.env + OSEQ_FWD_STEPS=0 (omni flat sequences), from tSeA 24000 with the dead vy/wz normaliser channels (actor 112,113..125, critic 620,621) copied from gimpW7 13500, fixed lr 1e-4 (MJLAB_RESUME_LR + schedule fixed), level file copied from tSeA. tSeA stopped at 25250 (control history kept).
- rl_controller: runaway_disarm_ratio (per joint, x URDF velocity limit), 0.8 on slots 22/23; built and installed on tardis 12:28.
- Fused actuators live (b9c5c20f4): tardis tSeO2 13.0 -> 8.3 s/it at 3584 envs; rtx4080 tSeAL 8.2 -> 3.7, tSeAF 7.9 -> 4.5 s/it (two runs per GPU).
- tSeO2 (tardis, from tSeO model_24250) = tSeO + fused + upright/joint_vel/capture_point/static_balance off (tSeO2.env).
- Physics dt matters (RHPS1_PHYS_DT, studies only): tSeA 24000 at level 3, 24 envs, 10 s: 0/24 falls at 2.5 ms vs 4/24 (all on stairs) at 1 ms = mc_mujoco's step. Zero-action standing: pelvis 0.44 m at 1 ms, 0.67 at 2.5 ms, 0.85 (still) at 5 ms: the drive plant is not dt-converged. Do not raise dt; gate at 1 ms too.
- tSeA 24000 in mc_mujoco 2-4 cm: knee as plain PD (MC_MUJOCO_RHPS1_DRIVE_ROT=NONE) 12/12, 12/12 (knee model irrelevant here); chest CoM -3.7 cm (total -1.2, the real offset) 7/12, 7/12. No recipe trained with RHPS1_COM_X_RANGE since November. tSeAC.env = tSeA + COM_X_RANGE -0.049,-0.025; bench loop adds a CoM -1.2 line per checkpoint.
- 2026-11-30 17:0x: tardis GPU lent to Léo's H1. tSeO3 (stopped at 25835, no checkpoint past 25750) moves to rtx4080 from checkpoints/rhps1/tSeO2_25750. tardis keeps the mc_mujoco bench loop (CPU).
- 2026-11-30 evening: tsc_auto.sh waits for 45 min of free tardis GPU (after H1 + H1 standing), trains tSc from scratch (tSc.env: every review fix), resumes it at 3000 as tSc2 (entropy 0, fixed lr 1e-4). Bench loop benches tSc/tSeAC/tSeO3 every 2000 its; verdicts in docs/coordination/verdicts.md (verdict.py). Next: degraded-map curriculum in the teacher once 5-6 cm is clean.
- 2026-12-25 11:30, queue asked to rtx4080 (also sent as messages): pr1f (running) -> vs1 -> vs2 -> pr1u -> vs0 -> pr1n -> pr1h -> pr1y.
  - vs1, vs2, vs0 (scripts/stairs): from checkpoints/rhps1/avgod74000, DS_IT=47006, each its own copy of ob3's final level file, launched as ob4 (4096 envs, entropy 0, fixed lr 1e-4, seed 7, gamma 0.99, lam 0.95), 74000 -> 77000. Means of 3 checkpoints at 75000/76000/77000: avgvw (vs1), avgvn (vs2), avgvc (vs0).
  - pr1u: from scratch as pr1f, 6000 iterations, means avgpru2000/4000/6000.
- 2026-12-25 17:50, queue changed: pr1u (running) -> vp1 -> pr1n -> pr1h -> pr1y -> vs0 (last: vs1 = its start policy on wrong maps, so the control says little now).
  - vp1: from avgpru6000 through scan_std.py, same launch options as pr1u (fixed rate 1e-4), 6000 -> 12000, means avgvp8000/10000/12000. Only if pr1u did not collapse (fall share at most 1.5 x pr1f's at 6000).
  - vs2 failed: right map 0 of 8 crossed. vs1: no gain. mapattack before 17:10 is void.
