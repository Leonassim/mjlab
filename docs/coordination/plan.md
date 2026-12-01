# Plan teacher escaliers (2026-12-01, à valider par Léo)

## Objectifs et comment chacun est vérifié

Tout se juge dans mc_mujoco : CoM réel, drives et ressorts actifs, politique à 50 Hz.
On ne compare que des runs pris au même nombre d'itérations.

| Objectif | Mesure automatique | Seuil |
|---|---|---|
| Monter et descendre 4 cm | 12 runs, 2-4 cm : sans chute / arrivée plateforme / descente finie | 11 / 10 / 10 sur 12 |
| Monter 5-6 cm | 6 runs | 5/6 sans chute, 5/6 plateforme |
| Monter 10 cm (plus tard) | 6 runs | idem |
| Robuste à une carte fausse | 4 runs à 4 cm, escalier déclaré décalé de ±3 cm en x | 3/4 plateforme |
| Toutes directions + arrêt | 1 run sur le plat : séquence latéral ±, lacet ±, arrière, puis arrêt | ratio ≥ 0,6 par axe, dérive à l'arrêt ≤ 3 cm |
| Pas de tremblement | Consigne en swing : bande 20-25 Hz (alternance) ; q_audit (4-12 Hz) | alternance rms ≤ 0,15° (slot 18 : 0,09 ; tSeA : 0,37) |
| Pas d'impacts durs | q_audit : pic Fz/BW à l'atterrissage | p90 ≤ 2 BW |
| Pas de couple ou posture bizarre | q_audit : couple ≥ 97 % de la limite, plages articulaires, dérive buste/tête | couple ≥ 97 % < 5 % du temps |
| Pieds à plat | q_audit : tangage/roulis de la semelle en charge | p95 ≤ 3° |
| Pas de petits pas ni de pas sur place | appuis qui avancent < 3 cm alors qu'on demande d'avancer | ≤ 1 par run |
| Marge à la contremarche | distance pointe-contremarche à chaque appui | médiane ≥ 3 cm |
| Pas de débord à la descente | semelle au-delà du nez de marche | médiane ≤ 3 cm |

Les métriques de qualité sont calculées sur les logs des 12 runs à 4 cm, sans simulation en plus.
Bench complet : environ 23 runs, soit environ 35 min par checkpoint, sur le CPU de tardis.
Un checkpoint sur 2000 itérations, pour chaque run.

## Runs : une base, une déviation par branche

**B0 = tSc.** C'est tSc from scratch avec toutes les corrections du 30/11. Il n'est pas encore validé en escaliers.

**Première décision (B0).** B0 doit atteindre le niveau de tSeAC à 4 cm, CoM réel :
- vers tSc2 15000 → on continue ;
- sinon → on bisecte ses corrections, car tSeAC reste la référence de secours.

**Branches.** Chacune ajoute un seul changement à B0, avec la même graine (7), et se compare à B0 graine 7 :

| Branche | Changement | Où | Départ | Critère de succès |
|---|---|---|---|---|
| J (tScJ) | pénalité d'à-coup de la consigne | rtx4080 | from scratch (en cours) | 20-25 Hz ≤ 0,3°, escaliers pas pires |
| U (tScU) | carte fausse de ±3 cm / ±3° / ±1 cm, acteur seul | tardis, après H1 | checkpoint de B0 graine 7 | bench carte décalée meilleur, marge à la contremarche ≥ 3 cm, nominal pas pire |
| P (tScP) | coût par appui qui n'avance pas sous commande d'avancer ; l'arrêt immobile reste gratuit | prochain slot libre | checkpoint de B0 graine 7 | pas sur place ≤ 1, petits pas avant la marche en baisse, arrêt stable |

- **Durée d'une décision :** au moins 2 checkpoints après la rampe, soit environ 4000 itérations, environ 4-8 h.
- **Fusion :** les gagnants fusionnent dans B1 = B0 + gagnants, avec 2 graines.
- **Suite sur B1, toujours un changement à la fois :**
  1. hauteur 5-6 cm, puis 10 cm ;
  2. vision dégradée : trous, occlusions, retard ;
  3. student.
- **tSc2 de tardis** (graine par défaut, en pause à 3750) : abandonné. C'est un second exemplaire de B0, à relancer seulement si on a besoin d'un contrôle de graine.

## Automatisation

- **Bench :** la boucle passe chaque nouveau checkpoint (tous les 2000 its) de B0, J, U et P dans le bench complet ci-dessus.
- **Verdicts :** `verdict.py` écrit une ligne par checkpoint dans `docs/coordination/verdicts.md` : objectifs, seuils atteints, comparaison avec la paire.
- **Réveil de Claude :** seulement sur un jalon atteint, une régression, une décision de paire prête, ou un run sans nouveau checkpoint depuis 2 h.
- **rtx4080 :** pousse ses checkpoints (`.pt` + `.onnx`) tous les 1000 its dans `checkpoints/rhps1/<run>_<it>/` ; ses éventuelles évaluations oseq vont dans `rtx4080.md`.

## À construire avant de lancer (aucun changement de run avant validation)

1. Script stairs : `RLQP_STAIRS_DX`, l'escalier déclaré au contrôleur décalé par rapport à la scène (bench de la carte fausse).
2. `q_audit` : indice d'alternance de la consigne en swing (bande 20-25 Hz).
3. `mcm_stairs_steps` : pas sur place, marge pointe-contremarche, lacet et décalage latéral en haut.
4. `mcm_omni.py` : rapports par segment de la séquence et dérive à l'arrêt.
5. `benchloop` + `verdict.py` : nouveau bench, nouvelles paires, nouveaux seuils.

Les deux benchs de base, 4 cm nominal et un seul run STEPS, sont remplacés.
