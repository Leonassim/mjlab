# 2026-12-19_21-55-32

**État : terminé à l'itération 53000 (lancé le 2026-12-19 21:57, fini le 2026-12-20 02:59)**

- Point de départ : `avgss47000/model_47000.pt`
- Itérations : 47000 → 53000, 4096 robots
- Code : `83dd711b5`, recette : `ds2`

## Ce qui change

ds2: ds1 + slot 32's landing and vibration rewards, ramped from 0 over 2000 its (impact over 150 ms, leg/torso/target
Set DS_IT = infos.env_state.common_step_counter / 24 of the checkpoint: the counter is restored on resume.
vibration, roll rate, swing foot pull-back). Trunk, clearance, skim and nosing margin stay tScF's: next stage.
Part de la recette `ds1`.

| Réglage de la recette | Valeur |
|---|---|
| IMP_WIN | 0.15 |
| IMP_FMAX | 735 |
| W_IMP | -30 |
| LEG_VIB_W | -30 |
| LEG_VIB_RAMP | 0 |
| TORSO_VIB_W | -20 |
| TORSO_VIB_RAMP | 0 |
| ROLL_RATE_W | -120 |
| TGT_VIB_W | 12 |
| TGT_VIB_HZ | 4,20 |
| TGT_VIB_START | 0 |
| TGT_VIB_RAMP | 48000 |
| W_RETR | -3 |
| WSCHED | stairs_impact,leg_vibration,torso_vibration,roll_rate,stairs_retr:47006:2000 |

## Récompenses (à faire)

| Poids | Quoi | Nom | Montée du poids |
|---:|---|---|---|
| 60 | se rapprocher du but (payé une seule fois par distance gagnée) | `stairs_progress` | fixe |
| 60 | sur le plat, avancer dans la direction demandée | `stairs_oprog` | fixe |
| 50 | arriver au bout de l'escalier (payé une fois) | `stairs_arrival` | fixe |
| 24 | sur le plat, suivre la vitesse demandée | `stairs_otrack` | fixe |
| 20 | prendre assez de temps entre deux pas | `stairs_cadence` | fixe |
| 10 | s'arrêter proprement quand la commande est nulle | `stairs_stop` | fixe |
| 10 | poser le pied sur une nouvelle marche | `stairs_tread` | fixe |
| 10 | à l'arrêt, reprendre la posture de repos | `stairs_stoppose` | fixe |
| 8 | plier le genou de la jambe en l'air | `stairs_swingk` | fixe |
| 6 | lever le pied assez haut au-dessus de la marche | `stairs_swing_clearance` | fixe |
| 2 | à l'arrêt, les deux pieds sur la même marche | `stairs_sametread` | fixe |
| 2 | rester debout | `stairs_alive` | fixe |
| 1 | faire de vrais pas (un pied en l'air un temps normal) | `stairs_air` | fixe |
| 0.5 | rester en face de l'escalier | `stairs_heading` | fixe |

## Pénalités (à éviter)

| Poids | Quoi | Nom | Montée du poids |
|---:|---|---|---|
| -200 | chute (payée une fois) | `stairs_fall_cost` | fixe |
| -150 | tronc penché sur le côté | `stairs_roll` | fixe |
| -150 | bassin qui tombe du côté du pied levé | `stairs_hike` | fixe |
| -120 | bassin qui tangue vite de gauche à droite | `roll_rate` | de 0 à 100 % entre 47006 et 49006 |
| -120 | tronc penché | `stairs_trunk` | fixe |
| -100 | genou trop plié sous la charge | `stairs_knee` | fixe |
| -60 | pieds qui glissent à l'arrêt | `stairs_stillslip` | fixe |
| -30 | vibration des jambes | `leg_vibration` | de 0 à 100 % entre 47006 et 49006 |
| -30 | aller plus vite que demandé | `stairs_overspeed` | fixe |
| -30 | choc trop fort à l'atterrissage du pied | `stairs_impact` | de 0 à 100 % entre 47006 et 49006 |
| -20 | pied au sol qui glisse | `slip_speed` | fixe |
| -20 | vibration du bassin | `torso_vibration` | de 0 à 100 % entre 47006 et 49006 |
| -20 | rester bloqué alors qu'on demande d'avancer | `stairs_stall` | fixe |
| -20 | pied en l'air trop incliné | `stairs_bwc_swing_foot` | fixe |
| -20 | pied qui reste en l'air trop longtemps | `stairs_long_swing` | fixe |
| -10 | articulation près de sa butée | `joint_limit` | fixe |
| -10 | le robot se touche lui-même | `self_collisions` | fixe |
| -10 | pied qui arrive trop vite au sol | `stairs_touchdown` | fixe |
| -10 | pied en l'air qui rase le sol | `stairs_fclear` | fixe |
| -10 | pied qui tape dans la contremarche | `stairs_riser_kick` | fixe |
| -10 | pied posé avec plus de la moitié dans le vide | `stairs_foothold` | fixe |
| -8 | articulations plus rapides que la marche de référence | `stairs_bwc_jvel` | fixe |
| -8 | écart entre les pieds différent de la posture de base | `stairs_stance` | fixe |
| -6 | couple moteur proche du maximum | `stairs_trq` | fixe |
| -6 | semelle qui n'est pas à plat sous la charge | `stairs_soleflat` | fixe |
| -5 | à-coups de vitesse du bassin | `stairs_vinst` | fixe |
| -4 | vibration des chevilles | `ankle_vibration` | fixe |
| -4 | bassin qui monte ou descend brusquement (sauts) | `stairs_vz` | fixe |
| -4 | semelle qui dépasse du bord de la marche | `stairs_overhang` | fixe |
| -3 | pas en face de l'escalier (gros écart d'angle) | `stairs_headerr` | fixe |
| -3 | piétiner sur place alors qu'on demande d'avancer | `stairs_inpl` | fixe |
| -3 | pied qui revient en arrière au moment de se poser | `stairs_retr` | de 0 à 100 % entre 47006 et 49006 |
| -2 | jambes trop proches (hanches) | `crotch_proximity` | fixe |
| -2 | jambes trop proches | `leg_proximity` | fixe |
| -2 | genoux trop proches | `knee_proximity` | fixe |
| -2 | bras trop près du torse | `arm_torso_proximity` | fixe |
| -2 | épaule trop près de la poitrine | `shoulder_chest_proximity` | fixe |
| -2 | épaule trop près du corps | `shoulder_body_proximity` | fixe |
| -2 | poignet trop près de la cuisse | `wrist_thigh_proximity` | fixe |
| -2 | cheville hors de la plage de la marche de référence | `stairs_bwc_ankle` | fixe |
| -2 | jambes qui s'éloignent lentement de la posture de base | `stairs_pdrift` | fixe |
| -2 | jambe qui touche l'escalier | `stairs_leg_contact` | fixe |
| -1 | pied d'appui qui bascule | `stairs_foot_tip` | fixe |
| -0.00625 | commandes qui changent trop vite d'un pas à l'autre | `action_rate_l2` | fixe |

En plus des récompenses : pénalité directe sur le tremblement des commandes (4-20 Hz), poids 12.

## Curriculum

- **Hauteur des marches** : de 0.5 à 6.0 cm (niveaux 0 à 6, environ 0.9 cm par niveau). Départ entre les niveaux 0 et 4, ou au niveau du run précédent si on reprend.
- Un robot monte d'un niveau quand il arrive au bout sans tomber, et descend d'un niveau s'il fait moins de la moitié du chemin.
- **Profondeur des marches** : 27, 30 cm.
- **Départ** : à 0.3 - 2.0 m de l'escalier, tourné de ±30°.
- **Répartition** : 50 % des terrains sont des escaliers, le reste est plat.
- **Poids qui montent petit à petit** : `stairs_impact` de 0 à 100 % entre 47006 et 49006; `leg_vibration` de 0 à 100 % entre 47006 et 49006; `torso_vibration` de 0 à 100 % entre 47006 et 49006; `roll_rate` de 0 à 100 % entre 47006 et 49006; `stairs_retr` de 0 à 100 % entre 47006 et 49006.

## Ce qui est tiré au hasard

- bruit des capteurs, biais des capteurs, gains moteurs, frottement du sol, centre de masse, poussées
- force des poussées (1 = normal) : 0.2
- retard des commandes jusqu'à (ms) : 20
- masse ajoutée à la poitrine (kg) : 3 à 6
- frottement : 0.3 à 1.2
- souplesse des hanches, roulis (N·m/rad) : 4500 à 12000
- erreur de la carte (m) : 0.018
- bruit de la carte (m) : 0
- raideur de la tâche de posture : 1000

## Fin d'un essai

- fin normale de l'épisode
- chute
- trop longtemps sur une jambe
- moteurs saturés trop longtemps

<details><summary>Tous les réglages</summary>

Apprentissage : gamma 0.99, lambda 0.95, entropie 0.005, graine 42, épisodes de 10 s.

```
MJLAB_MOTION_FILE=docs/bwc_motion_v3.npz
RHPS1_ABLATION=p0+hist5+mirror+masscom+prox+instr+swt+fclr+comshift+clock+steplen+swingbonus+descent
RHPS1_ACTION_DELAY_MS=20
RHPS1_ACTION_RATE_W=-0.00625
RHPS1_ACTION_SCALE_MULT=10
RHPS1_ANKLE_VIB_W=-4
RHPS1_BOUND=10
RHPS1_BOUND_W=1e-2
RHPS1_CHEST_MASS_ADD=3,6
RHPS1_CLEAN_LABELS=1
RHPS1_CMD_TAU=0.3
RHPS1_COM_X_RANGE=-0.049,-0.025
RHPS1_CYL_LIMITS=1
RHPS1_DECIMATION=8
RHPS1_DESCENT_LIMIT=0.12
RHPS1_DOUBLE_SUPPORT_W=2
RHPS1_DRIVE=cyl
RHPS1_DRIVE_SCALE=0.35,0.8
RHPS1_FEET_HEIGHT_STD=0.015
RHPS1_FEET_HEIGHT_W=5
RHPS1_FOOT_FRICTION=1.0
RHPS1_FRICTION_RANGE=0.3,1.2
RHPS1_FUSE_ACT=1
RHPS1_HEADING_W=1
RHPS1_HOLD_LAST_ACTION=1
RHPS1_KL_CLIP=10
RHPS1_LEG_TERRAIN=KNEE_P,ANKLE_R
RHPS1_LEG_VIB_RAMP=0
RHPS1_LEG_VIB_W=-30
RHPS1_LOWLEVEL_LAG=1
RHPS1_MIRROR=1
RHPS1_NOSLIP_W=3
RHPS1_POSTURE_K=1000
RHPS1_POSTURE_K_HI=0
RHPS1_PUSH_SCALE=0.2
RHPS1_ROBUST=obs,bias,gains,friction,com,push
RHPS1_ROLL_RATE_W=-120
RHPS1_SCAN_ENC=128,32
RHPS1_SERIES_DAMP_ANKLE_P=0.003,0.03
RHPS1_SERIES_DAMP_ANKLE_R=0.001,0.02
RHPS1_SERIES_DAMP_CROTCH_P=0.05,0.15
RHPS1_SERIES_DAMP_CROTCH_R=0.05,0.15
RHPS1_SERIES_DAMP_CROTCH_Y=0.001,0.02
RHPS1_SERIES_K_ANKLE_P=1100,1700
RHPS1_SERIES_K_ANKLE_R=500,2000
RHPS1_SERIES_K_CROTCH_P=4500,12000
RHPS1_SERIES_K_CROTCH_R=4500,12000
RHPS1_SERIES_K_CROTCH_Y=1800,2600
RHPS1_SLIP_SPEED_W=-20
RHPS1_STAIRS=1
RHPS1_STAIRS_AIR_WIN=0.3,1.2
RHPS1_STAIRS_AIR_WIN0=0.05,0.6
RHPS1_STAIRS_APPROACH_OFF=72000
RHPS1_STAIRS_APPROACH_RAMP=72000
RHPS1_STAIRS_ARRIVE_DESC=0.8
RHPS1_STAIRS_ARRIVE_FEET=1
RHPS1_STAIRS_ARRIVE_LOADED=1
RHPS1_STAIRS_BWC_RAMP=0
RHPS1_STAIRS_CAD_C=0.45
RHPS1_STAIRS_CAD_RAMP=72000
RHPS1_STAIRS_CLEAR_FWD=1
RHPS1_STAIRS_CLIMB_FRAC=0.6
RHPS1_STAIRS_CRITIC_CMD=1
RHPS1_STAIRS_DESC_EDGE=0.2,0.8
RHPS1_STAIRS_EPISODE_S=32
RHPS1_STAIRS_FALL_S0=0.15
RHPS1_STAIRS_FCLEAR_RAMP=1
RHPS1_STAIRS_FLAT_RL=1
RHPS1_STAIRS_FOOTHOLD_PRE=1
RHPS1_STAIRS_FOOTHOLD_REL=1
RHPS1_STAIRS_FPEAK_SUB=1
RHPS1_STAIRS_FRAC=0.5
RHPS1_STAIRS_GAP=0.3,2.0
RHPS1_STAIRS_H=0.005,0.18
RHPS1_STAIRS_IMP_FMAX=735
RHPS1_STAIRS_IMP_WIN=0.15
RHPS1_STAIRS_INIT_LEVEL=4
RHPS1_STAIRS_KNEE_FLEX_DESC=45
RHPS1_STAIRS_KNEE_FLEX_H_DESC=2.5
RHPS1_STAIRS_LAND_AIR=0.03
RHPS1_STAIRS_LAND_CAP=3
RHPS1_STAIRS_LAND_RAMP=72000
RHPS1_STAIRS_LAND_RAMP_OFF=72000
RHPS1_STAIRS_LAND_SHAPE=lin
RHPS1_STAIRS_LVL_MAX=6
RHPS1_STAIRS_MID_DESC_P=0.5
RHPS1_STAIRS_MODE_FIXED=1
RHPS1_STAIRS_ONE_LEG_T=2.0
RHPS1_STAIRS_OSEQ_FWD_STEPS=0
RHPS1_STAIRS_OSEQ_N=3,4
RHPS1_STAIRS_OSEQ_P=0.8
RHPS1_STAIRS_OSEQ_STALL=0.3
RHPS1_STAIRS_OSEQ_STANCE_TOL=0.25
RHPS1_STAIRS_OSEQ_T=5.0,9.0
RHPS1_STAIRS_OSEQ_WIN=1.0
RHPS1_STAIRS_OSEQ_YAW_SS=1
RHPS1_STAIRS_OVERHANG_FREE=0.03
RHPS1_STAIRS_PAUSE_P=0.5
RHPS1_STAIRS_PDRIFT_FREE=0.02
RHPS1_STAIRS_PDRIFT_FREE_H=1.5
RHPS1_STAIRS_PDRIFT_REF=stance
RHPS1_STAIRS_PDRIFT_STAIRS=0
RHPS1_STAIRS_PDRIFT_STD=0.05
RHPS1_STAIRS_REPLAY_P=0.2
RHPS1_STAIRS_RL=1
RHPS1_STAIRS_ROWS=20
RHPS1_STAIRS_SAT_RAMP=0
RHPS1_STAIRS_SAT_T=0.4
RHPS1_STAIRS_SAT_T0=0
RHPS1_STAIRS_SCAN_DX=0.01
RHPS1_STAIRS_SCAN_FIELD=0.018
RHPS1_STAIRS_SCAN_FIELD_L=0.25
RHPS1_STAIRS_SCAN_FWD=0.3
RHPS1_STAIRS_SCAN_NOISE=0
RHPS1_STAIRS_SCAN_UNC_RAMP=0
RHPS1_STAIRS_SETTLE_T=0.3
RHPS1_STAIRS_SETTLE_V=0.12
RHPS1_STAIRS_SOLEFLAT_LEAD=1
RHPS1_STAIRS_SOLEFLAT_LOAD_ST=0.6
RHPS1_STAIRS_STAIR_PAUSE_P=0.5
RHPS1_STAIRS_STALL_DESC_X=2
RHPS1_STAIRS_STALL_S=2
RHPS1_STAIRS_STANCE_W0=0.216
RHPS1_STAIRS_STAND_P=0.1
RHPS1_STAIRS_STATIC_AIR=1.2
RHPS1_STAIRS_STOP_COM_X=0.045
RHPS1_STAIRS_STOP_DS=1
RHPS1_STAIRS_STRIDE_MIN=0.05
RHPS1_STAIRS_SWINGK_PROG=0.1
RHPS1_STAIRS_SWING_MAX=1.2
RHPS1_STAIRS_TD_VMAX=0.13
RHPS1_STAIRS_TRQ_FRAC=0.9
RHPS1_STAIRS_TRQ_SHAPE=lin
RHPS1_STAIRS_TRUNK_DEAD=5
RHPS1_STAIRS_T_STEP=1.0
RHPS1_STAIRS_UP_LOAD=0.15
RHPS1_STAIRS_VCAP=0.12
RHPS1_STAIRS_VEL_TAU=1.0
RHPS1_STAIRS_VMAX=0.15
RHPS1_STAIRS_WSCHED=stairs_impact,leg_vibration,torso_vibration,roll_rate,stairs_retr:47006:2000
RHPS1_STAIRS_W_AIR=1
RHPS1_STAIRS_W_ALIVE=2
RHPS1_STAIRS_W_ARRIVAL=50
RHPS1_STAIRS_W_BWC_ANKLE=-2
RHPS1_STAIRS_W_BWC_JV=-8
RHPS1_STAIRS_W_BWC_SWING=-20
RHPS1_STAIRS_W_CAD=20
RHPS1_STAIRS_W_CLEAR=6
RHPS1_STAIRS_W_CP=0
RHPS1_STAIRS_W_DS=0
RHPS1_STAIRS_W_FALL=-200
RHPS1_STAIRS_W_FCLEAR=-10
RHPS1_STAIRS_W_FOOTHOLD=-10
RHPS1_STAIRS_W_HEADERR=-3
RHPS1_STAIRS_W_HEADING=0.5
RHPS1_STAIRS_W_HIKE=-150
RHPS1_STAIRS_W_IMP=-30
RHPS1_STAIRS_W_INPL=-3
RHPS1_STAIRS_W_JVEL=0
RHPS1_STAIRS_W_KNEE=-100
RHPS1_STAIRS_W_LSWING=-20
RHPS1_STAIRS_W_OPROG=60
RHPS1_STAIRS_W_OTRACK=24
RHPS1_STAIRS_W_OVERHANG=-4
RHPS1_STAIRS_W_OVERSPEED=-30
RHPS1_STAIRS_W_PDRIFT=-2.0
RHPS1_STAIRS_W_PROG=60
RHPS1_STAIRS_W_RETR=-3
RHPS1_STAIRS_W_ROLL=-150
RHPS1_STAIRS_W_SAMETREAD=2
RHPS1_STAIRS_W_SOLEFLAT=-6
RHPS1_STAIRS_W_STALL=-20
RHPS1_STAIRS_W_STANCE=-8
RHPS1_STAIRS_W_STATIC=0
RHPS1_STAIRS_W_STILLSLIP=-60
RHPS1_STAIRS_W_STOP=10
RHPS1_STAIRS_W_STOPPOSE=10
RHPS1_STAIRS_W_SWINGK=8
RHPS1_STAIRS_W_TD=-10
RHPS1_STAIRS_W_TREAD=10
RHPS1_STAIRS_W_TRQ=-6
RHPS1_STAIRS_W_TRUNK=-120
RHPS1_STAIRS_W_UPRIGHT=0
RHPS1_STAIRS_W_VINST=-5
RHPS1_STAIRS_W_VZ=-4
RHPS1_STAIRS_YAW_SPAWN=30
RHPS1_STANDING_START=0.8
RHPS1_STAND_SEGMENTS=1
RHPS1_STEP_TARGET=0.03
RHPS1_SWINGBONUS_H=0.05
RHPS1_SWT_TARGET=0.05
RHPS1_TGT_VIB_HZ=4,20
RHPS1_TGT_VIB_RAMP=48000
RHPS1_TGT_VIB_START=0
RHPS1_TGT_VIB_W=12
RHPS1_TORSO_VIB_RAMP=0
RHPS1_TORSO_VIB_W=-20
RHPS1_VEL_LIMITS=robot
RHPS1_WAIKO=1
RHPS1_W_CLOCK=2.0
RHPS1_W_DESCENT=-4.0
RHPS1_W_STEPLEN=2.0
RHPS1_W_SWING=0.0
RHPS1_W_SWINGBONUS=2.0
```

</details>

*Page écrite automatiquement par `src/mjlab/utils/training_doc.py`.*
