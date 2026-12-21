# 2026-12-19_21-55-32

**Status: finished at iteration 53000 (launched 2026-12-19 21:57, ended 2026-12-20 02:59)**

- Starts from: `avgss47000/model_47000.pt`
- Iterations: 47000 → 53000, 4096 robots in parallel
- Code: `c5d092f12`, recipe: `ds2`

<!-- bench -->
## Bench in mc_mujoco (realistic robot, 5 starts per height)

| Policy | Date | Steps | Reaches the top | Then the bottom | No fall |
|---|---|---:|---:|---:|---:|
| avgss47000 | 2026-12-21 | 6 cm | 5/5 | 5/5 | 5/5 |
| avgss47000 | 2026-12-21 | 8 cm | 4/5 | 3/5 | 2/5 |
| avgss47000 | 2026-12-21 | 10 cm | 0/5 | 0/5 | 0/5 |
| avgtt50000 | 2026-12-20 | 6 cm | 5/5 | 3/5 | 5/5 |
| avgtt50000 | 2026-12-20 | 8 cm | 3/5 | 0/5 | 3/5 |
| avgtt50000 | 2026-12-20 | 10 cm | 0/5 | 0/5 | 2/5 |

<!-- /bench -->

## What changes

ds2: ds1 + slot 32's landing and vibration rewards, ramped from 0 over 2000 its (impact over 150 ms, leg/torso/target
Set DS_IT = infos.env_state.common_step_counter / 24 of the checkpoint: the counter is restored on resume.
vibration, roll rate, swing foot pull-back). Trunk, clearance, skim and nosing margin stay tScF's: next stage.
Builds on recipe `ds1`.

| Recipe setting | Value |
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

Differences from the previous run (`2026-12-19_21-55-32`): none.

## Rewards (what to do)

| Weight | What | Name | Ramp |
|---:|---|---|---|
| 60 | getting closer to the goal (each distance gained is paid once) | `stairs_progress` | fixed |
| 60 | on flat ground, moving in the commanded direction | `stairs_oprog` | fixed |
| 50 | reaching the end of the stairs (paid once) | `stairs_arrival` | fixed |
| 24 | on flat ground, following the commanded velocity | `stairs_otrack` | fixed |
| 20 | taking enough time between two steps | `stairs_cadence` | fixed |
| 10 | stopping cleanly when the command is zero | `stairs_stop` | fixed |
| 10 | putting a foot on a new step | `stairs_tread` | fixed |
| 10 | when stopped, going back to the rest posture | `stairs_stoppose` | fixed |
| 8 | bending the knee of the leg in the air | `stairs_swingk` | fixed |
| 6 | lifting the foot high enough above the step | `stairs_swing_clearance` | fixed |
| 2 | when stopped, both feet on the same step | `stairs_sametread` | fixed |
| 2 | staying up | `stairs_alive` | fixed |
| 1 | taking real steps (each foot in the air for a normal time) | `stairs_air` | fixed |
| 0.5 | facing the stairs | `stairs_heading` | fixed |

## Penalties (what to avoid)

| Weight | What | Name | Ramp |
|---:|---|---|---|
| -200 | fall (paid once) | `stairs_fall_cost` | fixed |
| -150 | trunk leaning sideways | `stairs_roll` | fixed |
| -150 | pelvis dropping towards the lifted foot | `stairs_hike` | fixed |
| -120 | pelvis rocking quickly from side to side | `roll_rate` | 0 to 100 % from iteration 47006 to 49006 |
| -120 | leaning trunk | `stairs_trunk` | fixed |
| -100 | knee bent too much under load | `stairs_knee` | fixed |
| -60 | feet sliding while stopped | `stairs_stillslip` | fixed |
| -30 | leg vibration | `leg_vibration` | 0 to 100 % from iteration 47006 to 49006 |
| -30 | going faster than asked | `stairs_overspeed` | fixed |
| -30 | landing force too high | `stairs_impact` | 0 to 100 % from iteration 47006 to 49006 |
| -20 | foot sliding on the ground | `slip_speed` | fixed |
| -20 | pelvis vibration | `torso_vibration` | 0 to 100 % from iteration 47006 to 49006 |
| -20 | standing still while asked to move | `stairs_stall` | fixed |
| -20 | foot in the air tilted too much | `stairs_bwc_swing_foot` | fixed |
| -20 | foot staying in the air too long | `stairs_long_swing` | fixed |
| -10 | joint close to its limit | `joint_limit` | fixed |
| -10 | the robot touches itself | `self_collisions` | fixed |
| -10 | foot landing too fast | `stairs_touchdown` | fixed |
| -10 | foot in the air too close to the ground | `stairs_fclear` | fixed |
| -10 | foot hitting the vertical face of a step | `stairs_riser_kick` | fixed |
| -10 | foot placed with more than half of the sole over the void | `stairs_foothold` | fixed |
| -8 | joints faster than in the reference walk | `stairs_bwc_jvel` | fixed |
| -8 | distance between the feet different from the default posture | `stairs_stance` | fixed |
| -6 | motor torque close to the maximum | `stairs_trq` | fixed |
| -6 | sole not flat under load | `stairs_soleflat` | fixed |
| -5 | jerky pelvis speed | `stairs_vinst` | fixed |
| -4 | ankle vibration | `ankle_vibration` | fixed |
| -4 | pelvis moving up or down abruptly (hopping) | `stairs_vz` | fixed |
| -4 | sole sticking out over the edge of the step | `stairs_overhang` | fixed |
| -3 | not facing the stairs (large angle error) | `stairs_headerr` | fixed |
| -3 | stepping in place while asked to move | `stairs_inpl` | fixed |
| -3 | foot moving backwards just before landing | `stairs_retr` | 0 to 100 % from iteration 47006 to 49006 |
| -2 | legs too close (hips) | `crotch_proximity` | fixed |
| -2 | legs too close | `leg_proximity` | fixed |
| -2 | knees too close | `knee_proximity` | fixed |
| -2 | arm too close to the torso | `arm_torso_proximity` | fixed |
| -2 | shoulder too close to the chest | `shoulder_chest_proximity` | fixed |
| -2 | shoulder too close to the body | `shoulder_body_proximity` | fixed |
| -2 | wrist too close to the thigh | `wrist_thigh_proximity` | fixed |
| -2 | ankle outside the range of the reference walk | `stairs_bwc_ankle` | fixed |
| -2 | legs slowly drifting away from the default posture | `stairs_pdrift` | fixed |
| -2 | leg touching the stairs | `stairs_leg_contact` | fixed |
| -1 | stance foot tipping | `stairs_foot_tip` | fixed |
| -0.00625 | commands changing too fast from one step to the next | `action_rate_l2` | fixed |

On top of the rewards: direct penalty on trembling commands (4-20 Hz), weight 12.

## Curriculum

- **Step height**: 0.5 to 6.0 cm (levels 0 to 6, about 0.9 cm per level). Starts between levels 0 and 4, or at the previous run's levels on a resume.
- A robot goes up one level when it reaches the end without falling, and down one level when it covers less than half of the way.
- **Step depth**: 27, 30 cm.
- **Start**: 0.3 - 2.0 m from the stairs, turned by up to ±30°.
- **Terrain**: 50 % stairs, the rest is flat.
- **Weights that increase gradually**: `stairs_impact` 0 to 100 % from iteration 47006 to 49006; `leg_vibration` 0 to 100 % from iteration 47006 to 49006; `torso_vibration` 0 to 100 % from iteration 47006 to 49006; `roll_rate` 0 to 100 % from iteration 47006 to 49006; `stairs_retr` 0 to 100 % from iteration 47006 to 49006.

## Randomised

- sensor noise, sensor bias, motor gains, ground friction, center of mass, pushes
- push strength (1 = normal): 0.2
- command delay, up to (ms): 20
- mass added to the chest (kg): 3 to 6
- friction: 0.3 to 1.2
- hip roll stiffness (N·m/rad): 4500 to 12000
- height map error (m): 0.018
- height map noise (m): 0
- posture task stiffness: 1000

## An episode ends on

- normal end of the episode
- fall
- too long on one leg
- motors saturated for too long

<details><summary>All settings</summary>

Learning: gamma 0.99, lambda 0.95, entropy 0.005, seed 42, 10 s episodes.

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

*Written automatically by `src/mjlab/utils/training_doc.py`.*
