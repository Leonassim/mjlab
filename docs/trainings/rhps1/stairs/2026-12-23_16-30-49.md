# rhps1/stairs: 2026-12-23_16-30-49

**Status: finished at iteration 3500 (launched 2026-12-23 16:30, ended 2026-12-23 19:19)**

- Starts from: scratch
- Iterations: 0 → 3501, 4096 robots in parallel
- Code: `121e2051`, recipe: `pd1`

## Progress

| Iteration | Up (cm) | Down (cm) | Reaches the top | Reaches the bottom | Early end | Mean reward |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | — | — | — | — | 75 % | 188.7 |
| 2000 | — | — | — | — | 39 % | 473.0 |
| 3000 | — | — | — | — | 61 % | 367.0 |

Early end: share of the episodes that did not last until the end, mostly falls.

<!-- bench -->
## Bench in mc_mujoco (realistic robot, 5 starts per height)

| Policy | Date | Steps | Reaches the top | Then the bottom | No fall |
|---|---|---:|---:|---:|---:|
| mdA59500_vis | 2026-12-22 | 6 cm | 5/5 | 4/5 | 4/5 |
| mdA59500_vis | 2026-12-22 | 8 cm | 5/5 | 5/5 | 5/5 |
| mdA58500_vis | 2026-12-22 | 6 cm | 5/5 | 4/5 | 4/5 |
| mdA58500_vis | 2026-12-22 | 8 cm | 5/5 | 5/5 | 5/5 |
| mdA60500_vis | 2026-12-22 | 6 cm | 5/5 | 5/5 | 5/5 |
| mdA60500_vis | 2026-12-22 | 8 cm | 5/5 | 5/5 | 5/5 |
| mdA60000_vis | 2026-12-22 | 6 cm | 5/5 | 4/5 | 4/5 |
| mdA60000_vis | 2026-12-22 | 8 cm | 5/5 | 5/5 | 5/5 |
| mdA59000_vis | 2026-12-22 | 6 cm | 5/5 | 4/5 | 4/5 |
| mdA59000_vis | 2026-12-22 | 8 cm | 5/5 | 5/5 | 5/5 |
| mdA58000_vis | 2026-12-22 | 6 cm | 5/5 | 4/5 | 4/5 |
| mdA58000_vis | 2026-12-22 | 8 cm | 5/5 | 5/5 | 5/5 |

All policies tested: `bench.md` in this folder.

<!-- /bench -->

## What changes

pd1: cz0g (walking from scratch at 50 Hz) with the policy driving the joints directly: the controller's pass-through
posture mode (posture_passthrough) in place of the K 1000 posture task, 63 -> 20 ms on a ramp. Same seed, plant, rewards and
pushes as cz0g (run 2026-12-17_17-12-50, the K 1000 reference): compare the walking onset, falls and leg vibration.
Builds on recipe `cz0g`.

| Recipe setting | Value |
|---|---|
| POSTURE_DIRECT | 0.02 |

<details><summary>Differences from the previous run (`2026-12-23_13-24-32`): 85</summary>

| Name | Before | Now |
|---|---|---|
| leg_vibration | -30.0 | -15.0 |
| stairs_capture_point | 0.0 | -2.0 |
| stairs_fclear | -10.0 | -40.0 |
| stairs_impact | -30.0 | -15.0 |
| stairs_inpl | -3.0 | — |
| stairs_joint_vel | 0.0 | -0.005 |
| stairs_overhang | -4.0 | — |
| stairs_retr | -3.0 | — |
| stairs_skim | — | -400.0 |
| stairs_static_balance | 0.0 | 1.0 |
| stairs_swingh | — | 40.0 |
| stairs_touchdown | -10.0 | -5.0 |
| stairs_upright | 0.0 | -2.0 |
| MJLAB_RESUME_LR | 1e-4 | — |
| MJLAB_RESUME_STD | — | 0 |
| CHEST_MASS_ADD | 3,6 | — |
| COM_X_RANGE | -0.049,-0.025 | — |
| LEG_TERRAIN | KNEE_P,ANKLE_R | — |
| LEG_VIB_RAMP | 0 | 24000 |
| LEG_VIB_RAMP_OFF | — | 24000 |
| POSTURE_DIRECT | — | 0.02 |
| SERIES_DAMP_CROTCH_P | 0.05,0.15 | — |
| SERIES_DAMP_CROTCH_R | 0.05,0.15 | — |
| SERIES_K_CROTCH_P | 4500,12000 | — |
| SERIES_K_CROTCH_R | 4500,12000 | — |
| APPROACH_OFF | 72000 | 0 |
| BWC_RAMP | 0 | 72000 |
| CLEAR_H | — | 0.08 |
| FRAC | 0.5 | 0 |
| IMP_FMAX | 735 | — |
| IMP_WIN | 0.15 | — |
| INIT_LEVEL | 4 | 0 |
| KNEE_FLEX_DESC | 45 | — |
| KNEE_FLEX_H_DESC | 2.5 | — |
| LAND_RAMP | 72000 | 144000 |
| LAND_RAMP_OFF | 72000 | 0 |
| LVL_MAX | 10 | 6 |
| OBST_COLS | 8 | — |
| OBST_FRAC | 0.3 | — |
| OBST_H | 0.015,0.12 | — |
| OBST_LVL_MAX | 19 | — |
| OBST_N0 | 2 | — |
| OBST_SLOPE | 0.5 | — |
| OBST_SLOPE_COLS | 4 | — |
| OBST_TILT | 4 | — |
| OBST_TILT_P | 0.5 | — |
| OSEQ_FWD_STEPS | 0 | — |
| OSEQ_GRACE | — | 0.8 |
| OSEQ_V | — | 0.12,0.12,0.12,0.3 |
| OVERHANG_FREE | -0.015 | — |
| PDRIFT_FREE_H | 1.5 | — |
| PDRIFT_STAIRS | 0 | — |
| SAT_RAMP | 0 | 72000 |
| SAT_T0 | 0 | 1.0 |
| SCAN_DX | 0.01 | — |
| SCAN_FIELD | 0.018 | — |
| SCAN_FIELD_L | 0.25 | — |
| SCAN_UNC_RAMP | 0 | — |
| SKIM_STOP | — | 1 |
| SKIM_T | — | 2.0 |
| SOLEFLAT_LEAD | 1 | — |
| SOLEFLAT_LOAD_ST | 0.6 | — |
| SOLEFLAT_REL | 1 | — |
| STRIDE_MIN | 0.05 | — |
| SWINGH_TRK | — | 1 |
| SWINGK_PROG | 0.1 | — |
| TD_VMAX | 0.13 | 0.06 |
| TREADS | 0.27,0.30,0.33,0.36 | — |
| TRUNK_FWD | 15 | — |
| TRUNK_FWD_DESC | 15 | — |
| WSCHED | stairs_impact,leg_vibration,torso_vibration,roll_rate,stairs_retr:47006:2000 | action_rate_l2,ankle_vibration,leg_vibration,torso_vibration,roll_rate,stairs_touchdown,stairs_impact,stairs_vz,stairs_vinst,stairs_fclear,stairs_roll,stairs_stillslip,stairs_hike,stairs_pdrift,stairs_soleflat,stairs_skim,push_robot,stairs_stop,stairs_stoppose:1000000000:0 |
| TGT_VIB_RAMP | 1 | 0 |
| TGT_VIB_START | 0 | 1000000000 |
| TORSO_VIB_RAMP | 0 | 12000 |
| VEL_LIMITS | robot | — |
| agent.algorithm.entropy_coef | 0.0 | 0.002 |
| agent.max_iterations | 12001 | 3501 |
| commands.motion.stairs_kinds | — | ['flat'] |
| commands.motion.stairs_treads | — | [0.0] |
| events.base_com.ranges.0 | [-0.049, -0.025] | [-0.025, 0.025] |
| events.chest_mass.operation | add | — |
| events.chest_mass.ranges | [3.0, 6.0] | — |
| rewards.leg_vibration.ramp | 0 | 24000 |
| rewards.leg_vibration.ramp_off | 0 | 24000 |
| rewards.torso_vibration.ramp | 0 | 12000 |

</details>

## Rewards (what to do)

| Weight | What | Name | Ramp |
|---:|---|---|---|
| 60 | getting closer to the goal (each distance gained is paid once) | `stairs_progress` | fixed |
| 60 | on flat ground, moving in the commanded direction | `stairs_oprog` | fixed |
| 50 | reaching the end of the stairs (paid once) | `stairs_arrival` | fixed |
| 40 | W_SWINGH: unloaded sole height over the ground, linear up to SWINGH_H then flat, times min(/v_xy/ / SWINGH_V, 1), | `stairs_swingh` | fixed |
| 24 | on flat ground, following the commanded velocity | `stairs_otrack` | fixed |
| 20 | taking enough time between two steps | `stairs_cadence` | fixed |
| 10 | stopping cleanly when the command is zero | `stairs_stop` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| 10 | putting a foot on a new step | `stairs_tread` | fixed |
| 10 | when stopped, going back to the rest posture | `stairs_stoppose` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| 8 | bending the knee of the leg in the air | `stairs_swingk` | fixed |
| 6 | lifting the foot high enough above the step | `stairs_swing_clearance` | fixed |
| 2 | when stopped, both feet on the same step | `stairs_sametread` | fixed |
| 2 | staying up | `stairs_alive` | fixed |
| 1 | taking real steps (each foot in the air for a normal time) | `stairs_air` | fixed |
| 1 | Static balance (bonus): in single support, the CoM over the supported part of | `stairs_static_balance` | fixed |
| 0.5 | facing the stairs | `stairs_heading` | fixed |

## Penalties (what to avoid)

| Weight | What | Name | Ramp |
|---:|---|---|---|
| -400 | Within SKIM_T of leaving a standstill (and of entering one with SKIM_STOP): horizontal speed of each foot carrying < 25  | `stairs_skim` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -200 | fall (paid once) | `stairs_fall_cost` | fixed |
| -150 | trunk leaning sideways | `stairs_roll` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -150 | pelvis dropping towards the lifted foot | `stairs_hike` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -120 | pelvis rocking quickly from side to side | `roll_rate` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -120 | leaning trunk | `stairs_trunk` | fixed |
| -100 | knee bent too much under load | `stairs_knee` | fixed |
| -60 | feet sliding while stopped | `stairs_stillslip` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -40 | foot in the air too close to the ground | `stairs_fclear` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -30 | going faster than asked | `stairs_overspeed` | fixed |
| -20 | foot sliding on the ground | `slip_speed` | fixed |
| -20 | pelvis vibration | `torso_vibration` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -20 | standing still while asked to move | `stairs_stall` | fixed |
| -20 | foot in the air tilted too much | `stairs_bwc_swing_foot` | fixed |
| -20 | foot staying in the air too long | `stairs_long_swing` | fixed |
| -15 | leg vibration | `leg_vibration` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -15 | landing force too high | `stairs_impact` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -10 | joint close to its limit | `joint_limit` | fixed |
| -10 | the robot touches itself | `self_collisions` | fixed |
| -10 | foot hitting the vertical face of a step | `stairs_riser_kick` | fixed |
| -10 | foot placed with more than half of the sole over the void | `stairs_foothold` | fixed |
| -8 | joints faster than in the reference walk | `stairs_bwc_jvel` | fixed |
| -8 | distance between the feet different from the default posture | `stairs_stance` | fixed |
| -6 | motor torque close to the maximum | `stairs_trq` | fixed |
| -6 | sole not flat under load | `stairs_soleflat` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -5 | foot landing too fast | `stairs_touchdown` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -5 | jerky pelvis speed | `stairs_vinst` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -4 | ankle vibration | `ankle_vibration` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -4 | pelvis moving up or down abruptly (hopping) | `stairs_vz` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -3 | not facing the stairs (large angle error) | `stairs_headerr` | fixed |
| -2 | legs too close (hips) | `crotch_proximity` | fixed |
| -2 | legs too close | `leg_proximity` | fixed |
| -2 | knees too close | `knee_proximity` | fixed |
| -2 | arm too close to the torso | `arm_torso_proximity` | fixed |
| -2 | shoulder too close to the chest | `shoulder_chest_proximity` | fixed |
| -2 | shoulder too close to the body | `shoulder_body_proximity` | fixed |
| -2 | wrist too close to the thigh | `wrist_thigh_proximity` | fixed |
| -2 | Penalize non-flat base orientation. | `stairs_upright` | fixed |
| -2 | ankle outside the range of the reference walk | `stairs_bwc_ankle` | fixed |
| -2 | legs slowly drifting away from the default posture | `stairs_pdrift` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -2 | leg touching the stairs | `stairs_leg_contact` | fixed |
| -2 | Dynamic balance (required): in double support, and while standing, the capture | `stairs_capture_point` | fixed |
| -1 | stance foot tipping | `stairs_foot_tip` | fixed |
| -0.00625 | commands changing too fast from one step to the next | `action_rate_l2` | 0 to 100 % from iteration 1000000000 to 1000000000 |
| -0.005 | Penalize joint velocities on the articulation using L2 squared kernel. | `stairs_joint_vel` | fixed |

On top of the rewards: direct penalty on trembling commands (4-20 Hz), weight 12.

## Curriculum

- **Step height**: 0.5 to 6.0 cm (levels 0 to 6, about 0.9 cm per level). Starts between levels 0 and 0, or at the previous run's levels on a resume.
- A robot goes up one level when it reaches the end without falling, and down one level when it covers less than half of the way.
- **Step depth**: 27, 30 cm.
- **Start**: 0.3 - 2.0 m from the stairs, turned by up to ±30°.
- **Terrain**: 0 % stairs, the rest is flat.
- **Weights that increase gradually**: `action_rate_l2` 0 to 100 % from iteration 1000000000 to 1000000000; `ankle_vibration` 0 to 100 % from iteration 1000000000 to 1000000000; `leg_vibration` 0 to 100 % from iteration 1000000000 to 1000000000; `torso_vibration` 0 to 100 % from iteration 1000000000 to 1000000000; `roll_rate` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_touchdown` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_impact` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_vz` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_vinst` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_fclear` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_roll` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_stillslip` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_hike` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_pdrift` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_soleflat` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_skim` 0 to 100 % from iteration 1000000000 to 1000000000; `push_robot` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_stop` 0 to 100 % from iteration 1000000000 to 1000000000; `stairs_stoppose` 0 to 100 % from iteration 1000000000 to 1000000000.

## Commands

- `motion`: resampling_time_range [1000000000.0, 1000000000.0], pose_range.x [-0.0125, 0.0125], pose_range.y [-0.0125, 0.0125], pose_range.z [-0.0025, 0.0025], pose_range.roll [-0.025, 0.025], pose_range.pitch [-0.025, 0.025], pose_range.yaw [-0.05, 0.05], velocity_range.x [-0.125, 0.125], velocity_range.y [-0.125, 0.125], velocity_range.z [-0.05, 0.05], velocity_range.roll [-0.13, 0.13], velocity_range.pitch [-0.13, 0.13]

## Randomised

- sensor noise, sensor bias, motor gains, ground friction, center of mass, pushes
- push strength (1 = normal): 0.2
- command delay, up to (ms): 20
- friction: 0.3 to 1.2
- height map noise (m): 0
- posture task stiffness: 1000

| What | When | Name | Values |
|---|---|---|---|
| Randomize encoder bias to simulate joint encoder calibration errors. | startup | `encoder_bias` | bias_range [-0.01, 0.01] |
| Randomize geom friction. | startup | `foot_friction` | operation abs, ranges [0.3, 1.2], shared_random True |
| Randomize body COM offset (body_ipos). | startup | `base_com` | operation add, ranges.0 [-0.025, 0.025], ranges.1 [-0.05, 0.05], ranges.2 [-0.05, 0.05] |
| Draw the estimator offsets held for the episode. | reset | `obs_bias` | lin 0.1, grav 0.03 |
| Randomize PD stiffness and damping gains. | reset | `pd_gains` | kp_range [0.8, 1.2], kd_range [0.8, 1.2] |
| Push an entity by overwriting its root velocity with a sampled offset. | interval | `push_robot` | velocity_range.x [-0.1, 0.1], velocity_range.y [-0.1, 0.1], velocity_range.z [-0.04, 0.04], velocity_range.roll [-0.104, 0.104], velocity_range.pitch [-0.104, 0.104], velocity_range.yaw [-0.156, 0.156] |

## An episode ends on

- normal end of the episode
- fall
- too long on one leg
- motors saturated for too long

<details><summary>All settings</summary>

Learning: gamma 0.99, lambda 0.95, entropy 0.002, seed 7, 10 s episodes.

```
MJLAB_MOTION_FILE=docs/bwc_motion_v3.npz
MJLAB_RESUME_STD=0
RHPS1_ABLATION=p0+hist5+mirror+masscom+prox+instr+swt+fclr+comshift+clock+steplen+swingbonus+descent
RHPS1_ACTION_DELAY_MS=20
RHPS1_ACTION_RATE_W=-0.00625
RHPS1_ACTION_SCALE_MULT=10
RHPS1_ANKLE_VIB_W=-4
RHPS1_BOUND=10
RHPS1_BOUND_W=1e-2
RHPS1_CLEAN_LABELS=1
RHPS1_CMD_TAU=0.3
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
RHPS1_LEG_VIB_RAMP=24000
RHPS1_LEG_VIB_RAMP_OFF=24000
RHPS1_LEG_VIB_W=-15
RHPS1_LOWLEVEL_LAG=1
RHPS1_MIRROR=1
RHPS1_NOSLIP_W=3
RHPS1_POSTURE_DIRECT=0.02
RHPS1_POSTURE_K=1000
RHPS1_POSTURE_K_HI=0
RHPS1_PUSH_SCALE=0.2
RHPS1_ROBUST=obs,bias,gains,friction,com,push
RHPS1_ROLL_RATE_W=-120
RHPS1_SCAN_ENC=128,32
RHPS1_SERIES_DAMP_ANKLE_P=0.003,0.03
RHPS1_SERIES_DAMP_ANKLE_R=0.001,0.02
RHPS1_SERIES_DAMP_CROTCH_Y=0.001,0.02
RHPS1_SERIES_K_ANKLE_P=1100,1700
RHPS1_SERIES_K_ANKLE_R=500,2000
RHPS1_SERIES_K_CROTCH_Y=1800,2600
RHPS1_SLIP_SPEED_W=-20
RHPS1_STAIRS=1
RHPS1_STAIRS_AIR_WIN=0.3,1.2
RHPS1_STAIRS_AIR_WIN0=0.05,0.6
RHPS1_STAIRS_APPROACH_OFF=0
RHPS1_STAIRS_APPROACH_RAMP=72000
RHPS1_STAIRS_ARRIVE_DESC=0.8
RHPS1_STAIRS_ARRIVE_FEET=1
RHPS1_STAIRS_ARRIVE_LOADED=1
RHPS1_STAIRS_BWC_RAMP=72000
RHPS1_STAIRS_CAD_C=0.45
RHPS1_STAIRS_CAD_RAMP=72000
RHPS1_STAIRS_CLEAR_FWD=1
RHPS1_STAIRS_CLEAR_H=0.08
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
RHPS1_STAIRS_FRAC=0
RHPS1_STAIRS_GAP=0.3,2.0
RHPS1_STAIRS_H=0.005,0.18
RHPS1_STAIRS_INIT_LEVEL=0
RHPS1_STAIRS_LAND_AIR=0.03
RHPS1_STAIRS_LAND_CAP=3
RHPS1_STAIRS_LAND_RAMP=144000
RHPS1_STAIRS_LAND_RAMP_OFF=0
RHPS1_STAIRS_LAND_SHAPE=lin
RHPS1_STAIRS_LVL_MAX=6
RHPS1_STAIRS_MID_DESC_P=0.5
RHPS1_STAIRS_MODE_FIXED=1
RHPS1_STAIRS_ONE_LEG_T=2.0
RHPS1_STAIRS_OSEQ_GRACE=0.8
RHPS1_STAIRS_OSEQ_N=3,4
RHPS1_STAIRS_OSEQ_P=0.8
RHPS1_STAIRS_OSEQ_STALL=0.3
RHPS1_STAIRS_OSEQ_STANCE_TOL=0.25
RHPS1_STAIRS_OSEQ_T=5.0,9.0
RHPS1_STAIRS_OSEQ_V=0.12,0.12,0.12,0.3
RHPS1_STAIRS_OSEQ_WIN=1.0
RHPS1_STAIRS_OSEQ_YAW_SS=1
RHPS1_STAIRS_PAUSE_P=0.5
RHPS1_STAIRS_PDRIFT_FREE=0.02
RHPS1_STAIRS_PDRIFT_REF=stance
RHPS1_STAIRS_PDRIFT_STD=0.05
RHPS1_STAIRS_REPLAY_P=0.2
RHPS1_STAIRS_RL=1
RHPS1_STAIRS_ROWS=20
RHPS1_STAIRS_SAT_RAMP=72000
RHPS1_STAIRS_SAT_T=0.4
RHPS1_STAIRS_SAT_T0=1.0
RHPS1_STAIRS_SCAN_FWD=0.3
RHPS1_STAIRS_SCAN_NOISE=0
RHPS1_STAIRS_SETTLE_T=0.3
RHPS1_STAIRS_SETTLE_V=0.12
RHPS1_STAIRS_SKIM_STOP=1
RHPS1_STAIRS_SKIM_T=2.0
RHPS1_STAIRS_STAIR_PAUSE_P=0.5
RHPS1_STAIRS_STALL_DESC_X=2
RHPS1_STAIRS_STALL_S=2
RHPS1_STAIRS_STANCE_W0=0.216
RHPS1_STAIRS_STAND_P=0.1
RHPS1_STAIRS_STATIC_AIR=1.2
RHPS1_STAIRS_STOP_COM_X=0.045
RHPS1_STAIRS_STOP_DS=1
RHPS1_STAIRS_SWINGH_TRK=1
RHPS1_STAIRS_SWING_MAX=1.2
RHPS1_STAIRS_TD_VMAX=0.06
RHPS1_STAIRS_TRQ_FRAC=0.9
RHPS1_STAIRS_TRQ_SHAPE=lin
RHPS1_STAIRS_TRUNK_DEAD=5
RHPS1_STAIRS_T_STEP=1.0
RHPS1_STAIRS_UP_LOAD=0.15
RHPS1_STAIRS_VCAP=0.12
RHPS1_STAIRS_VEL_TAU=1.0
RHPS1_STAIRS_VMAX=0.15
RHPS1_STAIRS_WSCHED=action_rate_l2,ankle_vibration,leg_vibration,torso_vibration,roll_rate,stairs_touchdown,stairs_impact,stairs_vz,stairs_vinst,stairs_fclear,stairs_roll,stairs_stillslip,stairs_hike,stairs_pdrift,stairs_soleflat,stairs_skim,push_robot,stairs_stop,stairs_stoppose:1000000000:0
RHPS1_STAIRS_W_AIR=1
RHPS1_STAIRS_W_ALIVE=2
RHPS1_STAIRS_W_ARRIVAL=50
RHPS1_STAIRS_W_BWC_ANKLE=-2
RHPS1_STAIRS_W_BWC_JV=-8
RHPS1_STAIRS_W_BWC_SWING=-20
RHPS1_STAIRS_W_CAD=20
RHPS1_STAIRS_W_CLEAR=6
RHPS1_STAIRS_W_DS=0
RHPS1_STAIRS_W_FALL=-200
RHPS1_STAIRS_W_FCLEAR=-40
RHPS1_STAIRS_W_FOOTHOLD=-10
RHPS1_STAIRS_W_HEADERR=-3
RHPS1_STAIRS_W_HEADING=0.5
RHPS1_STAIRS_W_HIKE=-150
RHPS1_STAIRS_W_IMP=-15
RHPS1_STAIRS_W_KNEE=-100
RHPS1_STAIRS_W_LSWING=-20
RHPS1_STAIRS_W_OPROG=60
RHPS1_STAIRS_W_OTRACK=24
RHPS1_STAIRS_W_OVERSPEED=-30
RHPS1_STAIRS_W_PDRIFT=-2.0
RHPS1_STAIRS_W_PROG=60
RHPS1_STAIRS_W_ROLL=-150
RHPS1_STAIRS_W_SAMETREAD=2
RHPS1_STAIRS_W_SKIM=-400
RHPS1_STAIRS_W_SOLEFLAT=-6
RHPS1_STAIRS_W_STALL=-20
RHPS1_STAIRS_W_STANCE=-8
RHPS1_STAIRS_W_STATIC=1
RHPS1_STAIRS_W_STILLSLIP=-60
RHPS1_STAIRS_W_STOP=10
RHPS1_STAIRS_W_STOPPOSE=10
RHPS1_STAIRS_W_SWINGH=40
RHPS1_STAIRS_W_SWINGK=8
RHPS1_STAIRS_W_TD=-5
RHPS1_STAIRS_W_TREAD=10
RHPS1_STAIRS_W_TRQ=-6
RHPS1_STAIRS_W_TRUNK=-120
RHPS1_STAIRS_W_VINST=-5
RHPS1_STAIRS_W_VZ=-4
RHPS1_STAIRS_YAW_SPAWN=30
RHPS1_STANDING_START=0.8
RHPS1_STAND_SEGMENTS=1
RHPS1_STEP_TARGET=0.03
RHPS1_SWINGBONUS_H=0.05
RHPS1_SWT_TARGET=0.05
RHPS1_TGT_VIB_HZ=4,20
RHPS1_TGT_VIB_RAMP=0
RHPS1_TGT_VIB_START=1000000000
RHPS1_TGT_VIB_W=12
RHPS1_TORSO_VIB_RAMP=12000
RHPS1_TORSO_VIB_W=-20
RHPS1_WAIKO=1
RHPS1_W_CLOCK=2.0
RHPS1_W_DESCENT=-4.0
RHPS1_W_STEPLEN=2.0
RHPS1_W_SWING=0.0
RHPS1_W_SWINGBONUS=2.0
actions.joint_pos.actuator_names: ['.*']
actions.joint_pos.entity_name: robot
actions.joint_pos.offset: 0.0
actions.joint_pos.preserve_order: False
actions.joint_pos.scale..*_ANKLE_P: 0.0975
actions.joint_pos.scale..*_ANKLE_R: 0.0675
actions.joint_pos.scale..*_CROTCH_P: 0.105
actions.joint_pos.scale..*_CROTCH_R: 0.075
actions.joint_pos.scale..*_CROTCH_Y: 0.02625
actions.joint_pos.scale.CHEST_P: 0.007
actions.joint_pos.scale.CHEST_Y: 0.007
actions.joint_pos.scale.HEAD_P: 0.007
actions.joint_pos.scale.HEAD_Y: 0.007
actions.joint_pos.scale.L_ELBOW_P: 0.007
actions.joint_pos.scale.L_ELBOW_Y: 0.007
actions.joint_pos.scale.L_KNEE_P: 0.0525
actions.joint_pos.scale.L_SHOULDER_P: 0.007
actions.joint_pos.scale.L_SHOULDER_R: 0.007
actions.joint_pos.scale.L_SHOULDER_Y: 0.007
actions.joint_pos.scale.L_WRIST_R: 0.007
actions.joint_pos.scale.L_WRIST_Y: 0.007
actions.joint_pos.scale.R_ELBOW_P: 0.007
actions.joint_pos.scale.R_ELBOW_Y: 0.007
actions.joint_pos.scale.R_KNEE_P: 0.0525
actions.joint_pos.scale.R_SHOULDER_P: 0.007
actions.joint_pos.scale.R_SHOULDER_R: 0.007
actions.joint_pos.scale.R_SHOULDER_Y: 0.007
actions.joint_pos.scale.R_WRIST_R: 0.007
actions.joint_pos.scale.R_WRIST_Y: 0.007
actions.joint_pos.transmission_type: TransmissionType.JOINT
actions.joint_pos.use_default_offset: True
agent.actor.activation: elu
agent.actor.class_name: mjlab.tasks.tracking.config.rhps1.scan_encoder:ScanEncoderMLPModel
agent.actor.distribution_cfg.class_name: GaussianDistribution
agent.actor.distribution_cfg.init_std: 1.0
agent.actor.distribution_cfg.std_type: scalar
agent.actor.hidden_dims: [512, 256, 128]
agent.actor.obs_normalization: True
agent.actor.rnn_hidden_dim: 256
agent.actor.rnn_num_layers: 1
agent.algorithm.class_name: mjlab.tasks.tracking.config.rhps1.rl_ext:RHPS1PPO
agent.algorithm.clip_param: 0.2
agent.algorithm.desired_kl: 0.01
agent.algorithm.entropy_coef: 0.002
agent.algorithm.gamma: 0.99
agent.algorithm.lam: 0.95
agent.algorithm.learning_rate: 0.0001
agent.algorithm.max_grad_norm: 1.0
agent.algorithm.normalize_advantage_per_mini_batch: False
agent.algorithm.num_learning_epochs: 5
agent.algorithm.num_mini_batches: 4
agent.algorithm.optimizer: adam
agent.algorithm.schedule: fixed
agent.algorithm.share_cnn_encoders: False
agent.algorithm.symmetry_cfg.data_augmentation_func: mjlab.tasks.tracking.config.rhps1.rl_ext:rhps1_tracking_mirror
agent.algorithm.symmetry_cfg.mirror_loss_coeff: 1.0
agent.algorithm.symmetry_cfg.use_data_augmentation: False
agent.algorithm.symmetry_cfg.use_mirror_loss: True
agent.algorithm.use_clipped_value_loss: True
agent.algorithm.value_loss_coef: 1.0
agent.class_name: OnPolicyRunner
agent.clip_actions: 12.0
agent.critic.activation: elu
agent.critic.class_name: MLPModel
agent.critic.hidden_dims: [512, 256, 128]
agent.critic.obs_normalization: True
agent.critic.rnn_hidden_dim: 256
agent.critic.rnn_num_layers: 1
agent.experiment_name: rhps1_tracking
agent.logger: wandb
agent.max_iterations: 3501
agent.num_steps_per_env: 24
agent.obs_groups.actor: ['actor']
agent.obs_groups.critic: ['critic']
agent.save_interval: 250
agent.seed: 7
agent.upload_model: True
agent.wandb_project: mjlab
agent.wandb_tags: []
commands.motion.adaptive_alpha: 0.001
commands.motion.adaptive_kernel_size: 1
commands.motion.adaptive_lambda: 0.8
commands.motion.adaptive_uniform_ratio: 0.1
commands.motion.anchor_body_name: BODY
commands.motion.entity_name: robot
commands.motion.joint_position_range: [-0.025, 0.025]
commands.motion.motion_file: /home/leomoussafir/mjlab-rhps1/docs/bwc_motion_v3.npz
commands.motion.pose_range.pitch: [-0.025, 0.025]
commands.motion.pose_range.roll: [-0.025, 0.025]
commands.motion.pose_range.x: [-0.0125, 0.0125]
commands.motion.pose_range.y: [-0.0125, 0.0125]
commands.motion.pose_range.yaw: [-0.05, 0.05]
commands.motion.pose_range.z: [-0.0025, 0.0025]
commands.motion.resampling_time_range: [1000000000.0, 1000000000.0]
commands.motion.sampling_mode: adaptive
commands.motion.stairs_kinds: ['flat']
commands.motion.stairs_treads: [0.0]
commands.motion.standing_start_prob: 0.8
commands.motion.velocity_range.pitch: [-0.13, 0.13]
commands.motion.velocity_range.roll: [-0.13, 0.13]
commands.motion.velocity_range.x: [-0.125, 0.125]
commands.motion.velocity_range.y: [-0.125, 0.125]
commands.motion.velocity_range.yaw: [-0.195, 0.195]
commands.motion.velocity_range.z: [-0.05, 0.05]
decimation: 8
envs: 4096
events.base_com.operation: add
events.base_com.ranges.0: [-0.025, 0.025]
events.base_com.ranges.1: [-0.05, 0.05]
events.base_com.ranges.2: [-0.05, 0.05]
events.encoder_bias.bias_range: [-0.01, 0.01]
events.foot_friction.operation: abs
events.foot_friction.ranges: [0.3, 1.2]
events.foot_friction.shared_random: True
events.obs_bias.grav: 0.03
events.obs_bias.lin: 0.1
events.pd_gains.kd_range: [0.8, 1.2]
events.pd_gains.kp_range: [0.8, 1.2]
events.push_robot.velocity_range.pitch: [-0.104, 0.104]
events.push_robot.velocity_range.roll: [-0.104, 0.104]
events.push_robot.velocity_range.x: [-0.1, 0.1]
events.push_robot.velocity_range.y: [-0.1, 0.1]
events.push_robot.velocity_range.yaw: [-0.156, 0.156]
events.push_robot.velocity_range.z: [-0.04, 0.04]
rewards.ankle_vibration.hp_hz: 3.0
rewards.ankle_vibration.joint_names: ['L_ANKLE_R', 'L_ANKLE_P', 'R_ANKLE_R', 'R_ANKLE_P']
rewards.ankle_vibration.lp_hz: 10.0
rewards.arm_torso_proximity.min_dist: 0.05
rewards.arm_torso_proximity.sensor_name: arm_torso_proximity
rewards.crotch_proximity.min_dist: 0.04
rewards.crotch_proximity.sensor_name: crotch_proximity
rewards.knee_proximity.min_dist: 0.035
rewards.knee_proximity.sensor_name: knee_proximity
rewards.leg_proximity.min_dist: 0.02
rewards.leg_proximity.sensor_name: leg_proximity
rewards.leg_vibration.hp_hz: 3.0
rewards.leg_vibration.key: _lvib
rewards.leg_vibration.lp_hz: 10.0
rewards.leg_vibration.ramp: 24000
rewards.leg_vibration.ramp_off: 24000
rewards.self_collisions.force_threshold: 10.0
rewards.self_collisions.sensor_name: self_collision
rewards.shoulder_body_proximity.min_dist: 0.05
rewards.shoulder_body_proximity.sensor_name: shoulder_body_proximity
rewards.shoulder_chest_proximity.min_dist: 0.02
rewards.shoulder_chest_proximity.sensor_name: shoulder_chest_proximity
rewards.slip_speed.body_names: ['L_ANKLE_P_LINK', 'R_ANKLE_P_LINK']
rewards.slip_speed.sensor_name: feet_ground_contact
rewards.stairs_heading.std: 0.3
rewards.stairs_stop.std: 0.12
rewards.torso_vibration.hi: 8.0
rewards.torso_vibration.lo: 2.0
rewards.torso_vibration.ramp: 12000
rewards.wrist_thigh_proximity.min_dist: 0.05
rewards.wrist_thigh_proximity.sensor_name: wrist_thigh_proximity
```

</details>

*Written automatically by `src/mjlab/utils/training_doc.py`.*
