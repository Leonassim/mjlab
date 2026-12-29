# rhps1/stairs: 2026-12-29_10-45-57

**Status: finished at iteration 100000 (launched 2026-12-29 10:45, ended 2026-12-29 14:20)**

- Starts from: `vt14_start/model_94000.pt`
- Iterations: 94000 → 100001, 4096 robots in parallel
- Code: `1318f294`, recipe: `vt14`

## Progress

| Iteration | Up (cm) | Down (cm) | Reaches the top | Reaches the bottom | Early end | Mean reward |
|---:|---:|---:|---:|---:|---:|---:|
| 95000 | 5.5 | 6.9 | 52 % | 43 % | 46 % | -186.7 |
| 96000 | 5.8 | 6.5 | 44 % | 43 % | 48 % | -264.8 |
| 97000 | 5.9 | 6.7 | 52 % | 39 % | 49 % | -237.3 |
| 98000 | 5.8 | 6.4 | 51 % | 44 % | 47 % | -220.8 |
| 99000 | 5.8 | 6.4 | 47 % | 40 % | 49 % | -266.6 |
| 100000 | 5.9 | 6.7 | 49 % | 41 % | 49 % | -230.6 |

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

vt14: vt13 (vt12 continued on many different obstacles) plus a price on the weight leaving the ground that carries the robot.
On the corrected bench, set F, right map, vt12's 94000 falls 35 times of 72 on a block 40 cm wide moved up to 12 cm sideways: 28 times just after its first foot has landed behind the block.
One rule explains the falls on the block, at its sides and on the way down (503 single supports). Read the capture point (centre of mass + speed / sqrt(g / height)) when the other foot leaves the
ground: more than 2 cm outside the ground that carries the sole, behind it or on its outer side, 18 lost of 20; 1 to 2 cm, 7 of 13; otherwise 3 of 470. On every step down the foot lands 4 to 5 cm
closer to the other one than on flat ground, and the point comes to the outer edge of the sole. On flat ground it is 12 cm ahead of the heel and 6 cm inside the outer edge: nothing to pay there.
Same defect in the training simulator (128 robots, 81 steps down, 43 falls): point more than 9 cm outside of the ankle 26 falls of 26, 6 to 9 cm 6 of 9, under 6 cm 8 of 43; on flat ground it is 1.4 cm inside.
The third side is the front: past the toe or the far edge of the block when the other foot leaves, the robot falls forwards (vt12's 96000). With the three sides, 292 supports of 123 runs of three policies
on a block 1 m wide: more than 2 cm outside 79 lost of 79; 1 to 2 cm 7 of 9; 0 to 1 cm 1 of 8; inside 0 of 196.
One change from vt13: W_CAPT=-30, per 5 cm and per second, while a single foot carries, for a capture point less than 2 cm (CAPT_IN) inside the carried part of the sole at the back and on the outer side,
or past its front while the toe of the other foot is not there yet (CAPT_AHEAD=1), up to 10 cm.
Start: avgwf94000's model_94000, vt12's level file, DS_IT=47006, 94000 -> 100000. Means avgwh 96000, 98000, 100000. Runs before vt13, the same recipe without the price.
CPU trial (64 robots, 20 s, policy 94000): no fall, no error; the price takes 1.5 per second from climbing, 0.3 from walking, 0 from waiting; in all climb -9.5, wait -28.3, walk +15.6: climbing still pays.
The front side adds 0.1 to climbing and nothing to walking. Same trial with the policy 96000: climb -0.5, wait -26.2, walk +16.1.
To show, set F, map raised 1.5 cm, no landing check, corrected bench: block 40 cm wide moved up to 12 cm sideways at most 7 falls of 72; centred, right map, 7 of 8 crossed and at most 1 fall;
wrong maps at most 12 falls of 48; 1 m block at most 3 falls of 56; feet lifted at least 6.5 cm.
Builds on recipe `vt13`.

| Recipe setting | Value |
|---|---|
| W_CAPT | -30 |
| CAPT_IN | 0.02 |
| CAPT_AHEAD | 1 |

<details><summary>Differences from the previous run (`2026-12-29_08-21-34`): 114</summary>

| Name | Before | Now |
|---|---|---|
| stairs_capt | — | -30.0 |
| stairs_capture_point | -2.0 | 0.0 |
| stairs_edgest | — | -20.0 |
| stairs_edgesw | — | -100.0 |
| stairs_fclear | -40.0 | -10.0 |
| stairs_footback | -150.0 | — |
| stairs_inpl | — | -3.0 |
| stairs_joint_vel | -0.005 | 0.0 |
| stairs_overhang | — | -4.0 |
| stairs_restv | -30.0 | — |
| stairs_retr | — | -3.0 |
| stairs_skim | -400.0 | — |
| stairs_soleflat | -12.0 | -6.0 |
| stairs_static_balance | 1.0 | 0.0 |
| stairs_swing_clearance | 6.0 | 100.0 |
| stairs_touchdown | -8.0 | -10.0 |
| stairs_trunk | -1200.0 | -120.0 |
| stairs_upright | -2.0 | 0.0 |
| MJLAB_RESUME_LR | 0 | 1e-4 |
| MJLAB_RESUME_STD | 0 | — |
| AUTO_STD | 1.0,0.6:0.1:0.4 | — |
| CRITIC_STATE | 1 | — |
| DRIVE_SCALE | 0.35,0.8 | 0.6,0.85 |
| FULL_HISTORY | 10 | — |
| LEAN_FREE | 25 | — |
| LEAN_N | 60 | — |
| LEGS_ONLY | 1 | — |
| LEG_TERRAIN | — | KNEE_P,ANKLE_R |
| LEG_VIB_RAMP_OFF | 24000 | — |
| PUSH_XY | 0.5 | 0.15 |
| REWARD_FLOOR | -100 | -30 |
| AUTO | stairs_touchdown,stairs_impact,stairs_vz,stairs_vinst,stairs_fclear:0:0.25;action_rate_l2,ankle_vibration,leg_vibration,torso_vibration,roll_rate,target_vibration:0.15:0.4;stairs_trunk:0:0.7;stairs_pdrift,stairs_soleflat,stairs_roll,stairs_hike,stairs_skim,stairs_stop,stairs_stoppose,stairs_stillslip:0.35:0.6;push_robot:0:0.6;lean_robot:0.6:1.0;speed_range:0.6:1.0 | — |
| AUTO_DOWN | 0.45 | — |
| AUTO_IT | 3000 | — |
| AUTO_P0 | 0.6 | — |
| AUTO_UP | 0.6 | — |
| BWC_RAMP | 72000 | 0 |
| CAPT_AHEAD | — | 1 |
| CAPT_IN | — | 0.02 |
| CLEAR_H | 0.08 | — |
| CLEAR_ONCE | — | 1 |
| CLEAR_TOE | — | 0.04 |
| EDGE_M | — | 0.04 |
| EDGE_UP | — | 1 |
| FRAC | 0 | 0.3 |
| INIT_LEVEL | 0 | 4 |
| KNEE_FLEX_DESC | — | 45 |
| KNEE_FLEX_H_DESC | — | 2.5 |
| LAND_CAP | 20 | 3 |
| LAND_RAMP | 144000 | 72000 |
| LAND_RAMP_OFF | 0 | 72000 |
| LAND_SHAPE | log | lin |
| LVL_MAX | 6 | 10 |
| OBST_BOXW | — | 0.35,0.7 |
| OBST_FRAC | 0.3 | 0.5 |
| OBST_H | 0.005,0.03 | — |
| OBST_LAT | — | 0.6 |
| OBST_N0 | 2 | — |
| OBST_P | — | 0.5,0.15,0.175,0.175 |
| OBST_SIDES | — | 4 |
| OBST_SLOPE | — | 0.3 |
| OBST_SLOPE_COLS | — | 4 |
| OBST_TILT | — | 4 |
| OBST_TILT_P | — | 0.5 |
| OSEQ_FWD_STEPS | — | 0 |
| OSEQ_GRACE | 0.8 | — |
| OSEQ_SPEED | 0.6,2.0,1.3,1.3,1.3 | — |
| OSEQ_STALL | 0.5 | 0.3 |
| OSEQ_V | 0.12,0.12,0.12,0.3 | — |
| OSEQ_WIN | 1.8 | 1.0 |
| OVERHANG_FREE | — | -0.015 |
| PDRIFT_FREE_H | — | 1.5 |
| PDRIFT_STAIRS | — | 0 |
| PDRIFT_TAU | 3 | — |
| PUSH_FREE_MAP | — | 1 |
| PUSH_FREE_TERMS | stairs_trunk,stairs_roll,stairs_hike,stairs_stillslip,stairs_stance,stairs_overspeed,stairs_skim,stairs_fclear,stairs_vinst,stairs_vz,stairs_soleflat,stairs_pdrift,roll_rate,stairs_bwc_swing_foot | stairs_trunk,stairs_roll,stairs_hike,stairs_stillslip,stairs_stance,stairs_overspeed,stairs_soleflat,stairs_pdrift,roll_rate |
| PUSH_START_P | 0.5 | — |
| REPLAY_P | 0.2 | 0.5 |
| SAT_RAMP | 72000 | 0 |
| SAT_T0 | 1.0 | 0 |
| SCAN_DX | — | 0.01 |
| SCAN_FIELD | — | 0.018 |
| SCAN_FIELD_L | — | 0.25 |
| SCAN_UNC_RAMP | — | 0 |
| SKIM_STOP | 1 | — |
| SKIM_T | 2.0 | — |
| SOLEFLAT_LEAD | — | 1 |
| SOLEFLAT_LOAD_ST | — | 0.6 |
| SOLEFLAT_REL | — | 1 |
| STRIDE_MIN | — | 0.05 |
| SWINGH_H | 0.07 | 0.08 |
| SWINGK_PROG | — | 0.1 |
| TD_VMAX | 0.06 | 0.13 |
| TREADS | — | 0.27,0.30,0.33,0.36 |
| TRUNK_DEAD | 4 | 5 |
| TRUNK_FWD | — | 15 |
| TRUNK_FWD_DESC | — | 15 |
| T_STEP | 0.8 | 1.0 |
| WRONG_BRIEF | 0 | — |
| WRONG_CHECK | — | 0.03 |
| WRONG_P | 1 | 0.5 |
| WRONG_SET | blind | moved,height,relief,blind,ghost |
| WRONG_T | 0 | — |
| WSCHED |  | stairs_impact,leg_vibration,torso_vibration,roll_rate,stairs_retr:47006:2000;push_robot:80011:2000 |
| TGT_VIB_RAMP | 0 | 1 |
| VALUE_CLIP | 0 | — |
| agent.actor.distribution_cfg.class_name | mjlab.tasks.tracking.config.rhps1.learner:LegsGaussian | GaussianDistribution |
| agent.algorithm.entropy_coef | 0.002 | 0.0 |
| agent.algorithm.use_clipped_value_loss | False | True |
| agent.max_iterations | 4001 | 6001 |
| events.lean_robot.newtons | 60.0 | — |
| events.push_robot.velocity_range.x | [-0.5, 0.5] | [-0.15, 0.15] |
| events.push_robot.velocity_range.y | [-0.5, 0.5] | [-0.15, 0.15] |
| rewards.leg_vibration.ramp_off | 24000 | 0 |

</details>

## Rewards (what to do)

| Weight | What | Name | Ramp |
|---:|---|---|---|
| 100 | lifting the foot high enough above the step | `stairs_swing_clearance` | fixed |
| 60 | getting closer to the goal (each distance gained is paid once) | `stairs_progress` | fixed |
| 60 | on flat ground, moving in the commanded direction | `stairs_oprog` | fixed |
| 50 | reaching the end of the stairs (paid once) | `stairs_arrival` | fixed |
| 40 | W_SWINGH: unloaded sole height over the ground, linear up to SWINGH_H then flat, times min(/v_xy/ / SWINGH_V, 1), | `stairs_swingh` | fixed |
| 24 | on flat ground, following the commanded velocity | `stairs_otrack` | fixed |
| 20 | taking enough time between two steps | `stairs_cadence` | fixed |
| 10 | stopping cleanly when the command is zero | `stairs_stop` | fixed |
| 10 | putting a foot on a new step | `stairs_tread` | fixed |
| 10 | when stopped, going back to the rest posture | `stairs_stoppose` | fixed |
| 8 | bending the knee of the leg in the air | `stairs_swingk` | fixed |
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
| -100 | W_EDGESW (< 0): foot in the air that passes an edge with less than EDGE_M of height, times its horizontal speed: the cos | `stairs_edgesw` | fixed |
| -60 | feet sliding while stopped | `stairs_stillslip` | fixed |
| -30 | leg vibration | `leg_vibration` | 0 to 100 % from iteration 47006 to 49006 |
| -30 | going faster than asked | `stairs_overspeed` | fixed |
| -30 | landing force too high | `stairs_impact` | 0 to 100 % from iteration 47006 to 49006 |
| -30 | W_CAPT (< 0): on one foot, capture point behind the ground that carries the sole or on its outer side, where no step of  | `stairs_capt` | fixed |
| -20 | foot sliding on the ground | `slip_speed` | fixed |
| -20 | pelvis vibration | `torso_vibration` | 0 to 100 % from iteration 47006 to 49006 |
| -20 | standing still while asked to move | `stairs_stall` | fixed |
| -20 | foot in the air tilted too much | `stairs_bwc_swing_foot` | fixed |
| -20 | foot staying in the air too long | `stairs_long_swing` | fixed |
| -20 | W_EDGEST (< 0): loaded sole with an edge within EDGE_M of its outline: share of the cells there that are not at its leve | `stairs_edgest` | fixed |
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
| -2 | wrist too close to the thigh | `wrist_thigh_proximity` | fixed |
| -2 | ankle outside the range of the reference walk | `stairs_bwc_ankle` | fixed |
| -2 | legs slowly drifting away from the default posture | `stairs_pdrift` | fixed |
| -2 | leg touching the stairs | `stairs_leg_contact` | fixed |
| -1 | stance foot tipping | `stairs_foot_tip` | fixed |
| -0.00625 | commands changing too fast from one step to the next | `action_rate_l2` | fixed |

On top of the rewards: direct penalty on trembling commands (4-20 Hz), weight 12.

## Curriculum

- **Step height**: 0.5 to 9.7 cm (levels 0 to 10, about 0.9 cm per level). Starts between levels 0 and 4, or at the previous run's levels on a resume.
- A robot goes up one level when it reaches the end without falling, and down one level when it covers less than half of the way.
- **Step depth**: 27, 30, 33, 36 cm.
- **Start**: 0.3 - 2.0 m from the stairs, turned by up to ±30°.
- **Terrain**: 30 % stairs, the rest is flat.
- **Weights that increase gradually**: `stairs_impact` 0 to 100 % from iteration 47006 to 49006; `leg_vibration` 0 to 100 % from iteration 47006 to 49006; `torso_vibration` 0 to 100 % from iteration 47006 to 49006; `roll_rate` 0 to 100 % from iteration 47006 to 49006; `stairs_retr` 0 to 100 % from iteration 47006 to 49006; `push_robot` 0 to 100 % from iteration 80011 to 82011.

## Commands

- `motion`: resampling_time_range [1000000000.0, 1000000000.0], pose_range.x [-0.0125, 0.0125], pose_range.y [-0.0125, 0.0125], pose_range.z [-0.0025, 0.0025], pose_range.roll [-0.025, 0.025], pose_range.pitch [-0.025, 0.025], pose_range.yaw [-0.05, 0.05], velocity_range.x [-0.125, 0.125], velocity_range.y [-0.125, 0.125], velocity_range.z [-0.05, 0.05], velocity_range.roll [-0.13, 0.13], velocity_range.pitch [-0.13, 0.13]

## Randomised

- sensor noise, sensor bias, motor gains, ground friction, center of mass, pushes
- push strength (1 = normal): 0.2
- command delay, at least (ms): 5
- command delay, up to (ms): 25
- mass added to the chest (kg): 3 to 6
- friction: 0.3 to 1.2
- hip roll stiffness (N·m/rad): 5800 to 8500
- height map error (m): 0.018
- height map noise (m): 0
- share of the episodes whose height map turns wrong: 0.5
- posture task stiffness: 1000

| What | When | Name | Values |
|---|---|---|---|
| Randomize encoder bias to simulate joint encoder calibration errors. | startup | `encoder_bias` | bias_range [-0.01, 0.01] |
| Randomize geom friction. | startup | `foot_friction` | operation abs, ranges [0.3, 1.2], shared_random True |
| Randomize body COM offset (body_ipos). | startup | `base_com` | operation add, ranges.0 [-0.049, -0.025], ranges.1 [-0.05, 0.05], ranges.2 [-0.05, 0.05] |
| Randomize body mass. | startup | `chest_mass` | operation add, ranges [3.0, 6.0] |
| Draw the estimator offsets held for the episode. | reset | `obs_bias` | lin 0.1, grav 0.03 |
| Randomize PD stiffness and damping gains. | reset | `pd_gains` | kp_range [0.8, 1.2], kd_range [0.8, 1.2] |
| push robot | interval | `push_robot` | velocity_range.x [-0.15, 0.15], velocity_range.y [-0.15, 0.15], velocity_range.z [-0.04, 0.04], velocity_range.roll [-0.104, 0.104], velocity_range.pitch [-0.104, 0.104], velocity_range.yaw [-0.156, 0.156] |

## An episode ends on

- normal end of the episode
- fall
- too long on one leg
- motors saturated for too long

<details><summary>All settings</summary>

Learning: gamma 0.99, lambda 0.95, entropy 0.0, seed 7, 10 s episodes.
- running reward never below -30 per second, the fall cost apart

```
MJLAB_MOTION_FILE=docs/bwc_motion_v3.npz
MJLAB_RESUME_LR=1e-4
RHPS1_ABLATION=p0+hist5+mirror+masscom+prox+instr+swt+fclr+comshift+clock+steplen+swingbonus+descent
RHPS1_ACTION_DELAY_MIN_MS=5
RHPS1_ACTION_DELAY_MS=25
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
RHPS1_DECIMATION=4
RHPS1_DESCENT_LIMIT=0.12
RHPS1_DOUBLE_SUPPORT_W=2
RHPS1_DRIVE=cyl
RHPS1_DRIVE_GAINS_ANKLE=19,0.02
RHPS1_DRIVE_GAINS_CROTCH=52,0.02
RHPS1_DRIVE_GAINS_KNEE=13,0.02
RHPS1_DRIVE_ROT=KNEE
RHPS1_DRIVE_ROTOR=1
RHPS1_DRIVE_SCALE=0.6,0.85
RHPS1_FEET_HEIGHT_STD=0.015
RHPS1_FEET_HEIGHT_W=5
RHPS1_FOOT_FRICTION=1.0
RHPS1_FOOT_SOLREF=-1500,-20
RHPS1_FRICTION_RANGE=0.3,1.2
RHPS1_FUSE_ACT=1
RHPS1_HEADING_W=1
RHPS1_HOLD_LAST_ACTION=1
RHPS1_IMPRATIO=100
RHPS1_KL_CLIP=10
RHPS1_LEG_COLLISIONS=1
RHPS1_LEG_TERRAIN=KNEE_P,ANKLE_R
RHPS1_LEG_VIB_RAMP=0
RHPS1_LEG_VIB_W=-30
RHPS1_LINK_ARMATURE=0.03
RHPS1_LOWLEVEL_LAG=1
RHPS1_MIRROR=1
RHPS1_NOSLIP_W=3
RHPS1_PHYS_DT=0.005
RHPS1_POSTURE_K=1000
RHPS1_POSTURE_K_HI=0
RHPS1_PUSH_EVERY=4,8
RHPS1_PUSH_SCALE=0.2
RHPS1_PUSH_XY=0.15
RHPS1_REWARD_FLOOR=-30
RHPS1_ROBUST=obs,bias,gains,friction,com,push
RHPS1_ROLL_RATE_W=-120
RHPS1_SCAN_ENC=128,32
RHPS1_SERIES_DAMP_ANKLE_P=0.003,0.03
RHPS1_SERIES_DAMP_ANKLE_R=0.001,0.02
RHPS1_SERIES_DAMP_CROTCH_P=0.05,0.10
RHPS1_SERIES_DAMP_CROTCH_R=0.05,0.10
RHPS1_SERIES_DAMP_CROTCH_Y=0.001,0.02
RHPS1_SERIES_DAMP_KNEE=0.01,0.04
RHPS1_SERIES_K_ANKLE_P=1100,4500
RHPS1_SERIES_K_ANKLE_R=500,2000
RHPS1_SERIES_K_CROTCH_P=5800,8500
RHPS1_SERIES_K_CROTCH_R=5800,8500
RHPS1_SERIES_K_CROTCH_Y=1800,2600
RHPS1_SERIES_K_KNEE=7000,10300
RHPS1_SLIP_SPEED_W=-20
RHPS1_SOLVER=10,20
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
RHPS1_STAIRS_CAPT_AHEAD=1
RHPS1_STAIRS_CAPT_IN=0.02
RHPS1_STAIRS_CLEAR_FWD=1
RHPS1_STAIRS_CLEAR_ONCE=1
RHPS1_STAIRS_CLEAR_TOE=0.04
RHPS1_STAIRS_CLIMB_FRAC=0.6
RHPS1_STAIRS_CRITIC_CMD=1
RHPS1_STAIRS_DESC_EDGE=0.2,0.8
RHPS1_STAIRS_EDGE_M=0.04
RHPS1_STAIRS_EDGE_UP=1
RHPS1_STAIRS_EPISODE_S=32
RHPS1_STAIRS_FALL_S0=0.15
RHPS1_STAIRS_FCLEAR_RAMP=1
RHPS1_STAIRS_FLAT_RL=1
RHPS1_STAIRS_FOOTHOLD_PRE=1
RHPS1_STAIRS_FOOTHOLD_REL=1
RHPS1_STAIRS_FPEAK_SUB=1
RHPS1_STAIRS_FRAC=0.3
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
RHPS1_STAIRS_LVL_MAX=10
RHPS1_STAIRS_MID_DESC_P=0.5
RHPS1_STAIRS_MODE_FIXED=1
RHPS1_STAIRS_OBST_BOXW=0.35,0.7
RHPS1_STAIRS_OBST_COLS=8
RHPS1_STAIRS_OBST_FRAC=0.5
RHPS1_STAIRS_OBST_LAT=0.6
RHPS1_STAIRS_OBST_P=0.5,0.15,0.175,0.175
RHPS1_STAIRS_OBST_SIDES=4
RHPS1_STAIRS_OBST_SLOPE=0.3
RHPS1_STAIRS_OBST_SLOPE_COLS=4
RHPS1_STAIRS_OBST_TILT=4
RHPS1_STAIRS_OBST_TILT_P=0.5
RHPS1_STAIRS_ONE_LEG_T=2.0
RHPS1_STAIRS_OSEQ_FWD_STEPS=0
RHPS1_STAIRS_OSEQ_N=3,4
RHPS1_STAIRS_OSEQ_P=0.8
RHPS1_STAIRS_OSEQ_STALL=0.3
RHPS1_STAIRS_OSEQ_STANCE_TOL=0.25
RHPS1_STAIRS_OSEQ_T=5.0,9.0
RHPS1_STAIRS_OSEQ_WIN=1.0
RHPS1_STAIRS_OSEQ_YAW_SS=1
RHPS1_STAIRS_OVERHANG_FREE=-0.015
RHPS1_STAIRS_PAUSE_P=0.5
RHPS1_STAIRS_PDRIFT_FREE=0.02
RHPS1_STAIRS_PDRIFT_FREE_H=1.5
RHPS1_STAIRS_PDRIFT_REF=stance
RHPS1_STAIRS_PDRIFT_STAIRS=0
RHPS1_STAIRS_PDRIFT_STD=0.05
RHPS1_STAIRS_PUSH_FREE_LAND=0
RHPS1_STAIRS_PUSH_FREE_MAP=1
RHPS1_STAIRS_PUSH_FREE_TERMS=stairs_trunk,stairs_roll,stairs_hike,stairs_stillslip,stairs_stance,stairs_overspeed,stairs_soleflat,stairs_pdrift,roll_rate
RHPS1_STAIRS_REPLAY_P=0.5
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
RHPS1_STAIRS_SOLEFLAT_REL=1
RHPS1_STAIRS_STAIR_PAUSE_P=0.5
RHPS1_STAIRS_STALL_DESC_X=2
RHPS1_STAIRS_STALL_S=2
RHPS1_STAIRS_STANCE_W0=0.216
RHPS1_STAIRS_STAND_P=0.1
RHPS1_STAIRS_STATIC_AIR=1.2
RHPS1_STAIRS_STOP_COM_X=0.045
RHPS1_STAIRS_STOP_DS=1
RHPS1_STAIRS_STRIDE_MIN=0.05
RHPS1_STAIRS_SWINGH_FWD=0.6
RHPS1_STAIRS_SWINGH_H=0.08
RHPS1_STAIRS_SWINGH_LOW=1
RHPS1_STAIRS_SWINGH_TRK=1
RHPS1_STAIRS_SWINGK_PROG=0.1
RHPS1_STAIRS_SWING_MAX=1.2
RHPS1_STAIRS_TD_PUSH_FREE=1.5
RHPS1_STAIRS_TD_VMAX=0.13
RHPS1_STAIRS_TREADS=0.27,0.30,0.33,0.36
RHPS1_STAIRS_TRQ_FRAC=0.9
RHPS1_STAIRS_TRQ_SHAPE=lin
RHPS1_STAIRS_TRUNK_DEAD=5
RHPS1_STAIRS_TRUNK_FWD=15
RHPS1_STAIRS_TRUNK_FWD_DESC=15
RHPS1_STAIRS_T_STEP=1.0
RHPS1_STAIRS_UP_LOAD=0.15
RHPS1_STAIRS_VCAP=0.12
RHPS1_STAIRS_VEL_TAU=1.0
RHPS1_STAIRS_VMAX=0.15
RHPS1_STAIRS_WRONG_CHECK=0.03
RHPS1_STAIRS_WRONG_P=0.5
RHPS1_STAIRS_WRONG_SET=moved,height,relief,blind,ghost
RHPS1_STAIRS_WSCHED=stairs_impact,leg_vibration,torso_vibration,roll_rate,stairs_retr:47006:2000;push_robot:80011:2000
RHPS1_STAIRS_W_AIR=1
RHPS1_STAIRS_W_ALIVE=2
RHPS1_STAIRS_W_ARRIVAL=50
RHPS1_STAIRS_W_BWC_ANKLE=-2
RHPS1_STAIRS_W_BWC_JV=-8
RHPS1_STAIRS_W_BWC_SWING=-20
RHPS1_STAIRS_W_CAD=20
RHPS1_STAIRS_W_CAPT=-30
RHPS1_STAIRS_W_CLEAR=100
RHPS1_STAIRS_W_CP=0
RHPS1_STAIRS_W_DS=0
RHPS1_STAIRS_W_EDGEST=-20
RHPS1_STAIRS_W_EDGESW=-100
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
RHPS1_STAIRS_W_SWINGH=40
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
RHPS1_TGT_VIB_RAMP=1
RHPS1_TGT_VIB_START=0
RHPS1_TGT_VIB_W=12
RHPS1_TORSO_VIB_RAMP=0
RHPS1_TORSO_VIB_W=-20
RHPS1_VEL_FF=CROTCH_R:0.75,CROTCH_P:0.75,KNEE:0.98,ANKLE:1
RHPS1_VEL_LIMITS=robot
RHPS1_WAIKO=1
RHPS1_WARP_ACT=1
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
agent.algorithm.entropy_coef: 0.0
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
agent.max_iterations: 6001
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
commands.motion.standing_start_prob: 0.8
commands.motion.velocity_range.pitch: [-0.13, 0.13]
commands.motion.velocity_range.roll: [-0.13, 0.13]
commands.motion.velocity_range.x: [-0.125, 0.125]
commands.motion.velocity_range.y: [-0.125, 0.125]
commands.motion.velocity_range.yaw: [-0.195, 0.195]
commands.motion.velocity_range.z: [-0.05, 0.05]
decimation: 4
envs: 4096
events.base_com.operation: add
events.base_com.ranges.0: [-0.049, -0.025]
events.base_com.ranges.1: [-0.05, 0.05]
events.base_com.ranges.2: [-0.05, 0.05]
events.chest_mass.operation: add
events.chest_mass.ranges: [3.0, 6.0]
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
events.push_robot.velocity_range.x: [-0.15, 0.15]
events.push_robot.velocity_range.y: [-0.15, 0.15]
events.push_robot.velocity_range.yaw: [-0.156, 0.156]
events.push_robot.velocity_range.z: [-0.04, 0.04]
rewards.ankle_vibration.hp_hz: 3.0
rewards.ankle_vibration.joint_names: ['L_ANKLE_R', 'L_ANKLE_P', 'R_ANKLE_R', 'R_ANKLE_P']
rewards.ankle_vibration.lp_hz: 10.0
rewards.crotch_proximity.min_dist: 0.04
rewards.crotch_proximity.sensor_name: crotch_proximity
rewards.knee_proximity.min_dist: 0.035
rewards.knee_proximity.sensor_name: knee_proximity
rewards.leg_proximity.min_dist: 0.02
rewards.leg_proximity.sensor_name: leg_proximity
rewards.leg_vibration.hp_hz: 3.0
rewards.leg_vibration.key: _lvib
rewards.leg_vibration.lp_hz: 10.0
rewards.leg_vibration.ramp: 0
rewards.leg_vibration.ramp_off: 0
rewards.self_collisions.force_threshold: 10.0
rewards.self_collisions.sensor_name: self_collision
rewards.slip_speed.body_names: ['L_ANKLE_P_LINK', 'R_ANKLE_P_LINK']
rewards.slip_speed.sensor_name: feet_ground_contact
rewards.stairs_heading.std: 0.3
rewards.stairs_stop.std: 0.12
rewards.torso_vibration.hi: 8.0
rewards.torso_vibration.lo: 2.0
rewards.torso_vibration.ramp: 0
rewards.wrist_thigh_proximity.min_dist: 0.05
rewards.wrist_thigh_proximity.sensor_name: wrist_thigh_proximity
```

</details>

*Written automatically by `src/mjlab/utils/training_doc.py`.*
