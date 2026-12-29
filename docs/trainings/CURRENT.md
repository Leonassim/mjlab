# g1/velocity: 2026-12-29_17-56-51

**Status: finished at iteration 8000 (launched 2026-12-29 17:56, ended 2026-12-29 19:50)**

- Starts from: scratch
- Iterations: 0 → 8001, 4096 robots in parallel
- Code: `0e540afc`, recipe: `g1_t90`

## Progress

| Iteration | terrain levels/down | terrain levels/flat | terrain levels/max | terrain levels/mean | terrain levels/up | angular momentum mean | landing force mean | Early end | Mean reward |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 0.000435 | 0.0477 | 1.96 | 0.0102 | 0.00127 | 1.14 | 191 | 19 % | 42.0 |
| 2000 | 0.0485 | 1.78 | 9 | 0.41 | 0.0888 | 1.07 | 195 | 15 % | 49.5 |
| 3000 | 0.385 | 4.13 | 9 | 1.39 | 1.02 | 1.12 | 205 | 15 % | 49.4 |
| 4000 | 1.15 | 5.06 | 9 | 2.43 | 2.39 | 1.12 | 211 | 12 % | 55.2 |
| 5000 | 1.95 | 5.63 | 9 | 3.11 | 3 | 1.09 | 216 | 6 % | 61.3 |
| 6000 | 2.99 | 5.72 | 9 | 3.73 | 3.48 | 1.09 | 223 | 5 % | 67.5 |
| 7000 | 3.57 | 5.93 | 9 | 4.09 | 3.69 | 1.1 | 229 | 5 % | 67.5 |
| 8000 | 3.9 | 5.91 | 9 | 4.13 | 3.48 | 1.09 | 230 | 5 % | 68.0 |

Early end: share of the episodes that did not last until the end, mostly falls.

<!-- bench -->
<!-- /bench -->

## What changes

G1 with slow steps, light map noise: each foot stays in the air 0.9 s, as on a heavy robot with geared drives. g1_t60 and g1_t30 are the same with 0.6 and 0.3 s.
Question: is the map error a robot survives set by the time of a step? Once the other foot is in the air, a capture point that lies d outside the ground carrying the sole moves away as exp(T / tau),
tau = sqrt(height of the centre of mass / g) = 0.27 s here; the next foot catches it if d exp(T / tau) is less than its reach, about 35 cm.
Expected, written before the training: robots lost from 1.2 cm outside at 0.9 s, 4 cm at 0.6 s, 11 cm at 0.3 s (half of them, scripts/stairs/g1_maperr.py with G1_STEP set as here).
From scratch, 8000 iterations, about 2 h. Launch as g1_blocks.env, with the variables of this file exported.

| Recipe setting | Value |
|---|---|
| G1_STEP | 0.9,2 |
| G1_VX | 0.1,0.5 |

<details><summary>Differences from the previous run (`2026-12-29_06-26-10`): 10</summary>

| Name | Before | Now |
|---|---|---|
| step_timing | — | 2.0 |
| G1_STEP | — | 0.9,2 |
| G1_TAG | /g1b_lvl | /g1q_g1_t90_s1_lvl |
| G1_VX | — | 0.1,0.5 |
| agent.upload_last_only | — | False |
| commands.twist.ranges.ang_vel_z | [-0.5, 0.5] | [-0.3, 0.3] |
| commands.twist.ranges.lin_vel_x | [-0.3, 0.8] | [0.1, 0.5] |
| commands.twist.ranges.lin_vel_y | [-0.3, 0.3] | [-0.1, 0.1] |
| rewards.step_timing.both | — | 0.1 |
| rewards.step_timing.swing | — | 0.9 |

</details>

## Rewards (what to do)

| Weight | What | Name | Ramp |
|---:|---|---|---|
| 2 | Reward for tracking the commanded base linear velocity. | `track_linear_velocity` | fixed |
| 2 | Reward heading error for heading-controlled envs, angular velocity for others. | `track_angular_velocity` | fixed |
| 2 | Share of the feet in the air or on the ground as the clock says. | `step_timing` | fixed |
| 1 | Reward for keeping the base upright. | `upright` | fixed |
| 1 | Penalize deviation from default pose with speed-dependent tolerance. | `pose` | fixed |

## Penalties (what to avoid)

| Weight | What | Name | Ramp |
|---:|---|---|---|
| -2 | Penalize deviation from target clearance height, weighted by foot velocity. | `foot_clearance` | fixed |
| -1 | Penalize joint positions if they cross the soft limits. | `dof_pos_limits` | fixed |
| -1 | the robot touches itself | `self_collisions` | fixed |
| -0.25 | Penalize deviation from target swing height, evaluated at landing. | `foot_swing_height` | fixed |
| -0.1 | commands changing too fast from one step to the next | `action_rate_l2` | fixed |
| -0.1 | Penalize foot sliding (xy velocity while in contact). | `foot_slip` | fixed |
| -0.05 | Penalize excessive body angular velocities. | `body_ang_vel` | fixed |
| -0.02 | Penalize whole-body angular momentum to encourage natural arm swing. | `angular_momentum` | fixed |
| -0.02 | Penalize the acceleration of the actions using L2 squared kernel. | `action_acc_l2` | fixed |
| -2e-05 | Penalize joint torques applied on the articulation using L2 squared kernel. | `joint_torques_l2` | fixed |
| -1e-05 | Penalize high impact forces at landing to encourage soft footfalls. | `soft_landing` | fixed |

## Curriculum

- **Promote or demote envs by distance walked relative to distance commanded.** (`terrain_levels`): command_name twist

## Commands

- `twist`: resampling_time_range [3.0, 8.0], ranges.lin_vel_x [0.1, 0.5], ranges.lin_vel_y [-0.1, 0.1], ranges.ang_vel_z [-0.3, 0.3], ranges.heading [-3.141593, 3.141593]

## Randomised


| What | When | Name | Values |
|---|---|---|---|
| Reset root state for floating-base or mocap fixed-base entities. | reset | `reset_base` | pose_range.x [-0.5, 0.5], pose_range.y [-0.5, 0.5], pose_range.z [0.01, 0.05], pose_range.yaw [-3.14, 3.14] |
| reset robot joints | reset | `reset_robot_joints` | position_range [0.0, 0.0], velocity_range [0.0, 0.0] |
| Push an entity by overwriting its root velocity with a sampled offset. | interval | `push_robot` | velocity_range.x [-0.5, 0.5], velocity_range.y [-0.5, 0.5], velocity_range.z [-0.4, 0.4], velocity_range.roll [-0.52, 0.52], velocity_range.pitch [-0.52, 0.52], velocity_range.yaw [-0.78, 0.78] |
| Randomize geom friction. | startup | `foot_friction` | operation abs, ranges [0.3, 1.2], shared_random True |
| Randomize encoder bias to simulate joint encoder calibration errors. | startup | `encoder_bias` | bias_range [-0.015, 0.015] |
| Randomize body COM offset (body_ipos). | startup | `base_com` | operation add, ranges.0 [-0.025, 0.025], ranges.1 [-0.025, 0.025], ranges.2 [-0.03, 0.03] |

## An episode ends on

- normal end of the episode
- fell over
- out of terrain bounds

<details><summary>All settings</summary>

Learning: gamma 0.99, lambda 0.95, entropy 0.01, seed 1, 20 s episodes.

```
G1_STEP=0.9,2
G1_TAG=/g1q_g1_t90_s1_lvl
G1_VX=0.1,0.5
actions.joint_pos.actuator_names: ['.*']
actions.joint_pos.entity_name: robot
actions.joint_pos.offset: 0.0
actions.joint_pos.preserve_order: False
actions.joint_pos.scale..*_ankle_pitch_joint: 0.438577
actions.joint_pos.scale..*_ankle_roll_joint: 0.438577
actions.joint_pos.scale..*_elbow_joint: 0.438577
actions.joint_pos.scale..*_hip_pitch_joint: 0.547546
actions.joint_pos.scale..*_hip_roll_joint: 0.350661
actions.joint_pos.scale..*_hip_yaw_joint: 0.547546
actions.joint_pos.scale..*_knee_joint: 0.350661
actions.joint_pos.scale..*_shoulder_pitch_joint: 0.438577
actions.joint_pos.scale..*_shoulder_roll_joint: 0.438577
actions.joint_pos.scale..*_shoulder_yaw_joint: 0.438577
actions.joint_pos.scale..*_wrist_pitch_joint: 0.074501
actions.joint_pos.scale..*_wrist_roll_joint: 0.438577
actions.joint_pos.scale..*_wrist_yaw_joint: 0.074501
actions.joint_pos.scale.waist_pitch_joint: 0.438577
actions.joint_pos.scale.waist_roll_joint: 0.438577
actions.joint_pos.scale.waist_yaw_joint: 0.547546
actions.joint_pos.transmission_type: TransmissionType.JOINT
actions.joint_pos.use_default_offset: True
agent.actor.activation: elu
agent.actor.class_name: MLPModel
agent.actor.distribution_cfg.class_name: GaussianDistribution
agent.actor.distribution_cfg.init_std: 1.0
agent.actor.distribution_cfg.std_type: scalar
agent.actor.hidden_dims: [512, 256, 128]
agent.actor.obs_normalization: True
agent.actor.rnn_hidden_dim: 256
agent.actor.rnn_num_layers: 1
agent.algorithm.class_name: PPO
agent.algorithm.clip_param: 0.2
agent.algorithm.desired_kl: 0.01
agent.algorithm.entropy_coef: 0.01
agent.algorithm.gamma: 0.99
agent.algorithm.lam: 0.95
agent.algorithm.learning_rate: 0.001
agent.algorithm.max_grad_norm: 1.0
agent.algorithm.normalize_advantage_per_mini_batch: False
agent.algorithm.num_learning_epochs: 5
agent.algorithm.num_mini_batches: 4
agent.algorithm.optimizer: adam
agent.algorithm.schedule: adaptive
agent.algorithm.share_cnn_encoders: False
agent.algorithm.use_clipped_value_loss: True
agent.algorithm.value_loss_coef: 1.0
agent.class_name: OnPolicyRunner
agent.critic.activation: elu
agent.critic.class_name: MLPModel
agent.critic.hidden_dims: [512, 256, 128]
agent.critic.obs_normalization: True
agent.critic.rnn_hidden_dim: 256
agent.critic.rnn_num_layers: 1
agent.experiment_name: g1_velocity
agent.logger: wandb
agent.max_iterations: 8001
agent.num_steps_per_env: 24
agent.obs_groups.actor: ['actor']
agent.obs_groups.critic: ['critic']
agent.save_interval: 250
agent.seed: 1
agent.upload_last_only: False
agent.upload_model: False
agent.wandb_project: mjlab
agent.wandb_tags: []
commands.twist.entity_name: robot
commands.twist.heading_command: True
commands.twist.heading_control_stiffness: 0.5
commands.twist.init_velocity_prob: 0.0
commands.twist.ranges.ang_vel_z: [-0.3, 0.3]
commands.twist.ranges.heading: [-3.141593, 3.141593]
commands.twist.ranges.lin_vel_x: [0.1, 0.5]
commands.twist.ranges.lin_vel_y: [-0.1, 0.1]
commands.twist.rel_forward_envs: 0.2
commands.twist.rel_heading_envs: 0.3
commands.twist.rel_standing_envs: 0.1
commands.twist.rel_world_envs: 0.0
commands.twist.resampling_time_range: [3.0, 8.0]
commands.twist.use_gamepad: False
curriculum.terrain_levels.command_name: twist
decimation: 4
envs: 4096
events.base_com.operation: add
events.base_com.ranges.0: [-0.025, 0.025]
events.base_com.ranges.1: [-0.025, 0.025]
events.base_com.ranges.2: [-0.03, 0.03]
events.encoder_bias.bias_range: [-0.015, 0.015]
events.foot_friction.operation: abs
events.foot_friction.ranges: [0.3, 1.2]
events.foot_friction.shared_random: True
events.push_robot.velocity_range.pitch: [-0.52, 0.52]
events.push_robot.velocity_range.roll: [-0.52, 0.52]
events.push_robot.velocity_range.x: [-0.5, 0.5]
events.push_robot.velocity_range.y: [-0.5, 0.5]
events.push_robot.velocity_range.yaw: [-0.78, 0.78]
events.push_robot.velocity_range.z: [-0.4, 0.4]
events.reset_base.pose_range.x: [-0.5, 0.5]
events.reset_base.pose_range.y: [-0.5, 0.5]
events.reset_base.pose_range.yaw: [-3.14, 3.14]
events.reset_base.pose_range.z: [0.01, 0.05]
events.reset_robot_joints.position_range: [0.0, 0.0]
events.reset_robot_joints.velocity_range: [0.0, 0.0]
rewards.air_time.command_name: twist
rewards.air_time.command_threshold: 0.5
rewards.air_time.sensor_name: feet_ground_contact
rewards.air_time.threshold_max: 0.5
rewards.air_time.threshold_min: 0.05
rewards.angular_momentum.sensor_name: robot/root_angmom
rewards.foot_clearance.command_name: twist
rewards.foot_clearance.command_threshold: 0.05
rewards.foot_clearance.height_sensor_name: foot_height_scan
rewards.foot_clearance.target_height: 0.1
rewards.foot_slip.command_name: twist
rewards.foot_slip.command_threshold: 0.05
rewards.foot_slip.sensor_name: feet_ground_contact
rewards.foot_swing_height.command_name: twist
rewards.foot_swing_height.command_threshold: 0.05
rewards.foot_swing_height.height_sensor_name: foot_height_scan
rewards.foot_swing_height.sensor_name: feet_ground_contact
rewards.foot_swing_height.target_height: 0.1
rewards.pose.command_name: twist
rewards.pose.running_threshold: 1.5
rewards.pose.std_running..*ankle_pitch.*: 0.35
rewards.pose.std_running..*ankle_roll.*: 0.15
rewards.pose.std_running..*elbow.*: 0.35
rewards.pose.std_running..*hip_pitch.*: 0.5
rewards.pose.std_running..*hip_roll.*: 0.2
rewards.pose.std_running..*hip_yaw.*: 0.2
rewards.pose.std_running..*knee.*: 0.6
rewards.pose.std_running..*shoulder_pitch.*: 0.5
rewards.pose.std_running..*shoulder_roll.*: 0.2
rewards.pose.std_running..*shoulder_yaw.*: 0.15
rewards.pose.std_running..*waist_pitch.*: 0.2
rewards.pose.std_running..*waist_roll.*: 0.08
rewards.pose.std_running..*waist_yaw.*: 0.3
rewards.pose.std_running..*wrist.*: 0.3
rewards.pose.std_standing..*: 0.05
rewards.pose.std_walking..*ankle_pitch.*: 0.25
rewards.pose.std_walking..*ankle_roll.*: 0.1
rewards.pose.std_walking..*elbow.*: 0.15
rewards.pose.std_walking..*hip_pitch.*: 0.3
rewards.pose.std_walking..*hip_roll.*: 0.15
rewards.pose.std_walking..*hip_yaw.*: 0.15
rewards.pose.std_walking..*knee.*: 0.35
rewards.pose.std_walking..*shoulder_pitch.*: 0.15
rewards.pose.std_walking..*shoulder_roll.*: 0.15
rewards.pose.std_walking..*shoulder_yaw.*: 0.1
rewards.pose.std_walking..*waist_pitch.*: 0.1
rewards.pose.std_walking..*waist_roll.*: 0.08
rewards.pose.std_walking..*waist_yaw.*: 0.2
rewards.pose.std_walking..*wrist.*: 0.3
rewards.pose.walking_threshold: 0.05
rewards.self_collisions.force_threshold: 10.0
rewards.self_collisions.sensor_name: self_collision
rewards.soft_landing.command_name: twist
rewards.soft_landing.command_threshold: 0.05
rewards.soft_landing.sensor_name: feet_ground_contact
rewards.step_timing.both: 0.1
rewards.step_timing.swing: 0.9
rewards.track_angular_velocity.command_name: twist
rewards.track_angular_velocity.std: 0.707107
rewards.track_linear_velocity.command_name: twist
rewards.track_linear_velocity.std: 0.5
rewards.upright.std: 0.447214
terminations.fell_over.limit_angle: 1.22173
```

</details>

*Written automatically by `src/mjlab/utils/training_doc.py`.*
