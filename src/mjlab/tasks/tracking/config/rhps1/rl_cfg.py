"""RL configuration for RHPS1 tracking task."""

import os

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def rhps1_tracking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for RHPS1 tracking task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        # RHPS1_INIT_STD: initial action std. 1.0 is ~3-6 deg of white noise per leg
        # joint every 20 ms, 10-30x the 20000 N.m/rad servo's linear range.
        "init_std": float(os.environ.get("RHPS1_INIT_STD", "1.0")),
        "std_type": "scalar",
      },
      # RHPS1_SCAN_ENC="128,32": stairs height scan through an encoder to a latent (scan_encoder.py).
      class_name=(
        "mjlab.tasks.tracking.config.rhps1.scan_encoder:ScanEncoderMLPModel"
        if os.environ.get("RHPS1_SCAN_ENC")
        else "MLPModel"
      ),
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      # RHPS1_MIRROR=1: mirror loss on the actor, against the limp (see rl_ext.py).
      symmetry_cfg=(
        {
          "data_augmentation_func": (
            "mjlab.tasks.tracking.config.rhps1.rl_ext:rhps1_tracking_mirror"
          ),
          "use_data_augmentation": False,
          "use_mirror_loss": True,
          "mirror_loss_coeff": float(os.environ.get("RHPS1_MIRROR_COEFF", "1.0")),
        }
        if os.environ.get("RHPS1_MIRROR", "0") == "1"
        else None
      ),
      # RHPS1_LIPSCHITZ_W > 0: gradient penalty on the actor; RHPS1_BOUND_W > 0: action-mean bound (see rl_ext.RHPS1PPO).
      # RHPS1_AMP=1: discriminator style reward (see amp.RHPS1AMPPPO).
      class_name=(
        "mjlab.tasks.tracking.config.rhps1.amp:RHPS1AMPPPO"
        if os.environ.get("RHPS1_AMP", "0") == "1"
        else "mjlab.tasks.tracking.config.rhps1.rl_ext:RHPS1PPO"
        if float(os.environ.get("RHPS1_LIPSCHITZ_W", "0")) > 0
        or float(os.environ.get("RHPS1_BOUND_W", "0")) > 0
        or float(os.environ.get("RHPS1_KL_CLIP", "0")) > 0
        or float(os.environ.get("RHPS1_TGT_VIB_W", "0")) > 0
        else "PPO"
      ),
    ),
    experiment_name="rhps1_tracking",
    save_interval=500,
    num_steps_per_env=24,
    max_iterations=30_000,
  )
