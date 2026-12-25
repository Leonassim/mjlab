"""Tests of the Unitree H1 robot and tasks."""

import re
from pathlib import Path

import mujoco
import pytest
import torch

from mjlab.asset_zoo.robots import get_h1_robot_cfg
from mjlab.asset_zoo.robots.unitree_h1.h1_constants import get_spec_with_plates
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.velocity.config.h1.carry.env_cfg import CHECKPOINTS
from mjlab.tasks.velocity.config.h1.env_cfgs import LINK_MASSES

TASKS = [task for task in list_tasks() if "Unitree-H1" in task]


def test_every_joint_has_one_motor():
  robot = Entity(get_h1_robot_cfg())
  model = robot.spec.compile()
  joints = set(robot.joint_names)
  assert len(joints) == model.nu == 19
  assert {model.joint(i).name for i in model.actuator_trnid[:, 0]} == joints


def test_soles_touch_the_floor_in_the_standing_posture():
  robot = Entity(get_h1_robot_cfg())
  model = robot.spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  for side in ("left", "right"):
    assert data.site(f"{side}_foot").xpos[2] == pytest.approx(0.0, abs=0.02)


def test_plates_face_each_other():
  model = get_spec_with_plates().compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  left, right = (data.site(f"{s}_forearm_face").xpos for s in ("left", "right"))
  assert left[1] > 0 > right[1]
  assert left[1] == pytest.approx(-right[1], abs=1e-3)


def test_link_masses_are_those_of_the_model():
  model = Entity(get_h1_robot_cfg()).spec.compile()
  for pattern, (mass, *_) in LINK_MASSES.items():
    bodies = [
      i for i in range(model.nbody) if re.fullmatch(pattern, model.body(i).name)
    ]
    assert bodies
    assert model.body_mass[bodies] == pytest.approx(mass, abs=2e-3)


@pytest.mark.slow
@pytest.mark.parametrize("task", TASKS)
def test_task_runs(task: str):
  if "Carry" in task and not Path(CHECKPOINTS / "walk.pt").exists():
    pytest.skip("the box task needs trained legs")
  cfg = load_env_cfg(task)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device="cpu")
  obs, _ = env.reset()
  for _ in range(3):
    obs, reward, *_ = env.step(torch.zeros(2, env.action_manager.total_action_dim))
    assert torch.isfinite(reward).all()
  for group in obs.values():
    assert torch.isfinite(group).all()
  env.close()
