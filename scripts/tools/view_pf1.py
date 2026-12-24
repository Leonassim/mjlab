"""RHPS1 with the PF1 foot in the MuJoCo viewer (CPU, no policy).

  uv run python scripts/tools/view_pf1.py            # standing, posture held
  uv run python scripts/tools/view_pf1.py --hang     # pelvis fixed above ground
  uv run python scripts/tools/view_pf1.py --png out.png
  RHPS1_FOOT= uv run python scripts/tools/view_pf1.py   # original foot

Push the robot with ctrl + right-drag after double-clicking a body.
"""

import argparse
import os
import time

os.environ.setdefault("RHPS1_FOOT", "pf1")

import mujoco
import mujoco.viewer
import numpy as np
import torch

from mjlab.asset_zoo.robots.RHPS1 import pf1
from mjlab.asset_zoo.robots.RHPS1.pf1.spring import Pf1Law
from mjlab.asset_zoo.robots.RHPS1.rhps1_constants import (
  RHPS1_INIT_STATE,
  get_rhps1_robot_cfg,
)
from mjlab.entity import Entity


class Sim:
  def __init__(self, hang: bool):
    spec = Entity(get_rhps1_robot_cfg()).spec
    spec.option.timestep = 0.001
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=(3, 3, 0.1),
      rgba=(0.45, 0.47, 0.5, 1),
    )
    spec.worldbody.add_light(pos=(1, -1, 3), dir=(-0.3, 0.3, -1))
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200
    self.m = m = spec.compile()
    self.d = mujoco.MjData(m)
    self.hang = hang

    free = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    self.root = m.jnt_qposadr[free]
    qa, va, q0 = [], [], []
    stance = RHPS1_INIT_STATE.joint_pos or {}
    for j in range(m.njnt):
      name = m.joint(j).name.split("/")[-1]
      if j == free or pf1.PASSIVE_JOINT_TAG in name:
        continue
      qa.append(m.jnt_qposadr[j])
      va.append(m.jnt_dofadr[j])
      q0.append(stance.get(name, 0.0))
    self.qa, self.va, self.q0 = np.array(qa), np.array(va), np.array(q0)

    self.law = None
    if pf1.enabled():
      self.law = Pf1Law("cpu")
      self.feet = [(m.joint(f"{s}_pf1s_rear"), m.joint(f"{s}_pf1s_mtp")) for s in "LR"]
    self.reset()

  def reset(self):
    mujoco.mj_resetData(self.m, self.d)
    lift = 0.3 if self.hang else 0.0
    z = RHPS1_INIT_STATE.pos[2] + lift
    self.d.qpos[self.root : self.root + 7] = [0, 0, z, 1, 0, 0, 0]
    self.d.qpos[self.qa] = self.q0
    self.pin = self.d.qpos[self.root : self.root + 7].copy()
    mujoco.mj_forward(self.m, self.d)

  def step(self):
    d = self.d
    d.qfrc_applied[:] = 0.0
    # Posture hold with gravity compensation (stands in for the real servos).
    d.qfrc_applied[self.va] = (
      4000.0 * (self.q0 - d.qpos[self.qa])
      - 150.0 * d.qvel[self.va]
      + d.qfrc_bias[self.va]
    )
    if self.law is not None:
      for rear, toe in self.feet:
        qr, beta = d.qpos[rear.qposadr[0]], d.qpos[toe.qposadr[0]]
        x = 85.0 * np.sin(np.arcsin(60.0 / 85.0) + qr)
        F, tau = self.law(torch.tensor([x]).float(), torch.tensor([beta]).float())
        dxdq = 85e-3 * np.cos(np.arcsin(60.0 / 85.0) + qr)
        d.qfrc_applied[rear.dofadr[0]] = float(F[0]) * dxdq
        d.qfrc_applied[toe.dofadr[0]] = float(tau[0])
    mujoco.mj_step(self.m, d)
    if self.hang:
      d.qpos[self.root : self.root + 7] = self.pin
      d.qvel[:6] = 0.0

  def arch(self) -> str:
    if self.law is None:
      return "original foot"
    s = []
    for side, (rear, toe) in zip("LR", self.feet, strict=True):
      x = 85.0 * np.sin(np.arcsin(60.0 / 85.0) + self.d.qpos[rear.qposadr[0]])
      beta = np.degrees(self.d.qpos[toe.qposadr[0]])
      s.append(f"{side}: arch {x:.2f} mm, toe {beta:+.1f} deg")
    return " | ".join(s)


def render(sim: Sim, path: str):
  from PIL import Image

  for _ in range(1500):
    sim.step()
  print(sim.arch(), "| pelvis z", round(float(sim.d.qpos[sim.root + 2]), 3))
  r = mujoco.Renderer(sim.m, 600, 800)
  opt = mujoco.MjvOption()
  opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
  opt.sitegroup[:] = 0
  cam = mujoco.MjvCamera()
  tiles = []
  c = sim.d.qpos[sim.root : sim.root + 2]
  for look, dist, az, el in (
    ((c[0], c[1], 0.75), 2.8, 140, -12),
    ((c[0] + 0.03, c[1] + 0.09, 0.11), 0.65, 90, -5),
  ):
    cam.lookat[:] = look
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    r.update_scene(sim.d, cam, opt)
    tiles.append(r.render().copy())
  Image.fromarray(np.concatenate(tiles, axis=1)).save(path)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--hang", action="store_true")
  p.add_argument("--png")
  a = p.parse_args()
  sim = Sim(a.hang)
  if a.png:
    render(sim, a.png)
    return
  with mujoco.viewer.launch_passive(sim.m, sim.d) as v:
    v.opt.sitegroup[:] = 0
    v.opt.geomgroup[3] = 0  # press 3 to show collision geoms
    last = 0.0
    while v.is_running():
      t0 = time.time()
      with v.lock():
        for _ in range(16):
          sim.step()
        if sim.d.qpos[sim.root + 2] < 0.4:
          sim.reset()
      v.sync()
      if t0 - last > 1.0:
        print(sim.arch(), end="\r", flush=True)
        last = t0
      time.sleep(max(0.0, 0.016 - (time.time() - t0)))


if __name__ == "__main__":
  main()
