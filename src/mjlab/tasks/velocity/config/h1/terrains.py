"""Terrain for the blind H1 policy: loose blocks on flat ground.

The lab's obstacles are blocks of about 40 x 40 cm, 5 to 15 cm high, some with
an inclined top, laid loose on the floor. The training terrain scatters boxes
of 30 to 60 cm on a flat floor, some tilted, their height and number growing
with the terrain level, with margin over the lab's 15 cm.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains import BoxFlatTerrainCfg
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.terrains.utils import make_border
from mjlab.utils.color import brand_ramp, darken_rgba

_BLUE = (0.20, 0.45, 0.95)


@dataclass(kw_only=True)
class BoxBlocksTerrainCfg(SubTerrainCfg):
  """Boxes on a flat floor, optionally with a tilted top.

  At difficulty d: num_boxes * (0.2 + 0.8 d) boxes, height drawn in
  height_range scaled by (0.05 + 0.95 d), tilt up to tilt_max_deg * d about a
  random horizontal axis. A tilted box is sunk so that its top rises from
  about floor level on the low side, like a wedge. The spawn platform in the
  middle stays free.
  """

  num_boxes: int = 140
  box_size_range: tuple[float, float] = (0.3, 0.6)
  height_range: tuple[float, float] = (0.03, 0.18)
  tilt_max_deg: float = 0.0
  max_top: float = 0.2
  platform_width: float = 0.6
  border_width: float = 0.25

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    geometries = []
    wall_h = 1.0
    if self.border_width > 0.0:
      inner = (
        self.size[0] - 2 * self.border_width,
        self.size[1] - 2 * self.border_width,
      )
      center = (0.5 * self.size[0], 0.5 * self.size[1], -wall_h / 2)
      for g in make_border(body, self.size, inner, wall_h, center):
        geometries.append(
          TerrainGeometry(geom=g, color=darken_rgba(brand_ramp(_BLUE, 0.0), 0.85))
        )
    floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(
        (self.size[0] - 2 * self.border_width) / 2,
        (self.size[1] - 2 * self.border_width) / 2,
        0.05,
      ),
      pos=(self.size[0] / 2, self.size[1] / 2, -0.05),
    )
    geometries.append(TerrainGeometry(geom=floor, color=(0.4, 0.4, 0.4, 1.0)))

    lo = self.size[0] / 2 - self.platform_width / 2
    hi = self.size[0] / 2 + self.platform_width / 2
    n = int(self.num_boxes * (0.2 + 0.8 * difficulty))
    max_tilt = np.deg2rad(self.tilt_max_deg * difficulty)
    for _ in range(n):
      sx, sy = rng.uniform(*self.box_size_range, size=2)
      h = rng.uniform(*self.height_range) * (0.05 + 0.95 * difficulty)
      r = 0.5 * np.hypot(sx, sy)
      x = rng.uniform(self.border_width + r, self.size[0] - self.border_width - r)
      y = rng.uniform(self.border_width + r, self.size[1] - self.border_width - r)
      # Only the spawn footprint stays free: the robot reaches a block within
      # its first steps (with 1.2 m + the box diagonal free, it hardly ever did).
      if lo - r / 2 <= x <= hi + r / 2 and lo - r / 2 <= y <= hi + r / 2:
        continue
      yaw = rng.uniform(0.0, 2 * np.pi)
      tilt = rng.uniform(0.0, max_tilt) if max_tilt > 0 else 0.0
      # Tilt about the box's own x axis (after yaw): the top rises along y.
      q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
      q_tilt = np.array([np.cos(tilt / 2), np.sin(tilt / 2), 0, 0])
      quat = np.zeros(4)
      mujoco.mju_mulQuat(quat, q_yaw, q_tilt)
      # Box of height h + slack so the low edge stays in the floor when tilted;
      # the top centre sits at height h, the top edges at h -/+ sy/2 sin(tilt).
      # High edge at most max_top; low edge at least 2 cm above the floor.
      rise = 0.5 * sy * np.sin(tilt)
      h = max(min(h, self.max_top - rise), rise + 0.02)
      half_z = 0.5 * (h + 0.1)
      zc = h - half_z * np.cos(tilt)
      g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(sx / 2, sy / 2, half_z),
        pos=(x, y, zc),
      )
      g.quat = quat
      geometries.append(
        TerrainGeometry(geom=g, color=brand_ramp(_BLUE, rng.uniform(0.3, 0.8)))
      )

    origin = np.array([self.size[0] / 2, self.size[1] / 2, 0.0])
    return TerrainOutput(origin=origin, geometries=geometries)


BLOCKS_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=16,
  curriculum=True,
  sub_terrains={
    # Env 0 (the one filmed for wandb) gets the first terrain: blocks, not flat.
    "tilted_blocks": BoxBlocksTerrainCfg(proportion=0.45, tilt_max_deg=18.0),
    "blocks": BoxBlocksTerrainCfg(proportion=0.4),
    "flat": BoxFlatTerrainCfg(proportion=0.15),
  },
  add_lights=True,
)
