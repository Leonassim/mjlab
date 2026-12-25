"""Loose blocks on a flat floor, for blind walking."""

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
_WALL_HEIGHT = 1.0
_SUNK = 0.1  # part of each box below the floor, m


@dataclass(kw_only=True)
class BoxBlocksTerrainCfg(SubTerrainCfg):
  """Boxes scattered on a flat floor, some with a tilted top.

  Their number, height and tilt grow with the difficulty. The spawn platform in the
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
    centre = np.array(self.size) / 2
    inner = (self.size[0] - 2 * self.border_width, self.size[1] - 2 * self.border_width)
    geometries = []
    if self.border_width > 0.0:
      color = darken_rgba(brand_ramp(_BLUE, 0.0), 0.85)
      border = make_border(
        body, self.size, inner, _WALL_HEIGHT, (*centre, -_WALL_HEIGHT / 2)
      )
      geometries += [TerrainGeometry(geom=geom, color=color) for geom in border]
    floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(inner[0] / 2, inner[1] / 2, 0.05),
      pos=(*centre, -0.05),
    )
    geometries.append(TerrainGeometry(geom=floor, color=(0.4, 0.4, 0.4, 1.0)))

    for _ in range(int(self.num_boxes * (0.2 + 0.8 * difficulty))):
      geom = self._add_box(body, difficulty, rng)
      if geom is not None:
        color = brand_ramp(_BLUE, rng.uniform(0.3, 0.8))
        geometries.append(TerrainGeometry(geom=geom, color=color))
    return TerrainOutput(origin=np.array([*centre, 0.0]), geometries=geometries)

  def _add_box(
    self, body: mujoco.MjsBody, difficulty: float, rng: np.random.Generator
  ) -> mujoco.MjsGeom | None:
    sx, sy = rng.uniform(*self.box_size_range, size=2)
    height = rng.uniform(*self.height_range) * (0.05 + 0.95 * difficulty)
    radius = 0.5 * np.hypot(sx, sy)
    margin = self.border_width + radius
    x = rng.uniform(margin, self.size[0] - margin)
    y = rng.uniform(margin, self.size[1] - margin)
    free = (self.platform_width + radius) / 2
    if abs(x - self.size[0] / 2) <= free and abs(y - self.size[1] / 2) <= free:
      return None
    yaw = rng.uniform(0.0, 2 * np.pi)
    max_tilt = np.deg2rad(self.tilt_max_deg * difficulty)
    tilt = rng.uniform(0.0, max_tilt) if max_tilt > 0 else 0.0
    quat = np.zeros(4)
    mujoco.mju_mulQuat(
      quat,
      np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
      np.array([np.cos(tilt / 2), np.sin(tilt / 2), 0, 0]),
    )
    # High edge at most at `max_top`, low edge at least 2 cm above the floor.
    rise = 0.5 * sy * np.sin(tilt)
    height = max(min(height, self.max_top - rise), rise + 0.02)
    half_z = 0.5 * (height + _SUNK)
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(sx / 2, sy / 2, half_z),
      pos=(x, y, height - half_z * np.cos(tilt)),
    )
    geom.quat = quat
    return geom


BLOCKS_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=16,
  curriculum=True,
  sub_terrains={
    "tilted_blocks": BoxBlocksTerrainCfg(proportion=0.45, tilt_max_deg=18.0),
    "blocks": BoxBlocksTerrainCfg(proportion=0.4),
    "flat": BoxFlatTerrainCfg(proportion=0.15),
  },
  add_lights=True,
)
