"""The height map as the policy is allowed to see it: at most two parallel straight edges, with heights counted from the foot that carries the robot.

Any map, right or wrong, becomes one of a family given by five bounded numbers: direction and place of the first edge, distance to the second, height of the two
levels. Every error of the camera is then an error on these five numbers, small enough a space to be covered in training and searched for the worst case, which the
325 cells of the map are not. A map too high or too low as a whole changes nothing: the foot on the ground gives the level.
"""

from __future__ import annotations

import math

import torch


class EdgeFit:
  """Best least-squares fit among all the candidates: yaw of the edges, place of the first, tread to the second. xy: (cells, 2) m in the frame of the grid."""

  def __init__(self, xy: torch.Tensor, yaw_deg=40, dyaw_deg=10, ds=0.025, treads=(0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6), cost=0.002, hmax=0.12, dead=0.015, near=(-0.1, 0.45), far=0.25):
    self.hmax, self.dead = hmax, dead
    dev, xy = xy.device, torch.round(xy.double().cpu(), decimals=6)  # same candidates on every machine; the controller has them too (rl_controller, src/edge_fit.h)
    # A flight shows more edges than two and the near ones matter: cells behind the robot and far ahead weigh less, down to far.
    d = torch.maximum((near[0] - xy[:, 0]) / 0.15, (xy[:, 0] - near[1]) / 0.45).clamp(0, 1)
    self.cell = (1.0 - (1.0 - far) * d).float().to(dev)
    n, seen, sets, par = xy.shape[0], set(), [], []

    def add(region, *p):
      key = region.to(torch.int8).cpu().numpy().tobytes()
      if key not in seen:
        seen.add(key)
        sets.append(region)
        par.append(p)

    add(torch.zeros(n), 0.0, 1e3, 1e3, 0.0)
    for y in sorted(range(-yaw_deg, yaw_deg + 1, dyaw_deg), key=abs):  # the straightest of equal candidates is kept
      a = math.radians(y)
      s = xy[:, 0] * math.cos(a) + xy[:, 1] * math.sin(a)
      for k in range(1, int((s.max() - s.min()) / ds + 1e-6)):
        s1 = float(s.min()) + k * ds - 1e-4  # an edge never falls on a cell: rounding would decide its side
        for t in (1e3, *treads):
          region = (s >= s1).float() + (s >= s1 + t).float()
          if region.min() == 0 and region.max() == (1 if t > 10 else 2) and (region == 1).any():
            add(region, a, s1, t, 1.0 if t > 10 else 2.0)
    region = torch.stack(sets)  # (candidates, cells)
    region = region.to(dev)
    self.par = torch.tensor(par, device=dev, dtype=torch.float)  # yaw, first edge, tread, number of edges
    self.ind = torch.stack([(region == r).float() for r in range(3)], 1)  # (candidates, 3, cells)
    self.count = (self.ind * self.cell).sum(-1).clamp(min=1e-3)
    self.w = (self.ind * self.cell / self.count.sqrt()[..., None]).view(-1, n).T  # (cells, candidates * 3)
    self.cost = cost * self.par[:, 3]

  def __call__(self, h: torch.Tensor, foot: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """h: (n, cells) pelvis minus ground; foot: (n, 2) m, the foot that carries the robot; level: (n,) pelvis minus its sole. Returns the map the policy reads."""
    m = h.mean(-1, keepdim=True)
    p = ((h - m) @ self.w).view(h.shape[0], -1, 3)
    c = (p.square().sum(-1) - self.cost).argmax(-1)
    z = p[torch.arange(len(c), device=h.device), c] / self.count[c].sqrt()  # (n, 3) levels
    yaw, s1, t = self.par[c, 0], self.par[c, 1], self.par[c, 2]
    s = foot[:, 0] * torch.cos(yaw) + foot[:, 1] * torch.sin(yaw)
    r = (s >= s1).long() + (s >= s1 + t).long()
    dz = (z - z.gather(1, r[:, None])).clamp(-self.hmax, self.hmax)
    dz = torch.where(dz.abs() < self.dead, torch.zeros_like(dz), dz)
    self.last = torch.stack((yaw, s1, t, self.par[c, 3]), -1), dz
    return level[:, None] + (dz[:, :, None] * self.ind[c]).sum(1)
