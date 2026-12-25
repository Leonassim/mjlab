"""The height map as the policy is allowed to see it: at most two parallel straight edges across the path of the feet, and a side edge on each side, with heights
counted from the foot that carries the robot.

Any map, right or wrong, becomes one of a family given by nine bounded numbers: direction and place of the first edge, distance to the second, height of the two
levels; and on each side, where the ground beside the path begins (20, 25, 30 cm from the axis, or not in view) and its height. Every error of the camera is then an
error on these numbers, small enough a space to be covered in training and searched for the worst case, which the 325 cells of the map are not. A map too high or too
low as a whole changes nothing: the foot on the ground gives the level.
"""

from __future__ import annotations

import math

import torch


class EdgeFit:
  """Best least-squares fit among all the candidates: yaw of the edges, place of the first, tread to the second. xy: (cells, 2) m in the frame of the grid."""

  def __init__(self, xy: torch.Tensor, yaw_deg=40, dyaw_deg=10, ds=0.025, treads=(0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6), cost=0.002, hmax=0.12, dead=0.015, near=(-0.1, 0.45), far=0.25, path=0.16):
    self.hmax, self.dead = hmax, dead
    dev, xy = xy.device, torch.round(xy.double().cpu(), decimals=6)  # same candidates on every machine; the controller has them too (rl_controller, src/edge_fit.h)
    # A flight shows more edges than two and the near ones matter: cells behind the robot and far ahead weigh less, down to far.
    d = torch.maximum((near[0] - xy[:, 0]) / 0.15, (xy[:, 0] - near[1]) / 0.45).clamp(0, 1)
    along = (1.0 - (1.0 - far) * d).float()
    y = xy[:, 1]
    self.cell = (along * (y.abs() < path)).to(dev)  # the edges are looked for across the path of the feet only
    rows = [sorted({round(float(v), 6) for v in y if sg * v > path}, key=abs) for sg in (-1, 1)]
    self.rows = torch.stack([torch.stack([(y - v).abs() < 1e-4 for v in r]) for r in rows]).float().to(dev)  # (2 sides, rows from the path outwards, cells)
    self.along = along.to(dev)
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
          if all(float(self.cell.cpu()[region == r].sum()) > 2.01 for r in range(2 if t > 10 else 3)):
            add(region, a, s1, t, 1.0 if t > 10 else 2.0)
    region = torch.stack(sets)  # (candidates, cells)
    region = region.to(dev)
    self.par = torch.tensor(par, device=dev, dtype=torch.float)  # yaw, first edge, tread, number of edges
    self.ind = torch.stack([(region == r).float() for r in range(3)], 1)  # (candidates, 3, cells)
    self.count = (self.ind * self.cell).sum(-1).clamp(min=1e-3)
    self.w = (self.ind * self.cell / self.count.sqrt()[..., None]).view(-1, n).T  # (cells, candidates * 3)
    self.cost, self.cost_side = cost * self.par[:, 3], cost

  def __call__(self, h: torch.Tensor, foot: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """h: (n, cells) pelvis minus ground; foot: (n, 2) m, the foot that carries the robot; level: (n,) pelvis minus its sole. Returns the map the policy reads."""
    m = h.mean(-1, keepdim=True)
    p = ((h - m) @ self.w).view(h.shape[0], -1, 3)
    c = (p.square().sum(-1) - self.cost).argmax(-1)
    z = p[torch.arange(len(c), device=h.device), c] / self.count[c].sqrt()  # (n, 3) levels
    yaw, s1, t = self.par[c, 0], self.par[c, 1], self.par[c, 2]
    s = foot[:, 0] * torch.cos(yaw) + foot[:, 1] * torch.sin(yaw)
    r = (s >= s1).long() + (s >= s1 + t).long()
    z0 = z.gather(1, r[:, None])

    def bound(v):
      v = v.clamp(-self.hmax, self.hmax)
      return torch.where(v.abs() < self.dead, torch.zeros_like(v), v)

    dz = bound(z - z0)
    out = (dz[:, :, None] * self.ind[c]).sum(1)
    self.last = torch.stack((yaw, s1, t, self.par[c, 3]), -1), dz
    # Sides: from which row on is a flat strip a better description than the levels of the path?
    e = h - m - (z[:, :, None] * self.ind[c]).sum(1)
    g = h - m - z0
    for rows in self.rows:
      w = rows * self.along  # (rows, cells)
      k, n = len(rows), w.sum(-1)
      inside = torch.cat((torch.zeros_like(e[:, :1]), (e.square() @ w.T).cumsum(-1)), -1)  # rows before the cut follow the levels
      s1_, s2_ = (g @ w.T).flip(-1).cumsum(-1).flip(-1), (g.square() @ w.T).flip(-1).cumsum(-1).flip(-1)
      nn = n.flip(-1).cumsum(-1).flip(-1)
      strip = torch.cat((s2_ - s1_.square() / nn + self.cost_side, torch.zeros_like(e[:, :1])), -1)
      cut = (inside + strip).argmin(-1)  # k: no side edge
      v = bound(torch.cat((s1_ / nn, torch.zeros_like(e[:, :1])), -1).gather(1, cut[:, None]))
      beyond = (torch.arange(k, device=h.device)[None] >= cut[:, None]).float() @ rows
      out = torch.where(beyond > 0.5, v, out)
    return level[:, None] + out
