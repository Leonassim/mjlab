"""The stateful PD motors (finite_difference_pd_actuator.py, rhps1_cylinders.py) as three Warp kernels per physics step. RHPS1_WARP_ACT=1.

Why. In PyTorch they are about 1450 small GPU operations per physics step: 32 ms of a 68 ms policy step at 4096 robots, twice the physics
(scripts/learn/speed.py, RTX 4080, 2026-12-24), and nearly as much at 1024 robots, so the count is the cost, not the size.

What. The same equations in the same order, checked against the PyTorch ones on random states by scripts/learn/motor_check.py. States and
parameters stay torch tensors, shared with the actuator objects, so resets, randomisation and observations keep working unchanged.

After a reset only the robots reset are touched. The PyTorch path advanced the motors of ALL robots by one physics step each time any robot was
reset, nearly every policy step with 4096 robots: motors 12 % too fast with 8 physics steps per policy step, 25 % with 4 (found 2026-12-24).

Not covered, asserted at start-up: the finite-difference velocity target, the torque projection, the position filter, a drive without rotor. The
command delay is drawn once per episode; velocity and effort targets are not carried (position actions only).
"""

from __future__ import annotations

import math
import os

import torch
import warp as wp

SLOT_PD, SLOT_SPRING, SLOT_DRIVE, SLOT_CYL = 0, 1, 2, 3
f64 = wp.float64


def enabled() -> bool:
  return os.environ.get("RHPS1_WARP_ACT", "0") == "1"


@wp.struct
class Motors:
  # one value per motor
  kind: wp.array(dtype=wp.int32)
  qadr: wp.array(dtype=wp.int32)
  vadr: wp.array(dtype=wp.int32)
  ctrl: wp.array(dtype=wp.int32)
  joint: wp.array(dtype=wp.int32)
  group: wp.array(dtype=wp.int32)
  pair: wp.array(dtype=wp.int32)
  axis: wp.array(dtype=wp.int32)
  zeta: wp.array(dtype=wp.float32)
  acc_max: wp.array(dtype=wp.float32)
  vmax: wp.array(dtype=wp.float32)
  lag_hz: wp.array(dtype=wp.float32)
  lead: wp.array(dtype=wp.float32)
  drive_c: wp.array(dtype=wp.float32)
  drive_kp: wp.array(dtype=wp.float32)
  drive_wi: wp.array(dtype=wp.float32)
  drive_j: wp.array(dtype=wp.float32)
  # one value per robot and motor
  posture_k: wp.array2d(dtype=wp.float32)
  kp: wp.array2d(dtype=wp.float32)
  kd: wp.array2d(dtype=wp.float32)
  limit: wp.array2d(dtype=wp.float32)
  spring_k: wp.array2d(dtype=wp.float32)
  spring_c: wp.array2d(dtype=wp.float32)
  lag_scale: wp.array2d(dtype=wp.float32)
  drive_scale: wp.array2d(dtype=wp.float32)
  started: wp.array2d(dtype=wp.bool)
  target: wp.array2d(dtype=wp.float32)
  posture_q: wp.array2d(dtype=wp.float32)
  posture_v: wp.array2d(dtype=wp.float32)
  lag_q: wp.array2d(dtype=wp.float32)
  lag_v: wp.array2d(dtype=wp.float32)
  drive_q: wp.array2d(dtype=wp.float32)
  drive_i: wp.array2d(dtype=wp.float32)
  drive_v: wp.array2d(dtype=wp.float32)
  # command delay: ring of past targets (slot, robot, motor), lag per robot and delay group
  ring: wp.array3d(dtype=wp.float32)
  lag: wp.array2d(dtype=wp.int32)
  # motor side minus link side, entity joint order
  defl: wp.array2d(dtype=wp.float32)
  defl_v: wp.array2d(dtype=wp.float32)


@wp.struct
class Cylinders:
  # per joint pair, then per cylinder of the pair
  qadr: wp.array2d(dtype=wp.int32)
  vadr: wp.array2d(dtype=wp.int32)
  ctrl: wp.array2d(dtype=wp.int32)
  joint: wp.array2d(dtype=wp.int32)
  ankle: wp.array(dtype=wp.bool)
  off: wp.array(dtype=wp.vec3d)
  p0: wp.array2d(dtype=wp.vec3d)
  p2: wp.array2d(dtype=wp.vec3d)
  p3: wp.array2d(dtype=wp.vec3d)
  c: wp.array2d(dtype=wp.float64)
  fmax: wp.array2d(dtype=wp.float64)
  rotor: wp.array2d(dtype=wp.float64)
  kp: wp.array(dtype=wp.float64)
  wi: wp.array(dtype=wp.float64)
  # (robot, pair, pitch or roll) and (robot, pair, cylinder)
  target: wp.array3d(dtype=wp.float64)
  ks: wp.array3d(dtype=wp.float64)
  cs: wp.array3d(dtype=wp.float64)
  fresh: wp.array3d(dtype=wp.bool)
  q: wp.array3d(dtype=wp.float64)
  v: wp.array3d(dtype=wp.float64)
  integral: wp.array3d(dtype=wp.float64)
  scale: wp.array3d(dtype=wp.float64)
  link_bc: wp.float64
  link_bd: wp.float64


@wp.kernel
def _delay(m: Motors, cmd: wp.array2d(dtype=wp.float32), head: int, only: wp.array(dtype=wp.bool), partial: int):
  e, j = wp.tid()
  x = cmd[e, m.joint[j]]
  slots = m.ring.shape[0]
  if partial != 0:
    if only[e]:  # first target of the episode: it stands for all the past ones
      for k in range(slots):
        m.ring[k, e, j] = x
      m.target[e, j] = x
    return
  m.ring[head, e, j] = x
  i = head - m.lag[e, m.group[j]]
  if i < 0:
    i += slots
  m.target[e, j] = m.ring[i, e, j]


@wp.kernel
def _motor(m: Motors, cy: Cylinders, qpos: wp.array2d(dtype=wp.float32), qvel: wp.array2d(dtype=wp.float32),
           ctrl: wp.array2d(dtype=wp.float32), dt: float, only: wp.array(dtype=wp.bool), partial: int):
  e, j = wp.tid()
  if partial != 0 and not only[e]:
    return
  q = qpos[e, m.qadr[j]]
  qd = qvel[e, m.vadr[j]]
  t = m.target[e, j]
  fresh = not m.started[e, j]
  m.started[e, j] = True

  # The controller's posture task: a critically damped filter on the policy's target.
  pq = m.posture_q[e, j]
  pv = m.posture_v[e, j]
  if fresh:
    pq = t
    pv = 0.0
  k = m.posture_k[e, j]
  acc = k * (t - pq) - 2.0 * m.zeta[j] * wp.sqrt(k) * pv
  acc = wp.clamp(acc, -m.acc_max[j], m.acc_max[j])
  vm = m.vmax[j]
  if vm > 0.0:  # the QP's joint speed limit, Proportional(100) as in the controller
    acc = wp.clamp(acc, -100.0 * (vm + pv), 100.0 * (vm - pv))
  pv = pv + acc * dt
  pq = pq + pv * dt
  m.posture_q[e, j] = pq
  m.posture_v[e, j] = pv
  r = pq
  rv = pv

  hz = m.lag_hz[j]
  if m.lead[j] > 0.0:
    lead = m.lead[j]
    if hz > 0.0:
      lead = lead / m.lag_scale[e, j]
    r = r + lead * rv
  if hz > 0.0:  # drive seen as a first-order lag
    lq = m.lag_q[e, j]
    lv = m.lag_v[e, j]
    if fresh:
      lq = r
      lv = rv
    a = 1.0 - wp.exp(-2.0 * wp.pi * hz * m.lag_scale[e, j] * dt)
    lq = lq + a * (r - lq)
    lv = lv + a * (rv - lv)
    m.lag_q[e, j] = lq
    m.lag_v[e, j] = lv
    r = lq
    rv = lv

  kind = m.kind[j]
  lim = m.limit[e, j]
  if kind == SLOT_PD:
    ctrl[e, m.ctrl[j]] = wp.clamp(m.kp[e, j] * (r - q) + m.kd[e, j] * (rv - qd), -lim, lim)
    return
  ks = m.spring_k[e, j]
  cs = m.spring_c[e, j] * m.kd[e, j]
  if kind == SLOT_CYL:  # solved by pairs in _cylinder
    p = m.pair[j]
    i = m.axis[j]
    cy.target[e, p, i] = f64(r)
    cy.ks[e, p, i] = f64(ks)
    cy.cs[e, p, i] = f64(cs)
    cy.fresh[e, p, i] = fresh
    return
  mq = r
  mv = rv
  if kind == SLOT_DRIVE:  # position P, speed PI, rotor behind the hidden spring, backward Euler
    c = m.drive_c[j] * m.drive_scale[e, j]
    kp = m.drive_kp[j]
    wi = m.drive_wi[j]
    jr = m.drive_j[j]
    dq = m.drive_q[e, j]
    di = m.drive_i[e, j]
    dv = m.drive_v[e, j]
    if fresh:
      dq = r
      di = 0.0
      dv = qd
    e0 = r - dq
    f0 = c * ((1.0 + wi * dt) * kp * e0 + wi * di)
    d = c * (1.0 + wi * dt) * (1.0 + kp * dt)
    rhs = -ks * (dq - q) + cs * qd + jr * dv / dt
    den = ks * dt + cs + jr / dt
    v = (f0 + rhs) / (d + den)
    f = f0 - d * v
    sat = wp.abs(f) > lim
    if sat:
      v = (wp.sign(f) * lim + rhs) / den
    ev = kp * (e0 - dt * v) - v
    if not (sat and ev * f > 0.0):
      di = di + ev * dt
    dq = dq + dt * v
    m.drive_q[e, j] = dq
    m.drive_i[e, j] = di
    m.drive_v[e, j] = v
    mq = dq
    mv = v
    ctrl[e, m.ctrl[j]] = ks * (dq - q) + cs * (v - qd)
  else:
    ctrl[e, m.ctrl[j]] = wp.clamp(ks * (r - q) + cs * (rv - qd), -lim, lim)
  m.defl[e, m.joint[j]] = mq - q
  m.defl_v[e, m.joint[j]] = mv - qd


@wp.func
def _length(p: wp.float64, r: wp.float64, ankle: bool, off: wp.vec3d, p0: wp.vec3d, p2: wp.vec3d, p3: wp.vec3d, bc: wp.float64,
            bd: wp.float64) -> wp.float64:
  """CylinderDrive.lengths for one cylinder: closed form of hrpsys AngleToCylinder.cpp."""
  cp = wp.cos(p)
  sp = wp.sin(p)
  cr = wp.cos(r)
  sr = wp.sin(r)
  x = f64(0.0)
  y = f64(0.0)
  z = f64(0.0)
  if ankle:
    x = cp * p2[0] + sp * p2[2] + off[0] - p3[0]
    zz = -sp * p2[0] + cp * p2[2]
    y = cr * p2[1] - sr * zz + off[1] - p3[1]
    z = sr * p2[1] + cr * zz + off[2] - p3[2]
  else:
    w = p2 - off
    y = cr * w[1] + sr * w[2] - p3[1]
    zz = -sr * w[1] + cr * w[2]
    x = cp * w[0] - sp * zz - p3[0]
    z = sp * w[0] + cp * zz - p3[2]
  one = f64(1.0)
  xz = wp.abs(x) > wp.abs(z)
  den = x
  num = z
  if not xz:
    den = z
    num = x
  alp = (x * x + z * z + y * y - bc * bc + bd * bd) / (f64(2.0) * den)
  bet = -num / den
  gam = bet * alp
  de = alp * alp - bd * bd
  s = wp.sqrt(wp.max(gam * gam - (bet * bet + one) * de, f64(0.0)))
  u0 = (-gam + s) / (bet * bet + one)
  u1 = (-gam - s) / (bet * bet + one)
  x0 = u0
  z0 = alp + bet * u0
  x1 = u1
  z1 = alp + bet * u1
  if xz:
    x0 = alp + bet * u0
    z0 = u0
    x1 = alp + bet * u1
    z1 = u1
  xs = x1
  zs = z1
  if x0 < f64(0.0):
    xs = x0
    zs = z0
  d = p0 - p3
  return wp.sqrt((d[0] - xs) * (d[0] - xs) + d[1] * d[1] + (d[2] - zs) * (d[2] - zs))


@wp.kernel
def _cylinder(m: Motors, cy: Cylinders, qpos: wp.array2d(dtype=wp.float32), qvel: wp.array2d(dtype=wp.float32),
              ctrl: wp.array2d(dtype=wp.float32), dt32: float, only: wp.array(dtype=wp.bool), partial: int):
  """CylinderDrive._solve for one robot and one joint pair (pitch, roll)."""
  e, p = wp.tid()
  if partial != 0 and not only[e]:
    return
  dt = f64(dt32)
  one = f64(1.0)
  h = f64(1e-6)
  q = wp.vec2d(f64(qpos[e, cy.qadr[p, 0]]), f64(qpos[e, cy.qadr[p, 1]]))
  qd = wp.vec2d(f64(qvel[e, cy.vadr[p, 0]]), f64(qvel[e, cy.vadr[p, 1]]))
  t = wp.vec2d(cy.target[e, p, 0], cy.target[e, p, 1])
  ks = wp.vec2d(cy.ks[e, p, 0], cy.ks[e, p, 1])
  cs = wp.vec2d(cy.cs[e, p, 0], cy.cs[e, p, 1])
  qm = wp.vec2d(cy.q[e, p, 0], cy.q[e, p, 1])
  v0 = wp.vec2d(cy.v[e, p, 0], cy.v[e, p, 1])
  it = wp.vec2d(cy.integral[e, p, 0], cy.integral[e, p, 1])
  if cy.fresh[e, p, 0]:
    qm[0] = t[0]
    v0[0] = qd[0]
  if cy.fresh[e, p, 1]:
    qm[1] = t[1]
    v0[1] = qd[1]
  if cy.fresh[e, p, 0] or cy.fresh[e, p, 1]:
    it = wp.vec2d(f64(0.0), f64(0.0))
  cy.fresh[e, p, 0] = False
  cy.fresh[e, p, 1] = False

  kp = cy.kp[p]
  wi = cy.wi[p]
  a = kp * (one + wi * dt)
  b = (one + wi * dt) * (one + kp * dt)
  an = cy.ankle[p]
  off = cy.off[p]
  bc = cy.link_bc
  bd = cy.link_bd
  jac = wp.mat22d(f64(0.0), f64(0.0), f64(0.0), f64(0.0))  # (cylinder, pitch or roll)
  e0 = wp.vec2d(f64(0.0), f64(0.0))
  dd = wp.vec2d(f64(0.0), f64(0.0))
  f0 = wp.vec2d(f64(0.0), f64(0.0))
  fmax = wp.vec2d(f64(0.0), f64(0.0))
  rot = wp.vec2d(f64(0.0), f64(0.0))
  for c in range(2):
    p0 = cy.p0[p, c]
    p2 = cy.p2[p, c]
    p3 = cy.p3[p, c]
    jac[c, 0] = (_length(qm[0] + h, qm[1], an, off, p0, p2, p3, bc, bd) - _length(qm[0] - h, qm[1], an, off, p0, p2, p3, bc, bd)) / (f64(2.0) * h)
    jac[c, 1] = (_length(qm[0], qm[1] + h, an, off, p0, p2, p3, bc, bd) - _length(qm[0], qm[1] - h, an, off, p0, p2, p3, bc, bd)) / (f64(2.0) * h)
    e0[c] = _length(t[0], t[1], an, off, p0, p2, p3, bc, bd) - _length(qm[0], qm[1], an, off, p0, p2, p3, bc, bd)
    g = cy.c[p, c] * cy.scale[e, p, c]
    fmax[c] = cy.fmax[p, c] * cy.scale[e, p, c]
    dd[c] = b * g
    f0[c] = g * (a * e0[c] + wi * it[c])
    rot[c] = cy.rotor[p, c] / dt
  jt = wp.transpose(jac)
  rr = jt * wp.diag(rot) * jac
  rhs = -wp.cw_mul(ks, qm - q) + wp.cw_mul(cs, qd) + rr * v0
  base = wp.diag(ks * dt + cs) + rr
  v = wp.inverse(jt * wp.diag(dd) * jac + base) * (jt * f0 + rhs)
  f = f0 - wp.cw_mul(dd, jac * v)
  sat0 = wp.abs(f[0]) > fmax[0]
  sat1 = wp.abs(f[1]) > fmax[1]
  if sat0 or sat1:  # a motor at its current limit becomes a force source
    if sat0:
      dd[0] = f64(0.0)
      f0[0] = wp.sign(f[0]) * fmax[0]
    if sat1:
      dd[1] = f64(0.0)
      f0[1] = wp.sign(f[1]) * fmax[1]
    v = wp.inverse(jt * wp.diag(dd) * jac + base) * (jt * f0 + rhs)
    f = f0 - wp.cw_mul(dd, jac * v)
  jv = jac * v
  ev = kp * (e0 - dt * jv) - jv
  if not (sat0 and ev[0] * f[0] > f64(0.0)):
    it[0] = it[0] + ev[0] * dt
  if not (sat1 and ev[1] * f[1] > f64(0.0)):
    it[1] = it[1] + ev[1] * dt
  qm = qm + dt * v
  for i in range(2):
    cy.q[e, p, i] = qm[i]
    cy.v[e, p, i] = v[i]
    cy.integral[e, p, i] = it[i]
    ctrl[e, cy.ctrl[p, i]] = wp.float32(ks[i] * (qm[i] - q[i]) + cs[i] * (v[i] - qd[i]))
    m.defl[e, cy.joint[p, i]] = wp.float32(qm[i] - q[i])
    m.defl_v[e, cy.joint[p, i]] = wp.float32(v[i] - qd[i])


class _Lags:
  """Stands for the actuators' DelayBuffer: one lag per robot and delay group, drawn at each reset."""

  def __init__(self, n: int, groups: int, lo: int, hi: int, device: str):
    self.lo, self.hi = lo, hi
    self.lag = torch.zeros(n, groups, device=device, dtype=torch.int32)
    self.reset()

  def reset(self, env_ids=None) -> None:
    k = slice(None) if env_ids is None else env_ids
    self.lag[k] = torch.randint(self.lo, self.hi + 1, self.lag[k].shape, device=self.lag.device, dtype=torch.int32)

  def set_lags(self, lags, env_ids=None) -> None:
    k = slice(None) if env_ids is None else env_ids
    x = torch.as_tensor(lags, device=self.lag.device, dtype=torch.int32).clamp(self.lo, self.hi)
    self.lag[k] = x[:, None] if x.ndim == 1 else x


def _array(x):
  """The Warp array behind a simulation field, wrapped by mjlab or not."""
  return getattr(x, "wp_array", x)


class WarpMotors:
  """Takes over every stateful PD actuator of an entity. step() before each physics step, step(env_ids) after a reset."""

  # attribute of the actuator -> field of Motors
  SHARED = {
    "posture_stiffness": "posture_k", "stiffness": "kp", "damping": "kd", "force_limit": "limit", "_series_k": "spring_k",
    "_series_c": "spring_c", "_lag_scale": "lag_scale", "_drive_scale": "drive_scale", "_initialized": "started",
    "_posture_q": "posture_q", "_posture_qd": "posture_v", "_lag_q": "lag_q", "_lag_qd": "lag_v", "_drive_qm": "drive_q",
    "_drive_int": "drive_i", "_drive_v": "drive_v",
  }

  def __init__(self, entity, acts: list, mj_model, data, device: str):
    wp.init()
    self.entity, self.acts, self.device = entity, acts, device
    self.dt = float(mj_model.opt.timestep)
    n, ix = data.nworld, entity.indexing
    self.n = n
    names, kind, group, per = [], [], [], {k: [] for k in ("zeta", "acc_max", "vmax", "lag_hz", "lead", "drive_c", "drive_kp", "drive_wi", "drive_j")}
    groups, col, self.cols = 0, 0, []
    c0 = acts[0].cfg
    for a in acts:
      c, w = a.cfg, len(a.target_names)
      assert c.posture_task_stiffness is not None and c.posture_velocity_target, "RHPS1_WARP_ACT needs the posture filter"
      assert float(c.position_target_filter_alpha) == 0.0 and a.velocity_damper_progress <= 0.0, a.target_names
      assert c.torque_feasibility_ratio is None or a.torque_feasibility_progress <= 0.0, a.target_names
      assert (c.delay_min_lag, c.delay_max_lag) == (c0.delay_min_lag, c0.delay_max_lag), "one delay range for all motors"
      drive = c.drive_damping is not None
      assert not drive or c.drive_rotor_inertia > 0.0, "a drive without rotor is not covered"
      assert not drive or not any(j in t for t in a.target_names for j in ("ANKLE", "CROTCH_P", "CROTCH_R")), "cylinder joints: RHPS1_DRIVE=cyl"
      names += a.target_names
      kind += [SLOT_CYL if c.drive_cylinders else SLOT_DRIVE if drive else SLOT_SPRING if a._series_k is not None else SLOT_PD] * w
      for s in getattr(a, "_fd_children", [w]):
        group += [groups] * s
        groups += 1
      hz = a._p_lag_hz if c.lowlevel_lag_hz > 0.0 else 0.0
      ld = a._p_vff_lead if c.velocity_ff_lead > 0.0 else 0.0
      # RHPS1_VEL_LIMITS=robot: the speeds of the robot's URDF x 0.95, held by the QP on the robot and by nothing in training until now.
      vm = a._v_max if os.environ.get("RHPS1_VEL_LIMITS") == "robot" and a._v_max is not None else 0.0
      for k, v in (("zeta", c.posture_task_damping_ratio), ("acc_max", min(c.posture_task_accel_max, 1e9)), ("vmax", vm), ("lag_hz", hz), ("lead", ld),
                   ("drive_c", c.drive_damping or 0.0), ("drive_kp", c.drive_kp_pos), ("drive_wi", 2.0 * math.pi * c.drive_ki_hz),
                   ("drive_j", c.drive_rotor_inertia)):
        per[k] += v.tolist() if isinstance(v, torch.Tensor) else [float(v)] * w
      self.cols.append((col, col + w))
      col += w
    self.names, self.nj = names, col
    jn = list(entity.joint_names)
    joint = [jn.index(t) for t in names]
    ctrl = torch.cat([ix.ctrl_ids[a.ctrl_ids] for a in acts]).tolist()

    ints = lambda x: wp.array(x, dtype=wp.int32, device=device)  # noqa: E731
    m = self.m = Motors()
    m.kind, m.joint, m.group, m.ctrl = ints(kind), ints(joint), ints(group), ints(ctrl)
    m.qadr, m.vadr = ints(ix.joint_q_adr[joint].tolist()), ints(ix.joint_v_adr[joint].tolist())
    for k, v in per.items():
      setattr(m, k, wp.array(v, dtype=wp.float32, device=device))
    self.t = {}  # the shared torch tensors, by field
    for attr, field in self.SHARED.items():
      big = self.t[field] = torch.zeros(n, col, device=device, dtype=torch.bool if field == "started" else torch.float32)
      if field in ("lag_scale", "drive_scale"):
        big.fill_(1.0)
      for a, (i, j) in zip(acts, self.cols):
        own = getattr(a, attr, None)
        if own is not None or (attr == "_drive_v" and a.cfg.drive_damping is not None):
          if own is not None:
            big[:, i:j] = own
          setattr(a, attr, big[:, i:j])
      setattr(m, field, wp.from_torch(big))
    for f in ("defl", "defl_v"):
      att = "_rhps1_deflection" + ("_rate" if f == "defl_v" else "")
      if not hasattr(entity, att):
        setattr(entity, att, torch.zeros(n, len(jn), device=device))
      setattr(m, f, wp.from_torch(getattr(entity, att)))
    self.lags = _Lags(n, groups, c0.delay_min_lag, c0.delay_max_lag, device)
    self.slots = c0.delay_max_lag + 1
    self.t["target"], self.t["ring"] = torch.zeros(n, col, device=device), torch.zeros(self.slots, n, col, device=device)
    m.target, m.ring, m.lag = wp.from_torch(self.t["target"]), wp.from_torch(self.t["ring"]), wp.from_torch(self.lags.lag)
    for i, a in enumerate(acts):
      a._delay_buffer = self.lags if i == 0 else None
      # Values of the PyTorch path that nothing in the tracking task reads; None makes any reader fail loudly.
      a._raw_torque_peak = a._raw_torque_peak_kp = a._raw_torque_peak_kd = a._executed_position_target = None
      a.update = lambda dt: None
      a.compute = a.get_command = a.apply_delay = _taken_over

    cy = self.cy = Cylinders()
    self.pairs = 0
    pair, axis = [-1] * col, [-1] * col
    if SLOT_CYL in kind:
      d = entity._rhps1_cyl
      self.pairs = len(d.pairs)
      for j, t in enumerate(names):
        if kind[j] == SLOT_CYL:
          s, g, x = t.split("_")
          pair[j], axis[j] = d.pairs.index((s, g)), 0 if x == "P" else 1
      at = {(pair[j], axis[j]): j for j in range(col) if kind[j] == SLOT_CYL}
      grid = lambda v: ints([[int(v[at[p, i]]) for i in range(2)] for p in range(self.pairs)])  # noqa: E731
      cy.qadr, cy.vadr = grid(ix.joint_q_adr[joint].tolist()), grid(ix.joint_v_adr[joint].tolist())
      cy.ctrl, cy.joint = grid(ctrl), grid(joint)
      cy.ankle = wp.array(d.ankle.cpu().numpy(), dtype=wp.bool, device=device)
      cy.off = wp.array(d.offR.cpu().numpy(), dtype=wp.vec3d, device=device)
      for k, v in (("p0", d.pos0), ("p2", d.pos2), ("p3", d.pos3)):
        setattr(cy, k, wp.array(v.cpu().numpy(), dtype=wp.vec3d, device=device))
      cy.c, cy.fmax = (wp.array(v.cpu().numpy(), dtype=wp.float64, device=device) for v in (d.C, d.fmax))
      cy.rotor = wp.array((torch.zeros_like(d.C) if d.rotor is None else d.rotor).cpu().numpy(), dtype=wp.float64, device=device)
      cy.kp, cy.wi = (wp.array(v[:, 0].cpu().numpy(), dtype=wp.float64, device=device) for v in (d.kp, d.wi))
      cy.target, cy.ks, cy.cs, cy.q, cy.v, cy.integral, cy.scale = (
        wp.from_torch(v) for v in (d.target, d.ks, d.cs, d.qm, d.v, d.integral, d.scale))
      cy.fresh = wp.from_torch(d.fresh)
      from mjlab.asset_zoo.robots.RHPS1.rhps1_cylinders import LINK_BC, LINK_BD

      cy.link_bc, cy.link_bd = f64(LINK_BC), f64(LINK_BD)
    m.pair, m.axis = ints(pair), ints(axis)

    self.only = torch.zeros(n, dtype=torch.bool, device=device)
    self.only_wp = wp.from_torch(self.only)
    self.qpos, self.qvel, self.ctrl = _array(data.qpos), _array(data.qvel), _array(data.ctrl)
    self.cmd = None  # joint position targets, bound at the first step
    self.head, self.graphs = 0, {}
    self.wdev = wp.get_device(device)
    self.capture = self.wdev.is_cuda and self.wdev.is_mempool_enabled

  def posture_toward(self, end: tuple[float, float, float], share: float) -> None:
    """RHPS1_POSTURE_END="K,damping ratio,largest acceleration": the posture filter moved from the recipe's own to this one, 0 to 1.
    "5000,0.7071,200" is the controller's pass-through mode at 20 ms (no posture task): 20 ms of lag instead of 63 at K 1000."""
    if not hasattr(self, "_posture0"):
      self._posture0 = (self.t["posture_k"].clone(), self.m.zeta.numpy().copy(), self.m.acc_max.numpy().copy())
    k0, z0, a0 = self._posture0
    self.t["posture_k"][:] = k0 * (end[0] / k0) ** share
    self.m.zeta.assign(z0 + (end[1] - z0) * share)
    self.m.acc_max.assign(a0 if share < 1.0 else a0 * 0.0 + end[2])

  def _launch(self, head: int, partial: int) -> None:
    wp.launch(_delay, dim=(self.n, self.nj), inputs=[self.m, self.cmd, head, self.only_wp, partial], device=self.wdev)
    self._launch_motors(partial, self.ctrl)

  def _launch_motors(self, partial: int, ctrl) -> None:
    wp.launch(_motor, dim=(self.n, self.nj), inputs=[self.m, self.cy, self.qpos, self.qvel, ctrl, self.dt, self.only_wp, partial], device=self.wdev)
    if self.pairs:
      wp.launch(_cylinder, dim=(self.n, self.pairs), inputs=[self.m, self.cy, self.qpos, self.qvel, ctrl, self.dt, self.only_wp, partial],
                device=self.wdev)

  def step(self, env_ids=None) -> None:
    if self.cmd is None:
      self.cmd_t = self.entity.data.joint_pos_target
      self.cmd = wp.from_torch(self.cmd_t)
    assert self.entity.data.joint_pos_target is self.cmd_t, "the target tensor was replaced"
    partial = env_ids is not None
    if partial:
      self.only.zero_()
      self.only[env_ids] = True
      key = -1
    else:
      self.head = key = (self.head + 1) % self.slots
    if not self.capture:
      self._launch(self.head, int(partial))
      return
    g = self.graphs.get(key)
    if g is None:
      with wp.ScopedDevice(self.wdev), wp.ScopedCapture() as cap:
        self._launch(self.head, int(partial))
      g = self.graphs[key] = cap.graph
    wp.capture_launch(g)


def _taken_over(*_a, **_k):
  raise RuntimeError("this actuator runs in fd_warp.WarpMotors (RHPS1_WARP_ACT=1)")


def take_over(entity, custom: list, mj_model, data, device: str):
  """WarpMotors for these actuators, or None when the switch is off. All of them must be stateful PD actuators."""
  if not enabled() or not custom:
    return None
  from mjlab.actuator.finite_difference_pd_actuator import FiniteDifferencePdActuator

  assert all(type(a) is FiniteDifferencePdActuator for a in custom), [type(a).__name__ for a in custom]
  return WarpMotors(entity, custom, mj_model, data, device)
