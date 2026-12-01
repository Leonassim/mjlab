#pragma once

// RHPS1 low-level drives, as in mjlab (rhps1_cylinders.CylinderDrive), enabled with
// MC_MUJOCO_RHPS1_DRIVE=1. Hip and ankle roll/pitch: the two cylinder drives of each
// pair (target angles -> lengths with hrpsys' closed form, per motor P + series PI
// with its own integral and current limit, J^T F back), massless motors, the link on
// the motor side through a hidden spring. Hip yaw: hidden spring behind a lagged
// motor. MC_MUJOCO_RHPS1_DRIVE_ROT="CROTCH_Y,KNEE" (1 for both) puts those joints on
// their own per-joint cascade (mjlab RHPS1_DRIVE_ROT). Encoders report the motor side, as on the robot.
// MC_MUJOCO_RHPS1_{KP3,KI}_{ANKLE,CROTCH} override the cylinder drives' KP[3], KI[2].

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace mc_mujoco
{

struct Rhps1Drive
{
  struct Pair
  {
    int idx[2]; // index in MjRobot::mj_jnt_ids, [P, R]
    bool ankle;
    double offR[3];
    double p0[2][3], p2[2][3], p3[2][3];
    double C, kp, wi, fmax;
    double ks[2], cs[2];
    double qm[2] = {0, 0}, v[2] = {0, 0}, integral[2] = {0, 0};
    double tau[2] = {0, 0};
  };
  struct Spring
  {
    int idx;
    double k, c, lag_hz;
    bool pi = false;
    double C = 0, kp = 0, wi = 0, fmax = 0, integral = 0;
    double qm = 0, v = 0, tau = 0;
  };
  std::vector<Pair> pairs;
  std::vector<Spring> springs;
  bool fresh = true;

  static double env(const char * name, double def)
  {
    const char * v = std::getenv(name);
    return v ? std::atof(v) : def;
  }

  static bool enabled()
  {
    const char * v = std::getenv("MC_MUJOCO_RHPS1_DRIVE");
    return v && std::string(v) == "1";
  }

  // names: MuJoCo joint name of each entry of mj_jnt_ids
  bool init(const mjModel * m, const std::vector<int> & jnt_ids)
  {
    auto find = [&](const std::string & suffix) {
      for(size_t i = 0; i < jnt_ids.size(); ++i)
      {
        std::string n = mj_id2name(m, mjOBJ_JOINT, jnt_ids[i]);
        if(n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0)
        {
          return static_cast<int>(i);
        }
      }
      return -1;
    };
    const double counts_per_m = 42598.4e3;
    const double motor_rad_per_m = 2.0 * M_PI * counts_per_m / 65536.0;
    const double scale = env("MC_MUJOCO_RHPS1_DRIVE_SCALE", 0.53);
    for(std::string j : {"CROTCH", "ANKLE"})
    {
      for(std::string s : {"L", "R"})
      {
        Pair p;
        p.idx[0] = find(s + "_" + j + "_P");
        p.idx[1] = find(s + "_" + j + "_R");
        if(p.idx[0] < 0 || p.idx[1] < 0)
        {
          return false;
        }
        p.ankle = j == "ANKLE";
        int rb = m->jnt_bodyid[jnt_ids[p.idx[1]]];
        for(int k = 0; k < 3; ++k)
        {
          p.offR[k] = m->body_pos[3 * rb + k];
        }
        // RHPS1.in.conf parallel_cylinder_points: pos0, pos2, pos3 (inner, outer)
        double ys = (s == "R" ? 1.0 : -1.0);
        if(p.ankle)
        {
          for(int c = 0; c < 2; ++c)
          {
            double y = (c == 0 ? 0.029 : -0.029) * ys;
            double a0[3] = {0.024, y, -0.075}, a2[3] = {-0.04924, y, -0.008682}, a3[3] = {0.0, y, -0.317};
            for(int k = 0; k < 3; ++k)
            {
              p.p0[c][k] = a0[k];
              p.p2[c][k] = a2[k];
              p.p3[c][k] = a3[k];
            }
          }
        }
        else
        {
          for(int c = 0; c < 2; ++c)
          {
            double y = (c == 0 ? 0.035 : -0.035) * ys;
            double a0[3] = {0.0, y, -0.29}, a2[3] = {-0.05, y, -0.055}, a3[3] = {0.0, y, -0.05};
            for(int k = 0; k < 3; ++k)
            {
              p.p0[c][k] = a0[k];
              p.p2[c][k] = a2[k];
              p.p3[c][k] = a3[k];
            }
          }
        }
        // Kt, KP[2], KP[3], KI[2] [Hz], PL[1]: RHPS1_drive_data, hip Drive07/08/12/13, ankle 09/10/14/15
        // (ankle KI[2] 0.02 Hz on the robot since 2026-10-29, 2.0 before)
        double Kt = p.ankle ? 0.0487 : 0.246, KP2 = p.ankle ? 5e-6 : 1.1e-6;
        double KP3 = p.ankle ? env("MC_MUJOCO_RHPS1_KP3_ANKLE", 60.0) : env("MC_MUJOCO_RHPS1_KP3_CROTCH", 30.0);
        double KI = p.ankle ? env("MC_MUJOCO_RHPS1_KI_ANKLE", 0.02) : env("MC_MUJOCO_RHPS1_KI_CROTCH", 45.0);
        double PL = p.ankle ? 6.79 : 2.55;
        p.C = Kt * KP2 * counts_per_m * motor_rad_per_m * scale;
        p.fmax = Kt * PL * motor_rad_per_m * scale;
        p.kp = KP3;
        p.wi = 2.0 * M_PI * KI;
        // Hidden springs beyond the encoders (mjlab gate plant): ankle pitch / roll identified,
        // hips stiff structure.
        if(p.ankle)
        {
          p.ks[0] = env("MC_MUJOCO_RHPS1_K_ANKLE_P", 1400.0);
          p.cs[0] = env("MC_MUJOCO_RHPS1_C_ANKLE_P", 3.0);
          p.ks[1] = env("MC_MUJOCO_RHPS1_K_ANKLE_R", 900.0);
          p.cs[1] = env("MC_MUJOCO_RHPS1_C_ANKLE_R", 0.3);
        }
        else
        {
          p.ks[0] = p.ks[1] = 5e4;
          p.cs[0] = p.cs[1] = 260.0;
        }
        pairs.push_back(p);
      }
    }
    for(std::string s : {"L", "R"})
    {
      Spring sp;
      sp.idx = find(s + "_CROTCH_Y");
      if(sp.idx < 0)
      {
        return false;
      }
      sp.k = env("MC_MUJOCO_RHPS1_K_CROTCH_Y", 2200.0);
      sp.c = env("MC_MUJOCO_RHPS1_C_CROTCH_Y", 0.4);
      sp.lag_hz = 5.75;
      sp.fmax = env("MC_MUJOCO_RHPS1_CROTCH_Y_FMAX", 35.0);  // mjlab clamps the series spring at 35
      springs.push_back(sp);
    }
    const char * rv = std::getenv("MC_MUJOCO_RHPS1_DRIVE_ROT");
    std::string rot = rv ? rv : "";
    bool rot_all = rot == "1";
    // Joint-side c = Kt*KP[2]*counts*N^2, KP[3], KI[2] [Hz]: Drive02/04 (hip yaw), 03/05
    // (knee); mjlab's effort limits (knee 108, MC_MUJOCO_RHPS1_KNEE_FMAX=70 for the old cap).
    if(rot_all || rot.find("CROTCH_Y") != std::string::npos)
    {
      for(auto & sp : springs)
      {
        sp.pi = true;
        sp.C = 33.7 * scale;
        sp.kp = 39.0;
        sp.wi = 2.0 * M_PI * 45.0;
        sp.fmax = 35.0;
      }
    }
    if(rot_all || rot.find("KNEE") != std::string::npos)
    {
      for(std::string s : {"L", "R"})
      {
        Spring sp;
        sp.idx = find(s + "_KNEE_P");
        if(sp.idx < 0)
        {
          return false;
        }
        sp.k = 5e4;
        sp.c = 260.0;
        sp.lag_hz = 0;
        sp.pi = true;
        sp.C = 838.6 * scale;
        sp.kp = 50.0;
        sp.wi = 2.0 * M_PI * 0.02;
        sp.fmax = env("MC_MUJOCO_RHPS1_KNEE_FMAX", 108.0);  // mjlab trains the knee at 108
        springs.push_back(sp);
      }
    }
    return true;
  }

  // Lengths of both cylinders of a pair at joint angles (pitch, roll).
  static void lengths(const Pair & p, double qp, double qr, double L[2])
  {
    const double BC = 0.07, BD = 0.06;
    double cp = std::cos(qp), sp = std::sin(qp), cr = std::cos(qr), sr = std::sin(qr);
    for(int c = 0; c < 2; ++c)
    {
      double v[3];
      if(p.ankle)
      {
        // knee frame: P link at offR, rotated Rx(r) Ry(p)
        double x = p.p2[c][0], y = p.p2[c][1], z = p.p2[c][2];
        double x1 = cp * x + sp * z, z1 = -sp * x + cp * z;
        double y2 = cr * y - sr * z1, z2 = sr * y + cr * z1;
        v[0] = x1 + p.offR[0];
        v[1] = y2 + p.offR[1];
        v[2] = z2 + p.offR[2];
      }
      else
      {
        // P link frame: hip yaw origin seen from the P link, (Rx(r) Ry(p))^T (pos2 - offR)
        double x = p.p2[c][0] - p.offR[0], y = p.p2[c][1] - p.offR[1], z = p.p2[c][2] - p.offR[2];
        double y1 = cr * y + sr * z, z1 = -sr * y + cr * z;
        double x2 = cp * x - sp * z1, z2 = sp * x + cp * z1;
        v[0] = x2;
        v[1] = y1;
        v[2] = z2;
      }
      double X = v[0] - p.p3[c][0], Y = v[1] - p.p3[c][1], Z = v[2] - p.p3[c][2];
      bool xz = std::fabs(X) > std::fabs(Z);
      double den = xz ? X : Z;
      double alp = (X * X + Z * Z + Y * Y - BC * BC + BD * BD) / (2 * den);
      double bet = -(xz ? Z : X) / den;
      double gam = bet * alp, de = alp * alp - BD * BD;
      double s = std::sqrt(std::max(gam * gam - (bet * bet + 1) * de, 0.0));
      double u0 = (-gam + s) / (bet * bet + 1), u1 = (-gam - s) / (bet * bet + 1);
      double x0 = xz ? alp + bet * u0 : u0, z0 = xz ? u0 : alp + bet * u0;
      double x1 = xz ? alp + bet * u1 : u1, z1 = xz ? u1 : alp + bet * u1;
      double xs = x0 < 0 ? x0 : x1, zs = x0 < 0 ? z0 : z1;
      double d0 = p.p0[c][0] - p.p3[c][0] - xs, d1 = p.p0[c][1] - p.p3[c][1], d2 = p.p0[c][2] - p.p3[c][2] - zs;
      L[c] = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    }
  }

  // q, qd: link joint state; q_ref, qd_ref: targets, indexed like mj_jnt_ids.
  void step(const std::vector<double> & q,
            const std::vector<double> & qd,
            const std::vector<double> & q_ref,
            const std::vector<double> & qd_ref,
            double dt)
  {
    for(auto & p : pairs)
    {
      double qt[2] = {q_ref[p.idx[0]], q_ref[p.idx[1]]};
      double ql[2] = {q[p.idx[0]], q[p.idx[1]]};
      double qdl[2] = {qd[p.idx[0]], qd[p.idx[1]]};
      if(fresh)
      {
        p.qm[0] = qt[0];
        p.qm[1] = qt[1];
        p.integral[0] = p.integral[1] = 0;
      }
      double Lc[2], Lm[2], J[2][2], Lp[2], Lmn[2];
      lengths(p, qt[0], qt[1], Lc);
      lengths(p, p.qm[0], p.qm[1], Lm);
      const double h = 1e-6;
      for(int k = 0; k < 2; ++k)
      {
        double a[2] = {p.qm[0], p.qm[1]}, b[2] = {p.qm[0], p.qm[1]};
        a[k] += h;
        b[k] -= h;
        lengths(p, a[0], a[1], Lp);
        lengths(p, b[0], b[1], Lmn);
        for(int c = 0; c < 2; ++c)
        {
          J[c][k] = (Lp[c] - Lmn[c]) / (2 * h);
        }
      }
      double a = p.kp * (1.0 + p.wi * dt), bb = (1.0 + p.wi * dt) * (1.0 + p.kp * dt);
      double e0[2], D[2], f0[2], F[2], v[2];
      for(int c = 0; c < 2; ++c)
      {
        e0[c] = Lc[c] - Lm[c];
        D[c] = bb * p.C;
        f0[c] = p.C * (a * e0[c] + p.wi * p.integral[c]);
      }
      auto solve = [&](const double Dd[2], const double ff[2]) {
        double M[2][2], rhs[2];
        for(int i = 0; i < 2; ++i)
        {
          for(int j = 0; j < 2; ++j)
          {
            M[i][j] = J[0][i] * Dd[0] * J[0][j] + J[1][i] * Dd[1] * J[1][j];
          }
          M[i][i] += p.ks[i] * dt + p.cs[i];
          rhs[i] = J[0][i] * ff[0] + J[1][i] * ff[1] - p.ks[i] * (p.qm[i] - ql[i]) + p.cs[i] * qdl[i];
        }
        double det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
        v[0] = (M[1][1] * rhs[0] - M[0][1] * rhs[1]) / det;
        v[1] = (M[0][0] * rhs[1] - M[1][0] * rhs[0]) / det;
        for(int c = 0; c < 2; ++c)
        {
          F[c] = ff[c] - Dd[c] * (J[c][0] * v[0] + J[c][1] * v[1]);
        }
      };
      solve(D, f0);
      bool sat[2] = {std::fabs(F[0]) > p.fmax, std::fabs(F[1]) > p.fmax};
      if(sat[0] || sat[1])
      {
        double D2[2], f2[2];
        for(int c = 0; c < 2; ++c)
        {
          D2[c] = sat[c] ? 0.0 : D[c];
          f2[c] = sat[c] ? std::copysign(p.fmax, F[c]) : f0[c];
        }
        solve(D2, f2);
      }
      for(int c = 0; c < 2; ++c)
      {
        double Jv = J[c][0] * v[0] + J[c][1] * v[1];
        double ev = p.kp * (e0[c] - dt * Jv) - Jv;
        if(!(sat[c] && ev * F[c] > 0))
        {
          p.integral[c] += ev * dt;
        }
      }
      for(int k = 0; k < 2; ++k)
      {
        p.qm[k] += dt * v[k];
        p.v[k] = v[k];
        p.tau[k] = p.ks[k] * (p.qm[k] - ql[k]) + p.cs[k] * (v[k] - qdl[k]);
      }
    }
    for(auto & s : springs)
    {
      double qt = q_ref[s.idx], qdt = qd_ref[s.idx];
      if(fresh)
      {
        s.qm = qt;
        s.v = 0;
        s.integral = 0;
      }
      if(s.pi)
      {
        // Massless motor, backward Euler in the motor position and the integral (mjlab _drive).
        double ql = q[s.idx], qdl = qd[s.idx];
        double kpi = s.C * s.kp * (1.0 + s.wi * dt), den = s.C + s.c + s.C * s.wi * dt;
        double a = kpi * qt + s.C * s.wi * s.integral + s.k * ql + s.c * qdl;
        double qm0 = s.qm;
        s.qm = (qm0 + dt * a / den) / (1.0 + dt * (kpi + s.k) / den);
        s.v = (s.qm - qm0) / dt;
        double ev = s.kp * (qt - s.qm) - s.v;
        s.tau = s.k * (s.qm - ql) + s.c * (s.v - qdl);
        bool sat = std::fabs(s.tau) > s.fmax;
        s.tau = std::max(-s.fmax, std::min(s.fmax, s.tau));
        if(!(sat && ev * s.tau > 0))
        {
          s.integral += ev * dt;
        }
        continue;
      }
      double a = 1.0 - std::exp(-2.0 * M_PI * s.lag_hz * dt);
      double qm = s.qm + a * (qt - s.qm);
      s.v = s.v + a * (qdt - s.v);
      s.qm = qm;
      s.tau = s.k * (s.qm - q[s.idx]) + s.c * (s.v - qd[s.idx]);
      if(s.fmax > 0) { s.tau = std::max(-s.fmax, std::min(s.fmax, s.tau)); }
    }
    fresh = false;
  }
};

} // namespace mc_mujoco
