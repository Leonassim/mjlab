"""RHPS1_STAIRS=1: stairs on part of the terrain, the BWC copy unchanged on flat tiles.

Flat tiles keep every term of the copy; the reference is only re-anchored on the
tile. Stair tiles (a pyramid of N steps: climb to the platform, or descend from it)
drop the reference: the command is forward until the robot reaches the far level,
then zero, and the rewards are progress, arrival, no riser kicks and balance at
every stance (capture point inside the supported sole area; CoM inside is a bonus).
The policy sees the terrain through a yaw-aligned height map.

The ground is one plane under the grid and the steps are boxes on it: the copy
fell on flat box tiles (box-box contact) where it stands on the plane it was
trained on (2026-11-06, 3-4 falls in 2 s vs 0).
"""

import dataclasses
import math
import os

import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
import mujoco
import numpy as np

from dataclasses import dataclass, field

from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from .standing_start import StandingStartMotionCommand, StandingStartMotionCommandCfg


def _env(k: str, d: str) -> str:
  return os.environ.get("RHPS1_STAIRS_" + k, d)


TILE = float(_env("TILE", "10.0"))
NSTEPS = int(_env("NSTEPS", "3"))  # risers; 10 s episodes leave no time for more
PLATFORM = float(_env("PLATFORM", "1.6"))
TREADS = tuple(float(x) for x in _env("TREADS", "0.27,0.30").split(","))
H_RANGE = tuple(float(x) for x in _env("H", "0.02,0.18").split(","))
ROWS = int(_env("ROWS", "10"))
FRAC = float(_env("FRAC", "0.5"))
SPEED = float(_env("SPEED", "0.12"))
VEL_TAU = float(_env("VEL_TAU", "0"))  # s; >0: progress reward on the smoothed forward velocity
VEL_STD = float(_env("VEL_STD", "0.12"))
FOOTHOLD_PRE = _env("FOOTHOLD_PRE", "0") == "1"  # foothold penalty also on the landing swing foot
FOOTHOLD_REL = _env("FOOTHOLD_REL", "0") == "1"  # edge drop threshold = half the riser: placement from level 0
# Rays allowed off the tread before the foothold cost starts, in descents (climbs keep 2). Leo, 2026-11-17: in
# descent the foot lands astride the nosing. 2 = unchanged; 1 = cost from one full ray row (3 of 6) at 0.5.
FOOTHOLD_DESC_FREE = float(_env("FOOTHOLD_DESC_FREE", "2"))
STATIC_AIR = float(_env("STATIC_AIR", "0"))  # s; >0: static balance paid only during a swing shorter than this
STANCE_W0 = float(_env("STANCE_W0", "0.20"))  # m, stop-pose ankle width; q0 has 0.20, the real stance 0.216 (mc_mujoco and robot, 2026-11-27)
STOP_COM_X = float(_env("STOP_COM_X", "0.0"))  # m, stairs_stop_pose CoM target ahead of the ankle midpoint (slot 18 rests at +0.046)
STANCE_TOL = float(_env("STANCE_TOL", "0.03"))  # m, free band around it
T_STEP = float(_env("T_STEP", "2.0"))  # s, minimum time between two landings (Leo: ~2 s per step on stairs)
CAD_RAMP = int(_env("CAD_RAMP", "24000"))  # env steps from this launch to the full cadence cost
SWING_MAX = float(_env("SWING_MAX", "0"))  # s, >0: longer swings lose the cadence pay and pay stairs_long_swing
SWING_SOFT = float(_env("SWING_SOFT", "0"))  # s, >0: the cadence pay fades linearly over this time beyond SWING_MAX instead of stopping there
UP_LOAD = float(_env("UP_LOAD", "0"))  # BW fraction, >0: a foot counts as down only above it for UP_T (taps do not)
UP_T = float(_env("UP_T", "0.1"))
MID_DESC_P = float(_env("MID_DESC_P", "0"))  # share of descents spawned on an inner tread, facing down
PAUSE_P = float(_env("PAUSE_P", "0"))  # per-episode chance of a 1.5-3.5 s command pause mid-walk (stop on two feet)
# Leo 2026-11-14: stick released on the stairs. Per-episode chance of a 2-5 s stop triggered when the pelvis passes a
# random point of the flight (replaces the timed pause): time-drawn pauses landed on the flat approach.
STAIR_PAUSE_P = float(_env("STAIR_PAUSE_P", "0"))
SETTLE_T = float(_env("SETTLE_T", "0"))  # s, >0: the arrival bonus waits until still on two feet (25% BW each) this long
SETTLE_V = float(_env("SETTLE_V", "0.05"))  # m/s, v_ema bound for "settled"
ONE_LEG_OFF = float(_env("ONE_LEG_OFF", "0"))  # s, >0: one-leg termination threshold while the command is off
ARRIVE_LOADED = _env("ARRIVE_LOADED", "0") == "1"  # arrival and pause starts wait for both feet down (10% BW)
STOP_DS = _env("STOP_DS", "0") == "1"  # stairs_stop paid only with both feet carrying UP_LOAD (needs UP_LOAD)
ONE_LEG_T = float(_env("ONE_LEG_T", "0"))  # s, >0: a foot up longer ends the episode with the fall cost (CaT)
CAD_C = float(_env("CAD_C", "0"))  # >0: two-sided cadence, min(gap/T_STEP, 1) - CAD_C per landing (weight > 0)
AIR_WIN = tuple(float(x) for x in _env("AIR_WIN", "0.05,0.6").split(","))  # s, swing time paid by stairs_air
AIR_WIN0 = tuple(float(x) for x in _env("AIR_WIN0", _env("AIR_WIN", "0.05,0.6")).split(","))  # window at launch, ramped to AIR_WIN
AIR_MIN_H = float(_env("AIR_MIN_H", "0"))  # m, >0: stairs_air pays only while the swing sole is this high
STEP_MIN_H = float(_env("STEP_MIN_H", "0.03"))  # m, sole rise for stairs_step to pay a landing
STEP_T0 = float(_env("STEP_T0", "0.2"))  # s, swing time below which stairs_step pays nothing
INPL_D = float(_env("INPL_D", "0.03"))  # m, a landing closer than this to the foot's previous one is in place
SWINGH_H = float(_env("SWINGH_H", "0.06"))  # m, stairs_swing_h saturates at this sole height
OSEQ_GRACE = float(_env("OSEQ_GRACE", "0"))  # s after leaving a standstill before stairs_otrack asks for the speed
SKIM_H = float(_env("SKIM_H", "0.02"))  # m, stairs_skim: lowest swing peak of a real step
SKIM_T = float(_env("SKIM_T", "1.5"))  # s after leaving a standstill over which stairs_skim looks
SKIM_STOP = _env("SKIM_STOP", "0") == "1"  # stairs_skim also over SKIM_T s after entering a standstill (the stop step)
STOP_RAMP = float(_env("STOP_RAMP", "0"))  # s; >0: stop and stop-pose rewards ramp in over this time after a stop
DECEL_T = float(_env("DECEL_T", "0"))  # s; >0: a stop ramps the sequence command down over this time (Leo 2026-12-17)
SWINGH_TRK = _env("SWINGH_TRK", "0") == "1"  # swing height paid in proportion to the command tracking (stairs_otrack)
SWINGH_V = float(_env("SWINGH_V", "0.2"))  # m/s, foot speed for full stairs_swing_h pay
SWINGH_FWD = float(_env("SWINGH_FWD", "0"))  # m/s, > 0: stairs_swing_h and stairs_swing_knee pay the foot's speed along the direction asked, full at this, instead of |v| / SWINGH_V
SWINGH_LOW = _env("SWINGH_LOW", "0") == "1"  # stairs_swing_h reads the lowest end of the sole, not the ankle: a heel kicked up earns nothing
FOOTBACK_M = float(_env("FOOTBACK_M", "0.12"))  # m, how far an unloaded foot may trail before stairs_foot_back counts
SWINGK_DEG = float(_env("SWINGK_DEG", "20"))  # deg, stairs_swing_knee saturates at this swing-over-stance flexion
SWINGK_PROG = float(_env("SWINGK_PROG", "0"))  # m/s: stairs_swing_knee scaled by forward speed on stair tiles, full at this
SOLEYAW_RAMP = float(_env("SOLEYAW_RAMP", "12000"))  # env steps, ramp of stairs_sole_yaw (~500 its x 24 steps)
# Loaded soles flat (tardis 2026-11-27): in mc_mujoco slot 18 lands with 0.3 deg of sole roll and rests flat (0.1);
# slots 24/25 land at 5.5-6.4 deg, rest at 1.3-3.5 (the robot logs agree: 4.6-5.6 / 2-4), gimpCT 11000 4.1 / 1.3-1.8.
SOLEFLAT_DEAD_R = math.radians(float(_env("SOLEFLAT_DEAD_R", "0.5")))  # free sole roll, rad
SOLEFLAT_DEAD_P = math.radians(float(_env("SOLEFLAT_DEAD_P", "2.0")))  # free sole pitch (heel strike, toe-off), rad
SOLEFLAT_STD = math.radians(float(_env("SOLEFLAT_STD", "2.0")))  # rad
SOLEFLAT_LEAD = _env("SOLEFLAT_LEAD", "0") == "1"  # bill only the more loaded sole: the trailing toe pivot of a climb cost 1550/s
SOLEFLAT_LOAD_ST = float(_env("SOLEFLAT_LOAD_ST", "0.1"))  # BW fraction from which a sole on stair tiles is billed: stairs need
# the trailing toe pivot (34 deg climbing) and a toe-first lower foot (25 deg descending) while the weight moves over
CLIMB_FRAC = float(_env("CLIMB_FRAC", "0.5"))  # share of stair spawns that climb
# MODE_FIXED=1: each env keeps its mode, so climbs and descents each get their own curriculum level
# (shared, rl40 settled at 5 cm where climbs arrived 44% and descents 12%: descents stopped learning).
MODE_FIXED = _env("MODE_FIXED", "0") == "1"
# REPLAY_P: share of stair episodes on a random level at or below the env's curriculum level, which
# they leave unchanged (rl40 forgot 0.5 cm steps once the levels moved up: 2/2 at 11000, 0/2 after).
REPLAY_P = float(_env("REPLAY_P", "0"))
LVL_FILE = _env("LVL_FILE", "")  # per-env curriculum levels, saved during training and loaded on resume
SCAN_SIZE = tuple(float(x) for x in _env("SCAN", "1.2,0.6").split(","))
SCAN_RES = float(_env("SCAN_RES", "0.05"))
SCAN_OFFSET = float(_env("SCAN_OFFSET", "0.84"))
SCAN_FWD = float(_env("SCAN_FWD", "0"))  # m, grid centre ahead of the pelvis (0.3: -0.3 to +0.9 m)
SCAN_NOISE = float(_env("SCAN_NOISE", "0.02"))  # actor-scan uniform noise, m; 0 = exact teacher map
BW = 57.64 * 9.81
GAP = tuple(float(x) for x in _env("GAP", "0.15,0.35").split(","))
# OBST_FRAC: share of the terrain given to obstacle fields (ObstacleFieldCfg), carved from the flat tiles (Leo 2026-12-22:
# the stairs policy refused a lone 40x40 cm block on the robot and in mc_mujoco; generalise the climbing to any shape).
OBST_FRAC = float(_env("OBST_FRAC", "0"))
OBST_H = tuple(float(x) for x in _env("OBST_H", "0.03,0.12").split(","))  # riser height at level 0 and at the top level
OBST_N = int(_env("OBST_N", "14"))  # obstacles per tile
OBST_P = tuple(float(x) for x in _env("OBST_P", "0.35,0.15,0.25,0.25").split(","))  # shares: box, round, two-step, flight
OBST_BOXW = tuple(float(x) for x in _env("OBST_BOXW", "0.3,1.5").split(","))  # m, width of the boxes; the soles take 32 cm side by side
OBST_TILT = math.radians(float(_env("OBST_TILT", "0")))  # tilted tops: up to this slope whatever the riser (0: ob1's, 40 % of the riser)
OBST_TILT_P = float(_env("OBST_TILT_P", "0.4"))  # share of the boxes (and rounds when OBST_TILT > 0) with a tilted top
# Share of the obstacle tiles that hold one gable (a slope up then down, no riser) instead of the field; its slope and the
# tilted tops then grow with the level, from OBST_SLOPE_DEG[0] to [1]. Spawns face the gable within 50 deg of its slope.
OBST_SLOPE = float(_env("OBST_SLOPE", "0"))
OBST_SLOPE_DEG = tuple(math.radians(float(x)) for x in _env("OBST_SLOPE_DEG", "1,6").split(","))
# OBST_COLS / OBST_SLOPE_COLS: the generator makes one column per sub-terrain, so one "obst" entry is a single layout per
# level, shared by every robot on it. OBST_COLS > 0: that many field columns, and OBST_SLOPE_COLS gable columns for the
# OBST_SLOPE share; a robot keeps its family (its level is a field level or a slope level) and draws a column per episode.
OBST_COLS = int(_env("OBST_COLS", "0"))
OBST_SLOPE_COLS = int(_env("OBST_SLOPE_COLS", "4"))
OBST_N0 = int(_env("OBST_N0", "0"))  # > 0: obstacles per field at level 0, growing to OBST_N at mid level
# Shape curriculum: at level 0 obstacle edges stay within OBST_YAW0 deg of square to the path and obstacles are at least
# OBST_WIDE0 m wide (both feet get on), both easing to any yaw and width at mid level. -1 / 0: any from level 0.
OBST_YAW0 = float(_env("OBST_YAW0", "-1"))
OBST_WIDE0 = float(_env("OBST_WIDE0", "0"))
OBST_LVL_MAX = int(_env("OBST_LVL_MAX", "-1"))  # level cap on obstacle tiles; -1: LVL_MAX
# 1: on obstacle tiles W_SOLEFLAT reads the sole's tilt against the ground under it, not the horizontal.
SOLEFLAT_REL = _env("SOLEFLAT_REL", "0") == "1"
OBST_R = float(_env("OBST_R", "1.65"))  # obstacles fill the disk of this radius around the tile centre, m
OBST_SPAWN = float(_env("OBST_SPAWN", "2.0"))  # spawn this far from the centre facing it, m
OBST_LAT = float(_env("OBST_LAT", "0.3"))  # m, half width of the band of spawns across the path on obstacle tiles
# Sides the obstacle tiles are entered from when OBST_SLOPE > 0. 4: the fields from all their sides, the gables still from
# two; needs OBST_COLS > 0, the only case where the gables are known.
OBST_SIDES = int(_env("OBST_SIDES", "2"))
OBST_PAST = float(_env("OBST_PAST", "0.5"))  # goal: this far past the centre (arrival = crossed the field), m  # climb spawn distance from the first riser, m
# Leo 2026-11-14: approach from flat ground at an angle, place the feet before the first step. Spawn heading
# spread around the stairs axis (+-, deg) and a yaw command (sign, as the direction command) toward that axis.
YAW_SPAWN = math.radians(float(_env("YAW_SPAWN", str(math.degrees(0.15)))))
LAT_SPAWN = float(_env("LAT_SPAWN", "0.6"))  # m, width of the band of spawns across the axis of the stairs
HEAD_CMD = _env("HEAD_CMD", "0") == "1"
HEAD_DB = math.radians(float(_env("HEAD_DB", "10")))  # no yaw command inside this heading error
# ap2 43000 froze on the run-up: flat ground in the scan had only ever meant "arrived, stand". GAP, YAW_SPAWN and
# DESC_EDGE open from the old spawn (0.15-0.35 m, +-0.15 rad, 0.05-0.5 m) over APPROACH_RAMP env steps.
APPROACH_RAMP = int(_env("APPROACH_RAMP", "0"))
APPROACH_OFF = int(_env("APPROACH_OFF", "0"))  # env steps of the ramp already done (resume)
# ap4 43250 drifted to +-60 deg on the run-up: exp(-e^2/0.3^2) is ~0 past 25 deg, no pull back from 30 deg spawns.
HEADING_STD = float(_env("HEADING_STD", "0.3"))
DESC_EDGE = tuple(float(x) for x in _env("DESC_EDGE", "0.25,0.5").split(","))  # top-start descents: distance to the edge, m
ARRIVE = 0.2  # pelvis past the last edge, m
ARRIVE_DESC = float(_env("ARRIVE_DESC", str(ARRIVE)))  # descents: flat ground walked past the last edge before the stop, m
ARRIVE_FEET = _env("ARRIVE_FEET", "0") == "1"  # arrival also needs both ankles past the last edge
HOLD_S = float(_env("HOLD_S", "1.0"))  # arming hold on stair envs (copy: up to 3 s)
EPISODE_S = float(_env("EPISODE_S", "0"))  # stair-env episode length, 0 = the copy's
HELD_ARRIVAL = _env("HELD_ARRIVAL", "1") == "1"  # curriculum promotes only arrivals without a fall
# rl48b/49 sat at the level where half the climbs fall (one held arrival up, one failure down).
PROMOTE_N = int(_env("PROMOTE_N", "1"))  # consecutive held arrivals at a level before promotion
# With one arrival up and one fall down every robot settles where it falls half of the time, and going on only pays under ~12 % of falls (frontprice.py): the policy learns to refuse.
# PROMOTE_N=6 settles at 11 % of failures (0.5 ** (1/6) = 0.89). STOP_DOWN=1: on obstacle fields an episode that ends in front of the obstacle, without arrival nor fall, goes down too.
STOP_DOWN = _env("STOP_DOWN", "0") == "1"
# LVL_FREEZE=1: levels never move (loaded from LVL_FILE). For distillation: the student's failures must not pull the
# level mix away from the teacher's, the teacher labels the hard levels whatever the student does.
LVL_FREEZE = _env("LVL_FREEZE", "0") == "1"
# rl53 39000: once the knee cost cut the falls the curriculum climbed 3.8 -> 4.9 in 500 its and the falls came back:
# the frontier keeps every env at ~50 %. LVL_MAX caps it (an env past the cap is redrawn uniformly below it), so the
# training mass stays on the heights the robot must master (Leo: 5 cm reliable first).
LVL_MAX = int(_env("LVL_MAX", "-1"))
TEACHER_MASK = _env("TEACHER_MASK", "flat")  # flat: only where the scan is flat; all: whole stair tile
TEACHER = _env("TEACHER", "logs/rsl_rl/rhps1_tracking/2026-11-06_stairs_init/model_13498.pt")
# Full RL (Leo, 2026-11-09): no copy term, the goal reached at the robot's own pace.
RL = _env("RL", "0") == "1"
# Leo 2026-11-14, from-scratch 50 Hz run: flat tiles run the RL task (walk to a goal, stop), not the copy; STAND_P of
# the episodes get no command at all (stand still). Both stay out of the curriculum.
FLAT_RL = _env("FLAT_RL", "0") == "1"
# RL with COPY_FLAT=1 (and FLAT_RL=0): flat tiles keep the BWC copy terms (slot 18's recipe: rewards, anchor
# terminations, reference in the critic) while stair tiles run the RL rewards (Leo 2026-11-20, stage A/B plan).
COPY_FLAT = _env("COPY_FLAT", "0") == "1"
STAND_P = float(_env("STAND_P", "0"))
# User 2026-11-19 (gamepad in mc_mujoco): the stairs policy must also side-step and turn in place to line up with the
# stairs. OMNI_P of the flat-tile episodes get a lateral (vy = +-1) or turn (yaw = +-1) command instead of forward;
# progress pays the lateral metres or OMNI_R x the turned angle (same ratchet and VCAP), then the robot must stop.
OMNI_P = float(_env("OMNI_P", "0"))
OMNI_SIDE_FRAC = float(_env("OMNI_SIDE_FRAC", "0.5"))  # side-step share of the omni episodes, the rest turn
OMNI_SIDE = tuple(float(x) for x in _env("OMNI_SIDE", "0.3,0.8").split(","))  # lateral distance, m
OMNI_TURN = tuple(float(x) for x in _env("OMNI_TURN", "0.5,1.6").split(","))  # turn angle, rad
OSEQ_P = float(_env("OSEQ_P", "0"))  # share of flat tiles running a command sequence (o50, Leo 2026-11-19)
OSEQ_N = tuple(int(x) for x in _env("OSEQ_N", "3,5").split(","))  # segments per episode, then zero until the end
OSEQ_T = tuple(float(x) for x in _env("OSEQ_T", "1.5,4.0").split(","))  # s per segment
OSEQ_ZERO = float(_env("OSEQ_ZERO", "0.25"))  # share of zero segments (stop and restart)
OSEQ_COMBO = float(_env("OSEQ_COMBO", "0.3"))  # share of 2- and 3-axis sign combos among the moving segments
OSEQ_V = tuple(float(x) for x in _env("OSEQ_V", "0.12,0.08,0.08,0.3").split(","))  # fwd, back, side m/s, yaw rad/s
# OSEQ_SPEED="0.6,2.0": each moving axis of a segment asks for this share of OSEQ_V (uniform), and the policy reads that share instead of a sign.
# "speed_range" in AUTO opens the range from 1: the walk is learnt at one speed first. Five values: lowest share, then the highest forward, back, side, yaw.
OSEQ_SPEED = tuple(float(x) for x in _env("OSEQ_SPEED", "").split(",") if x)
OSEQ_TAU = float(_env("OSEQ_TAU", "0.4"))  # s, body-velocity smoothing for the tracking reward
OSEQ_STD = float(_env("OSEQ_STD", "0.7"))
VRATE_DEAD = float(_env("VRATE_DEAD", "1.2"))  # stairs_vrate free band, slot 18 p95 (tardis 2026-11-25)
PDRIFT_TAU = float(_env("PDRIFT_TAU", "1.0"))  # s, stairs_posture_drift window
PDRIFT_FREE = float(_env("PDRIFT_FREE", "0.05"))  # rad, free band on the averaged offset
PDRIFT_STD = float(_env("PDRIFT_STD", "0.10"))  # rad
PDRIFT_ALL = _env("PDRIFT_ALL", "0") == "1"  # every joint, not only the legs: velocity actions let the arms drift too (vcurp 1000: shoulder yaw +-40 deg, head -29)
PDRIFT_FREE_UPPER = float(_env("PDRIFT_FREE_UPPER", str(PDRIFT_FREE)))  # rad, free band for the non-leg joints under PDRIFT_ALL (arms may swing for balance: only free-arm velocity runs learned fast)
PDRIFT_REF = _env("PDRIFT_REF", "q0")  # "stance": legs pulled to the real robot's standing posture, not q0
PDRIFT_STAIRS = _env("PDRIFT_STAIRS", "1") == "1"  # 0: no drift cost on the flight (on_st); pose_rewards.py: the feasible stair poses cost 270-800/s
PDRIFT_FREE_H = math.radians(float(_env("PDRIFT_FREE_H", "0")))  # deg per cm of riser added to the legs' free band on
# stair tiles: a 10 cm descent holds the stance knee 25-30 deg past the stance for ~1 s (desc_feas.py), billed ~-80/s
# Real RHPS1 standing posture (deg), held by the controller before arming (logs 2026-11-25 / 11-26, 0.2 deg apart;
# mc_mujoco identical), L/R symmetrised. Slot 18 rests there after walking (BWC's stance); q0 has the knees 6 deg more
# bent, so a policy resting at q0 sits with the pelvis ~5 deg further back (mc_mujoco IMU -1.8 vs +3.2 to +4.1).
STANCE_DEG = {"CROTCH_Y": 2.85, "CROTCH_R": 2.33, "CROTCH_P": -14.28, "KNEE_P": 29.59, "ANKLE_R": -2.27, "ANKLE_P": -18.72}
CRITIC_CMD = _env("CRITIC_CMD", "0") == "1"  # critic reads the sequence command, tracked velocity, stall timer
W_OPROG = float(_env("W_OPROG", "0"))  # per metre: sequence progress ratchet (stairs_oprog)
OSEQ_R = float(_env("OSEQ_R", "0.27"))  # m per rad of yaw in that ratchet (0.08 m/s side ~ 0.3 rad/s)
OSEQ_YAW_SS = _env("OSEQ_YAW_SS", "0") == "1"  # yaw tracked/ratcheted only while in single support (tardis)
OSEQ_STALL = float(_env("OSEQ_STALL", "0"))  # >0: stall cost on sequence envs below this speed ratio
OSEQ_X_NEG_P = float(_env("OSEQ_X_NEG_P", "0.5"))  # share of vx segments drawn backward (vallB: the forward-only base never stepped back)
OSEQ_FWD_STEPS = int(_env("OSEQ_FWD_STEPS", "0"))  # command curriculum (tardis, Leo 2026-11-26): before this many
# env steps (common_step_counter, 24 per iteration), every moving sequence segment is forward; then all axes
OSEQ_FWD_RAMP = int(_env("OSEQ_FWD_RAMP", "0"))  # >0: after OSEQ_FWD_STEPS, the share of segments drawn on every axis
# rises linearly over this many env steps (the rest stay forward); 0: all axes at once (gcur froze at the switch)
OSEQ_FWD_P = float(_env("OSEQ_FWD_P", "0"))  # constant share of moving segments forced forward, from the start
# (tardis option c: every axis present from iteration 0, no switch that turns unseen commands into a "stop" cue)
OSEQ_WIN = float(_env("OSEQ_WIN", "0"))  # s, >0: tracked velocity = net pelvis displacement (xy, yaw) over this window
# instead of the OSEQ_TAU EMA (tardis: the stride sway cancels exactly, without the EMA's ~1 s lag)
OSEQ_STANCE_TOL = float(_env("OSEQ_STANCE_TOL", "0"))  # m, >0: stance free band while a vy command is on (tardis:
# one 0.08 m/s side step opens the width ~20 cm, ~32/s of stairs_stance against an OTRACK ceiling of 8/s)  # tracking kernel width, in units of the per-axis target speed
OMNI_R = float(_env("OMNI_R", "0.4"))  # m per rad of turn in the progress ratchet (VCAP 0.12 -> 0.3 rad/s)
# Léo 2026-11-30 (mc_mujoco tSeA 24000): 8 steps of 2-7 cm before the first riser, the cadence pay only asked
# for a 1 cm record per step; descents put 10-18 cm of the 23.5 cm sole past the nosing.
STRIDE_MIN = float(_env("STRIDE_MIN", "0"))  # m of new progress record a step must add to earn stairs_cadence
STEEP_H = float(_env("STEEP_H", "0.02"))  # m: stairs_steep looks at how far the foot travels while it comes down this last part
STEEP_FREE = float(_env("STEEP_FREE", "0.01"))  # m of that travel for free
STEEP_ALL = _env("STEEP_ALL", "0") == "1"  # every landing, not only those on another level
RETR_WIN = float(_env("RETR_WIN", "0.15"))  # s before touchdown scanned for pull-back (stairs_retract)
RETR_FREE = float(_env("RETR_FREE", "0.005"))  # m of pull-back allowed for free
OVERHANG_FREE = float(_env("OVERHANG_FREE", "0.03"))  # m of sole past its level's edge allowed (stairs_overhang)
STALL_S = float(_env("STALL_S", "3.0"))  # s without 1 cm of new progress before the stall cost
STALL_DESC_X = float(_env("STALL_DESC_X", "1"))
FLOOR_STEP = float(_env("FLOOR_STEP", "0"))  # m, > 0: every step finds the floor this much higher or lower at most (_floor_step)
VMAX = float(_env("VMAX", "0.25"))  # m/s, smoothed; faster costs
# rl1 ran the course at ~0.3 m/s and fell off the far edge: progress beyond VCAP on average is not paid.
VCAP = float(_env("VCAP", "0"))  # m/s, 0 = off
BUCKET = float(_env("BUCKET", "0.1"))  # m of credit, so in-step pelvis surges are still paid
# Copy terms kept in RL mode: the robot's own regularizers, none reads the reference.
_RL_KEEP = ("action_rate_l2", "joint_limit", "self_collisions", "slip_speed", "ankle_vibration", "leg_vibration", "torso_vibration", "roll_rate",
            "joint_speed_cap", "action_acc_l2")  # only built with RHPS1_JOINT_VMAX (tSeK), RHPS1_ACTION_ACC_W (tScJ)
# BWC landing limits (rl3 landed 3x harder than slot 20). A landing needs LAND_AIR s airborne first:
# under exploration noise the copy's caps counted every contact chatter and rl4 fell on purpose.
TD_VMAX = float(_env("TD_VMAX", "0.21"))  # m/s, the BWC's fastest landing
PUSH_START_P = float(_env("PUSH_START_P", "0"))  # share of the starts from rest that begin with a push along the command (_State._push_start)
PUSH_START_LAG = tuple(float(x) for x in _env("PUSH_START_LAG", "0.04,0.12").split(","))  # s from that push to the command, unfiltered
PUSH_FREE_LAND = _env("PUSH_FREE_LAND", "1") == "1"  # 0: the costs of a hard landing stay on after a push
TD_PUSH_FREE = float(_env("TD_PUSH_FREE", "0"))  # s without landing costs after a push_robot event
PUSH_FREE_MAP = _env("PUSH_FREE_MAP", "0") == "1"  # the same time after a landing that contradicts the map (WRONG_CHECK): the robot must catch itself there too
PUSH_FREE_TERMS = [x for x in _env("PUSH_FREE_TERMS", "").split(",") if x]  # rewards that are off too during that time
IMP_FMAX = float(_env("IMP_FMAX", "729"))  # N, slot 13's p99
LAND_AIR = float(_env("LAND_AIR", "0.08"))
LAND_RAMP = int(_env("LAND_RAMP", "12000"))  # env steps from this launch (the counter survives a resume)
LAND_RAMP_OFF = int(_env("LAND_RAMP_OFF", "0"))  # env steps of the ramp already done (resume)
# rl7 stomped at 2 m/s / 4 kN p90: a squared excess capped at 2x prices every stomp alike. "lin": linear, capped at LAND_CAP x.
# "log" with a high LAND_CAP: a slope at every speed. The linear cost is flat past 0.24 m/s (cap 3, TD_VMAX 0.06), where every young gait lands: there it is
# a price per step, so the policy takes fewer steps instead of softer ones.
LAND_SHAPE = _env("LAND_SHAPE", "sq")
LAND_CAP = float(_env("LAND_CAP", "1.0"))
# rl8 at 3000: knee at its limit 20-70 % of the time, pelvis p95 10-32 deg, hopping (Leo: neutral trunk, slow).
TRQ_FRAC = float(_env("TRQ_FRAC", "0.8"))  # leg torque free up to this fraction of the drive limit
# rl11 walked 0.5 cm gently but froze at 2.4 cm risers: the soft gait lifted its feet 1-2 cm.
CLEAR_H = float(_env("CLEAR_H", "0.06"))  # m, swing sole height over the ground under the ankle
CLEAR_FWD = _env("CLEAR_FWD", "0") == "1"  # swing_clearance only for a foot moving toward the goal
# CLEAR_TOE (m, > 0): swing_clearance and edge_swing read the lowest end of the sole, not the sole under the ankle (the toe hangs ~1 cm lower: 1.0-1.7 cm over the edge
# for 3 asked, 2026-12-28); swing_clearance pays in full from this height, and per metre travelled (0.4 m/s as before), so that a slow swing earns nothing more.
CLEAR_TOE = float(_env("CLEAR_TOE", "0"))
# CLEAR_ONCE=1: with CLEAR_TOE, ground already covered by a foot is not paid again: a foot swung back and forth over an edge earned as much per second as a climb once W_CLEAR is 100.
CLEAR_ONCE = _env("CLEAR_ONCE", "0") == "1"
# rl15 dived off steps at 0.6-1.6 m/s under an overspeed cost on a 1 s average; and the climb needs some lean.
VINST = float(_env("VINST", "0.35"))  # m/s, instantaneous pelvis speed allowed
TRUNK_DEAD = math.radians(float(_env("TRUNK_DEAD", "0")))  # tilt allowed for free
# tardis 2026-11-30: tSeA leans <= 7 deg and tips backward at 5 cm; the static step-up needs 20-35 deg at 18 cm.
TRUNK_FWD = math.radians(float(_env("TRUNK_FWD", "0")))  # extra forward pitch free on climbing stairs envs only
# pitch band free either way on descending stairs envs (pose_rewards.py: descent poses cost 85-100/s of stairs_trunk)
TRUNK_FWD_DESC = math.radians(float(_env("TRUNK_FWD_DESC", "0")))
FALL_S0 = float(_env("FALL_S0", "1"))  # fall cost fraction at launch, ramped to 1 with the regularizers
FCLEAR_RAMP = _env("FCLEAR_RAMP", "0") == "1"
_TRQ_LIM = {"KNEE": 108.0, "ANKLE_P": 65.0, "ANKLE_R": 45.0, "CROTCH_P": 140.0, "CROTCH_R": 100.0, "CROTCH_Y": 35.0}
# rl48b sat at the clip (knee 12 % of the time at 108, over 70 18 %): a cost that starts below the clip and grows
# linearly, so saturation is never free. TRQ_LIM="KNEE=70": per-joint maxima (the robot's knee reducer is 70).
_TRQ_LIM.update({k: float(v) for k, v in (x.split("=") for x in _env("TRQ_LIM", "").split(",") if x)})
TRQ_SHAPE = _env("TRQ_SHAPE", "sq")  # "lin": linear excess, nonzero slope at the threshold
# rl50 in mc_mujoco: the stance knee pinned at 108 N.m for 0.7-1 s on a step-up, then the robot fell backward.
SAT_T = float(_env("SAT_T", "0"))  # s, >0: a leg joint at >=97 % of its limit this long ends the episode (CaT)
SAT_T0 = float(_env("SAT_T0", "0"))  # s, >SAT_T: threshold at launch, ramped down to SAT_T over SAT_RAMP env steps
# rl51 36000 at 1.4 cm: ~35 cm lunges landing on a 55-60 deg knee, which then lifted the body at 108 N.m for
# 0.5-1 s per step and buckled (forward falls) or pushed the robot back. A saturated torque is flat in the
# flexion, the angle is not. Allowance: KNEE_FLEX deg + KNEE_FLEX_H deg per cm of riser (static study: 55-80 at 18 cm).
KNEE_FLEX = math.radians(float(_env("KNEE_FLEX", "40")))
KNEE_FLEX_H = math.radians(float(_env("KNEE_FLEX_H", "2")))
# descents: a flat lower foot 2 cm past the riser needs a loaded knee of 47/61/72 deg at 5/10/15 cm (static,
# scripts/tools/desc_feas.py); 40 + 2/cm left no room, so the policy lunged instead of lowering on the stance knee
KNEE_FLEX_DESC = math.radians(float(_env("KNEE_FLEX_DESC", _env("KNEE_FLEX", "40"))))
KNEE_FLEX_H_DESC = math.radians(float(_env("KNEE_FLEX_H_DESC", _env("KNEE_FLEX_H", "2"))))
SAT_RAMP = int(_env("SAT_RAMP", "0"))
# 50 Hz: a policy step spans 8 physics steps and the sampled foot load misses 5-15 ms impact peaks. FPEAK_SUB=1
# keeps the feet sensor's substep history and takes the landing peak over it.
FPEAK_SUB = _env("FPEAK_SUB", "0") == "1"
# s after touchdown over which the landing peak is taken. 0.06 misses the CoM catch: cz7 policies peak at 2 BW
# 90-105 ms after contact in mc_mujoco (real_metrics.py takes 150 ms), while training saw 0.7 BW.
IMP_WIN = float(_env("IMP_WIN", "0.06"))

# Reference terms: meaningless on stairs, kept on flat tiles only.
_FLAT_ONLY = ("contact_schedule", "double_support", "heading_hold", "still_when_reference_still",
              "rest_load_shift", "rest_yaw_vibration", "yaw_momentum_still", "arm_swing",
              "motion_feet_pos", "head_level", "head_stable", "head_yaw_still")
_FLAT_ONLY_TERMINATIONS = ("anchor_pos", "anchor_ori", "ee_body_pos")


@dataclass(kw_only=True)
class GroundPlaneCfg(SubTerrainCfg):
  """Flat tile, no geometry of its own; the first one adds the plane under the whole grid."""

  def function(self, difficulty, spec, rng) -> TerrainOutput:
    del difficulty, rng
    geoms = []
    body = spec.body("terrain")
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in body.geoms):
      g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
      g.rgba[:] = (0.55, 0.55, 0.55, 1.0)
      geoms.append(TerrainGeometry(geom=g))
    return TerrainOutput(origin=np.array((self.size[0] / 2, self.size[1] / 2, 0.0)), geometries=geoms)


@dataclass(kw_only=True)
class StepPyramidCfg(SubTerrainCfg):
  """NSTEPS nested boxes on the plane: risers of step_height, treads of step_width."""

  step_height_range: tuple[float, float]
  step_width: float
  num_steps: int = 4
  platform_width: float = 1.6

  def function(self, difficulty, spec, rng) -> TerrainOutput:
    del rng
    h = self.step_height_range[0] + difficulty * (self.step_height_range[1] - self.step_height_range[0])
    body = spec.body("terrain")
    cx, cy = self.size[0] / 2, self.size[1] / 2
    geoms = []
    for k in range(1, self.num_steps + 1):
      half = self.platform_width / 2 + (self.num_steps - k) * self.step_width
      zt = k * h
      g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(half, half, zt / 2), pos=(cx, cy, zt / 2))
      shade = 0.35 + 0.5 * k / self.num_steps
      g.rgba[:] = (0.2 * shade, 0.45 * shade, 0.95 * shade, 1.0)
      geoms.append(TerrainGeometry(geom=g))
    return TerrainOutput(origin=np.array((cx, cy, self.num_steps * h)), geometries=geoms)


@dataclass(kw_only=True)
class ObstacleFieldCfg(SubTerrainCfg):
  """Plane plus OBST_N random obstacles around a clear centre: boxes at any yaw (some tilted into shallow ramps),
  round blocks, two-step stacks (square or round) and short flights of 3-4 steps up and down, risers of up to
  height_range scaled by difficulty."""

  height_range: tuple[float, float]
  num_obstacles: int = 14
  radius: float = 1.65
  gable: bool | None = None  # None: drawn with OBST_SLOPE

  def function(self, difficulty, spec, rng) -> TerrainOutput:
    hmax = self.height_range[0] + difficulty * (self.height_range[1] - self.height_range[0])
    body = spec.body("terrain")
    geoms = []
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in body.geoms):
      g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
      g.rgba[:] = (0.55, 0.55, 0.55, 1.0)
      geoms.append(TerrainGeometry(geom=g))
    cx, cy = self.size[0] / 2, self.size[1] / 2
    placed: list[tuple[float, float, float]] = []

    def add(gtype, size, pos, quat, z_top):
      g = body.add_geom(type=gtype, size=size, pos=pos)
      g.quat[:] = quat
      shade = 0.35 + 0.6 * min(1.0, z_top / max(self.height_range[1] * 2, 1e-3))
      g.rgba[:] = (0.95 * shade, 0.55 * shade, 0.2 * shade, 1.0)
      geoms.append(TerrainGeometry(geom=g))

    grow = 1.0 if OBST_SLOPE <= 0 else 0.25 + 0.75 * difficulty  # tilted tops
    if (OBST_SLOPE > 0 and rng.random() < OBST_SLOPE) if self.gable is None else self.gable:
      a = OBST_SLOPE_DEG[0] + difficulty * (OBST_SLOPE_DEG[1] - OBST_SLOPE_DEG[0])
      run, half_w, th = 1.5, 1.9, 0.15  # horizontal run of each side, half width, half thickness (sunk)
      yaw, top = rng.uniform(-1, 1) * np.radians(50), run * np.tan(a)
      for side in (1.0, -1.0):
        x, z = side * (run / 2 - th * np.sin(a)), top / 2 - th * np.cos(a)
        cq, sq, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(a / 2), side * np.sin(a / 2)
        add(mujoco.mjtGeom.mjGEOM_BOX, (run / 2 / np.cos(a), half_w, th),
            (cx + x * np.cos(yaw), cy + x * np.sin(yaw), z), (cq * cp, -sq * sp, cq * sp, sq * cp), top)
      return TerrainOutput(origin=np.array((cx, cy, 0.0)), geometries=geoms)
    count = self.num_obstacles
    if OBST_N0 > 0:
      count = round(OBST_N0 + (count - OBST_N0) * min(1.0, 2 * difficulty))
    ease = min(1.0, 2 * difficulty)
    wide = OBST_WIDE0 * (1 - ease)
    for _ in range(40 * self.num_obstacles):
      if len(placed) >= count:
        break
      kind = rng.choice(4, p=OBST_P)  # box/ramp, round, two-step, flight
      h = lambda: hmax * rng.uniform(0.6, 1.0)  # noqa: E731
      yaw = rng.uniform(0, np.pi)
      if OBST_YAW0 >= 0:
        yaw = (yaw / np.pi - 0.5) * 2 * np.radians(OBST_YAW0 + (90 - OBST_YAW0) * ease)
      if kind == 0:
        L, W = rng.uniform(0.3, 1.2), max(wide, rng.uniform(*OBST_BOXW))
        R = 0.5 * np.hypot(L, W)
      elif kind == 1:
        rad = rng.uniform(0.2, 0.7)
        R = rad
      elif kind == 2:
        t = rng.uniform(0.27, 0.45)
        round_ = rng.random() < 0.4
        top = rng.uniform(0.3, 0.8)
        L, W = top + 2 * t, max(wide, rng.uniform(0.6, 1.6))
        R = 0.5 * np.hypot(L, W) if not round_ else L / 2
      else:
        t = rng.uniform(0.27, 0.45)
        n = int(rng.integers(3, 5))
        top = rng.uniform(0.3, 0.6)
        L, W = top + 2 * (n - 1) * t, max(wide, rng.uniform(0.6, 1.4))
        R = 0.5 * np.hypot(L, W)
      if R > self.radius:
        continue
      r = self.radius * np.sqrt(rng.random()) * (1 - R / self.radius)
      th = rng.uniform(0, 2 * np.pi)
      px, py = cx + r * np.cos(th), cy + r * np.sin(th)
      if any(np.hypot(px - x, py - y) < R + Rj + 0.3 for x, y, Rj in placed):
        continue
      placed.append((px, py, R))
      qy = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
      B, C = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
      if kind == 0:
        hz = h()
        if rng.random() < OBST_TILT_P:  # shallow ramp: the top rises by at most 40 % of the riser along L
          a = rng.uniform(-1, 1) * np.arcsin(min(1.0, 0.4 * hz / L))
          if OBST_TILT > 0:  # the low edge keeps the riser, the top gains at most 5 cm
            a = rng.uniform(-1, 1) * min(OBST_TILT * grow, np.arcsin(0.05 / L) if L > 0.05 else OBST_TILT)
          qp = (np.cos(a / 2), 0.0, np.sin(a / 2), 0.0)
          q = (qy[0] * qp[0], -qy[3] * qp[2], qy[0] * qp[2], qy[3] * qp[0])
          hh = hz / 2 + 0.5 * L * abs(np.sin(a))
          add(B, (L / 2, W / 2, hh), (px, py, hz / 2), q, hz)
        else:
          add(B, (L / 2, W / 2, hz / 2), (px, py, hz / 2), qy, hz)
      elif kind == 1:
        hz = h()
        if OBST_TILT > 0 and rng.random() < OBST_TILT_P:
          a = rng.uniform(-1, 1) * min(OBST_TILT * grow, np.arcsin(min(1.0, 0.025 / rad)))
          qp = (np.cos(a / 2), 0.0, np.sin(a / 2), 0.0)
          q = (qy[0] * qp[0], -qy[3] * qp[2], qy[0] * qp[2], qy[3] * qp[0])
          add(C, (rad, hz / 2 + rad * abs(np.sin(a)), 0), (px, py, hz / 2), q, hz)
        else:
          add(C, (rad, hz / 2, 0), (px, py, hz / 2), (1.0, 0.0, 0.0, 0.0), hz)
      elif kind == 2:
        z1 = h()
        z2 = z1 + h()
        if round_:
          add(C, (L / 2, z1 / 2, 0), (px, py, z1 / 2), (1.0, 0.0, 0.0, 0.0), z1)
          add(C, (top / 2, z2 / 2, 0), (px, py, z2 / 2), (1.0, 0.0, 0.0, 0.0), z2)
        else:
          add(B, (L / 2, W / 2, z1 / 2), (px, py, z1 / 2), qy, z1)
          add(B, (top / 2, W / 2, z2 / 2), (px, py, z2 / 2), qy, z2)
      else:
        z = 0.0
        for k in range(n):
          z += h()
          lk = top + 2 * (n - 1 - k) * t
          add(B, (lk / 2, W / 2, z / 2), (px, py, z / 2), qy, z)
    return TerrainOutput(origin=np.array((cx, cy, 0.0)), geometries=geoms)


class _State:
  """Per-env stairs task state, shared by the command, rewards and terminations."""

  def __init__(self, env, kinds: list[str], treads: list[float]):
    dev = env.device
    n = env.num_envs
    terrain = env.scene.terrain
    types = terrain.terrain_types.to(dev)
    kind = torch.tensor([{"flat": 0, "up": 1, "obst": 0, "slope": 0}[k] for k in kinds], device=dev)
    self.obst = torch.tensor([k in ("obst", "slope") for k in kinds], device=dev)[types]
    self.gable = torch.tensor([k == "slope" for k in kinds], device=dev)[types]
    self.obst_cols = [(m, kinds.index(k), kinds.count(k)) for k, m in (("obst", self.obst & ~self.gable), ("slope", self.gable))
                      if k in kinds]  # (robots, first column, columns) of each family
    self.xy0 = torch.zeros(n, 2, device=dev)  # spawn position (obstacle-field promotion)
    tread = torch.tensor(treads, device=dev)
    self.kind = kind[types]
    self.pyr = self.kind > 0  # pyramid tiles (stair geometry)
    self.is_stairs = self.pyr | ((self.kind == 0) & RL & FLAT_RL)  # every env run by the RL task
    self.standing = torch.zeros(n, dtype=torch.bool, device=dev)
    self.omni = torch.zeros(n, dtype=torch.long, device=dev)  # 0 forward, 1 side-step, 2 turn (OMNI_P)
    self.odir = torch.ones(n, device=dev)  # +1 left / counter-clockwise
    self.oaxis = torch.zeros(n, 2, device=dev)  # side-step direction (world)
    self.oang = torch.zeros(n, device=dev)  # turned angle this episode, rad (unwrapped)
    self.oyaw = torch.zeros(n, device=dev)  # last yaw, rad
    self.oseq = torch.zeros(n, dtype=torch.bool, device=dev)  # OSEQ_P: flat env running a command sequence
    self.seg_cmd = torch.zeros(n, OSEQ_N[1] + 1, 3, device=dev)  # signs (vx, vy, yaw); the last slot stays zero
    self.seg_end = torch.full((n, OSEQ_N[1] + 1), 10**9, dtype=torch.long, device=dev)  # steps after cmd_on
    self.ocmd = torch.zeros(n, 3, device=dev)  # current sequence command (signs)
    self.catch_at = torch.full((n,), -1, dtype=torch.long, device=dev)  # PUSH_START_P: episode step the command comes on after the push
    self.ov = torch.zeros(n, 3, device=dev)  # smoothed body-frame (vx, vy, wz)
    # W_OPROG: per-segment ratchet on the displacement along the commanded direction (+ OSEQ_R x yaw turned)
    self.oseg = torch.full((n,), -1, dtype=torch.long, device=dev)
    self.ocmd_p = torch.zeros(n, 3, device=dev)
    self.oyr = torch.zeros(n, device=dev)
    self.oyr0 = torch.zeros(n, device=dev)
    self.oyw_prev = torch.zeros(n, device=dev)  # OSEQ_YAW_SS: previous heading, and the single-support yaw accrued
    self.oyc = torch.zeros(n, device=dev)
    self.op0 = torch.zeros(n, 2, device=dev)
    self.odir_w = torch.zeros(n, 2, device=dev)
    self.oyu = torch.zeros(n, device=dev)  # unwrapped yaw
    self.oyaw_p = torch.zeros(n, device=dev)
    self.oy0 = torch.zeros(n, device=dev)
    self.obest = torch.zeros(n, device=dev)
    self.ocred = torch.zeros(n, device=dev)
    self.ogain = torch.zeros(n, device=dev)
    nw = max(1, int(round(OSEQ_WIN / env.step_dt))) + 1
    self.obuf = torch.zeros(n, nw, 3, device=dev)  # OSEQ_WIN: (x, y, unwrapped yaw) history, oldest first
    self.tread = tread[types]
    self.nsteps = torch.tensor([NSTEPS if t > 0 else 0 for t in treads], device=dev)[types]
    self.center = torch.zeros(n, 2, device=dev)
    self.u = torch.zeros(n, 2, device=dev)
    self.face = torch.zeros(n, 2, device=dev)
    self.goal = torch.zeros(n, device=dev)  # arrival when sign * (s - goal) > 0
    self.sign = torch.ones(n, device=dev)
    self.climb = torch.zeros(n, dtype=torch.bool, device=dev)
    self.mode_climb = torch.rand(n, device=dev) < CLIMB_FRAC
    self.lvl_cur = None
    self.replayed = torch.zeros(n, dtype=torch.bool, device=dev)
    self.arrived = torch.zeros(n, dtype=torch.bool, device=dev)
    self.arrived_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.progress = torch.zeros(n, device=dev)  # fraction of the stairs crossed
    self.s0 = torch.zeros(n, device=dev)  # spawn position along u
    self.sp_trig = torch.full((n,), float("nan"), device=dev)  # STAIR_PAUSE_P trigger along u, nan = none
    self.sp_dur = torch.zeros(n, dtype=torch.long, device=dev)
    self.cmd_on = torch.zeros(n, dtype=torch.long, device=dev)
    self.t_go = torch.zeros(n, device=dev)
    self.t_stop = torch.zeros(n, device=dev)
    self.olast = torch.zeros(n, 3, device=dev)  # DECEL_T: last moving command
    self.t_zero = torch.zeros(n, device=dev)  # DECEL_T: s since the sequence command went to zero
    self.hold_end = torch.zeros(n, dtype=torch.long, device=dev)
    self.pause0 = torch.full((n,), 10**9, dtype=torch.long, device=dev)  # command pause [pause0, pause1), steps
    self.pause1 = torch.full((n,), 10**9, dtype=torch.long, device=dev)
    self.paused = torch.zeros(n, dtype=torch.bool, device=dev)
    self.p_on = torch.zeros(n, dtype=torch.bool, device=dev)  # pause started (latched)
    self.settle_t = torch.zeros(n, device=dev)
    self.settled = torch.zeros(n, dtype=torch.bool, device=dev)
    self.settled_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.prev_com = torch.zeros(n, 3, device=dev)
    self.com_vel = torch.zeros(n, 3, device=dev)
    self.v_ema = torch.zeros(n, 2, device=dev)  # (forward, lateral) in the facing frame
    self.best = torch.zeros(n, device=dev)  # closest approach to the goal this episode, m
    self.best_land = torch.zeros(n, device=dev)  # best at the previous landing (STRIDE_MIN)
    self.stride = torch.zeros(n, device=dev)  # progress record added since the previous landing, at a landing
    self.gain = torch.zeros(n, device=dev)  # its decrease over the last step
    self.mark = torch.zeros(n, device=dev)
    self.last_gain = torch.zeros(n, dtype=torch.long, device=dev)
    self.trk = torch.zeros(2, device=dev)  # AUTO: share of the commanded speed reached, summed, and the number of samples
    self.credit = torch.zeros(n, device=dev)
    self.air = torch.zeros(n, 2, device=dev)  # time since each foot was last loaded, s
    self.sup = torch.zeros(n, 2, device=dev)  # time each foot has carried UP_LOAD continuously, s
    self.up = torch.zeros(n, 2, device=dev)  # time since each foot was last really standing (UP_LOAD for UP_T), s
    self.load = torch.zeros(n, 2, device=dev)  # normal load on each foot, N
    self.clear_back = torch.zeros(n, 2, device=dev)  # CLEAR_ONCE
    self.since_land = torch.full((n,), 10.0, device=dev)  # time since the last landing of either foot, s
    self.land_gap = torch.zeros(n, device=dev)  # that time at this step's landing
    self.swing_land = torch.zeros(n, 2, device=dev)  # landing foot's swing time at this step's landing
    self.hmax = torch.zeros(n, 2, device=dev)  # highest sole height over the ground in the current swing, m
    self.land_h = torch.zeros(n, 2, device=dev)  # that height at this step's landing
    # Landing speed = fastest descent over the last 50 ms (11 samples at 200 Hz, 3 at 50 Hz).
    self.vz_buf = torch.zeros(n, int(round(0.05 / env.step_dt)) + 1, 2, device=dev)
    self.land = torch.zeros(n, 2, dtype=torch.bool, device=dev)
    self.fland = torch.zeros(n, 2, 2, device=dev)  # xy of each foot's previous landing
    self.fxy_buf = torch.zeros(n, int(round(RETR_WIN / env.step_dt)) + 1, 2, 2, device=dev)  # swing foot xy, last RETR_WIN s
    self.retr = torch.zeros(n, 2, device=dev)  # m the foot came back along its step before this landing
    self.inpl = torch.zeros(n, 2, dtype=torch.bool, device=dev)  # in-place landing this step
    self.v_land = torch.zeros(n, 2, device=dev)
    self.f_t = torch.ones(n, 2, device=dev)
    self.f_peak = torch.zeros(n, 2, device=dev)
    self.f_close = torch.zeros(n, 2, dtype=torch.bool, device=dev)
    names = env.scene["stairs_feet"].primary_names
    self.foot_ids = [env.scene["robot"].body_names.index(b) for b in names]

  def spawn(self, env, ids: torch.Tensor):
    """Root pose for stair envs: at the bottom facing the stairs, or on top facing the edge."""
    dev = env.device
    k = len(ids)
    origin = env.scene.env_origins[ids]
    c = origin[:, :2]
    ax = torch.randint(0, 4, (k,), device=dev)
    ang = ax.float() * (math.pi / 2)
    quarter = ax
    u = torch.stack([torch.cos(ang), torch.sin(ang)], 1)
    climb = self.mode_climb[ids] if MODE_FIXED else torch.rand(k, device=dev) < CLIMB_FRAC
    span = PLATFORM / 2 + (self.nsteps[ids] - 1) * self.tread[ids]  # outer riser
    r = 1.0
    if APPROACH_RAMP > 0:
      c0 = getattr(env, "_ap_c0", None)
      if c0 is None:
        c0 = env._ap_c0 = env.common_step_counter
      r = min(1.0, (env.common_step_counter - c0 + APPROACH_OFF) / APPROACH_RAMP)
    g0, g1 = 0.15 + (GAP[0] - 0.15) * r, 0.35 + (GAP[1] - 0.35) * r
    outside = span + g0 + torch.rand(k, device=dev) * (g1 - g0)
    e0, e1 = 0.05 + (DESC_EDGE[0] - 0.05) * r, 0.5 + (DESC_EDGE[1] - 0.5) * r  # ramped from rl54's 0.05-0.5 m
    inside = PLATFORM / 2 - e1 + torch.rand(k, device=dev) * (e1 - e0)
    # climb: on the plane facing the center; descend: on the platform facing out.
    from_out = climb
    s0 = torch.where(from_out, outside, inside)
    face = torch.where(from_out[:, None], -u, u)
    lat = torch.stack([-u[:, 1], u[:, 0]], 1) * (torch.rand(k, 1, device=dev) - 0.5) * LAT_SPAWN
    xy = c + u * s0[:, None] + lat
    ground = torch.where(from_out, torch.zeros_like(s0), origin[:, 2])
    if MID_DESC_P > 0:
      # rl39 froze on the top platform from 4 cm on: spawn on tread j (1..n-1 below the platform) to practise stepping down.
      n = self.nsteps[ids]
      mid = ~climb & (torch.rand(k, device=dev) < MID_DESC_P) & (n > 1)
      j = 1 + (torch.rand(k, device=dev) * (n - 1).clamp(min=1).float()).long()
      j = torch.minimum(j, (n - 1).clamp(min=1))
      s_mid = PLATFORM / 2 + (j.float() - 0.5) * self.tread[ids]
      g_mid = origin[:, 2] * (1.0 - j.float() / n.float())
      s0 = torch.where(mid, s_mid, s0)
      ground = torch.where(mid, g_mid, ground)
      xy = c + u * s0[:, None] + lat
    self.center[ids] = c
    self.u[ids] = u
    self.face[ids] = face
    self.goal[ids] = torch.where(from_out, PLATFORM / 2 - ARRIVE, span + ARRIVE_DESC)
    self.sign[ids] = torch.where(from_out, -1.0, 1.0)
    self.climb[ids] = climb
    self.arrived[ids] = False
    self.settle_t[ids] = 0.0
    self.p_on[ids] = False
    self.settled[ids] = False
    self.progress[ids] = 0.0
    self.s0[ids] = s0
    yaw = torch.atan2(face[:, 1], face[:, 0]) + (torch.rand(k, device=dev) * 2 - 1) * (0.15 + (YAW_SPAWN - 0.15) * r)
    self.omni[ids] = 0
    if OMNI_P > 0:
      om = (self.kind[ids] == 0) & (torch.rand(k, device=dev) < OMNI_P)
      side = torch.rand(k, device=dev) < OMNI_SIDE_FRAC
      mode = torch.where(om, torch.where(side, 1, 2), 0)
      odir = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
      hf = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1)  # actual heading: the side-step keeps it
      ax = torch.stack([-hf[:, 1], hf[:, 0]], 1) * odir[:, None]
      dist = OMNI_SIDE[0] + torch.rand(k, device=dev) * (OMNI_SIDE[1] - OMNI_SIDE[0])
      ang = OMNI_TURN[0] + torch.rand(k, device=dev) * (OMNI_TURN[1] - OMNI_TURN[0])
      s_side = ((xy - c) * ax).sum(-1)
      g = torch.where(mode == 1, s_side + dist, OMNI_R * ang)
      self.omni[ids] = mode
      self.odir[ids] = odir
      self.oaxis[ids] = ax
      self.oang[ids] = 0.0
      self.oyaw[ids] = yaw
      self.goal[ids] = torch.where(om, g, self.goal[ids])
      self.sign[ids] = torch.where(om, torch.ones_like(odir), self.sign[ids])
      self.face[ids] = torch.where(om[:, None], hf, self.face[ids])
    self.oseq[ids] = False
    if OSEQ_P > 0:
      self._seq_spawn(env, ids)
    if OBST_FRAC > 0 and self.obst[ids].any():
      # Obstacle fields: walk to a goal across the field, as a climb (no omni, no sequence).
      o = self.obst[ids]
      s_o = OBST_SPAWN + torch.rand(k, device=dev) * 0.2
      if OBST_SLOPE > 0:  # from +-x only: a gable is met on its slopes, never on its flank
        two = o & self.gable[ids] if OBST_SIDES == 4 and OBST_COLS > 0 else o
        u = torch.where(two[:, None], torch.stack([torch.where(quarter < 2, 1.0, -1.0), torch.zeros_like(s_o)], 1), u)
        self.u[ids] = u
      lat_o = torch.stack([-u[:, 1], u[:, 0]], 1) * (torch.rand(k, 1, device=dev) - 0.5) * 2 * OBST_LAT
      xy = torch.where(o[:, None], c + u * s_o[:, None] + lat_o, xy)
      ground = torch.where(o, torch.zeros_like(ground), ground)
      self.face[ids] = torch.where(o[:, None], -u, self.face[ids])
      self.goal[ids] = torch.where(o, torch.full_like(s_o, -OBST_PAST), self.goal[ids])
      self.sign[ids] = torch.where(o, -torch.ones_like(s_o), self.sign[ids])
      self.climb[ids] = self.climb[ids] | o
      self.s0[ids] = torch.where(o, s_o, self.s0[ids])
      self.omni[ids] = torch.where(o, torch.zeros_like(self.omni[ids]), self.omni[ids])
      self.oseq[ids] = self.oseq[ids] & ~o
      y_o = torch.atan2(-u[:, 1], -u[:, 0]) + (torch.rand(k, device=dev) * 2 - 1) * 0.15
      yaw = torch.where(o, y_o, yaw)
    self.xy0[ids] = xy
    return xy, ground, yaw

  def _seq_spawn(self, env, ids: torch.Tensor):
    """Flat tiles: OSEQ_N[0]-OSEQ_N[1] command segments of OSEQ_T s, drawn among zero, the six single axes and
    2-3 axis sign combos (tardis: ~70 % single or zero, ~30 % combos: the joystick can send any of the 27 states)."""
    dev = env.device
    k = len(ids)
    m = OSEQ_N[1]
    sq = (self.kind[ids] == 0) & (torch.rand(k, device=dev) < OSEQ_P)
    nseg = torch.randint(OSEQ_N[0], m + 1, (k,), device=dev)
    single = torch.zeros(k, m, 3, device=dev)
    ax = torch.randint(0, 3, (k, m), device=dev)
    neg = torch.where(ax == 0, OSEQ_X_NEG_P, 0.5)
    sgn = torch.where(torch.rand(k, m, device=dev) < neg, -1.0, 1.0)
    single.scatter_(2, ax[..., None], sgn[..., None])
    pneg = torch.tensor([OSEQ_X_NEG_P, 0.5, 0.5], device=dev)
    combo = torch.where(torch.rand(k, m, 3, device=dev) < pneg, -1.0, 1.0)
    drop = torch.randint(0, 3, (k, m), device=dev)
    keep3 = torch.rand(k, m, device=dev) < 0.5
    combo = combo * torch.where(keep3[..., None], torch.ones_like(combo),
                                1.0 - torch.nn.functional.one_hot(drop, 3).float())
    r = torch.rand(k, m, device=dev)
    cmd = torch.where((r < OSEQ_COMBO)[..., None], combo, single)
    cmd = cmd * (torch.rand(k, m, device=dev) >= OSEQ_ZERO)[..., None]
    cmd = cmd * (torch.arange(m, device=dev)[None] < nseg[:, None])[..., None]
    if OSEQ_SPEED:
      g = auto_share(env, "speed_range")
      top = OSEQ_SPEED[1:] if len(OSEQ_SPEED) == 5 else OSEQ_SPEED[1:2] * 4
      hi = torch.stack([torch.where(cmd[..., 0] > 0, top[0], top[1]), torch.full_like(cmd[..., 0], top[2]), torch.full_like(cmd[..., 0], top[3])], -1)
      lo, hi = 1.0 + (OSEQ_SPEED[0] - 1.0) * g, 1.0 + (hi - 1.0) * g
      cmd = cmd * (lo + (hi - lo) * torch.rand(k, m, 3, device=dev))
    p_all = 1.0 if env.common_step_counter >= OSEQ_FWD_STEPS else 0.0
    if OSEQ_FWD_RAMP > 0:
      p_all = min(1.0, max(0.0, (env.common_step_counter - OSEQ_FWD_STEPS) / OSEQ_FWD_RAMP))
    p_all = min(p_all, 1.0 - OSEQ_FWD_P)
    if p_all < 1.0:
      fwd = torch.nn.functional.pad((cmd.abs().sum(-1, keepdim=True) > 0).float(), (0, 2))
      cmd = torch.where((torch.rand(k, m, device=dev) < p_all)[..., None], cmd, fwd)
    dur = ((OSEQ_T[0] + torch.rand(k, m, device=dev) * (OSEQ_T[1] - OSEQ_T[0])) / env.step_dt).long()
    end = dur.cumsum(1)
    last = end.gather(1, (nseg - 1)[:, None])
    end = torch.where(torch.arange(m, device=dev)[None] < nseg[:, None], end, last)  # unused: end with the last
    self.seg_cmd[ids, :m] = cmd
    self.seg_cmd[ids, m] = 0.0
    self.seg_end[ids, :m] = end
    self.seg_end[ids, m] = 10**9
    self.oseq[ids] = sq
    self.ov[ids] = 0.0
    self.goal[ids] = torch.where(sq, torch.full_like(self.goal[ids], 1e6), self.goal[ids])
    self.sign[ids] = torch.where(sq, torch.ones_like(self.sign[ids]), self.sign[ids])

  def _floor_step(self, env):
    """FLOOR_STEP: about 0.1 s after each lift-off the sole of that foot moves up or down in the foot, so every step finds the floor a few mm lower or higher than
    the encoders say, as on the robot (scripts/wm/landing.py, 2026-12-24)."""
    gp = env.sim.model.geom_pos
    if not hasattr(self, "sole"):
      m = env.sim.mj_model
      self.sole = [torch.tensor([g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.endswith(f"{s}_ANKLE_P_LINK") and m.geom_contype[g] + m.geom_conaffinity[g] > 0],
                                device=env.device) for s in "LR"]
      assert all(len(x) for x in self.sole) and gp.shape[0] == env.num_envs, "FLOOR_STEP: no sole, or geom_pos not expanded per robot"
      self.sole_z = [gp[0, x, 2].clone() for x in self.sole]
    new = (self.air >= 0.09) & (self.air - env.step_dt < 0.09)  # not on a multiple of the step: rounding would skip it
    a = FLOOR_STEP * auto_share(env, "floor_step")
    dz = (torch.rand_like(self.air) * 2 - 1) * a
    for f in (0, 1):
      e = new[:, f].nonzero().flatten()
      if len(e):
        gp[e[:, None], self.sole[f][None], 2] = self.sole_z[f][None] + dz[e, f][:, None]

  def _push_start(self, env, go) -> None:
    """A robot at rest whose command comes on is, PUSH_START_P of the time, pushed along that command (+-30 deg, up to the current range of
    push_robot); the command follows PUSH_START_LAG later without its filter. On the robot the controller gives the command when it feels the push."""
    ep = env.episode_length_buf
    self.catch_at = torch.where(ep <= 1, torch.full_like(self.catch_at, -1), self.catch_at)
    d = _walk_dir(self)
    now = ep == self.catch_at
    if now.any() and hasattr(env, "_cmd_filt"):
      env._cmd_filt[now] = d[now].to(env._cmd_filt.dtype)
    ids = (go & (self.t_go < 1.5 * env.step_dt) & self.is_stairs & (ep >= self.hold_end) & (d[:, :2] != 0).any(-1)
           & (torch.rand(len(ep), device=ep.device) < PUSH_START_P)).nonzero().flatten()
    if len(ids) == 0 or not any("push_robot" in v for v in env.event_manager.active_terms.values()):
      return
    robot = env.scene["robot"]
    q = robot.data.root_link_quat_w[ids]
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    a = yaw + torch.atan2(d[ids, 1], d[ids, 0]) + (torch.rand(len(ids), device=ep.device) * 2 - 1) * 0.52
    v = torch.rand(len(ids), device=ep.device) * env.event_manager.get_term_cfg("push_robot").params["velocity_range"]["x"][1]
    vel = robot.data.root_link_vel_w[ids].clone()
    vel[:, 0] += v * torch.cos(a)
    vel[:, 1] += v * torch.sin(a)
    robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
    lo, hi = PUSH_START_LAG
    self.catch_at[ids] = ep[ids] + ((lo + (hi - lo) * torch.rand(len(ids), device=ep.device)) / env.step_dt).round().long()
    _mark_push(env, ids)

  def update(self, env):
    robot = env.scene["robot"]
    p = robot.data.root_link_pos_w[:, :2]
    s = ((p - self.center) * self.u).sum(-1)
    if OMNI_P > 0:
      q = robot.data.root_link_quat_w
      yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
      dy = torch.atan2(torch.sin(yaw - self.oyaw), torch.cos(yaw - self.oyaw))
      self.oang = torch.where(env.episode_length_buf <= 1, torch.zeros_like(dy), self.oang + dy)
      self.oyaw = yaw
      turn = self.omni == 2
      s = torch.where(self.omni == 1, ((p - self.center) * self.oaxis).sum(-1), s)
      s = torch.where(turn, OMNI_R * self.odir * self.oang, s)
      self.face = torch.where(turn[:, None], torch.stack([torch.cos(yaw), torch.sin(yaw)], 1), self.face)
    seq_zero = torch.zeros_like(self.oseq)
    if OSEQ_P > 0:
      ep = env.episode_length_buf
      t = ep - self.cmd_on
      # unused slots end with the last real one, then the extra slot is zero until the end
      idx = (t[:, None] >= self.seg_end).sum(-1).clamp(max=OSEQ_N[1])
      cur = self.seg_cmd.gather(1, idx[:, None, None].expand(-1, 1, 3))[:, 0]
      self.ocmd = torch.where((self.oseq & (t >= 0))[:, None], cur, torch.zeros_like(cur))
      if DECEL_T > 0:  # a stop fades the last command linearly to zero (obs and tracking target)
        z = self.oseq & (self.ocmd == 0).all(-1)
        fresh = ep <= 1
        self.olast = torch.where((fresh | ~z)[:, None], self.ocmd, self.olast)
        self.t_zero = torch.where(z & ~fresh, self.t_zero + env.step_dt, torch.zeros_like(self.t_zero))
        fade = (1.0 - self.t_zero / DECEL_T).clamp(0.0, 1.0)
        self.ocmd = torch.where(z[:, None], self.olast * fade[:, None], self.ocmd)
      seq_zero = self.oseq & (t >= 0) & (self.ocmd == 0).all(-1)
      q = robot.data.root_link_quat_w
      yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
      hf = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1)
      self.face = torch.where(self.oseq[:, None], hf, self.face)
      v = robot.data.root_link_lin_vel_w[:, :2]
      vb = torch.stack([(v * hf).sum(-1), -v[:, 0] * hf[:, 1] + v[:, 1] * hf[:, 0],
                        robot.data.root_link_ang_vel_w[:, 2]], 1)
      if OSEQ_WIN > 0:
        last = self.obuf[:, -1]
        if OSEQ_YAW_SS:
          # tardis: a double-support pivot earns no yaw (gy's sole-yaw cost only slowed the pivot); the window's yaw
          # channel accrues the heading change only while exactly one sole carries the robot (previous step's loads)
          dyw = torch.atan2(torch.sin(yaw - self.oyw_prev), torch.cos(yaw - self.oyw_prev))
          self.oyw_prev = yaw
          ss = ((self.load > 0.1 * BW).sum(-1) == 1).float()
          self.oyc = torch.where(ep <= 1, torch.zeros_like(self.oyc), self.oyc + dyw * ss)
          cur = torch.stack([p[:, 0], p[:, 1], self.oyc], 1)
        else:
          dyaw = torch.atan2(torch.sin(yaw - last[:, 2]), torch.cos(yaw - last[:, 2]))
          cur = torch.stack([p[:, 0], p[:, 1], last[:, 2] + dyaw], 1)
        fresh = (ep <= 1)[:, None, None]
        self.obuf = torch.where(fresh, cur[:, None].expand_as(self.obuf), torch.cat([self.obuf[:, 1:], cur[:, None]], 1))
        d = (self.obuf[:, -1] - self.obuf[:, 0]) / OSEQ_WIN
        self.ov = torch.stack([d[:, 0] * hf[:, 0] + d[:, 1] * hf[:, 1], -d[:, 0] * hf[:, 1] + d[:, 1] * hf[:, 0], d[:, 2]], 1)
      else:
        a = min(1.0, env.step_dt / OSEQ_TAU)
        self.ov = torch.where((ep <= 1)[:, None], torch.zeros_like(vb), self.ov + a * (vb - self.ov))
      if W_OPROG != 0:
        # fw learned forward only through the stairs progress ratchet (linear, paid the moment a cm is gained, blind
        # to the in-step sway); the otrack kernel alone left ft 750 leaning 6-7 deg forward without a step.
        first = ep <= 1
        dy = torch.atan2(torch.sin(yaw - self.oyaw_p), torch.cos(yaw - self.oyaw_p))
        gate = ((self.load > 0.1 * BW).sum(-1) == 1).float() if OSEQ_YAW_SS else 1.0
        self.oyu = torch.where(first, yaw, self.oyu + dy * gate)
        self.oyaw_p = yaw
        c = self.ocmd
        newseg = first | (idx != self.oseg) | (c != self.ocmd_p).any(-1)  # the command also turns on at cmd_on
        self.oseg = idx
        self.ocmd_p = c.clone()
        cxy = c[:, :2]
        dirb = cxy / cxy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        dw = torch.stack([dirb[:, 0] * hf[:, 0] - dirb[:, 1] * hf[:, 1], dirb[:, 0] * hf[:, 1] + dirb[:, 1] * hf[:, 0]], 1)
        self.odir_w = torch.where(newseg[:, None], dw, self.odir_w)
        self.op0 = torch.where(newseg[:, None], p, self.op0)
        self.oy0 = torch.where(newseg, self.oyu, self.oy0)
        # real (uncredited) unwrapped heading, and its value at the segment start: stairs_headhold
        self.oyr = torch.where(first, yaw, self.oyr + dy)
        self.oyr0 = torch.where(newseg, self.oyr, self.oyr0)
        self.obest = torch.where(newseg, torch.zeros_like(self.obest), self.obest)
        proj = ((p - self.op0) * self.odir_w).sum(-1) + OSEQ_R * (torch.sign(c[:, 2]) if OSEQ_SPEED else c[:, 2]) * (self.oyu - self.oy0)
        moving = self.oseq & (t >= 0) & (c != 0).any(-1)
        vx_t = torch.where(c[:, 0] > 0, OSEQ_V[0], OSEQ_V[1]) * c[:, 0].abs()
        rate = torch.sqrt(vx_t**2 + (OSEQ_V[2] * c[:, 1]) ** 2) + OSEQ_R * OSEQ_V[3] * c[:, 2].abs()
        self.ocred = torch.where(newseg | ~moving, torch.zeros_like(self.ocred),
                                 (self.ocred + rate * env.step_dt).clamp(max=BUCKET))
        g = torch.minimum((proj - self.obest).clamp(min=0.0), self.ocred) * moving
        self.ocred = self.ocred - g
        self.obest = self.obest + g
        self.ogain = g
    span = PLATFORM / 2 + (self.nsteps - 1) * self.tread
    start = torch.where(self.sign < 0, span, PLATFORM / 2)
    end = torch.where(self.sign < 0, PLATFORM / 2, span)
    den = end - start
    frac = ((s - start) / torch.where(den.abs() > 1e-6, den, torch.ones_like(den))).clamp(0.0, 1.0)
    self.progress = torch.where(self.pyr, torch.maximum(self.progress, frac), self.progress)
    # From one tread before the first riser to the last tread: where TRUNK_FWD applies.
    self.on_st = self.pyr & ((s - start) * torch.sign(den) > -self.tread) & (frac < 1.0)
    if STAIR_PAUSE_P > 0:
      ep = env.episode_length_buf
      trig = ~torch.isnan(self.sp_trig) & (self.sign * (s - self.sp_trig) > 0) & (ep >= self.cmd_on) & ~self.arrived
      trig = trig & (self.omni == 0)
      self.pause0 = torch.where(trig, ep, self.pause0)
      self.pause1 = torch.where(trig, ep + self.sp_dur, self.pause1)
      self.sp_trig = torch.where(trig, torch.full_like(self.sp_trig, float("nan")), self.sp_trig)
    win = (env.episode_length_buf >= self.pause0) & (env.episode_length_buf < self.pause1)
    vm = getattr(env, "_vision", None)
    if vm is not None and vm.gate_on:  # RHPS1_VIS_GATE: the controller pauses the command on a doubtful map
      win = win | vm.gate_pause(int(env.common_step_counter))
    sw = getattr(env, "_scan_wrong", None)
    if WRONG_CHECK > 0 and sw is not None and "lost" in sw:
      win = win | (sw["lost"] & (env.episode_length_buf > 1))  # the feet found the map wrong
    win = win | seq_zero  # a zero segment is a pause: the stop rewards and the ARRIVE_LOADED latch apply
    if ARRIVE_LOADED:
      # The command used to drop mid-swing and the policy froze that swing (front foot up after the goal).
      down = (self.load > 0.1 * BW).all(-1)
      self.p_on = (self.p_on | (win & down)) & win
      self.paused = self.p_on
    else:
      self.paused = win
    go = (env.episode_length_buf >= self.cmd_on) & ~self.paused & ~self.arrived & (env.episode_length_buf > 1)
    self.t_go = torch.where(go, self.t_go + env.step_dt, torch.zeros_like(self.t_go))  # since the last standstill, s
    self.t_stop = torch.where(go, torch.zeros_like(self.t_stop), self.t_stop + env.step_dt)  # since the last stop, s
    if PUSH_START_P > 0:
      self._push_start(env, go)
    on = (env.episode_length_buf >= self.cmd_on) & ~self.paused
    hit = self.is_stairs & on & (self.sign * (s - self.goal) > 0) & ~self.arrived & ~self.oseq
    if ARRIVE_FEET:
      # rl14 "arrived" diving off the last step, feet still on the tread: both feet past the last edge.
      sf = ((robot.data.body_link_pos_w[:, self.foot_ids, :2] - self.center[:, None]) * self.u[:, None]).sum(-1)
      edge = torch.where(self.sign < 0, PLATFORM / 2, span)
      hit = hit & ((self.sign[:, None] * (sf - edge[:, None]) > 0).all(-1) | (self.omni > 0))
    if ARRIVE_LOADED:
      hit = hit & (self.load > 0.1 * BW).all(-1)
    self.arrived_now = hit
    self.arrived |= hit
    com = robot.data.data.subtree_com[:, robot.data.indexing.root_body_id]
    fresh = (env.episode_length_buf <= 1)[:, None]
    self.com_vel = torch.where(fresh, torch.zeros_like(com), (com - self.prev_com) / env.step_dt)
    self.prev_com = com.clone()
    # In-step speed oscillation made standing still out-earn the gait on the raw velocity.
    v = robot.data.root_link_lin_vel_w[:, :2]
    f = self.face
    vf = torch.stack([(v * f).sum(-1), -v[:, 0] * f[:, 1] + v[:, 1] * f[:, 0]], 1)
    a = min(1.0, env.step_dt / VEL_TAU) if VEL_TAU > 0 else 1.0
    self.v_ema = torch.where(fresh, torch.zeros_like(vf), self.v_ema + a * (vf - self.v_ema))
    ep = env.episode_length_buf
    fr = fresh[:, 0]
    _, _, _, _, fn = _feet(env)
    fl = fn.view(fn.shape[0], 2, -1).sum(-1)
    ld = fl > 10.0
    vz = robot.data.body_link_lin_vel_w[:, self.foot_ids, 2]
    self.vz_buf = torch.where(fresh[:, :, None], vz[:, None].expand_as(self.vz_buf),
                              torch.cat([self.vz_buf[:, 1:], vz[:, None]], 1))
    self.land = ld & (self.air >= LAND_AIR) & ~fresh
    fxy = robot.data.body_link_pos_w[:, self.foot_ids, :2]
    self.inpl = self.land & ((fxy - self.fland).norm(dim=-1) < INPL_D)
    # Pull-back before touchdown (Leo 2026-12-18, the foot moving back just before contact): farthest the foot went
    # past its landing spot along the step (previous landing -> this one) in the last RETR_WIN s.
    self.fxy_buf = torch.where(fresh[:, :, None, None], fxy[:, None].expand_as(self.fxy_buf),
                               torch.cat([self.fxy_buf[:, 1:], fxy[:, None]], 1))
    d = fxy - self.fland
    dn = d.norm(dim=-1)
    u = d / dn.clamp(min=1e-6)[..., None]
    over = ((self.fxy_buf - fxy[:, None]) * u[:, None]).sum(-1).max(1).values.clamp(min=0.0)
    self.retr = torch.where(self.land & (dn > 0.03), over, torch.zeros_like(over))
    self.fland = torch.where((self.land | fresh)[..., None], fxy, self.fland)
    self.v_land = (-self.vz_buf.min(1).values).clamp(min=0.0)
    t = torch.where(self.land, torch.zeros_like(self.f_t), (self.f_t + env.step_dt).clamp(max=1.0))
    fpk = fl
    if FPEAK_SUB:
      h = env.scene["stairs_feet"].data.force_history  # [B, 2 feet x slots, substeps, 3], global frame
      fpk = torch.maximum(fl, h.norm(dim=-1).view(h.shape[0], 2, -1, h.shape[2]).sum(2).max(-1).values)
    self.f_peak = torch.where(self.land, fpk, torch.maximum(self.f_peak, fpk * (t < IMP_WIN)))
    self.f_close = (self.f_t < IMP_WIN) & (t >= IMP_WIN)
    self.f_t = torch.where(fresh, torch.ones_like(t), t)
    self.swing_land = torch.where(self.land, self.air, torch.zeros_like(self.air))
    hs = robot.data.body_link_pos_w[:, self.foot_ids, 2] - 0.10 - env.scene["stairs_ground"].data.hit_pos_w[:, :2, 2]
    self.land_h = torch.where(self.land, self.hmax, torch.zeros_like(self.hmax))
    self.hmax = torch.where(ld | fresh, torch.zeros_like(self.hmax), torch.maximum(self.hmax, hs))
    self.load = fl
    self.air = torch.where(ld | fresh, torch.zeros_like(self.air), self.air + env.step_dt)
    if UP_LOAD > 0:
      # rl27 det held a foot 7 cm up after arrival; under action noise it tapped the ground, resetting air.
      self.sup = torch.where((fl > UP_LOAD * BW) & ~fresh, self.sup + env.step_dt, torch.zeros_like(self.sup))
      self.up = torch.where((self.sup >= UP_T) | fresh, torch.zeros_like(self.up), self.up + env.step_dt)
    else:
      self.up = self.air
    if FLOOR_STEP > 0:
      self._floor_step(env)
    anyl = self.land.any(-1)
    self.land_gap = self.since_land.clone()
    self.since_land = torch.where(fr, torch.full_like(self.since_land, 10.0),
                                  torch.where(anyl, torch.zeros_like(self.since_land), self.since_land + env.step_dt))
    rem = (-self.sign * (s - self.goal)).clamp(min=0.0)
    best = torch.where(on, torch.minimum(self.best, rem), self.best)
    self.gain = torch.where(fr, torch.zeros_like(rem), self.best - best)
    self.best = torch.where(fr, rem, best)
    if STRIDE_MIN > 0:
      self.stride = torch.where(anyl, self.best_land - self.best, torch.zeros_like(self.stride))
      self.best_land = torch.where(fr | anyl, self.best, self.best_land)
    if VCAP > 0:
      c = torch.where(fr, torch.zeros_like(rem), (self.credit + VCAP * env.step_dt * on).clamp(max=BUCKET))
      self.gain = torch.minimum(self.gain, c)
      self.credit = c - self.gain
    if OSEQ_P > 0:
      self.gain = torch.where(self.oseq, torch.zeros_like(self.gain), self.gain)  # paid by stairs_otrack instead
    moved = (self.best < self.mark - 0.01) | self.oseq  # no stall cost on sequence envs
    if OSEQ_P > 0 and OSEQ_STALL > 0:
      # fx froze standing on every axis once the forward goal tiles (whose stall cost started fw's gait) were gone:
      # a sequence env counts as moving only at >= OSEQ_STALL of the commanded speed (mean over the commanded axes).
      c = self.ocmd
      vmax = torch.stack([torch.where(c[:, 0] > 0, OSEQ_V[0], OSEQ_V[1]), torch.full_like(c[:, 0], OSEQ_V[2]),
                          torch.full_like(c[:, 0], OSEQ_V[3])], 1)
      nz = (c != 0).sum(-1)
      ratio = (self.ov * c / (vmax * c**2 if OSEQ_SPEED else vmax).clamp(min=1e-6)).sum(-1) / nz.clamp(min=1)  # share of the speed asked
      moved = (self.best < self.mark - 0.01) | (self.oseq & ((nz == 0) | (ratio >= OSEQ_STALL)))
      if AUTO:  # 2 s after the start of a move, once the 1 s window is full
        k = self.oseq & (nz > 0) & (self.t_go > 2.0)
        self.trk += torch.stack([(ratio.clamp(0.0, 1.0) * k).sum(), k.float().sum()])
    self.mark = torch.where(fr | moved, self.best, self.mark)
    self.last_gain = torch.where(fr | moved | ~on | self.arrived, ep, self.last_gain)
    if SETTLE_T > 0:
      calm = self.arrived & (self.load.min(-1).values > 0.25 * BW) & (self.v_ema.norm(dim=-1) < SETTLE_V)
      self.settle_t = torch.where(calm & ~fr, self.settle_t + env.step_dt, torch.zeros_like(self.settle_t))
      self.settled_now = (self.settle_t >= SETTLE_T) & ~self.settled
      self.settled |= self.settled_now


class StairsMotionCommand(StandingStartMotionCommand):
  """The copy's command, re-anchored on its tile; stair envs spawn and walk on their own."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self._off = torch.zeros(self.num_envs, 3, device=self.device)
    self._in_reset = False
    env._stairs = _State(env, cfg.stairs_kinds, cfg.stairs_treads)

  @property
  def body_pos_w(self) -> torch.Tensor:
    return super().body_pos_w + self._off[:, None, :]

  @property
  def anchor_pos_w(self) -> torch.Tensor:
    return super().anchor_pos_w + self._off

  def reset(self, env_ids):
    self._in_reset = True
    try:
      return super().reset(env_ids)
    finally:
      self._in_reset = False

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    hold = getattr(self._env, "_action_hold_steps", None)
    saved = hold.clone() if hold is not None else None
    super()._resample_command(env_ids)
    st = self._env._stairs
    sid = env_ids[st.is_stairs[env_ids]]
    if len(sid) == 0:
      return
    hold = getattr(self._env, "_action_hold_steps", None)
    if hold is None:
      hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
      self._env._action_hold_steps = hold
    if self._in_reset:
      hmax = HOLD_S
      dt = self._env.step_dt
      h = torch.randint(0, max(int(hmax / dt), 1), (len(sid),), device=self.device)
      hold[sid] = h
      st.hold_end[sid] = h
      st.cmd_on[sid] = h + (torch.rand(len(sid), device=self.device) * 0.6 / dt + 0.2 / dt).long()
      stand = torch.rand(len(sid), device=self.device) < STAND_P
      st.standing[sid] = stand
      st.cmd_on[sid] = torch.where(stand, torch.full_like(st.cmd_on[sid], 10**9), st.cmd_on[sid])
      if PAUSE_P > 0:
        # Stop and stand mid-walk, then go on: the only stop rl21-31 saw was the arrival, and they balanced on one leg.
        k = len(sid)
        p0 = st.cmd_on[sid] + ((1.5 + 4.5 * torch.rand(k, device=self.device)) / dt).long()
        p1 = p0 + ((1.5 + 2.0 * torch.rand(k, device=self.device)) / dt).long()
        yes = torch.rand(k, device=self.device) < PAUSE_P
        st.pause0[sid] = torch.where(yes, p0, torch.full_like(p0, 10**9))
        st.pause1[sid] = torch.where(yes, p1, torch.full_like(p1, 10**9))
      if STAIR_PAUSE_P > 0:
        k = len(sid)
        span = PLATFORM / 2 + (st.nsteps[sid] - 1) * st.tread[sid]
        lo = torch.where(st.climb[sid], torch.full_like(span, PLATFORM / 2), st.s0[sid].clamp(min=PLATFORM / 2))
        trig = lo + torch.rand(k, device=self.device) * (span - lo).clamp(min=0.0)
        yes = torch.rand(k, device=self.device) < STAIR_PAUSE_P
        st.sp_trig[sid] = torch.where(yes, trig, torch.full_like(trig, float("nan")))
        st.sp_dur[sid] = ((2.0 + 3.0 * torch.rand(k, device=self.device)) / dt).long()
        st.pause0[sid] = torch.where(yes, torch.full_like(st.pause0[sid], 10**9), st.pause0[sid])
        st.pause1[sid] = torch.where(yes, torch.full_like(st.pause1[sid], 10**9), st.pause1[sid])
    elif saved is not None:
      hold[sid] = saved[sid]  # a clip wrap must not re-hold a walking stair env

  def _write_reference_state_to_sim(self, env_ids, root_pos, root_ori, root_lin_vel,
                                    root_ang_vel, joint_pos, joint_vel) -> None:
    st = self._env._stairs
    stairs = st.is_stairs[env_ids]
    root_pos = root_pos.clone()
    flat = ~stairs
    if flat.any() and _env("ANCHOR", "1") == "1":
      fid = env_ids[flat]
      origin = self._env.scene.env_origins[fid]
      self._off[fid, :2] += origin[:, :2] - root_pos[flat, :2]
      root_pos[flat, :2] = origin[:, :2]
    if stairs.any():
      if not self._in_reset:
        keep = ~stairs
        if not keep.any():
          return
        env_ids, root_pos, root_ori = env_ids[keep], root_pos[keep], root_ori[keep]
        root_lin_vel, root_ang_vel = root_lin_vel[keep], root_ang_vel[keep]
        joint_pos, joint_vel = joint_pos[keep], joint_vel[keep]
      else:
        from mjlab.utils.lab_api.math import quat_from_euler_xyz

        sid = env_ids[stairs]
        xy, ground, yaw = st.spawn(self._env, sid)
        robot = self._env.scene["robot"]
        root_pos[stairs, :2] = xy
        root_pos[stairs, 2] = ground + robot.data.default_root_state[sid, 2] + 0.005
        z = torch.zeros_like(yaw)
        root_ori = root_ori.clone()
        root_ori[stairs] = quat_from_euler_xyz(z, z, yaw)
        root_lin_vel = root_lin_vel.clone(); root_lin_vel[stairs] = 0.0
        root_ang_vel = root_ang_vel.clone(); root_ang_vel[stairs] = 0.0
        joint_pos = joint_pos.clone(); joint_pos[stairs] = robot.data.default_joint_pos[sid]
        joint_vel = joint_vel.clone(); joint_vel[stairs] = 0.0
    super()._write_reference_state_to_sim(
      env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
    )

  def _update_command(self, env_ids=None):
    super()._update_command(env_ids)
    self._env._stairs.update(self._env)


@dataclass(kw_only=True)
class StairsMotionCommandCfg(StandingStartMotionCommandCfg):
  stairs_kinds: list = field(default_factory=list)
  stairs_treads: list = field(default_factory=list)

  def build(self, env) -> StairsMotionCommand:
    return StairsMotionCommand(self, env)


# ---------------------------------------------------------------------------
# Command, masks
# ---------------------------------------------------------------------------


@requires_model_fields("geom_pos")
def _floor_step_fields(env, env_ids) -> None:
  """Gives every robot its own geom_pos; _State._floor_step moves the soles."""


def _walk_dir(st) -> torch.Tensor:
  """Commanded direction in the heading frame (vx, vy, yaw signs), whether or not the command is on."""
  d = torch.stack([(st.omni == 0).float(), (st.omni == 1).float() * st.odir, (st.omni == 2).float() * st.odir], -1)
  return torch.where(st.oseq[:, None], st.ocmd, d) if OSEQ_P > 0 else d


def _command_wrapper(orig):
  def cmd(env, command_name: str):
    u = orig(env, command_name)
    st = getattr(env, "_stairs", None)
    if st is None:
      return u
    on = ~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on)
    if PUSH_START_P > 0:
      on = on & (env.episode_length_buf >= st.catch_at)
    forced = torch.zeros_like(u)
    forced[:, 0] = (on & (st.omni == 0)).to(u.dtype)
    forced[:, 1] = (on & (st.omni == 1)).to(u.dtype) * st.odir
    forced[:, 2] = (on & (st.omni == 2)).to(u.dtype) * st.odir
    if OSEQ_P > 0:
      forced = torch.where(st.oseq[:, None], st.ocmd.to(u.dtype) * on[:, None].to(u.dtype), forced)
    if HEAD_CMD:
      q = env.scene["robot"].data.root_link_quat_w
      yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
      d = torch.atan2(st.face[:, 1], st.face[:, 0]) - yaw
      e = torch.atan2(torch.sin(d), torch.cos(d))
      forced[:, 2] = (torch.sign(e) * (e.abs() > HEAD_DB) * on).to(u.dtype)
    return torch.where(st.is_stairs[:, None], forced, u)

  cmd.__name__ = orig.__name__
  return cmd


def _flat_only(func):
  def f(env, *a, **kw):
    r = func(env, *a, **kw)
    st = getattr(env, "_stairs", None)
    if st is None:
      return r
    keep = ~st.is_stairs
    return r & keep if r.dtype == torch.bool else r * keep.to(r.dtype)

  f.__name__ = getattr(func, "__name__", "flat_only")
  return f


def _stairs_mask(func):
  def f(env, *a, **kw):
    return func(env, *a, **kw) * env._stairs.is_stairs.float()

  f.__name__ = getattr(func, "__name__", "stairs_mask")
  return f


def _zeroed(func):
  def f(env, *a, **kw):
    return torch.zeros_like(func(env, *a, **kw))

  f.__name__ = getattr(func, "__name__", "zeroed")
  return f


def _stairs_only(r: torch.Tensor, env) -> torch.Tensor:
  return r * env._stairs.is_stairs.to(r.dtype)


# Walking-quality terms scaled by FLIGHT_RELAX on the flight (on_st: one tread before the first riser to the last
# tread), full weight elsewhere: slot 32's flat gait keeps its reward, the stairs get room (Leo 2026-12-19).
FLIGHT_RELAX = float(_env("FLIGHT_RELAX", "1"))
FLIGHT_RELAX_TERMS = tuple(x for x in _env("FLIGHT_RELAX_TERMS", "").split(",") if x)


def _flight_relaxed(f):
  def g(env, **kw):
    r = f(env, **kw)
    on = getattr(env._stairs, "on_st", None)
    return r if on is None else r * torch.where(on.bool(), FLIGHT_RELAX, 1.0).to(r.dtype)
  return g


# ---------------------------------------------------------------------------
# Rewards (stair envs only)
# ---------------------------------------------------------------------------


def stairs_lin_vel(env, std: float) -> torch.Tensor:
  st = env._stairs
  robot = env.scene["robot"]
  v = robot.data.root_link_lin_vel_w[:, :2]
  on = (~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on)).float()
  fwd = (v * st.face).sum(-1)
  lat = v[:, 0] * -st.face[:, 1] + v[:, 1] * st.face[:, 0]
  e = (fwd - on * SPEED) ** 2 + lat**2
  if VEL_TAU > 0:
    # Progress: slot 20's smoothed error is as large as SPEED, so a kernel paid standing nearly as much.
    go = (st.v_ema[:, 0] / SPEED).clamp(0.0, 1.0)
    stop = torch.exp(-(st.v_ema**2).sum(-1) / std**2)
    return _stairs_only(torch.where(on > 0, go, stop), env)
  return _stairs_only(torch.exp(-e / std**2), env)


def stairs_progress(env) -> torch.Tensor:
  """Ratchet on the distance left: each new closest approach is paid once, at any pace
  (weight x metres over the episode)."""
  return _stairs_only(env._stairs.gain / env.step_dt, env)


def _auto_base(env) -> float:
  c0 = getattr(env, "_land_c0", None)
  if c0 is None:
    c0 = env._land_c0 = env.common_step_counter
  return min(1.0, max(auto_progress(env) / AUTO_BASE, (env.common_step_counter - c0) / (24 * AUTO_BASE_IT)))


def _land_ramp(env) -> float:
  if AUTO:
    return _auto_base(env)
  c0 = getattr(env, "_land_c0", None)
  if c0 is None:
    c0 = env._land_c0 = env.common_step_counter
  return min(1.0, (env.common_step_counter - c0 + LAND_RAMP_OFF) / LAND_RAMP) if LAND_RAMP > 0 else 1.0


def _land_cost(e: torch.Tensor) -> torch.Tensor:
  if LAND_SHAPE == "log":
    return torch.log1p(e)
  return e if LAND_SHAPE == "lin" else e**2


def stairs_stance(env) -> torch.Tensor:
  """Lateral ankle distance (pelvis yaw frame) away from the initial posture's, beyond STANCE_TOL, per 5 cm,
  squared (ramped). Leo saw the feet planted very wide."""
  robot = env.scene["robot"]
  st = env._stairs
  d = robot.data.body_link_pos_w[:, st.foot_ids[0], :2] - robot.data.body_link_pos_w[:, st.foot_ids[1], :2]
  q = robot.data.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  w = (-d[:, 0] * torch.sin(yaw) + d[:, 1] * torch.cos(yaw)).abs()
  wide = STANCE_TOL
  if OSEQ_STANCE_TOL > 0:
    # widening only (tardis): a symmetric band would free narrowing down to crossed feet
    side = st.oseq & (st.ocmd[:, 1] != 0) & ~st.paused
    wide = torch.where(side, OSEQ_STANCE_TOL, STANCE_TOL)
  e = (torch.relu(w - STANCE_W0 - wide) + torch.relu(STANCE_W0 - w - STANCE_TOL)) / 0.05
  return _stairs_only(e**2, env) * _land_ramp(env)


def stairs_cadence(env) -> torch.Tensor:
  """Per landing: shortfall of the time since the previous landing under T_STEP (fraction), ramped from launch.
  Quick steps balance dynamically; on stairs Leo wants ~2 s per step to place the foot."""
  st = env._stairs
  r = min(1.0, (env.common_step_counter - getattr(env, "_land_c0", env.common_step_counter) + LAND_RAMP_OFF) / CAD_RAMP) if CAD_RAMP > 0 else 1.0
  if AUTO:
    r = _auto_base(env)
  if CAD_C > 0:
    # Penalty only: not landing is the cheapest answer, rl21/22 froze. Two-sided (cf. feet air time): standing
    # earns 0, the rate (g - c) / gap peaks at gap = T_STEP. Pay full from launch, shortfall ramped.
    g = (st.land_gap / T_STEP).clamp(max=1.0) - CAD_C
    on = ~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on)
    # Paid only if the step set a 1 cm progress record: rl23 earned it stepping in place.
    adv = (env.episode_length_buf - st.last_gain).float() * env.step_dt < st.land_gap
    if STRIDE_MIN > 0:
      # 2-7 cm shuffles toward a riser earned it too; flat sequences track their command instead (stairs_otrack)
      adv = adv & ((st.stride >= STRIDE_MIN) | st.oseq)
    if SWING_MAX > 0:
      # The gap must be spent in double support: rl25 held one leg up 2 s for it.
      adv = adv & (st.swing_land <= SWING_MAX + SWING_SOFT).all(-1)
    pay = g * (on & adv)
    if SWING_MAX > 0 and SWING_SOFT > 0:
      # Around a block nearly no swing is under 0.7 s (median 1.03): with a hard limit nothing says that 0.9 s is better than 1.1.
      pay = pay * ((SWING_MAX + SWING_SOFT - st.swing_land.max(-1).values) / SWING_SOFT).clamp(0.0, 1.0)
    e = torch.where(g >= 0, pay, g * r)
    return _stairs_only(st.land.any(-1).float() * e / env.step_dt, env)
  e = torch.relu(T_STEP - st.land_gap) / T_STEP
  return _stairs_only(st.land.any(-1).float() * e / env.step_dt * r, env)


def stairs_long_swing(env) -> torch.Tensor:
  """A foot up longer than SWING_MAX, growing per SWING_MAX (ramped): pauses belong in double support."""
  e = (torch.relu(env._stairs.up.max(-1).values - SWING_MAX) / SWING_MAX).clamp(max=3.0)
  return _stairs_only(e * (env.episode_length_buf >= env._stairs.hold_end), env) * _land_ramp(env)


def stairs_retract(env) -> torch.Tensor:
  """W_RETR (< 0): per landing, cm the swing foot came back along its step in the last RETR_WIN s beyond RETR_FREE,
  linear. mc_mujoco footland.py: slot 32 0.8 cm p90, avgmm39500 2.2 cm p90 with 66 % of landings moving back."""
  st = env._stairs
  e = torch.relu(st.retr - RETR_FREE) / 0.01
  return (st.land.float() * e).sum(-1) / env.step_dt * _not_pushed(env)


def stairs_steep(env) -> torch.Tensor:
  """W_STEEP (< 0): per landing on another level, cm the foot still travels while its lowest end comes down the last STEEP_H, beyond STEEP_FREE, linear. An obstacle that much higher than
  the map takes this travel off the landing: 3 cm less sole on the block per cm of height in mc_mujoco (680 pairs), and the falls follow the sole left on the block."""
  st = env._stairs
  rob = env.scene["robot"].data
  p = torch.cat([rob.body_link_pos_w[:, st.foot_ids, :2], _sole_low(env)[..., None]], -1)
  buf = getattr(env, "_steep_buf", None)
  if buf is None:
    buf = p[:, None].repeat(1, int(round(0.6 / env.step_dt)) + 1, 1, 1)
    env._steep_z = p[..., 2].clone()  # height of each foot's previous landing
  fresh = env.episode_length_buf <= 1
  buf = env._steep_buf = torch.where(fresh[:, None, None, None], p[:, None].expand_as(buf), torch.cat([buf[:, 1:], p[:, None]], 1))
  above = buf[..., 2] > p[:, None, :, 2] + STEEP_H
  last = torch.where(above, torch.arange(buf.shape[1], device=buf.device)[None, :, None], -1).max(1).values  # -1: never that high
  at = buf.gather(1, last.clamp(min=0)[:, None, :, None].expand(-1, 1, -1, 3))[:, 0]
  d = (p[..., :2] - at[..., :2]).norm(dim=-1)
  new = st.land & (last >= 0) & (STEEP_ALL | ((p[..., 2] - env._steep_z).abs() > 0.01))
  env._steep_z = torch.where(st.land | fresh[:, None], p[..., 2], env._steep_z)
  env._steep_d = torch.where(new, d, torch.full_like(d, float("nan")))  # read by the probes
  return _stairs_only((torch.relu(d - STEEP_FREE) / 0.01 * new).sum(-1), env) / env.step_dt * _not_pushed(env)


def stairs_touchdown(env) -> torch.Tensor:
  """Per landing: squared excess of the foot's landing speed over the BWC's, capped at 1+LAND_CAP x."""
  st = env._stairs
  e = (torch.relu(st.v_land - TD_VMAX) / TD_VMAX).clamp(max=LAND_CAP)
  return (st.land.float() * _land_cost(e)).sum(-1) / env.step_dt * _land_ramp(env) * (_not_pushed(env) if PUSH_FREE_LAND else 1.0)


def _not_pushed(env) -> torch.Tensor | float:
  """0 for TD_PUSH_FREE s after a push_robot event (marked by _push_marked), so recovery steps may land fast, and during a strong held push (pushes.py)."""
  hard = getattr(env, "_lean_hard", None)
  held = 1.0 if hard is None else (~hard).float()
  t = getattr(env, "_td_push_step", None)
  if TD_PUSH_FREE <= 0 or t is None:
    return held
  return ((int(env.common_step_counter) - t) * env.step_dt > TD_PUSH_FREE).float() * held


def _push_marked(push):
  """push_robot that records the step of each push per env."""
  def f(env, env_ids, *a, **kw):
    out = push(env, env_ids, *a, **kw)
    _mark_push(env, slice(None) if env_ids is None else env_ids)
    return out
  return f


def _mark_push(env, ids) -> None:
  t = getattr(env, "_td_push_step", None)
  if t is None:
    t = env._td_push_step = torch.full((env.num_envs,), -10**9, dtype=torch.long, device=env.device)
  t[ids] = int(env.common_step_counter)


def _push_free(func):
  def f(env, *a, **kw):
    return func(env, *a, **kw) * _not_pushed(env)
  return f


def stairs_impact(env) -> torch.Tensor:
  """Per landing: squared excess of the 60 ms peak foot load over IMP_FMAX, capped at 1+LAND_CAP x."""
  st = env._stairs
  e = (torch.relu(st.f_peak - IMP_FMAX) / IMP_FMAX).clamp(max=LAND_CAP)
  return (st.f_close.float() * _land_cost(e)).sum(-1) / env.step_dt * _land_ramp(env) * (_not_pushed(env) if PUSH_FREE_LAND else 1.0)


def _tilt2(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return (2 * (x * z - w * y)) ** 2 + (2 * (y * z + w * x)) ** 2


def stairs_trunk(env) -> torch.Tensor:
  """Pelvis and chest tilt, sin^2 each (ramped)."""
  robot = env.scene["robot"]
  if not hasattr(env, "_st_chest"):
    env._st_chest = list(robot.body_names).index("CHEST_P_LINK")
  q = robot.data.body_link_quat_w
  t2 = torch.stack([_tilt2(robot.data.root_link_quat_w), _tilt2(q[:, env._st_chest])], -1)
  if TRUNK_FWD > 0 or TRUNK_FWD_DESC > 0:
    st = env._stairs
    on = getattr(st, "on_st", st.pyr).bool()
    up = (on & st.climb.bool())[:, None]
    dn = (on & ~st.climb.bool())[:, None]
    qs = torch.stack([robot.data.root_link_quat_w, q[:, env._st_chest]], 1)
    w, x, y, z = qs.unbind(-1)
    gx, gy = 2 * (w * y - x * z), 2 * (y * z + w * x)  # gravity in body frame, gx > 0 = pitched forward
    gx = torch.where(up, gx - gx.clamp(0, math.sin(TRUNK_FWD)), gx)
    b = math.sin(TRUNK_FWD_DESC)
    gx = torch.where(dn, gx - gx.clamp(-b, b), gx)
    t2 = gx ** 2 + gy ** 2
  if TRUNK_DEAD > 0:
    t2 = torch.sin(torch.relu(torch.asin(t2.clamp(0, 1).sqrt()) - TRUNK_DEAD)) ** 2
  return t2.sum(-1) * _land_ramp(env)


def stairs_roll(env) -> torch.Tensor:
  """Pelvis and chest roll, sin^2 each, no dead zone (weight RHPS1_STAIRS_W_ROLL < 0). tardis 2026-11-19: s50e sways at
  3.8 deg roll p95 vs slot 18's 2.2, all inside TRUNK_DEAD, so stairs_trunk gave no gradient there."""
  robot = env.scene["robot"]
  if not hasattr(env, "_st_chest"):
    env._st_chest = list(robot.body_names).index("CHEST_P_LINK")

  def r2(q):
    w, x, y, z = q.unbind(-1)
    return (2 * (y * z + w * x)) ** 2

  return (r2(robot.data.root_link_quat_w) + r2(robot.data.body_link_quat_w[:, env._st_chest])) * _land_ramp(env)


def stairs_hike(env) -> torch.Tensor:
  """Pelvis roll toward the swing side in single support, sin, linear, ramped (weight RHPS1_STAIRS_W_HIKE < 0). s50e lifts
  the swing foot by hiking the pelvis (+2.1 deg toward the swing side, knee p99 0.78 rad/s); slot 18 bends the knee
  (+21 deg swing excursion, 0.7 deg hike). A symmetric roll cost at -1000 moved it 0.3 deg in 1000 its."""
  st = env._stairs
  q = env.scene["robot"].data.root_link_quat_w
  w, x, y, z = q.unbind(-1)
  roll = 2 * (y * z + w * x)  # sin(roll), > 0 lifts the left side
  ld = st.load > 0.1 * BW
  one = ld.sum(-1) == 1
  sgn = torch.where(ld[:, 1], 1.0, -1.0)  # foot_ids = (left, right): right loaded -> left swing
  return _stairs_only(torch.relu(roll * sgn) * one, env) * _land_ramp(env)


def stairs_vz(env) -> torch.Tensor:
  """Pelvis vertical speed squared: climbing needs ~0.2 m/s, hopping 1 m/s (ramped)."""
  return env.scene["robot"].data.root_link_lin_vel_w[:, 2] ** 2 * _land_ramp(env)


def stairs_vinst(env) -> torch.Tensor:
  """Instantaneous pelvis horizontal speed over VINST, squared relative excess (ramped)."""
  v = env.scene["robot"].data.root_link_lin_vel_w[:, :2].norm(dim=-1)
  return (torch.relu(v - VINST) / VINST) ** 2 * _land_ramp(env)


def stairs_torque(env) -> torch.Tensor:
  """Leg torque beyond TRQ_FRAC of the per-joint maximum, normalized to 1 there, squared or linear (ramped)."""
  robot = env.scene["robot"]
  lim = getattr(env, "_st_trq_lim", None)
  if lim is None:
    lim = env._st_trq_lim = torch.tensor(
      [next((v for g, v in _TRQ_LIM.items() if g in n), float("inf")) for n in robot.joint_names], device=env.device)
  r = torch.relu(robot.data.qfrc_actuator.abs() / lim - TRQ_FRAC) / (1 - TRQ_FRAC)
  return (r if TRQ_SHAPE == "lin" else r**2).sum(-1) * _land_ramp(env)


def stairs_knee_flex(env) -> torch.Tensor:
  """Flexion of a loaded knee (> 0.1 BW on its foot) beyond the step's allowance, rad, linear."""
  robot = env.scene["robot"]
  ids = getattr(env, "_st_knee_ids", None)
  if ids is None:
    ids = env._st_knee_ids = [robot.joint_names.index(n) for n in ("L_KNEE_P", "R_KNEE_P")]
  lvl = env.scene.terrain.terrain_levels.float()
  h_cm = 100 * (H_RANGE[0] + lvl / max(ROWS - 1, 1) * (H_RANGE[1] - H_RANGE[0])) * env._stairs.pyr  # flat tiles: no riser
  climb = env._stairs.climb | ~env._stairs.pyr  # flat tiles keep the walking allowance
  allow = torch.where(climb, KNEE_FLEX + KNEE_FLEX_H * h_cm, KNEE_FLEX_DESC + KNEE_FLEX_H_DESC * h_cm)
  e = torch.relu(robot.data.joint_pos[:, ids] - allow[:, None])
  return _stairs_only((e * (env._stairs.load > 0.1 * BW)).sum(-1), env)


def stairs_feet_clear(env) -> torch.Tensor:
  """Swing feet below CLEAR_H over the ground under them, weighted by their horizontal speed (SOTA feet clearance)."""
  st = env._stairs
  robot = env.scene["robot"]
  fp = robot.data.body_link_pos_w[:, st.foot_ids]
  fv = robot.data.body_link_lin_vel_w[:, st.foot_ids, :2].norm(dim=-1)
  h = fp[..., 2] - 0.10 - env.scene["stairs_ground"].data.hit_pos_w[:, :2, 2]
  _, _, _, _, fn = _feet(env)
  swing = fn.view(fp.shape[0], 2, -1).sum(-1) <= 10.0
  e = (torch.relu(CLEAR_H - h) / CLEAR_H) ** 2
  return (e * fv * swing).sum(-1) * (_land_ramp(env) if FCLEAR_RAMP else 1.0)


def stairs_tread(env) -> torch.Tensor:
  """One-shot per tread: a loaded foot on a tread nearer the goal than any it stood on this episode
  (cf. Humanoid Parkour Learning's per-stair footstep reward). rl12 never put a foot on the 2.4 cm step:
  pelvis progress pays only after the step is taken."""
  st = env._stairs
  robot = env.scene["robot"]
  span = PLATFORM / 2 + (st.nsteps - 1) * st.tread
  sf = ((robot.data.body_link_pos_w[:, st.foot_ids, :2] - st.center[:, None]) * st.u[:, None]).sum(-1) - span[:, None]
  lvl = (-sf / st.tread.clamp(min=1e-3)[:, None]).ceil().clamp(0, NSTEPS)
  lvl = torch.where(st.climb[:, None], lvl, NSTEPS - lvl)  # levels gained toward the goal
  _, _, _, _, fn = _feet(env)
  loaded = fn.view(sf.shape[0], 2, -1).sum(-1) > 50.0
  best = getattr(env, "_tread_best", None)
  fresh = (env.episode_length_buf <= 1)[:, None]
  if best is None or best.shape != lvl.shape:
    best = lvl.clone()
  best = torch.where(fresh, lvl, best)
  new = torch.where(loaded & st.pyr[:, None], torch.maximum(best, lvl), best)
  gain = (new - best).sum(-1)
  env._tread_best = new
  return gain / env.step_dt


def stairs_air(env) -> torch.Tensor:
  """One foot in a 0.05-0.6 s swing while asked to go (cf. feet air time in the SOTA):
  from scratch the gait otherwise slides its feet."""
  st = env._stairs
  one = (st.air > 0).sum(-1) == 1
  r = _land_ramp(env) if AIR_WIN0 != AIR_WIN else 1.0
  lo, hi = (w0 + (w1 - w0) * r for w0, w1 in zip(AIR_WIN0, AIR_WIN))
  inwin = (st.air > lo) & (st.air < hi)
  if AIR_MIN_H > 0:
    # fn 500 shuffled (lift 0.1 cm, 3 % single support) and still earned the air time with 1 mm lifts: pay only
    # while the swing sole is AIR_MIN_H above the ground under it.
    fp = env.scene["robot"].data.body_link_pos_w[:, st.foot_ids, 2]
    h = fp - 0.10 - env.scene["stairs_ground"].data.hit_pos_w[:, :2, 2]
    inwin = inwin & (h > AIR_MIN_H)
  ok = inwin.any(-1) & one
  on = ~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on)
  return _stairs_only((ok & on).float(), env)


def stairs_oprog(env) -> torch.Tensor:
  """W_OPROG (per metre): the sequence ratchet, metres gained along the commanded direction this step (yaw counted as
  OSEQ_R x angle), each new record paid once and capped by a credit filled at the target speed (as VCAP/BUCKET)."""
  return _stairs_only(env._stairs.ogain / env.step_dt, env)


def _asked_dir(env) -> tuple[torch.Tensor, torch.Tensor]:
  """(n, 2) unit vector of the direction asked, in the world (towards the stairs without a sequence), and (n, 1) whether there is one (not for a turn in place)."""
  st = env._stairs
  q = env.scene["robot"].data.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  c, s, o = torch.cos(yaw), torch.sin(yaw), st.ocmd
  d = torch.where(st.oseq[:, None], torch.stack([c * o[:, 0] - s * o[:, 1], s * o[:, 0] + c * o[:, 1]], 1), st.face)
  n = d.norm(dim=-1, keepdim=True)
  return d / n.clamp(min=1e-6), n > 0


def _foot_go(env) -> torch.Tensor:
  """(n, 2), 0..1: how much each foot travels, min(|v_xy| / SWINGH_V, 1). SWINGH_FWD: its speed along the direction asked, nothing backwards (turning in
  place keeps |v|). pr1rj 31000 kicked the foot 20 cm behind the pelvis (slot 1: 10): at 0.12 m/s, a 1 s swing needs a detour to stay above 0.2 m/s."""
  st = env._stairs
  rob = env.scene["robot"].data
  v = rob.body_link_lin_vel_w[:, st.foot_ids, :2]
  r = (v.norm(dim=-1) / SWINGH_V).clamp(max=1.0)
  if SWINGH_FWD <= 0:
    return r
  d, on = _asked_dir(env)
  return torch.where(on, ((v * d[:, None]).sum(-1) / SWINGH_FWD).clamp(0.0, 1.0), r)


def stairs_foot_back(env) -> torch.Tensor:
  """W_FOOTBACK (< 0): m by which an unloaded foot trails more than FOOTBACK_M behind its place under the hip, along the direction asked, both feet, while a move is
  asked and no push is being caught. pr1rk 37000 takes the foot off 12 cm behind the pelvis by bending the knee alone, and leaves it there while the body moves on: 19 cm."""
  st, rob = env._stairs, env.scene["robot"].data
  d, on = _asked_dir(env)
  q = rob.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  left = torch.stack([-torch.sin(yaw), torch.cos(yaw)], 1)[:, None] * 0.09
  rel = rob.body_link_pos_w[:, st.foot_ids, :2] - rob.root_link_pos_w[:, None, :2] - torch.cat([left, -left], 1)
  back = torch.relu(-(rel * d[:, None]).sum(-1) - FOOTBACK_M) * on
  _, _, _, _, fn = _feet(env)
  swing = fn.view(d.shape[0], 2, -1).sum(-1) <= 10.0
  go = (~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on))[:, None]
  if "stairs_scan" in env.scene.sensors:  # on an obstacle the foot left one tread below trails by 25 cm
    z = env.scene["stairs_scan"].data.hit_pos_w[..., 2]
    go = go & (z.amax(-1) - z.amin(-1) < 0.015)[:, None]
  return _stairs_only((back * swing * go).sum(-1), env) * _not_pushed(env)


def stairs_swing_h(env) -> torch.Tensor:
  """W_SWINGH: unloaded sole height over the ground, linear up to SWINGH_H then flat, times min(|v_xy| / SWINGH_V, 1),
  while a move is commanded (tardis: clearance while the foot travels; a per-second height pay taught rl25 to hold a
  leg up). gi2 2500 lifted 2.4 cm with the swing knee at +7 deg (slot 18: 5.6-6.4 cm, +22)."""
  st = env._stairs
  robot = env.scene["robot"]
  fp = robot.data.body_link_pos_w[:, st.foot_ids]
  h = (_sole_low(env) if SWINGH_LOW else fp[..., 2] - 0.10) - env.scene["stairs_ground"].data.hit_pos_w[:, :2, 2]
  _, _, _, _, fn = _feet(env)
  swing = fn.view(fp.shape[0], 2, -1).sum(-1) <= 10.0
  on = (~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on))[:, None]
  r = (h / SWINGH_H).clamp(0.0, 1.0) * _foot_go(env) * swing * on
  r = r.sum(-1)
  if SWINGH_TRK:
    # wkvlw/wkvlp lifted 5-6 cm whatever the command: otrack fell from 17 to 4/s, yaw from 0.95 to 0.3 of it.
    r = r * torch.where(st.oseq, stairs_otrack(env, grace=False), torch.ones_like(r))
  return _stairs_only(r, env)


def stairs_swing_knee(env) -> torch.Tensor:
  """W_SWINGK: swing-knee flexion above the stance knee, linear to SWINGK_DEG then flat, x min(|v_xy| / SWINGH_V, 1) on
  the unloaded leg while a move is commanded (tardis: reward the intended lever; gs's swing height was bought with hip
  hike, roll p95 1.8 -> 3.0 deg, knee +7 -> +6; h1's hike cost -150 also left the knee at +7; slot 18: +21)."""
  st = env._stairs
  robot = env.scene["robot"]
  ids = getattr(env, "_st_knee_ids", None)
  if ids is None:
    ids = env._st_knee_ids = [robot.joint_names.index(n) for n in ("L_KNEE_P", "R_KNEE_P")]
  q = robot.data.joint_pos[:, ids]
  ex = torch.stack([q[:, 0] - q[:, 1], q[:, 1] - q[:, 0]], -1)  # each leg above the other, feet ordered L, R
  _, _, _, _, fn = _feet(env)
  swing = fn.view(q.shape[0], 2, -1).sum(-1) <= 10.0
  on = (~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on))[:, None]
  r = (ex / math.radians(SWINGK_DEG)).clamp(0.0, 1.0) * _foot_go(env) * swing * on
  if SWINGK_PROG > 0:
    # stalled envs earned 113 vs 62 for arrivals by marching in place at the riser
    r = r * torch.where(st.pyr, (st.v_ema[:, 0] / SWINGK_PROG).clamp(0.0, 1.0), torch.ones_like(st.v_ema[:, 0]))[:, None]
  return _stairs_only(r.sum(-1), env)


def stairs_sole_yaw(env) -> torch.Tensor:
  """W_SOLEYAW (< 0): yaw rate of the loaded soles (> 50 N), rad/s summed over both feet, linear, while a move is
  commanded, ramped in over SOLEYAW_RAMP env steps. tardis: in RL mode the only slip cost is slip_speed (yaw through a
  0.1 m lever), so a 0.3 rad/s double-foot pivot cost ~1.2/s against up to 24/s of OTRACK yaw; gs 3000 turned by
  sliding both feet (yaw single support 39-44 %, lift 0-1 cm in mc_mujoco)."""
  st = env._stairs
  robot = env.scene["robot"]
  w = robot.data.body_link_ang_vel_w[:, st.foot_ids, 2].abs()
  _, _, _, _, fn = _feet(env)
  loaded = fn.view(w.shape[0], 2, -1).sum(-1) > 50.0
  on = (~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on))[:, None]
  c0 = getattr(env, "_soleyaw_c0", None)
  if c0 is None:
    c0 = env._soleyaw_c0 = env.common_step_counter
  ramp = min(1.0, (env.common_step_counter - c0) / SOLEYAW_RAMP) if SOLEYAW_RAMP > 0 else 1.0
  return _stairs_only((w * loaded * on).sum(-1), env) * ramp


def stairs_sole_flat(env) -> torch.Tensor:
  """W_SOLEFLAT (< 0): tilt of each sole carrying > 10 % BW beyond SOLEFLAT_DEAD_R (roll) / _P (pitch), per
  SOLEFLAT_STD, squared, summed over the feet. Flat ground only (the sole frame is flat on it). The RL walkers land
  and stand on the sole's edge (Léo 2026-11-27: feet not flat at rest, poor foot placement)."""
  st = env._stairs
  pit, rol = _foot_tilt(env)
  if SOLEFLAT_REL and OBST_FRAC > 0:
    rp, rr, ok = _sole_ground_tilt(env)
    ok = ok & st.obst[:, None]
    pit, rol = torch.where(ok, rp, pit), torch.where(ok, rr, rol)
  e = (torch.relu(rol.abs() - SOLEFLAT_DEAD_R) / SOLEFLAT_STD) ** 2 + (torch.relu(pit.abs() - SOLEFLAT_DEAD_P) / SOLEFLAT_STD) ** 2
  thr = torch.where(st.pyr, SOLEFLAT_LOAD_ST, 0.1)[:, None] * BW
  on = st.load > thr
  if SOLEFLAT_LEAD:
    on = on & (st.load >= st.load.flip(-1))
  return _stairs_only((e * on).sum(-1), env)


def stairs_headhold(env) -> torch.Tensor:
  """W_HEADHOLD (< 0): |heading change since the segment start| (rad, linear) while a translation is commanded with no
  yaw. The robot test of gyaw 4000 / gcy 4500 (2026-11-25) drifted +4-9 deg per 3-6 s on forward; the OTRACK yaw
  kernel barely sees 0.02-0.05 rad/s against a 0.3 rad/s scale. Needs W_OPROG (the segment bookkeeping)."""
  st = env._stairs
  c = st.ocmd
  on = st.oseq & ~st.paused & (env.episode_length_buf >= st.cmd_on) & (c[:, :2] != 0).any(-1) & (c[:, 2] == 0)
  return _stairs_only((st.oyr - st.oyr0).abs() * on, env)


def stairs_step(env) -> torch.Tensor:
  """Per landing of a real step while asked to move: swing time (capped at 1 s) minus STEP_T0, paid only if the sole
  rose STEP_MIN_H during that swing (legged_gym feet air time with a height gate). fo/fp moved by sliding the feet
  (lift 0.1-0.6 cm): every air-time or landing reward was reachable with 1 mm lifts."""
  st = env._stairs
  on = (~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on))[:, None]
  ok = st.land & (st.land_h >= STEP_MIN_H) & on
  e = (st.swing_land.clamp(max=1.0) - STEP_T0) * ok
  return _stairs_only(e.sum(-1) / env.step_dt, env)


def stairs_inplace(env) -> torch.Tensor:
  """Per landing within INPL_D of that foot's previous one while asked to translate (Leo 2026-11-30: stepping in
  place is counterproductive). Turns and stops are free: they need it or cost nothing standing."""
  st = env._stairs
  on = ~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on) & (st.omni != 2)
  on = on & ~(st.oseq & (st.ocmd[:, :2] == 0).all(-1))
  return _stairs_only((st.inpl & on[:, None]).float().sum(-1) / env.step_dt, env)


def stairs_stop(env, std: float) -> torch.Tensor:
  st = env._stairs
  still = st.arrived
  if PAUSE_P > 0 or STAIR_PAUSE_P > 0:
    still = st.arrived | st.paused | ((env.episode_length_buf < st.cmd_on) & (env.episode_length_buf >= st.hold_end))
  r = still * torch.exp(-(st.v_ema**2).sum(-1) / std**2) * _stop_ramp(st)
  if STOP_DS:
    # rl29 det balanced on one leg after arrival: still on two feet costs ~0 (zero-action test), pay that.
    # Graded on the lighter foot's load (full at 25% BW): rl30's binary gate was never reached.
    r = r * (st.load.min(-1).values / (0.25 * BW)).clamp(0.0, 1.0)
  return _stairs_only(r, env)


def _stop_ramp(st) -> torch.Tensor | float:
  """Leo 2026-12-16: the robot may take its time to stop; paying stillness at once bought one long catch step."""
  return (st.t_stop / STOP_RAMP).clamp(0.0, 1.0) if STOP_RAMP > 0 else 1.0


def _still(env) -> torch.Tensor:
  st = env._stairs
  still = st.arrived
  if PAUSE_P > 0 or STAIR_PAUSE_P > 0:
    still = st.arrived | st.paused | ((env.episode_length_buf < st.cmd_on) & (env.episode_length_buf >= st.hold_end))
  return still


def stairs_rest_speed(env) -> torch.Tensor:
  """W_RESTV (< 0): rms speed of the twelve leg joints, rad/s, while the command is off, from 1 s after the stop, apart from the pushes. stairs_stop averages the
  speed of the body and leg_vibration starts at 4 Hz: neither saw pr1rk 37000 rock at 1.6 Hz after a walk, 1.7 deg/s in mjlab and 8 in mc_mujoco."""
  st, rob = env._stairs, env.scene["robot"]
  ids = getattr(env, "_leg_ids", None)
  if ids is None:
    ids = env._leg_ids = torch.tensor([i for i, n in enumerate(rob.joint_names) if any(k in n for k in ("CROTCH", "KNEE", "ANKLE"))], device=env.device)
  v = rob.data.joint_vel[:, ids].square().mean(-1).sqrt()
  return _stairs_only(_still(env) * (st.t_stop > 1.0) * v, env) * _not_pushed(env)


def stairs_stop_pose(env) -> torch.Tensor:
  """Stopped like slot 18 (tardis 2026-11-19): feet side by side (stagger along the heading, std 3 cm) at the nominal
  width (std 3 cm), CoM over the middle of the feet (std 2 cm; STOP_COM_X ahead of it: the feet are the ankle frames, and
  slot 18 rests with the CoM 4.6 cm ahead of them, so 0 paid gimpS for leaning back), both feet loaded. Paid only while the command is off.
  s50e stopped with the feet 6 cm staggered and rocked fore-aft instead of taking a closing step."""
  st = env._stairs
  robot = env.scene["robot"]
  fp = robot.data.body_link_pos_w[:, st.foot_ids, :2]
  q = robot.data.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  hf = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1)
  d = fp[:, 0] - fp[:, 1]
  dx = (d * hf).sum(-1)
  w = (-d[:, 0] * hf[:, 1] + d[:, 1] * hf[:, 0]).abs()
  com = robot.data.data.subtree_com[:, robot.data.indexing.root_body_id, :2]
  c = (com - fp.mean(1) - STOP_COM_X * hf).norm(dim=-1)
  k = torch.exp(-((dx / 0.03) ** 2) - ((w - STANCE_W0) / 0.03) ** 2 - (c / 0.02) ** 2)
  both = (st.load.min(-1).values / (0.25 * BW)).clamp(0.0, 1.0)
  return _stairs_only(_still(env) * k * both * _stop_ramp(st), env) * _land_ramp(env)  # ramped (tardis: full guards collapsed the copy)


def stairs_still_slip(env) -> torch.Tensor:
  """Horizontal speed of each foot carrying > 25 % BW while the command is off, m/s summed (weight < 0): a closing step
  must cost less than sliding a loaded foot back into place (s50e slid 13 cm after a release)."""
  st = env._stairs
  robot = env.scene["robot"]
  v = robot.data.body_link_lin_vel_w[:, st.foot_ids, :2].norm(dim=-1)
  loaded = st.load > 0.25 * BW
  return _stairs_only(_still(env) * (v * loaded).sum(-1), env) * _land_ramp(env)


def stairs_skim(env) -> torch.Tensor:
  """Within SKIM_T of leaving a standstill (and of entering one with SKIM_STOP): horizontal speed of each foot carrying < 25 % BW, times the shortfall of its
  height under SKIM_H (weight < 0, per metre skimmed). avgpuqm2 answers every command with one foot moved 3-5 cm in 0.12 s
  under 5 mm, then steps with the other one; slot 18 shifts its weight and steps (Leo 2026-12-14). The first form, per
  event and saturated from 2 cm of travel, gave no slope: wkvlk kept the gesture after 2000 its."""
  st = env._stairs
  robot = env.scene["robot"]
  h = robot.data.body_link_pos_w[:, st.foot_ids, 2] - 0.10 - env.scene["stairs_ground"].data.hit_pos_w[:, :2, 2]
  v = robot.data.body_link_lin_vel_w[:, st.foot_ids, :2].norm(dim=-1)
  e = v * (torch.relu(SKIM_H - h) / SKIM_H).clamp(max=1.0) * (st.load < 0.25 * BW)
  win = (st.t_go > 0) & (st.t_go <= SKIM_T)
  if SKIM_STOP:
    win = win | ((st.t_stop > 0) & (st.t_stop <= SKIM_T))
  return _stairs_only(e.sum(-1) * win, env)


def stairs_posture_drift(env) -> torch.Tensor:
  """Slow drift of the leg joints (PDRIFT_ALL: every joint) away from the default pose (PDRIFT_REF stance: the real standing posture while the command is off): their 1 s moving average of (q - q0), beyond a free
  band PDRIFT_FREE, in units of PDRIFT_STD, squared and summed (W_PDRIFT < 0; tardis 2026-11-26). Velocity actions hold
  wherever they are, so the posture random-walks into a fall (vcur 500: pitch +11 -> -8 deg, pelvis -7 cm); the gait's
  own oscillation averages out of the window, only the drift pays."""
  robot = env.scene["robot"]
  ids = getattr(env, "_pd_ids", None)
  if ids is None:
    legs = ("CROTCH", "KNEE", "ANKLE")
    ids = env._pd_ids = torch.tensor([i for i, n in enumerate(robot.joint_names)
                                      if PDRIFT_ALL or any(k in n for k in legs)], device=env.device)
  q = robot.data.joint_pos[:, ids]
  ema = getattr(env, "_pd_ema", None)
  if ema is None:
    ema = env._pd_ema = q.clone()
  a = min(1.0, env.step_dt / PDRIFT_TAU)
  fresh = (env.episode_length_buf <= 1)[:, None]
  env._pd_ema = torch.where(fresh, q, ema + a * (q - ema))
  q0 = robot.data.default_joint_pos[:, ids]
  if PDRIFT_REF == "stance":
    # Stance only while the command is off: slot 18 walks between the stance and q0 (knee +3.5, hip +3.2 deg over it).
    sr = getattr(env, "_pd_stance", None)
    if sr is None:
      sr = env._pd_stance = q0[:1].clone()
      for c, i in enumerate(ids.tolist()):
        n = robot.joint_names[i]
        k = n[2:] if n[:2] in ("L_", "R_") else n
        if k in STANCE_DEG:
          mirror = -1.0 if n.startswith("R_") and k in ("CROTCH_Y", "CROTCH_R", "ANKLE_R") else 1.0
          sr[0, c] = math.radians(mirror * STANCE_DEG[k])
    q0 = torch.where(_still(env)[:, None], sr, q0)
  d = env._pd_ema - q0
  free = getattr(env, "_pd_free", None)
  if free is None:
    leg = torch.tensor([any(k in robot.joint_names[i] for k in ("CROTCH", "KNEE", "ANKLE")) for i in ids.tolist()],
                       device=env.device)
    env._pd_leg = leg
    free = env._pd_free = torch.where(leg, PDRIFT_FREE, PDRIFT_FREE_UPPER)
  if PDRIFT_FREE_H > 0:
    lvl = env.scene.terrain.terrain_levels.float()
    h_cm = 100 * (H_RANGE[0] + lvl / max(ROWS - 1, 1) * (H_RANGE[1] - H_RANGE[0])) * env._stairs.pyr
    free = free + (PDRIFT_FREE_H * h_cm)[:, None] * env._pd_leg[None]
  e = torch.relu(d.abs() - free) / PDRIFT_STD
  r = (e**2).sum(-1)
  if not PDRIFT_STAIRS:
    r = r * ~env._stairs.on_st.bool()
  return r


def stairs_vrate(env) -> torch.Tensor:
  """Change of the measured joint velocity (mean over the policy step) between two policy steps, per joint in units
  of slot 18's p99 speed, squared and summed (W_VRATE < 0; tardis 2026-11-25). Slot 18 in mc_mujoco: 0.64 per step.
  The acceleration cost for velocity actions: action_rate on the sampled action bills the exploration noise itself
  (white noise at std 0.5 = 15 per step, 23x the slot-18 gait), while the posture filter keeps it out of the joints."""
  from mjlab.tasks.tracking.config.rhps1.hold_action import SLOT18_P99_VEL

  robot = env.scene["robot"]
  q = robot.data.joint_pos
  if getattr(env, "_vr_q", None) is None:
    env._vr_s = torch.tensor([SLOT18_P99_VEL.get(n, 1.0) for n in robot.joint_names], device=env.device)
    env._vr_q, env._vr_v = q.clone(), torch.zeros_like(q)
    return torch.zeros(env.num_envs, device=env.device)
  v = (q - env._vr_q) / env.step_dt
  e = (((v - env._vr_v) / env._vr_s) ** 2).sum(-1)
  env._vr_q, env._vr_v = q.clone(), v
  # Dead zone at slot 18's p95 (1.2): gi2 2500 reads 0.60 and velocity noise at std 0.5 reads 0.79, so a plain
  # cost would bill the exploration about as much as a slot-18 gait; only jerkier motion pays.
  return torch.relu(e - VRATE_DEAD) * (env.episode_length_buf >= 3)  # the first two differences straddle the reset


def stairs_otrack(env, grace: bool = True) -> torch.Tensor:
  """OSEQ envs while moving: body-frame velocity tracking, exp(-sum((v_i - target_i) / scale_i)^2 / OSEQ_STD^2), smoothed
  over OSEQ_TAU. Targets: sign x (fwd or back, side, yaw) speed; scale = side speed for vx, vy and yaw speed for wz.
  t3 (positional goals) learned not to fall by not moving: a speed target pays the motion itself.
  OSEQ_GRACE: leaving a standstill, full pay to any speed between 0 and the target for that long, then the lower bound
  rises to the target over OSEQ_WIN (Leo 2026-12-14: time to shift the weight; paid from the first instant, the policy
  kicked one foot off the ground to leave at 0.4 s, slot 18 at 1 s)."""
  st = env._stairs
  on = ~st.paused & (env.episode_length_buf >= st.cmd_on) & st.oseq & (st.ocmd != 0).any(-1)
  c = st.ocmd
  vx = torch.where(c[:, 0] > 0, OSEQ_V[0], OSEQ_V[1]) * c[:, 0]
  tgt = torch.stack([vx, OSEQ_V[2] * c[:, 1], OSEQ_V[3] * c[:, 2]], 1)
  sc = torch.tensor([OSEQ_V[2], OSEQ_V[2], OSEQ_V[3]], device=c.device)
  if grace and OSEQ_GRACE > 0:
    lo = ((st.t_go - OSEQ_GRACE) / max(OSEQ_WIN, OSEQ_TAU)).clamp(0.0, 1.0)
    k = ((st.ov * tgt / sc**2).sum(-1) / ((tgt / sc) ** 2).sum(-1).clamp(min=1e-6))  # share of the target reached
    tgt = tgt * torch.where(lo < 1.0, torch.minimum(torch.maximum(k, lo), torch.ones_like(k)), torch.ones_like(k))[:, None]
  e = (((st.ov - tgt) / sc) ** 2).sum(-1)
  return torch.exp(-e / OSEQ_STD**2) * on


def stairs_same_tread(env) -> torch.Tensor:
  """Stopped with both feet loaded on one tread (Leo: preferred, one foot per tread allowed)."""
  st = env._stairs
  robot = env.scene["robot"]
  span = PLATFORM / 2 + (st.nsteps - 1) * st.tread
  sf = ((robot.data.body_link_pos_w[:, st.foot_ids, :2] - st.center[:, None]) * st.u[:, None]).sum(-1) - span[:, None]
  lvl = (-sf / st.tread.clamp(min=1e-3)[:, None]).ceil().clamp(0, NSTEPS)
  both = (st.load > 0.25 * BW).all(-1)
  return _stairs_only((st.paused & both & (lvl[:, 0] == lvl[:, 1])).float(), env)


def stairs_stall(env) -> torch.Tensor:
  """No centimetre gained for STALL_S while asked to go: pauses are free, standing is not. STALL_DESC_X scales it on
  descents: rl46 froze on the top platform, 8 s of stall (discounted ~-130) being cheaper than a fall (-200)."""
  st = env._stairs
  idle = (env.episode_length_buf - st.last_gain).float() * env.step_dt > STALL_S
  x = torch.where(st.climb, 1.0, STALL_DESC_X) if STALL_DESC_X != 1.0 else 1.0
  return _stairs_only(idle.float() * x, env)


def stairs_overspeed(env) -> torch.Tensor:
  st = env._stairs
  vm = VMAX
  if OSEQ_SPEED:  # the limit follows the speed asked, with the same margin
    c = st.ocmd
    v = torch.stack([torch.where(c[:, 0] > 0, OSEQ_V[0], OSEQ_V[1]) * c[:, 0], OSEQ_V[2] * c[:, 1]], 1).norm(dim=-1)
    vm = VMAX * (v / OSEQ_V[0]).clamp(min=1.0)
  return _stairs_only(((st.v_ema.norm(dim=-1) - vm).clamp(min=0.0) / VMAX) ** 2, env)


def stairs_fall_cost(env) -> torch.Tensor:
  """One-shot on a fall (weight = the cost). FALL_S0 < 1: cheap falls first, so a scratch run
  lunges forward before it must walk (rl16 at full cost froze)."""
  s = FALL_S0 + (1.0 - FALL_S0) * _land_ramp(env) if FALL_S0 < 1 else 1.0
  return env.termination_manager.terminated.float() / env.step_dt * s


def stairs_heading(env, std: float) -> torch.Tensor:
  st = env._stairs
  q = env.scene["robot"].data.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  e = torch.atan2(torch.sin(yaw - torch.atan2(st.face[:, 1], st.face[:, 0])),
                  torch.cos(yaw - torch.atan2(st.face[:, 1], st.face[:, 0])))
  return _stairs_only(torch.exp(-(e**2) / std**2), env)


def stairs_heading_err(env) -> torch.Tensor:
  """Heading error to the stairs axis beyond HEAD_DB, rad, linear (weight < 0). ap5's stronger heading reward (W 2, std 0.7)
  paid standing aligned at 2/s and froze the run: a cost has no value for standing still."""
  st = env._stairs
  q = env.scene["robot"].data.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  d = yaw - torch.atan2(st.face[:, 1], st.face[:, 0])
  e = torch.atan2(torch.sin(d), torch.cos(d)).abs()
  return _stairs_only(torch.relu(e - HEAD_DB), env)


def stairs_alive(env) -> torch.Tensor:
  return env._stairs.is_stairs.float()


def stairs_arrival(env) -> torch.Tensor:
  """One-shot: worth its weight once per episode (reward = value * weight * dt)."""
  if SETTLE_T > 0:
    # Paid once still on two feet after the goal: rl21-32 crossed it and balanced on one leg.
    return env._stairs.settled_now.float() / env.step_dt
  return env._stairs.arrived_now.float() / env.step_dt


def _feet(env):
  s = env.scene["stairs_feet"].data
  n = s.normal
  f = s.force
  found = s.found > 0
  fn = (f * n).sum(-1).abs() * found
  return s.pos, n, f, found, fn


# Walking envelope of slot 18 (the best real-robot copy, 2026-10-29_06-55-45 model_12499) measured in this env
# on flat tiles (training randomization, its KI 2 ankle plant): free inside, squared beyond, ramped over BWC_RAMP
# env steps (Leo, 2026-11-11: guide the learning into a minimal admissible walking mode, freeze nothing).
# Knee and hip positions stay free: stairs need more than flat walking. rl41 on 2-4 cm stairs: ankle pitch speed
# p99 3.66 vs 1.41, hip pitch 2.1 vs 1.0, ankle pitch -82..-12 vs -36..-13 deg, swing sole 39 / 18 vs 12 / 5.5 deg.
BWC_JV = {"KNEE_P": 1.76, "ANKLE_P": 1.41, "CROTCH_P": 1.00, "CROTCH_R": 0.71, "ANKLE_R": 1.10, "CROTCH_Y": 0.70}
BWC_JV_MARGIN = float(_env("BWC_JV_MARGIN", "1.5"))
BWC_ANKLE_P = (math.radians(-36.2 - float(_env("BWC_ANKLE_P_MARGIN", "12"))),
               math.radians(-12.7 + float(_env("BWC_ANKLE_P_MARGIN", "12"))))
BWC_ANKLE_R = math.radians(12.4 + 5.0)
BWC_SWING_PITCH = math.radians(12.3 + 10.0)  # swing sole vs horizontal
BWC_SWING_ROLL = math.radians(5.5 + 4.0)
BWC_COP_X = (-0.009 - 0.02, 0.065 + 0.02)  # m, loaded foot's CoP in the ankle frame (BWC LIPM ZMP); slot 18 itself
BWC_COP_Y = 0.048 + 0.015  # reaches the sole edges at heel strike / toe-off, so this one does not discriminate
BWC_RAMP = float(_env("BWC_RAMP", "24000"))
BWC_RAMP_OFF = float(_env("BWC_RAMP_OFF", "0"))  # env steps of the BWC ramp already done (resume)


def _bwc_ramp(env, key: str) -> float:
  if AUTO:
    return _auto_base(env)
  c0 = getattr(env, key, None)
  if c0 is None:
    c0 = env.common_step_counter
    setattr(env, key, c0)
  return min(1.0, (env.common_step_counter - c0 + BWC_RAMP_OFF) / BWC_RAMP) if BWC_RAMP > 0 else 1.0


def _leg_ids(env, groups):
  key = "_bwc_ids_" + "_".join(groups)
  if not hasattr(env, key):
    names = env.scene["robot"].joint_names
    ids = [i for i, n in enumerate(names) if any(n.endswith(g) for g in groups)]
    grp = [next(g for g in groups if names[i].endswith(g)) for i in ids]
    setattr(env, key, (torch.tensor(ids, device=env.device), grp))
  return getattr(env, key)


def stairs_bwc_jvel(env) -> torch.Tensor:
  """Leg joint speed beyond BWC_JV_MARGIN x slot 18's p99, per joint, in units of that p99."""
  ids, grp = _leg_ids(env, tuple(BWC_JV))
  cap = getattr(env, "_bwc_jv_cap", None)
  if cap is None:
    cap = env._bwc_jv_cap = torch.tensor([BWC_JV[g] for g in grp], device=env.device)
  qd = env.scene["robot"].data.joint_vel[:, ids].abs()
  e = (torch.relu(qd - BWC_JV_MARGIN * cap) / cap) ** 2
  return _stairs_only(e.sum(-1), env) * _bwc_ramp(env, "_bwc_c0_jv")


def stairs_bwc_ankle(env) -> torch.Tensor:
  """Ankle pitch outside slot 18's range + margin, roll beyond its p99 + 5 deg, per 10 / 5 deg."""
  ip, _ = _leg_ids(env, ("ANKLE_P",))
  ir, _ = _leg_ids(env, ("ANKLE_R",))
  q = env.scene["robot"].data.joint_pos
  p = q[:, ip]
  ep = (torch.relu(BWC_ANKLE_P[0] - p) + torch.relu(p - BWC_ANKLE_P[1])) / math.radians(10.0)
  er = torch.relu(q[:, ir].abs() - BWC_ANKLE_R) / math.radians(5.0)
  return _stairs_only((ep**2).sum(-1) + (er**2).sum(-1), env) * _bwc_ramp(env, "_bwc_c0_ank")


def _foot_tilt(env):
  q = env.scene["robot"].data.body_link_quat_w[:, env._stairs.foot_ids]  # wxyz
  w, x, y, z = q.unbind(-1)
  return torch.asin((2 * (x * z - w * y)).clamp(-1, 1)), torch.asin((2 * (y * z + w * x)).clamp(-1, 1))


def _sole_ground_tilt(env):
  """(n, 2) pitch and roll (rad) of each sole against the plane under it, least squares on its 6 rays in the foot frame,
  and whether these hits are one plane within 4 mm (False over an edge)."""
  d = env.scene["stairs_soles"].data
  b = d.distances.shape[0]
  rob = env.scene["robot"].data
  p, q = rob.body_link_pos_w[:, env._stairs.foot_ids], rob.body_link_quat_w[:, env._stairs.foot_ids]
  h = d.hit_pos_w.view(b, 2, -1, 3) - p[:, :, None]
  qi = torch.cat((q[..., :1], -q[..., 1:]), -1)[:, :, None].expand(-1, -1, h.shape[2], -1)
  v = _rotate(qi, h)  # hits in the foot frame
  v = v - v.mean(2, keepdim=True)
  x, y, z = v.unbind(-1)
  xx, yy, xy = (x * x).sum(-1), (y * y).sum(-1), (x * y).sum(-1)
  det = (xx * yy - xy * xy).clamp(min=1e-9)
  gx = ((x * z).sum(-1) * yy - (y * z).sum(-1) * xy) / det
  gy = ((y * z).sum(-1) * xx - (x * z).sum(-1) * xy) / det
  res = (z - gx[..., None] * x - gy[..., None] * y).abs().max(-1).values
  ok = (res < 0.004) & (d.distances.view(b, 2, -1) >= 0).all(-1)
  return torch.atan(gx), torch.atan(gy), ok


def stairs_bwc_swing_foot(env) -> torch.Tensor:
  """Swing sole tilted beyond slot 18's (pitch 22, roll 9.5 deg), per 10 / 5 deg: no toes-up riser dodging."""
  st = env._stairs
  pit, rol = _foot_tilt(env)
  sw = (st.load < UP_LOAD).float() if hasattr(st, "load") and st.load is not None else 1.0
  e = (torch.relu(pit.abs() - BWC_SWING_PITCH) / math.radians(10.0)) ** 2 + (
    torch.relu(rol.abs() - BWC_SWING_ROLL) / math.radians(5.0)) ** 2
  return _stairs_only((e * sw).sum(-1), env) * _bwc_ramp(env, "_bwc_c0_sw")


def _cop(env):
  """Centre of pressure of each foot in its ankle frame (fore-aft, lateral; m) and its load (N)."""
  pos, _, _, _, fn = _feet(env)
  b = fn.shape[0]
  fn = fn.view(b, 2, -1)
  pos = pos.view(b, 2, -1, 3)
  load = fn.sum(-1)
  cop = (pos * fn[..., None]).sum(-2) / load.clamp(min=1e-6)[..., None]
  robot = env.scene["robot"]
  idx = env._stairs.foot_ids
  a = robot.data.body_link_pos_w[:, idx]
  q = robot.data.body_link_quat_w[:, idx]
  w, x, y, z = q.unbind(-1)
  fx = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), -1)
  fy = torch.stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), -1)
  d = cop - a
  return (d * fx).sum(-1), (d * fy).sum(-1), load


def stairs_bwc_cop(env) -> torch.Tensor:
  """Loaded foot's centre of pressure outside the BWC's ZMP zone (+2 cm fore-aft, +1.5 cm lateral), in the
  ankle frame, per 2 / 1.5 cm."""
  rx, ry, load = _cop(env)
  e = ((torch.relu(BWC_COP_X[0] - rx) + torch.relu(rx - BWC_COP_X[1])) / 0.02) ** 2 + (
    torch.relu(ry.abs() - BWC_COP_Y) / 0.015) ** 2
  on = (load > 0.15 * BW).float()
  return _stairs_only((e * on).sum(-1), env) * _bwc_ramp(env, "_bwc_c0_cop")


def stairs_even_feet(env) -> torch.Tensor:
  """Standing, command off, both feet loaded: the two feet should carry the robot alike. Gap between their centres of
  pressure (per 8 cm fore-aft, 6 cm lateral, mirrored) and between their loads (per 30 % BW), squared, at most 4 (weight < 0).
  The real robot presses its left toe and its right heel (legs 0.6 deg apart, 14 logs)."""
  rx, ry, load = _cop(env)
  e = ((rx[:, 0] - rx[:, 1]) / 0.08) ** 2 + (ry.sum(-1) / 0.06) ** 2 + ((load[:, 0] - load[:, 1]) / (0.3 * BW)) ** 2
  both = (load > 0.15 * BW).all(-1)
  return _stairs_only(_still(env) * both * e.clamp(max=4.0), env)


def stairs_riser_kick(env) -> torch.Tensor:
  """Force on the feet from near-vertical faces (risers, nosing edges), in body weights."""
  _, n, f, found, _ = _feet(env)
  side = (n[..., 2].abs() < 0.5) & found
  r = (f.norm(dim=-1) * side).sum(-1) / BW
  return _stairs_only(r, env)


def stairs_leg_contact(env) -> torch.Tensor:
  d = env.scene["stairs_legs"].data
  r = (d.force.norm(dim=-1) > 1.0).float().sum(-1)
  return _stairs_only(r, env)


def stairs_foot_tip(env) -> torch.Tensor:
  """Stance foot rotating about a horizontal axis: tipping over an edge or rocking heel/toe."""
  _, n, _, found, fn = _feet(env)
  b = fn.shape[0]
  load = fn.view(b, 2, -1).sum(-1)
  robot = env.scene["robot"]
  idx = env._stairs.foot_ids
  w = robot.data.body_link_ang_vel_w[:, idx, :2].norm(dim=-1)
  return _stairs_only((w * (load > 50.0)).sum(-1), env)


def _hull_margin(pts: torch.Tensor, valid: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Signed distance-like margin of x [B,2] to the convex hull of the valid pts [B,K,2].

  A pair (i, j) is a CCW hull edge when every valid point lies left of it; the margin
  is the minimum over hull edges of the signed distance to the edge line (> 0 inside).
  """
  d = pts[:, None, :, :] - pts[:, :, None, :]  # [B,i,j,2] = pj - pi
  length = d.norm(dim=-1)
  rel = pts[:, None, :, :] - pts[:, :, None, :]  # pk - pi, indexed [B,i,k]
  cross = d[:, :, :, None, 0] * rel[:, :, None, :, 1] - d[:, :, :, None, 1] * rel[:, :, None, :, 0]
  ok_k = (cross >= -1e-5) | ~valid[:, None, None, :]
  edge = ok_k.all(-1) & valid[:, :, None] & valid[:, None, :] & (length > 2e-3)
  xr = x[:, None, None, :] - pts[:, :, None, :]
  sd = (d[..., 0] * xr[..., 1] - d[..., 1] * xr[..., 0]) / length.clamp(min=1e-6)
  sd = torch.where(edge, sd, torch.full_like(sd, 1e3))
  m = sd.flatten(1).min(-1).values
  has = edge.flatten(1).any(-1)
  return torch.where(has, m, torch.full_like(m, -0.05)), has


SOLE_RAY_DEPTH = 0.097 + 0.012  # ankle to sole bottom, plus 1.2 cm of allowed gap


def _support(env):
  """Points of the soles actually resting on something: 6 rays per foot from the
  ankle along the foot's -z, kept when the foot is loaded and the ray lands within
  1.2 cm of the sole. Over a nosing the rays past the edge fall to the step below.
  Returns the points [B,12,3], their validity and the per-foot load flag [B,2]."""
  d = env.scene["stairs_soles"].data
  b = d.distances.shape[0]
  _, _, _, _, fn = _feet(env)
  loaded = fn.view(b, 2, -1).sum(-1) > 10.0
  hit = (d.distances >= 0) & (d.distances < SOLE_RAY_DEPTH)
  valid = hit & loaded.repeat_interleave(d.distances.shape[1] // 2, dim=1)
  return d.hit_pos_w, valid, loaded


def stairs_swing_clearance(env) -> torch.Tensor:
  """Swing foot over what lies under and just ahead of it (toe + 10 cm), when that is
  higher than the ground under the ankle: +1 at 3 cm over the top, 0 level, -1 below.
  Gives the lift a gradient where the blind gait would stall or stub."""
  st = env._stairs
  robot = env.scene["robot"]
  b = robot.data.root_link_pos_w.shape[0]
  fp = robot.data.body_link_pos_w[:, st.foot_ids]
  scan = env.scene["stairs_scan"].data.hit_pos_w
  q = robot.data.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  c, sn = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
  rx = scan[:, None, :, 0] - fp[:, :, None, 0]
  ry = scan[:, None, :, 1] - fp[:, :, None, 1]
  lx, ly = c * rx + sn * ry, -sn * rx + c * ry
  win = (lx > -0.10) & (lx < 0.23) & (ly.abs() < 0.07)
  top = torch.where(win, scan[:, None, :, 2], torch.full_like(lx, -1e3)).max(-1).values
  ground = env.scene["stairs_ground"].data.hit_pos_w[:, :2, 2]
  ahead = win.any(-1) & (top > ground + 0.01)
  _, _, _, _, fn = _feet(env)
  loaded = fn.view(b, 2, -1).sum(-1) > 10.0
  on = ~loaded & ahead & (env.episode_length_buf >= st.cmd_on)[:, None] & ~st.arrived[:, None] & ~st.paused[:, None]
  if CLEAR_FWD:
    # rl12 stepped in place at the riser, feet high, for +3.3/s: only a foot moving toward the goal counts.
    fv = (robot.data.body_link_lin_vel_w[:, st.foot_ids, :2] * st.face[:, None]).sum(-1)
    on = on & (fv > 0.05)
  if CLEAR_TOE > 0:
    v = (robot.data.body_link_lin_vel_w[:, st.foot_ids, :2] * st.face[:, None]).sum(-1)
    if CLEAR_ONCE:
      # st.clear_back: metres each foot went back and has not covered again, 0.5 at most (a walk asked backwards does not weigh on the next one)
      ds, back = v * env.step_dt, st.clear_back * (env.episode_length_buf > 1)[:, None]
      st.clear_back = (back - ds).clamp(0.0, 0.5)
      v = (ds - back).clamp(min=0.0) / env.step_dt
    v = v.clamp(0.0, 1.0) / 0.4
    return _stairs_only((((_sole_low(env) - top) / CLEAR_TOE).clamp(-1.0, 1.0) * v * on).sum(-1), env)
  r = ((fp[..., 2] - 0.10 - top) / 0.03).clamp(-1.0, 1.0)
  return _stairs_only((r * on).sum(-1), env)


def stairs_double_support(env) -> torch.Tensor:
  """Both feet loaded: the copy's double_support needs the reference and is masked here,
  and slip_speed / no_slip alone push the gait to 86 % single support."""
  st = env._stairs
  b = env.scene["robot"].data.root_link_pos_w.shape[0]
  _, _, _, _, fn = _feet(env)
  both = (fn.view(b, 2, -1).sum(-1) > 10.0).all(-1)
  return _stairs_only((both & (env.episode_length_buf >= st.hold_end)).float(), env)


def _rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """Rotate v (..., 3) by unit quaternions q (..., 4), wxyz."""
  w, u = q[..., :1], q[..., 1:]
  t = 2.0 * torch.cross(u, v, dim=-1)
  return v + w * t + torch.cross(u, t, dim=-1)


_SOLE_PTS = ((-0.1025, 0.0, -0.10), (0.1325, 0.0, -0.10))  # heel, toe of the contact pads, ankle-pitch frame


def _sole_low(env) -> torch.Tensor:
  """(n, 2) height of the lowest end (heel or toe) of each sole."""
  rob, ids = env.scene["robot"].data, env._stairs.foot_ids
  p, q = rob.body_link_pos_w[:, ids], rob.body_link_quat_w[:, ids]
  pts = torch.tensor(_SOLE_PTS, device=p.device).expand(*p.shape[:2], 2, 3)
  return p[..., 2] + _rotate(q[:, :, None].expand(-1, -1, 2, -1), pts)[..., 2].min(-1).values


def sole_overhang(env) -> torch.Tensor:
  """(n, 2) m of each sole past the outer edge of the level it stands on, along the stairs axis (0 off stair tiles).
  The level is the one under the sole's innermost point (1 cm tolerance for a toe against a riser); the pyramid's
  far side is mirrored."""
  st = env._stairs
  rob = env.scene["robot"]
  p = rob.data.body_link_pos_w[:, st.foot_ids]  # (n, 2, 3)
  q = rob.data.body_link_quat_w[:, st.foot_ids]
  pts = torch.tensor(_SOLE_PTS, device=p.device)  # (2, 3)
  w = _rotate(q[:, :, None].expand(-1, -1, 2, -1), pts.expand(*p.shape[:2], 2, 3)) + p[:, :, None]
  s = ((w[..., :2] - st.center[:, None, None]) * st.u[:, None, None]).sum(-1)  # (n, 2, 2)
  side = torch.sign(((p[..., :2] - st.center[:, None]) * st.u[:, None]).sum(-1))
  side = torch.where(side == 0, torch.ones_like(side), side)
  s = s * side[..., None]
  smin, smax = s.min(-1).values, s.max(-1).values
  tread = st.tread[:, None]
  k = torch.ceil((smin - PLATFORM / 2 - 0.01) / tread).clamp(min=0)
  edge = torch.where(k >= st.nsteps[:, None], torch.full_like(smin, float("inf")), PLATFORM / 2 + k * tread)
  return torch.relu(smax - edge) * st.pyr.float()[:, None]


def stairs_overhang(env) -> torch.Tensor:
  """W_OVERHANG (< 0): loaded sole past its level's edge (sole_overhang) beyond OVERHANG_FREE, per 5 cm, linear,
  per foot. tSeA 24000 descended with 10-18 cm of its 23.5 cm sole past the nosing (mc_mujoco, Léo 2026-11-30);
  stairs_foothold is free up to half the sole."""
  over = torch.relu(sole_overhang(env) - OVERHANG_FREE) / 0.05
  loaded = (env._stairs.load > 0.1 * BW).float()
  return _stairs_only((over * loaded).sum(-1), env)


# EDGE_M: room (m) kept around every edge, in length and in height, sized on the error of the map. The climbing policies clear the front edge of a block by 0 to 1 cm and
# land with 2 to 8 cm of sole over the void (mc_mujoco, 2026-12-26): a map 2 cm too low makes them trip on the first footfall, before any check can act.
EDGE_M = float(_env("EDGE_M", "0.04"))
# EDGE_UP=1: stairs_edge_swing only where the ground rises in front of the foot. Without it every foot that lifts off a slight slope, leaves the top or steps down also pays,
# although it can catch nothing: 2.4/s on terrains without an edge, which a robot standing before the block does not pay; vt2 stopped before it 4 times in 8 with a right map.
EDGE_UP = _env("EDGE_UP", "0") == "1"


def _edge_cells(env, m=EDGE_M):
  """True heights around each sole, seen from the foot: cells within m of its outline fore and aft [B,2,C], and the sole's height."""
  st, robot = env._stairs, env.scene["robot"]
  fp, q = robot.data.body_link_pos_w[:, st.foot_ids], robot.data.body_link_quat_w[:, st.foot_ids]
  scan = env.scene["stairs_scan"].data.hit_pos_w
  yaw = torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))
  c, sn = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
  rx, ry = scan[:, None, :, 0] - fp[..., None, 0], scan[:, None, :, 1] - fp[..., None, 1]
  lx, ly = c * rx + sn * ry, -sn * rx + c * ry
  win = (lx > _SOLE_PTS[0][0] - m) & (lx < _SOLE_PTS[1][0] + m) & (ly.abs() < 0.07)
  return win, scan[:, None, :, 2].expand_as(lx), fp[..., 2] - 0.10


def stairs_edge_stance(env) -> torch.Tensor:
  """W_EDGEST (< 0): loaded sole with an edge within EDGE_M of its outline: share of the cells there that are not at its level. Off on ramps."""
  win, z, sole = _edge_cells(env)
  bad = win & ((z - sole[..., None]).abs() > 0.015)
  loaded = (env._stairs.load > 0.1 * BW).float()
  return _stairs_only((bad.sum(-1) / win.sum(-1).clamp(min=1) * loaded).sum(-1) * ~env._stairs.gable, env)


DEEP_OUT = tuple(float(x) for x in _env("DEEP_OUT", "0.04,0.16").split(","))  # m of sole over the lower side: full pay up to the first, nothing from the second


def stairs_deep(env) -> torch.Tensor:
  """W_DEEP (> 0), paid once per level: first landing on ground higher than any this episode, by the sole over the lower side (DEEP_OUT). Off on ramps.
  mc_mujoco, 6.5 cm block, right map, 369 runs of all policies: 7 % of falls when the heel sticks out by at most 8 cm at that landing, 50 % beyond."""
  st = env._stairs
  win, z, _ = _edge_cells(env, 0.0)
  top = torch.where(win, z, torch.full_like(z, -1e3)).max(-1).values  # [B, 2]
  fresh = env.episode_length_buf <= 1
  low = torch.where((top > -100).all(-1), top.min(-1).values, top.max(-1).values)
  st.gmax = torch.where(fresh, low, st.gmax) if hasattr(st, "gmax") else low
  rise = top - st.gmax[:, None]
  new = st.land & (rise > 0.004) & (rise < 0.3) & ~fresh[:, None]
  out = 0.235 * (win & (z < (top - 0.5 * rise)[..., None])).sum(-1) / win.sum(-1).clamp(min=1)
  out = torch.where(st.pyr[:, None], sole_overhang(env), out)  # exact on the pyramids; the scan has 5 cm cells
  r = (((DEEP_OUT[1] - out) / (DEEP_OUT[1] - DEEP_OUT[0])).clamp(0.0, 1.0) * new).max(-1).values
  up = new.any(-1)
  st.gmax = torch.where(st.land, top, torch.full_like(top, -1e3)).max(-1).values.maximum(st.gmax)
  if DEEP_STEP[1] > 0:  # deep by standing close to the edge, not by a lunge
    r = r * ((DEEP_STEP[1] - _step_ahead(env)) / (DEEP_STEP[1] - DEEP_STEP[0])).clamp(0.0, 1.0)
  if DEEP_COMMIT > 0:
    d = _capture_ahead(env).flip(1)  # of the foot that carried until now
    hold = (1.0 - d / DEEP_COMMIT).clamp(0.0, 1.0)
    if DEEP_FLAT[1] > 0:  # vt8 reached far ahead with the foot pitched by 12 deg to be paid at the first touch
      pit, rol = _foot_tilt(env)
      rp, rr, ok = _sole_ground_tilt(env)
      ok = ok & st.obst[:, None]
      tilt = torch.maximum(torch.where(ok, rp, pit).abs(), torch.where(ok, rr, rol).abs())
      hold = hold * ((DEEP_FLAT[1] - tilt) / (DEEP_FLAT[1] - DEEP_FLAT[0])).clamp(0.0, 1.0)
    # The way down pays too, once per level left: the whole sole on lower ground (top is then the lower level).
    gmin = torch.where(fresh, top.max(-1).values, st.gmin) if hasattr(st, "gmin") else top.max(-1).values
    down = st.land & (top < gmin[:, None] - 0.01) & (top > -100) & ~fresh[:, None]
    rise_top = torch.where(new, top, torch.full_like(top, -1e3)).max(-1).values
    st.gmin = torch.where(up, rise_top, torch.where(down, top, gmin[:, None].expand_as(top)).min(-1).values)
    r = torch.where(up, (r[:, None] * hold * new).max(-1).values, (hold * down).max(-1).values)
  return _stairs_only(r * ~st.gable, env) / env.step_dt


# The bench (2026-12-28, vt7's 90000): at the landing the capture point is 3 to 6 cm past the toe of the carrying foot on the flat, 11 cm on the way up a 6.5 cm block and 16 cm on the way down.
# The robot is committed before the ground confirms the map: a block missing, unseen or 2 cm off makes it fall.
DEEP_COMMIT = float(_env("DEEP_COMMIT", "0"))  # m, > 0: stairs_deep times 1 with the capture point behind that toe, 0 this far past it, and also paid on the way down
DEEP_FLAT = tuple(math.radians(float(x)) for x in _env("DEEP_FLAT", "0,0").split(","))  # deg, with DEEP_COMMIT: full pay for a foot landing up to the first tilt, nothing from the second. 0,0: off
COMMIT_CAP = float(_env("COMMIT_CAP", "0.15"))  # m, stairs_commit saturates
# vt9 (2026-12-28): paid for the whole sole on the block, it waited 9 to 13 cm from the edge and lunged by 25 to 39 cm. Overhang = sole (23.5) + gap to the edge - step.
DEEP_STEP = tuple(float(x) for x in _env("DEEP_STEP", "0,0").split(","))  # m from foot to foot along the heading at the first landing on a level: stairs_deep in full up to the first, nothing from the second. 0,0: off


def _step_ahead(env) -> torch.Tensor:
  """(n,) m between the two ankles along the heading of the pelvis."""
  st, rob = env._stairs, env.scene["robot"].data
  p, b = rob.body_link_pos_w[:, st.foot_ids, :2], rob.root_link_quat_w
  yaw = torch.atan2(2 * (b[:, 0] * b[:, 3] + b[:, 1] * b[:, 2]), 1 - 2 * (b[:, 2] ** 2 + b[:, 3] ** 2))
  return ((p[:, 0] - p[:, 1]) * torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)).sum(-1).abs()


def _capture_ahead(env) -> torch.Tensor:
  """(n, 2) m of the capture point past the toe of each foot, along the heading of the pelvis."""
  st, rob = env._stairs, env.scene["robot"].data
  q, p, com = rob.body_link_quat_w[:, st.foot_ids], rob.body_link_pos_w[:, st.foot_ids], _com(env)
  toe = p + _rotate(q, torch.tensor(_SOLE_PTS[1], device=p.device).expand_as(p))
  h = (com[:, None, 2] - toe[..., 2]).clamp(min=0.3)
  cp = com[:, None, :2] + st.com_vel[:, None, :2] / torch.sqrt(9.81 / h)[..., None]
  b = rob.root_link_quat_w
  yaw = torch.atan2(2 * (b[:, 0] * b[:, 3] + b[:, 1] * b[:, 2]), 1 - 2 * (b[:, 2] ** 2 + b[:, 3] ** 2))
  return ((cp - toe[..., :2]) * torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)[:, None]).sum(-1)


def _edge_near(env) -> torch.Tensor:
  """An edge under or just in front of the robot, real or drawn by a ghost."""
  rob = env.scene["robot"].data
  p, b, scan = rob.root_link_pos_w, rob.root_link_quat_w, env.scene["stairs_scan"].data.hit_pos_w
  yaw = torch.atan2(2 * (b[:, 0] * b[:, 3] + b[:, 1] * b[:, 2]), 1 - 2 * (b[:, 2] ** 2 + b[:, 3] ** 2))
  c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
  r = scan[..., :2] - p[:, None, :2]
  x, y = c * r[..., 0] + s * r[..., 1], c * r[..., 1] - s * r[..., 0]
  win = (x > -0.15) & (x < 0.45) & (y.abs() < 0.25)
  z = scan[..., 2]
  near = torch.where(win, z, torch.full_like(z, -1e3)).max(-1).values - torch.where(win, z, torch.full_like(z, 1e3)).min(-1).values > 0.015
  w = getattr(env, "_scan_wrong", None)
  if w is not None:
    g = w["box"][:, :2] - p[:, :2]
    near = near | ((w["kind"] == 4) & w["on"] & (g.norm(dim=-1) < w["box"][:, 3] + 0.45))
  return near


def stairs_commit(env) -> torch.Tensor:
  """W_COMMIT (< 0): on one foot near an edge, capture point past the toe of that foot, per 5 cm. The robot can still stop there if the ground is not where the map says."""
  st = env._stairs
  up = st.load <= 10.0
  one = up.sum(-1) == 1
  d = torch.where(up, torch.zeros_like(st.load), _capture_ahead(env)).sum(-1).clamp(0.0, COMMIT_CAP) / 0.05
  return _stairs_only(d * one * _edge_near(env) * (env.episode_length_buf >= st.cmd_on) * ~st.gable, env)


# CAPT_IN: m, how far inside the carried part of the sole the capture point must be when a single foot is on the ground. mc_mujoco, 6.5 cm block, right map, 503 single supports on the block and
# just behind it (2026-12-29), lost within 1.5 s: 18 of the 20 where the point is more than 2 cm outside when the other foot leaves, 7 of 13 from 1 to 2 cm, 3 of the 470 others.
# On the way down the feet land 4 cm closer to each other than on flat ground and the point is 4 to 8 cm outside of the ankle: 8 falls of 10 beyond 6.5 (the sole ends at 5), 2 of 33 below.
CAPT_IN = float(_env("CAPT_IN", "0.02"))
CAPT_CAP = float(_env("CAPT_CAP", "0.10"))
# CAPT_AHEAD=1: also a point past the front of that ground (toe, or far edge of a block) while the toe of the other foot is still behind it. Same bench, vt12's 96000 on a block 1 m wide: past the
# far edge by more than 4 cm when the other foot leaves, 13 lost of 13, all forwards; otherwise 1 of 89. A normal step costs nothing: the other foot is there before the point leaves the ground.
CAPT_AHEAD = _env("CAPT_AHEAD", "0") == "1"


def stairs_capture_single(env) -> torch.Tensor:
  """W_CAPT (< 0): on one foot, capture point behind the ground that carries the sole or on its outer side, where no step of the other foot can catch the robot, from CAPT_IN inside, per 5 cm.
  CAPT_AHEAD: also past its front, as long as the other foot is not there."""
  st, rob = env._stairs, env.scene["robot"].data
  d = env.scene["stairs_carry"].data
  p, q = rob.body_link_pos_w[:, st.foot_ids], rob.body_link_quat_w[:, st.foot_ids]
  n, r = p.shape[0], d.distances.shape[1] // 2
  ok = ((d.distances >= 0) & (d.distances < SOLE_RAY_DEPTH)).view(n, 2, r)
  ax = [_rotate(q, torch.tensor(v, device=p.device).expand_as(p))[..., :2] for v in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]
  fwd, out = (a / a.norm(dim=-1, keepdim=True).clamp(min=1e-3) for a in ax)
  out = out * torch.tensor((1.0, -1.0), device=p.device)[None, :, None]  # foot_ids = (left, right)
  pts = d.hit_pos_w[..., :2].view(n, 2, r, 2) - p[:, :, None, :2]
  back = torch.where(ok, (pts * fwd[:, :, None]).sum(-1), torch.full_like(pts[..., 0], 1e3)).min(-1).values
  side = torch.where(ok, (pts * out[:, :, None]).sum(-1), torch.full_like(pts[..., 0], -1e3)).max(-1).values
  com = _com(env)
  h = (com[:, None, 2] - p[..., 2] + 0.10).clamp(min=0.3)
  cp = com[:, None, :2] + st.com_vel[:, None, :2] / torch.sqrt(9.81 / h)[..., None] - p[..., :2]
  short = torch.maximum(back - (cp * fwd).sum(-1), (cp * out).sum(-1) - side) + CAPT_IN
  if CAPT_AHEAD:
    front = torch.where(ok, (pts * fwd[:, :, None]).sum(-1), torch.full_like(pts[..., 0], -1e3)).max(-1).values
    other = ((p.flip(1) - p)[..., :2] * fwd).sum(-1) + _SOLE_PTS[1][0]
    short = torch.maximum(short, (cp * fwd).sum(-1) - torch.maximum(front, other))
  on = st.load > 10.0
  one = (on.sum(-1) == 1) & (env.episode_length_buf >= st.cmd_on)
  return _stairs_only((short.clamp(0.0, CAPT_CAP) / 0.05 * on * ok.any(-1)).sum(-1) * one, env)


def stairs_edge_swing(env) -> torch.Tensor:
  """W_EDGESW (< 0): foot in the air that passes an edge with less than EDGE_M of height, times its horizontal speed: the cost of a crossing does not depend on its pace. Off on ramps."""
  st = env._stairs
  win, z, sole = _edge_cells(env)
  sole = _sole_low(env) if CLEAR_TOE > 0 else sole
  top = torch.where(win, z, torch.full_like(z, -1e3)).max(-1).values
  low = torch.where(win, z, torch.full_like(z, 1e3)).min(-1).values
  v = env.scene["robot"].data.body_link_lin_vel_w[:, st.foot_ids, :2].norm(dim=-1)
  if EDGE_UP:
    d = (env.scene["stairs_scan"].data.hit_pos_w[:, None, :, :2] - env.scene["robot"].data.body_link_pos_w[:, st.foot_ids][:, :, None, :2]).norm(dim=-1)
    v = v * (z.gather(-1, d.argmin(-1, keepdim=True))[..., 0] < top - 0.012)  # the ankle is still over the lower side
  e = ((top + EDGE_M - sole) / EDGE_M).clamp(0.0, 1.0) * v * (top - low > 0.012) * win.any(-1) * (st.load <= 10.0)
  return _stairs_only(e.sum(-1) * ~st.gable, env)


def stairs_foothold(env) -> torch.Tensor:
  """Loaded foot with more than half its sole over the void (cf. arXiv 2603.07928):
  0 up to one ray row out (heel or toe overhang is fine), 1 from 4 of 6 rays out."""
  st = env._stairs
  d = env.scene["stairs_soles"].data
  b = d.distances.shape[0]
  _, _, _, _, fn = _feet(env)
  loaded = fn.view(b, 2, -1).sum(-1) > 10.0
  if FOOTHOLD_PRE:
    # Also the swing foot over an edge in its last 5 cm: the penalty comes before the bad landing.
    # Hit heights, not ray lengths: a pitched foot at heel strike lengthens the toe rays.
    z = torch.where(d.distances >= 0, d.hit_pos_w[..., 2], torch.full_like(d.distances, -1e3)).view(b, 2, -1)
    top = z.max(-1).values
    drop = 0.012
    if FOOTHOLD_REL:
      # Rays read the edge only below 1.2 cm: on 0.5-1.2 cm risers the foothold term never fired.
      lv = env.scene.terrain.terrain_levels.float()
      h = H_RANGE[0] + lv / max(ROWS - 1, 1) * (H_RANGE[1] - H_RANGE[0])
      drop = (0.5 * h).clamp(0.002, 0.012)[:, None, None]
    out = (z < top[..., None] - drop).sum(-1).float()
    ankle = env.scene["robot"].data.body_link_pos_w[:, st.foot_ids, 2]
    clear = ankle - (SOLE_RAY_DEPTH - 0.012) - top
    wgt = torch.where(loaded, 1.0, (1.0 - clear / 0.05).clamp(0.0, 1.0))
  else:
    hit = (d.distances >= 0) & (d.distances < SOLE_RAY_DEPTH)
    out = (~hit).view(b, 2, -1).sum(-1).float()
    wgt = loaded.float()
  free = 2.0
  if FOOTHOLD_DESC_FREE != 2.0:
    free = torch.where(st.climb, 2.0, FOOTHOLD_DESC_FREE)[:, None]
  r = ((out - free) / 2.0).clamp(0.0, 1.0) * wgt
  return _stairs_only(r.sum(-1) * (env.episode_length_buf >= st.hold_end), env)


def _com(env):
  robot = env.scene["robot"]
  return robot.data.data.subtree_com[:, robot.data.indexing.root_body_id]


def stairs_capture_point(env) -> torch.Tensor:
  """Dynamic balance (required): in double support, and while standing, the capture
  point stays inside the hull of the supported sole points. In single support the CP
  normally runs ahead of the stance foot (the next step catches it), so it is not
  judged there. 0..1, saturating 10 cm outside."""
  st = env._stairs
  pos, valid, loaded = _support(env)
  com = _com(env)
  zc = (pos[..., 2] * valid).sum(-1) / valid.sum(-1).clamp(min=1)
  h = (com[:, 2] - zc).clamp(min=0.3)
  cp = com[:, :2] + st.com_vel[:, :2] / torch.sqrt(9.81 / h)[:, None]
  m, _ = _hull_margin(pos[..., :2], valid, cp)
  standing = st.arrived | st.paused | (env.episode_length_buf < st.cmd_on)
  # Not during the arming hold: the held plant rocks foot to foot and the policy cannot act.
  armed = env.episode_length_buf >= st.hold_end
  active = (loaded.all(-1) | (standing & loaded.any(-1))) & valid.any(-1) & armed
  r = (-m).clamp(0.0, 0.1) / 0.1 * active
  return _stairs_only(r, env)


def stairs_static_balance(env) -> torch.Tensor:
  """Static balance (bonus): in single support, the CoM over the supported part of
  the stance sole -- the robot could stop dead on that foot."""
  pos, valid, loaded = _support(env)
  m, _ = _hull_margin(pos[..., :2], valid, _com(env)[:, :2])
  single = (loaded.sum(-1) == 1) & (env.episode_length_buf >= env._stairs.hold_end)
  if STATIC_AIR > 0:
    # Paid during a step only: standing on one leg at the riser collected it for free.
    single = single & (env._stairs.up.max(-1).values < STATIC_AIR)
  return _stairs_only(((m > 0.01) & single).float(), env)


_TEACHER = {}


def _teacher(env):
  """Frozen start policy (its scan columns are zero, so it is the blind walk)."""
  if "net" not in _TEACHER:
    sd = torch.load(TEACHER, map_location=env.device, weights_only=False)["actor_state_dict"]
    lin = [k[:-7] for k in sd if k.startswith("mlp.") and k.endswith(".weight")]
    _TEACHER["net"] = (sd["obs_normalizer._mean"], sd["obs_normalizer._std"],
                       [(sd[k + ".weight"], sd[k + ".bias"]) for k in lin])
  return _TEACHER["net"]


def stairs_teacher_match(env) -> torch.Tensor:
  """Penalty (weight < 0): squared gap to the start policy's action where the scan
  sees flat ground, so the stairs reshape the gait near steps only."""
  mean, std, layers = _teacher(env)
  x = (env.obs_buf["actor"] - mean) / (std + 1e-2)
  with torch.no_grad():
    for i, (w, b) in enumerate(layers):
      x = x @ w.T + b
      if i < len(layers) - 1:
        x = torch.nn.functional.elu(x)
  armed = env.episode_length_buf >= env._stairs.hold_end
  if TEACHER_MASK == "flat":
    z = env.scene["stairs_scan"].data.hit_pos_w[..., 2]
    armed = armed & ((z.max(-1).values - z.min(-1).values) < 0.01)
  gap = (env.action_manager.action - x).pow(2).mean(-1)
  return _stairs_only(gap * armed, env)


# ---------------------------------------------------------------------------
# Terminations, curriculum, observations
# ---------------------------------------------------------------------------


def stairs_fall(env) -> torch.Tensor:
  robot = env.scene["robot"]
  ground = env.scene["stairs_ground"].data.hit_pos_w[:, 2, 2]
  low = robot.data.root_link_pos_w[:, 2] - ground < 0.5
  tilt = robot.data.projected_gravity_b[:, 2] > -0.55
  body = env.scene["stairs_body"].data.found.sum(-1) > 0
  return (env._stairs.is_stairs | RL) & (low | tilt | body)


def stairs_one_leg(env) -> torch.Tensor:
  """Constraint as termination (cf. CaT, arXiv 2403.18765): rl25-27 kept standing on one leg through the
  long-swing cost."""
  st = env._stairs
  lim = torch.full_like(st.settle_t, ONE_LEG_T)
  if ONE_LEG_OFF > 0:
    lim = torch.where(st.arrived | st.paused, torch.full_like(lim, ONE_LEG_OFF), lim)
  return st.is_stairs & (st.up.max(-1).values > lim) & (env.episode_length_buf >= st.hold_end)


def stairs_saturation(env) -> torch.Tensor:
  """Constraint as termination: a leg joint held at its torque limit longer than the (ramped) threshold."""
  robot = env.scene["robot"]
  if not hasattr(env, "_st_sat_lim"):
    env._st_sat_lim = torch.tensor([next((v for g, v in _TRQ_LIM.items() if g in n), float("inf"))
                                    for n in robot.joint_names], device=env.device)
    env._st_sat_run = torch.zeros(env.num_envs, device=env.device)
    env._st_sat_c0 = env.common_step_counter
  sat = (robot.data.qfrc_actuator.abs() >= 0.97 * env._st_sat_lim).any(-1)
  fresh = env.episode_length_buf <= 1
  env._st_sat_run = torch.where(sat & ~fresh, env._st_sat_run + env.step_dt, torch.zeros_like(env._st_sat_run))
  t = SAT_T
  if SAT_T0 > SAT_T and SAT_RAMP > 0:
    r = _auto_base(env) if AUTO else min(1.0, (env.common_step_counter - env._st_sat_c0) / SAT_RAMP)
    t = SAT_T0 + (SAT_T - SAT_T0) * r
  return env._stairs.is_stairs & (env._st_sat_run > t) & (env.episode_length_buf >= env._stairs.hold_end)


def stairs_time_out(env) -> torch.Tensor:
  lim = torch.where(env._stairs.is_stairs, math.ceil(EPISODE_S / env.step_dt), env.max_episode_length)
  return env.episode_length_buf >= lim


# WSCHED (Leo 2026-12-16, staged curriculum): "names:start_it:ramp_it;..." scales each named reward term (or
# "push_robot", its velocity range) from 0 before start_it to its configured value at start_it + ramp_it.
WSCHED = [(n.split(","), int(a), int(b)) for n, a, b in
          (x.split(":") for x in _env("WSCHED", "").split(";") if x.strip())]


# AUTO (Léo 2026-12-24: one run instead of nine stages resumed by hand): same form as WSCHED with progress marks in place of iterations,
# "names:a:b;..." = 0 up to progress a, the configured value from b on. One progress for everything, 0 at launch, 1 at the end, moved by the
# robot itself once per iteration: up by 1/AUTO_IT while at least AUTO_UP of the finished episodes reached their end and the commanded speed is
# followed at AUTO_TRK, down at that pace under AUTO_DOWN, still in between (both measured over about AUTO_WIN iterations). The launch ramps (fall
# cost, regularisers, envelope, saturation, cadence) follow it too, complete at AUTO_BASE, or with time over AUTO_BASE_IT iterations if that is sooner.
AUTO = [(n.split(","), float(a), float(b)) for n, a, b in
        (x.split(":") for x in _env("AUTO", "").split(";") if x.strip())]
AUTO_IT, AUTO_WIN = float(_env("AUTO_IT", "2000")), float(_env("AUTO_WIN", "30"))
AUTO_UP, AUTO_DOWN, AUTO_TRK = (float(_env(k, d)) for k, d in (("AUTO_UP", "0.65"), ("AUTO_DOWN", "0.5"), ("AUTO_TRK", "0.5")))
AUTO_BASE, AUTO_P0, AUTO_BASE_IT = float(_env("AUTO_BASE", "0.5")), float(_env("AUTO_P0", "0")), float(_env("AUTO_BASE_IT", "4000"))


def auto_progress(env) -> float:
  return getattr(env, "_auto_p", AUTO_P0)


def auto_share(env, name: str) -> float:
  """Share of its final value a scheduled item has now, 1 when it is not in AUTO."""
  for names, a, b in AUTO:
    if name in names:
      return min(1.0, max(0.0, (auto_progress(env) - a) / max(b - a, 1e-6)))
  return 1.0


def _auto_step(env, env_ids: torch.Tensor) -> dict:
  st, tm = env._stairs, env.termination_manager
  s = getattr(env, "_auto_s", None)
  if s is None:
    env._auto_p, env._auto_it = AUTO_P0, env.common_step_counter // 24
    s = env._auto_s = torch.zeros(4, device=env.device)  # episodes finished, reached their end, speed ratio summed, over how many samples
    env._auto_m = [0.0] * 4
  if env.common_step_counter > 0:
    s[0] += len(env_ids)
    s[1] += (~tm.terminated[env_ids]).sum()
  it = env.common_step_counter // 24
  if it > env._auto_it:
    s[2:] += st.trk
    st.trk.zero_()
    now = s.tolist()
    s.zero_()
    k = 1.0 - (it - env._auto_it) / AUTO_WIN
    env._auto_m = m = [max(0.0, k) * a + b for a, b in zip(env._auto_m, now)]
    env._auto_end, env._auto_trk = m[1] / max(m[0], 1.0), m[3] and m[2] / m[3]
    d = (it - env._auto_it) / AUTO_IT
    if m[0] >= 200 and env._auto_end >= AUTO_UP and env._auto_trk >= AUTO_TRK:
      env._auto_p = min(1.0, env._auto_p + d)
    elif m[0] >= 200 and env._auto_end < AUTO_DOWN:
      env._auto_p = max(0.0, env._auto_p - d)
    env._auto_it = it
  return {k: torch.tensor(float(v)) for k, v in
          (("auto_progress", env._auto_p), ("auto_end_reached", getattr(env, "_auto_end", 0.0)), ("auto_speed", getattr(env, "_auto_trk", 0.0)))}


def w_sched(env, env_ids: torch.Tensor) -> dict:
  it = env.common_step_counter / 24
  st = getattr(env, "_wsched", None)
  if st is None:
    st = env._wsched = {}
    for names, _, _ in WSCHED + AUTO:
      for n in names:
        if n in ("target_vibration", "lean_robot", "speed_range", "floor_step"):  # they read auto_share themselves
          continue
        if n == "posture_end":
          st[n] = tuple(float(x) for x in os.environ["RHPS1_POSTURE_END"].split(","))
          continue
        if n == "push_robot" and not any(n in v for v in env.event_manager.active_terms.values()):  # play/export: no pushes
          continue
        if n == "push_robot":
          st[n] = {k: tuple(v) for k, v in env.event_manager.get_term_cfg(n).params["velocity_range"].items()}
        else:
          st[n] = env.reward_manager.get_term_cfg(n).weight
  out = _auto_step(env, env_ids) if AUTO else {}
  for names, a, b in WSCHED + AUTO:
    if AUTO:
      r = auto_share(env, names[0])
    else:
      r = min(1.0, max(0.0, (it - a) / b)) if b > 0 else float(it >= a)
    for n in names:
      if n not in st:
        continue
      if n == "posture_end":
        if getattr(env, "_posture_share", None) != r:
          env.scene["robot"]._warp_motors.posture_toward(st[n], r)
          env._posture_share = r
      elif n == "push_robot":
        env.event_manager.get_term_cfg(n).params["velocity_range"] = {k: (v[0] * r, v[1] * r) for k, v in st[n].items()}
      else:
        env.reward_manager.get_term_cfg(n).weight = st[n] * r
      out[n] = torch.tensor(r)
  return out


def stairs_levels(env, env_ids: torch.Tensor) -> dict:
  st = env._stairs
  terrain = env.scene.terrain
  s = st.pyr[env_ids] & ~st.standing[env_ids]
  # Promote on an arrival the robot survives (descents used to "arrive" and fall off the last step).
  held = st.arrived[env_ids] & ~env.termination_manager.terminated[env_ids]
  up = (held if HELD_ARRIVAL else st.arrived[env_ids]) & s
  down = ~st.arrived[env_ids] & (st.progress[env_ids] < 0.5) & s
  if OBST_FRAC > 0:
    # Obstacle fields: up on an arrival across the field without a fall, down on a fall.
    o = st.obst[env_ids]
    fell = env.termination_manager.terminated[env_ids]
    up = up | (o & st.arrived[env_ids] & ~fell)
    down = down | (o & fell)
    if STOP_DOWN:
      down = down | (o & ~st.arrived[env_ids] & ~st.standing[env_ids])
  if WRONG_CHECK > 0 and "lost" in (getattr(env, "_scan_wrong", None) or {}):
    down = down & ~(env._scan_wrong["lost"][env_ids] & ~env.termination_manager.terminated[env_ids])  # stopped by the footfall check: says nothing on the level
  if env.common_step_counter == 0 or LVL_FREEZE:
    up = torch.zeros_like(up)
    down = torch.zeros_like(down)
  if REPLAY_P > 0:
    if st.lvl_cur is None:
      st.lvl_cur = terrain.terrain_levels.clone()
      if LVL_FILE and os.path.exists(LVL_FILE):
        # A resumed run starts where the last one stopped: rl41-46 re-climbed from INIT_LEVEL for ~700 it each.
        d = torch.load(LVL_FILE, map_location=env.device)
        if d["lvl"].shape == st.lvl_cur.shape:
          st.lvl_cur = d["lvl"].to(st.lvl_cur.dtype)
          st.mode_climb = d["climb"].clone()
    st.n_lvl_calls = getattr(st, "n_lvl_calls", 0) + 1
    if LVL_FILE and st.n_lvl_calls % 2000 == 0:
      torch.save({"lvl": st.lvl_cur, "climb": st.mode_climb}, LVL_FILE + ".tmp")
      os.replace(LVL_FILE + ".tmp", LVL_FILE)
    keep = st.replayed[env_ids]  # a replay episode moves nothing
    if PROMOTE_N > 1:
      if getattr(st, "streak", None) is None:
        st.streak = torch.zeros_like(st.lvl_cur)
      k = st.streak[env_ids]
      k = torch.where(keep, k, torch.where(up, k + 1, torch.zeros_like(k)))
      up = up & (k >= PROMOTE_N)
      st.streak[env_ids] = torch.where(up, torch.zeros_like(k), k)
    cur = st.lvl_cur[env_ids] + (up & ~keep).long() - (down & ~keep).long()
    top = terrain.max_terrain_level if LVL_MAX < 0 else min(terrain.max_terrain_level, LVL_MAX + 1)
    over = cur >= top
    if OBST_LVL_MAX >= 0:
      over = torch.where(st.obst[env_ids], cur >= min(terrain.max_terrain_level, OBST_LVL_MAX + 1), over)
    redraw = torch.randint_like(cur, top)
    cur = torch.where(over, redraw, cur.clamp(min=0))
    if OBST_COLS > 0:
      for m, c0, nc in st.obst_cols:
        i = env_ids[m[env_ids]]
        terrain.terrain_types[i] = torch.randint(c0, c0 + nc, (len(i),), device=env.device).to(terrain.terrain_types.dtype)
    st.lvl_cur[env_ids] = cur
    rep = (torch.rand(len(env_ids), device=env.device) < REPLAY_P) & s
    lvl = torch.where(rep, (torch.rand(len(env_ids), device=env.device) * (cur + 1).float()).long(), cur)
    terrain.terrain_levels[env_ids] = lvl.to(terrain.terrain_levels.dtype)
    terrain.env_origins[env_ids] = terrain.terrain_origins[lvl, terrain.terrain_types[env_ids]]
    st.replayed[env_ids] = rep
  else:
    terrain.update_env_origins(env_ids, up, down)
  lv = (st.lvl_cur if st.lvl_cur is not None else terrain.terrain_levels).float()
  out = {}
  if OBST_FRAC > 0 and st.obst.any():
    out["obst_level"] = lv[st.obst].mean()
    if st.gable.any():
      out["slope_level"], out["field_level"] = lv[st.gable].mean(), lv[st.obst & ~st.gable].mean()
    out["obst_height"] = (OBST_H[0] + lv[st.obst] / max(ROWS - 1, 1) * (OBST_H[1] - OBST_H[0])).mean()
  m = st.kind == 1
  if m.any():
    out["level"] = lv[m].mean()
    if MODE_FIXED:
      out["level_climb"] = lv[m & st.mode_climb].mean()
      out["level_descend"] = lv[m & ~st.mode_climb].mean()
    out["step_height"] = (H_RANGE[0] + lv[m] / max(ROWS - 1, 1) * (H_RANGE[1] - H_RANGE[0])).mean()
  if s.any():
    out["arrival"] = st.arrived[env_ids][s].float().mean()
    out["progress"] = st.progress[env_ids][s].mean()
    out["arrival_held"] = held[s].float().mean()
    climb = st.climb[env_ids] & s
    if climb.any():
      out["arrival_climb"] = st.arrived[env_ids][climb].float().mean()
    desc = ~st.climb[env_ids] & s
    if desc.any():
      out["arrival_descend"] = st.arrived[env_ids][desc].float().mean()
  return out


def stairs_state(env) -> torch.Tensor:
  st = env._stairs
  on = (~st.arrived & ~st.paused & (env.episode_length_buf >= st.cmd_on)).float()
  return torch.stack([st.is_stairs.float(), st.arrived.float(), on], -1)


def stairs_critic_cmd(env) -> torch.Tensor:
  """CRITIC_CMD: the critic's view of the sequence task: the direction command the actor reads (unfiltered), the
  tracked velocity window in units of the per-axis target, and the stall timer. Without it the critic only saw the
  BWC clip command and (stairs, arrived, on): it could not tell a side command from a forward one (fx/fy/fz)."""
  from . import env_cfgs as E

  st = env._stairs
  cmd = E._reference_velocity_command(env, "motion")
  sc = torch.tensor([OSEQ_V[2], OSEQ_V[2], OSEQ_V[3]], device=cmd.device)
  idle = ((env.episode_length_buf - st.last_gain).float() * env.step_dt / max(STALL_S, 1e-3)).clamp(0.0, 2.0)
  return torch.cat([cmd, (st.ov / sc).clamp(-3.0, 3.0), idle[:, None]], -1)


def scan_dim() -> int:
  nx = len(torch.arange(-SCAN_SIZE[0] / 2, SCAN_SIZE[0] / 2 + SCAN_RES * 0.5, SCAN_RES))
  ny = len(torch.arange(-SCAN_SIZE[1] / 2, SCAN_SIZE[1] / 2 + SCAN_RES * 0.5, SCAN_RES))
  return nx * ny


@dataclass
class _ShiftedGridCfg(GridPatternCfg):
  """Grid moved SCAN_FWD ahead: a pelvis-centred map spent half its rays behind the robot."""

  fwd: float = 0.0

  def generate_rays(self, mj_model, device):
    o, d = super().generate_rays(mj_model, device)
    o = o.clone()
    o[:, 0] += self.fwd
    return o, d


# Map uncertainty (Leo 2026-12-01: tSeAC put its toes against the riser, the teacher read an exact map). Actor only,
# per episode: the whole map shifted SCAN_DX m in x/y, rotated SCAN_DYAW deg, raised SCAN_DZ m, ramped in over
# SCAN_UNC_RAMP env steps from this launch. The critic keeps the exact scan.
SCAN_DX = float(_env("SCAN_DX", "0"))
SCAN_DYAW = math.radians(float(_env("SCAN_DYAW", "0")))
SCAN_DZ = float(_env("SCAN_DZ", "0"))
SCAN_UNC_RAMP = int(_env("SCAN_UNC_RAMP", "0"))
# Map error as the onboard map makes it (vismoke on tVS: |err| 1.2-1.7 cm, 3-14 % of cells > 3 cm, persistent): a
# smooth random field fixed to the ground, std SCAN_FIELD m, correlation length SCAN_FIELD_L m, new each episode.
SCAN_FIELD = float(_env("SCAN_FIELD", "0"))
SCAN_FIELD_L = float(_env("SCAN_FIELD_L", "0.25"))
_FIELD_M = 16
# Noise of published recipes, added to the errors above (docs of the comparison: scripts/stairs/cm0.env). SCAN_GAIN: heights times 1 +- SCAN_GAIN, one draw per episode (Sun 2025, eq. 7, with SCAN_DZ for the offset).
SCAN_GAIN = float(_env("SCAN_GAIN", "0"))
# SCAN_MIKI=1: the three regimes of Miki 2022 (supplement S8), good map 60 %, large offsets 30 %, unusable map 10 %, drawn at the start of an episode and once more in its middle. Gaussian, sigma in m:
# each point x y | each point z | each foot x y | each foot z | outliers z | their probability | each foot for the whole episode, x y z. A foot's points = the half of the grid on its side.
SCAN_MIKI = _env("SCAN_MIKI", "0") == "1"
_MIKI = ((0.004, 0.005, 0.01, 0.04, 0.03, 0.05, 0.1), (0.004, 0.005, 0.01, 0.1, 0.1, 0.02, 0.1), (0.004, 0.1, 0.1, 0.3, 0.3, 0.3, 0.1))
# SCAN_JIT="slow,fast,tilt,lag": height of the whole map that moves with time, as on the robot where the pelvis height comes from the legs: slow and fast random errors (m, time constants 1.5 and 0.1 s),
# tilt (deg, 0.3 s), pelvis height read up to lag steps late; each episode draws its own share of them. Off everywhere: on vs0f 3 mm of the whole map change the actions by 0.1 % (2026-12-28).
SCAN_JIT = tuple(float(x) for x in _env("SCAN_JIT", "0,0,0,0").split(","))


def _scan_jitter(env, st, h, z):
  n, dev, dt = h.shape[0], h.device, env.step_dt
  k = int(SCAN_JIT[3]) + 1
  j = st.get("jit")
  if j is None:
    j = st["jit"] = {"x": torch.zeros(n, 4, device=dev), "a": torch.rand(n, 4, device=dev), "d": torch.randint(0, k, (n,), device=dev), "z": z[:, None].repeat(1, k)}
  new = env.episode_length_buf == 0
  if new.any():
    m = int(new.sum())
    j["x"][new], j["a"][new], j["d"][new], j["z"][new] = 0.0, torch.rand(m, 4, device=dev), torch.randint(0, k, (m,), device=dev), z[new][:, None].expand(-1, k)
  tau = torch.tensor([1.5, 0.1, 0.3, 0.3], device=dev)
  g = torch.exp(-dt / tau)
  j["x"] = g * j["x"] + torch.sqrt(1 - g * g) * torch.randn(n, 4, device=dev)
  j["z"] = torch.cat((z[:, None], j["z"][:, :-1]), 1)
  t = math.radians(SCAN_JIT[2])
  e = j["x"] * j["a"] * torch.tensor([SCAN_JIT[0], SCAN_JIT[1], t, t], device=dev)
  xy = st["xy"].view(-1, 2)
  late = j["z"].gather(1, j["d"][:, None]) - z[:, None]
  return h + e[:, :1] + e[:, 1:2] + e[:, 2:3] * (xy[None, :, 0] + SCAN_FWD) + e[:, 3:4] * xy[None, :, 1] + late


def uncertain_scan(env, sensor_name: str, offset: float) -> torch.Tensor:
  h = envs_mdp.height_scan(env, sensor_name, offset)
  n, dev = h.shape[0], h.device
  nx = len(torch.arange(-SCAN_SIZE[0] / 2, SCAN_SIZE[0] / 2 + SCAN_RES * 0.5, SCAN_RES))
  ny = h.shape[1] // nx
  st = getattr(env, "_scan_unc", None)
  if st is None:
    st = env._scan_unc = {"p": torch.zeros(n, 4, device=dev), "c0": env.common_step_counter, "first": True}
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, ny, device=dev), torch.linspace(-1, 1, nx, device=dev), indexing="ij")
    st["xy"] = torch.stack((xs * (nx - 1) * SCAN_RES / 2, ys * (ny - 1) * SCAN_RES / 2), -1)  # (ny, nx, 2) m
    st["half"] = torch.tensor([(nx - 1) * SCAN_RES / 2, (ny - 1) * SCAN_RES / 2], device=dev)
    if SCAN_FIELD > 0:
      st["fk"] = torch.randn(n, _FIELD_M, 2, device=dev) / SCAN_FIELD_L
      st["fp"] = torch.rand(n, _FIELD_M, device=dev) * 2 * math.pi
      st["fa"] = torch.zeros(n, device=dev)
  r = 1.0 if SCAN_UNC_RAMP <= 0 else min(1.0, (env.common_step_counter - st["c0"]) / SCAN_UNC_RAMP)
  new = (env.episode_length_buf == 0) | st.pop("first", False)
  if new.any():
    k = int(new.sum())
    u = torch.rand(k, 4, device=dev) * 2 - 1
    st["p"][new] = u * torch.tensor([SCAN_DX, SCAN_DX, SCAN_DYAW, SCAN_DZ], device=dev) * r
    if SCAN_FIELD > 0:
      st["fk"][new] = torch.randn(k, _FIELD_M, 2, device=dev) / SCAN_FIELD_L
      st["fp"][new] = torch.rand(k, _FIELD_M, device=dev) * 2 * math.pi
      st["fa"][new] = SCAN_FIELD * r
    if SCAN_GAIN > 0:
      st.setdefault("g", torch.ones(n, 1, device=dev))[new] = 1.0 + SCAN_GAIN * r * (2 * torch.rand(k, 1, device=dev) - 1)
  p = st["p"]
  c, s_ = torch.cos(p[:, 2]), torch.sin(p[:, 2])
  x, y = st["xy"][..., 0][None], st["xy"][..., 1][None]
  # The map a robot offset by p would read: sample the true map at R(yaw) * cell + (dx, dy).
  sx = c[:, None, None] * x - s_[:, None, None] * y + p[:, 0, None, None]
  sy = s_[:, None, None] * x + c[:, None, None] * y + p[:, 1, None, None]
  grid = torch.stack((sx / st["half"][0], sy / st["half"][1]), -1)
  img = torch.nn.functional.grid_sample(h.view(n, 1, ny, nx), grid, mode="bilinear", padding_mode="border",
                                        align_corners=True)
  out = img.view(n, -1) * st.get("g", 1.0) + p[:, 3:4]
  if SCAN_FIELD > 0:  # height reads pelvis - terrain: a terrain error e reads as -e
    xy = env.scene[sensor_name].data.hit_pos_w[..., :2]  # (n, rays, 2) world
    ph = torch.einsum("nrd,nmd->nrm", xy, st["fk"]) + st["fp"][:, None]
    out = out - st["fa"][:, None] * math.sqrt(2.0 / _FIELD_M) * torch.cos(ph).sum(-1)
  if any(SCAN_JIT):
    out = _scan_jitter(env, st, out, env.scene[sensor_name].data.frame_pos_w[:, 0, 2])
  return out


def miki_scan(env, sensor_name: str, offset: float) -> torch.Tensor:
  f = uncertain_scan if SCAN_DX or SCAN_DYAW or SCAN_DZ or SCAN_FIELD or SCAN_GAIN or any(SCAN_JIT) else envs_mdp.height_scan
  h = f(env, sensor_name, offset)
  n, r, dev = h.shape[0], h.shape[1], h.device
  nx = len(torch.arange(-SCAN_SIZE[0] / 2, SCAN_SIZE[0] / 2 + SCAN_RES * 0.5, SCAN_RES))
  ny = r // nx
  st = getattr(env, "_scan_miki", None)
  if st is None:
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, ny, device=dev), torch.linspace(-1, 1, nx, device=dev), indexing="ij")
    st = env._scan_miki = {"u": torch.stack((xs, ys), -1).view(1, r, 2), "foot": (ys.reshape(-1) < 0).long(), "z": torch.zeros(n, 7, device=dev), "w": torch.zeros(n, 2, 3, device=dev),
                           "mid": torch.zeros(n, dtype=torch.long, device=dev), "half": torch.tensor([(nx - 1) * SCAN_RES / 2, (ny - 1) * SCAN_RES / 2], device=dev), "first": True}
  new = (env.episode_length_buf == 0) | st.pop("first", False)
  if new.any():
    k = int(new.sum())
    st["w"][new] = torch.randn(k, 2, 3, device=dev)
    long = math.ceil(EPISODE_S / env.step_dt) if EPISODE_S > 0 else env.max_episode_length
    st["mid"][new] = env.episode_length_buf[new] + torch.randint(long // 3, 2 * long // 3, (k,), device=dev)
  draw = new | (env.episode_length_buf == st["mid"])
  if draw.any():
    st["z"][draw] = torch.tensor(_MIKI, device=dev)[torch.multinomial(torch.tensor([0.6, 0.3, 0.1], device=dev), int(draw.sum()), replacement=True)]
  z = st["z"][:, None]  # (n, 1, 7)
  foot = torch.randn(n, 2, 3, device=dev) * z[..., [2, 2, 3]] + st["w"] * z[..., 6:]
  e = foot[:, st["foot"]] + torch.randn(n, r, 3, device=dev) * z[..., [0, 0, 1]]
  out = torch.nn.functional.grid_sample(h.view(n, 1, ny, nx), (st["u"] + e[..., :2] / st["half"]).view(n, ny, nx, 2), mode="bilinear", padding_mode="border", align_corners=True).view(n, -1)
  return out + e[..., 2] + (torch.rand(n, r, device=dev) < z[..., 5]) * torch.randn(n, r, device=dev) * z[..., 4]


# A map that looks right but is wrong: no check on the image can see it (docs/vision_safety.md). WRONG_P: share of the episodes whose map turns wrong at a
# random moment, half of them for 1 to 4 s, the others until the end: moved sideways, too high or low, blind to the obstacles, or with one that is not there.
# Actor only: the critic keeps the exact map.
WRONG_P = float(_env("WRONG_P", "0"))
WRONG_DX = float(_env("WRONG_DX", "0.06"))  # m, sideways, any direction
WRONG_DZ = float(_env("WRONG_DZ", "0.04"))  # m, up or down
WRONG_H = tuple(float(x) for x in _env("WRONG_H", "0.02,0.10").split(","))  # m, height of the obstacle that is not there; a hole 3 times in 10
WRONG_T = float(_env("WRONG_T", "10"))  # s, latest start
WRONG_BRIEF = float(_env("WRONG_BRIEF", "0.5"))  # share of the errors that last 1 to 4 s only
WRONG_KINDS = ("right", "moved", "height", "blind", "ghost", "relief", "leg")
# leg: the camera takes the raised knee of the robot for a wall, and the map keeps it once the leg is gone. Four real climbs of 2026-12-24: each time a knee came more than 22 cm ahead of the
# pelvis (15 on flat ground), 1 to 6 cells, 23 to 58 cm high, for 1.2 to 3.1 s. On the bench the climber then falls 16 times of 16. Whole episodes, never given up by the feet check.
# relief: every height counted from the foot that carries the robot is multiplied by 1 +- WRONG_RELIEF: a 6.5 cm block read 2.6 to 10.4 cm. "height" moves the whole map, floor
# included, which hardly matters; a block drawn 2 cm too low with a right floor topples 7 runs of 8 and was never trained before 2026-12-26.
WRONG_RELIEF = float(_env("WRONG_RELIEF", "0.6"))
WRONG_SET = [WRONG_KINDS.index(x) for x in _env("WRONG_SET", "moved,height,blind,ghost").split(",")]
LEG = WRONG_KINDS.index("leg")
# The feet check the map, as src/touch_check.h of the controller: an error lasts until the first landing on it. Up to WRONG_CHECK (m, 0: off) the map becomes right again,
# beyond, or with a foot in the air that far under the shown ground, the robot is told to stop until the end of the episode (the wrong map stays, as on the robot).
WRONG_CHECK = float(_env("WRONG_CHECK", "0"))


def _feet_check(env, st: dict, h: torch.Tensor, out: torch.Tensor, xy: torch.Tensor, bottom: torch.Tensor) -> None:
  """h: true map, out: what the policy reads (base above ground, so a higher ground reads lower). bottom: world height of the lowest point the base-to-ground reading refers to."""
  g, rob = env._stairs, env.scene["robot"].data
  pos, q = rob.body_link_pos_w[:, g.foot_ids], rob.body_link_quat_w[:, g.foot_ids]
  yaw = torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))
  d = xy[:, None] - pos[:, :, None, :2]  # (n, 2, rays, 2)
  c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
  under = ((c * d[..., 0] + s * d[..., 1] - 0.015).abs() < 0.12) & ((c * d[..., 1] - s * d[..., 0]).abs() < 0.07)
  mid = ((c * d[..., 0] + s * d[..., 1] - 0.015).abs() < 0.05) & ((c * d[..., 1] - s * d[..., 0]).abs() < 0.03)  # an edge under the toe is not a hole
  top = lambda m, w=under: torch.where(w, m[:, None], torch.full_like(m[:, None], 1e3)).min(-1).values  # highest cell under each sole
  known = under.any(-1).all(-1)
  true, seen = top(h), top(out)
  if "air" not in st:
    st["air"], st["lost"] = torch.zeros_like(g.load), torch.zeros_like(st["on"])
  new = env.episode_length_buf <= 1
  st["air"][new], st["lost"][new] = 0, False
  landed = (g.load > 60.0) & (st["air"] > 0.08)
  st["air"] = torch.where(g.load < 30.0, st["air"] + env.step_dt, torch.where(g.load > 60.0, torch.zeros_like(st["air"]), st["air"]))
  err = (seen - true) - (seen - true).flip(1)  # what this landing contradicts, the other foot as reference
  sole = pos[..., 2] + _SOLE_PTS[0][2]
  gap = lambda m: bottom[:, None] - m - sole  # shown ground above each sole
  sunk = (st["air"] > 0.08) & (g.load.flip(1) > 60.0) & (gap(top(out, mid)) - gap(seen).flip(1) > WRONG_CHECK)
  on = (st["kind"] > 0) & (st["kind"] != LEG) & st["on"] & known & ~new & ~st["lost"]  # a map given up once is not read again before the next episode
  small = on & (landed & (err.abs() > 0.01) & (err.abs() <= WRONG_CHECK)).any(-1)
  big = on & ((landed & (err.abs() > WRONG_CHECK)) | sunk).any(-1)
  st["kind"] = torch.where(small & ~big, torch.zeros_like(st["kind"]), st["kind"])
  st["lost"] |= big
  if PUSH_FREE_MAP and TD_PUSH_FREE > 0:
    _mark_push(env, small | big)
  st["found"] = st.get("found", 0) + torch.stack((small.sum(), big.sum())).float()


def _leg_wall(env, st: dict, on: torch.Tensor, new: torch.Tensor, data, yaw: torch.Tensor, sole: torch.Tensor, offset: float, out: torch.Tensor) -> torch.Tensor:
  """A knee that comes forward leaves a narrow wall where it is, for 0.3 to 3 s."""
  rob, (n, dev) = env.scene["robot"], (out.shape[0], out.device)
  if "leg" not in st:
    st["knees"] = [rob.body_names.index(f"{s}_KNEE_P_LINK") for s in "LR"]
    st["leg"], st["fwd"] = torch.zeros(n, 2, 6, device=dev), torch.zeros(n, 2, dtype=torch.bool, device=dev)  # x, y, half sizes, height of the top, time left
  base, knee = data.frame_pos_w[:, 0], rob.data.body_link_pos_w[:, st["knees"]]
  d = knee[..., :2] - base[:, None, :2]
  fwd = torch.cos(yaw)[:, None] * d[..., 0] + torch.sin(yaw)[:, None] * d[..., 1] > 0.14 + 0.08 * st["u"][:, 6:7]
  start = on[:, None] & fwd & ~st["fwd"]
  st["fwd"] = fwd
  st["leg"][..., 5] = torch.where((on & ~new)[:, None], st["leg"][..., 5] - env.step_dt, 0.0)
  if start.any():
    r = torch.rand(n, 2, 6, device=dev)
    wall = torch.stack((knee[..., 0] + 0.06 * r[..., 0] - 0.03, knee[..., 1] + 0.06 * r[..., 1] - 0.03, 0.03 + 0.06 * r[..., 2], 0.03 + 0.06 * r[..., 3],
                        sole[:, None] + 0.15 + 0.45 * r[..., 4], 0.3 + 2.7 * r[..., 5]), -1)
    st["leg"] = torch.where(start[..., None], wall, st["leg"])
  w = st["leg"][:, :, None]  # (n, 2, 1, 6)
  p = (data.hit_pos_w[:, None, :, :2] - w[..., :2]).abs()
  top = torch.where((w[..., 5] > 0) & (p[..., 0] < w[..., 2]) & (p[..., 1] < w[..., 3]), w[..., 4], -1e3).amax(1)
  return torch.minimum(out, base[:, 2:3] - top - offset)


def wrong_scan(env, sensor_name: str, offset: float) -> torch.Tensor:
  f = uncertain_scan if SCAN_DX or SCAN_DYAW or SCAN_DZ or SCAN_FIELD or SCAN_GAIN or any(SCAN_JIT) else envs_mdp.height_scan
  h = f(env, sensor_name, offset)
  n, dev = h.shape[0], h.device
  data = env.scene[sensor_name].data
  xy, base = data.hit_pos_w[..., :2], data.frame_pos_w[:, 0]
  st = getattr(env, "_scan_wrong", None)
  if st is None:
    st = env._scan_wrong = {"kind": torch.zeros(n, dtype=torch.long, device=dev), "t": torch.zeros(n, 2, device=dev), "u": torch.zeros(n, 8, device=dev),
                            "box": torch.zeros(n, 6, device=dev), "on": torch.zeros(n, dtype=torch.bool, device=dev), "first": True}
  new = (env.episode_length_buf == 0) | st.pop("first", False)
  if new.any():
    k = int(new.sum())
    st["on"][new] = False
    r = torch.rand(k, 3, device=dev)
    st["kind"][new] = torch.where(r[:, 0] < WRONG_P, torch.tensor(WRONG_SET, device=dev)[torch.randint(0, len(WRONG_SET), (k,), device=dev)], 0)
    end = torch.where(torch.rand(k, device=dev) < WRONG_BRIEF, r[:, 1] * WRONG_T + 1.0 + 3.0 * r[:, 2], torch.full((k,), 1e9, device=dev))
    st["t"][new] = torch.stack((r[:, 1] * WRONG_T, end), -1)
    st["t"][new & (st["kind"] == LEG)] = torch.tensor((0.0, 1e9), device=dev)
    st["u"][new] = torch.rand(k, 8, device=dev)
  t = env.episode_length_buf * env.step_dt
  on = (st["kind"] > 0) & (t >= st["t"][:, 0]) & (t < st["t"][:, 1])
  start = on & ~st["on"]
  st["on"] = on
  if not on.any():
    return h
  kind, u = st["kind"] * on, st["u"]
  s = u * 2 - 1
  q = data.frame_quat_w[:, 0]
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  if start.any():  # the obstacle that is not there stays where it appeared: x, y, yaw, half length, half width, height
    a, hl, hw = yaw + s[:, 0] * 0.8, 0.125 + 0.475 * u[:, 1], 0.15 + 0.6 * u[:, 2]
    d = 0.1 + 0.5 * u[:, 3] + hl
    z = (WRONG_H[0] + (WRONG_H[1] - WRONG_H[0]) * u[:, 4]) * torch.where(u[:, 5] < 0.3, -1.0, 1.0)
    box = torch.stack((base[:, 0] + d * torch.cos(yaw), base[:, 1] + d * torch.sin(yaw), a, hl, hw, z), -1)
    st["box"][start] = box[start]
  nx = len(torch.arange(-SCAN_SIZE[0] / 2, SCAN_SIZE[0] / 2 + SCAN_RES * 0.5, SCAN_RES))
  ny = h.shape[1] // nx
  # moved
  gx = torch.linspace(-1, 1, nx, device=dev)[None, None] + (s[:, 0] * WRONG_DX / ((nx - 1) * SCAN_RES / 2))[:, None, None]
  gy = torch.linspace(-1, 1, ny, device=dev)[None, :, None] + (s[:, 1] * WRONG_DX / ((ny - 1) * SCAN_RES / 2))[:, None, None]
  grid = torch.stack((gx.expand(n, ny, nx), gy.expand(n, ny, nx)), -1)
  moved = torch.nn.functional.grid_sample(h.view(n, 1, ny, nx), grid, mode="nearest", padding_mode="border", align_corners=True).view(n, -1)
  # blind: flat at the level of the foot that carries the robot
  g = env._stairs
  ankle = env.scene["robot"].data.body_link_pos_w[:, g.foot_ids, 2]
  sole = torch.where(g.load[:, 0] >= g.load[:, 1], ankle[:, 0], ankle[:, 1]) + _SOLE_PTS[0][2]
  # ghost
  b = st["box"]
  p = xy - b[:, None, :2]
  c, sn = torch.cos(b[:, 2:3]), torch.sin(b[:, 2:3])
  inside = ((c * p[..., 0] + sn * p[..., 1]).abs() < b[:, 3:4]) & ((c * p[..., 1] - sn * p[..., 0]).abs() < b[:, 4:5])
  out = torch.where((kind == 1)[:, None], moved, h)
  out = torch.where((kind == 2)[:, None], h - (s[:, 0] * WRONG_DZ)[:, None], out)
  out = torch.where((kind == 3)[:, None], (base[:, 2] - sole - offset)[:, None], out)
  out = torch.where((kind == 4)[:, None] & inside, h - b[:, 5:6], out)
  flat = (base[:, 2] - sole - offset)[:, None]
  out = torch.where((kind == 5)[:, None], flat + (1 + s[:, 0:1] * WRONG_RELIEF) * (h - flat), out)
  if LEG in WRONG_SET:
    out = _leg_wall(env, st, kind == LEG, new, data, yaw, sole, offset, out)
  if WRONG_CHECK > 0:
    _feet_check(env, st, h, out, xy, base[:, 2] - offset)
  return out


# EDGES=1: the actor reads the map through edges.py, two straight edges at most across the path and a border on each side, heights counted from the foot that
# carries the robot. Whatever is wrong in the map becomes an error on nine bounded numbers.
EDGES = _env("EDGES", "0") == "1"


def _edge_scan(orig):
  def edge_scan(env, sensor_name: str, offset: float) -> torch.Tensor:
    h = orig(env, sensor_name, offset)
    fit = getattr(env, "_edge_fit", None)
    if fit is None:
      from mjlab.tasks.tracking.config.rhps1.edges import EdgeFit

      x = torch.arange(-SCAN_SIZE[0] / 2, SCAN_SIZE[0] / 2 + SCAN_RES * 0.5, SCAN_RES, device=h.device) + SCAN_FWD
      y = torch.arange(-SCAN_SIZE[1] / 2, SCAN_SIZE[1] / 2 + SCAN_RES * 0.5, SCAN_RES, device=h.device)
      gy, gx = torch.meshgrid(y, x, indexing="ij")
      fit = env._edge_fit = EdgeFit(torch.stack((gx, gy), -1).view(-1, 2))
    st, data = env._stairs, env.scene[sensor_name].data
    base, q = data.frame_pos_w[:, 0], data.frame_quat_w[:, 0]
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    p = env.scene["robot"].data.body_link_pos_w[:, st.foot_ids]
    p = torch.where((st.load[:, 1] > st.load[:, 0])[:, None], p[:, 1], p[:, 0])
    r = p[:, :2] - base[:, :2]
    foot = torch.stack((c * r[:, 0] + s_ * r[:, 1] + 0.015, c * r[:, 1] - s_ * r[:, 0]), -1)  # middle of the sole
    return fit(h, foot, base[:, 2] - (p[:, 2] + _SOLE_PTS[0][2]) - offset)

  return edge_scan


def scan_mirror_perm() -> list[int]:
  nx = len(torch.arange(-SCAN_SIZE[0] / 2, SCAN_SIZE[0] / 2 + SCAN_RES * 0.5, SCAN_RES))
  ny = len(torch.arange(-SCAN_SIZE[1] / 2, SCAN_SIZE[1] / 2 + SCAN_RES * 0.5, SCAN_RES))
  return [(ny - 1 - iy) * nx + ix for iy in range(ny) for ix in range(nx)]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def apply(cfg, play: bool = False) -> None:
  from dataclasses import fields as _fields

  # No rl_ext import here: it imports the velocity task, whose ablation rewrites the
  # shared RHPS1_ACTION_SCALE (knee 0.0525 -> 0.081) for every cfg built after it.
  from . import env_cfgs as E

  # Terrain: one column per tread, then the flat column (the copy). Stairs first so
  # env 0, the one the training videos film, is on stairs; any flat tile adds the plane.
  kinds, treads, subs = [], [], {}
  for t in TREADS if FRAC > 0 else ():  # FRAC=0: no stair tile at all (the generator keeps a row of each kind)
    subs[f"up{int(round(t * 100))}"] = StepPyramidCfg(
      proportion=FRAC / len(TREADS), step_height_range=H_RANGE, step_width=t,
      num_steps=NSTEPS, platform_width=PLATFORM,
    )
    kinds.append("up")
    treads.append(t)
  if _env("FLATBOX", "0") == "1":
    from mjlab.terrains import BoxFlatTerrainCfg

    subs["flat"] = BoxFlatTerrainCfg(proportion=max(1.0 - FRAC - OBST_FRAC, 1e-3))
  else:
    subs["flat"] = GroundPlaneCfg(proportion=max(1.0 - FRAC - OBST_FRAC, 1e-3))
  kinds.append("flat")
  treads.append(0.0)
  if OBST_FRAC > 0:  # after the flat column: the pyramid and flat tiles keep their type index (LVL_FILE)
    fam = [("obst", OBST_FRAC, None)]
    if OBST_COLS > 0:
      ns = OBST_SLOPE_COLS if OBST_SLOPE > 0 else 0
      fam = [(f"obst{i}", OBST_FRAC * (1 - OBST_SLOPE) / OBST_COLS, False) for i in range(OBST_COLS)]
      fam += [(f"slope{i}", OBST_FRAC * OBST_SLOPE / ns, True) for i in range(ns)]
    for name, share, gable in fam:
      subs[name] = ObstacleFieldCfg(proportion=share, height_range=OBST_H, num_obstacles=OBST_N, radius=OBST_R, gable=gable)
      kinds.append("slope" if gable else "obst")
      treads.append(0.0)
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=(TILE, TILE), num_rows=ROWS, curriculum=True, border_width=0.0,
      sub_terrains=subs, color_scheme="height",
    ),
    max_init_terrain_level=int(_env("INIT_LEVEL", "2")),
  )
  # Foot-on-step is box-box: the default convex path gives 1-8 drifting contacts per
  # flat foot and the copy fell on flat box tiles where it stands on the plane.
  if _env("NATIVE_BOXBOX", "1") == "1":
    cfg.sim.mujoco.disableflags = tuple(set(cfg.sim.mujoco.disableflags) | {"nativeccd"})
  # Raising the solver buffers costs 1.2 GB at 4096 envs (300/160: OOM on the 11 GB card).
  cfg.sim.nconmax = max(cfg.sim.nconmax or 0, int(_env("NCONMAX", "0")))
  cfg.sim.njmax = max(cfg.sim.njmax or 0, int(_env("NJMAX", "0")))

  # The copy already trains the knees at 108 N.m (Leo OK'd 100 for stairs); forcing 70
  # or 100 on slot 20 made it fall on flat ground. Override only on request.
  if os.environ.get("RHPS1_KNEE_LIMIT"):
    for a in cfg.scene.entities["robot"].articulation.actuators:
      if any("KNEE" in e for e in a.target_names_expr):
        a.effort_limit = float(os.environ["RHPS1_KNEE_LIMIT"])

  stage = int(_env("STAGE", "9"))  # bisection: 1 terrain, 2 + sensors, 3 + command, 9 all
  if stage < 2:
    return
  if float(_env("W_CAPT", "0")) != 0:  # the whole sole, 11 x 5 rays
    cfg.scene.sensors = cfg.scene.sensors + (RayCastSensorCfg(
      name="stairs_carry", frame=tuple(ObjRef(type="body", name=b, entity="robot") for b in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")),
      pattern=GridPatternCfg(size=(0.235, 0.10), resolution=(0.0235, 0.025), offset=(0.015, 0.0)), ray_alignment="base", max_distance=0.4, include_geom_groups=(0,)),)
  feet = r"^(L_ANKLE_P_LINK|R_ANKLE_P_LINK)$"
  cfg.scene.sensors = cfg.scene.sensors + (
    RayCastSensorCfg(
      name="stairs_scan", frame=ObjRef(type="body", name="BODY", entity="robot"),
      pattern=_ShiftedGridCfg(size=SCAN_SIZE, resolution=SCAN_RES, fwd=SCAN_FWD), ray_alignment="yaw",
      max_distance=3.0, include_geom_groups=(0,),
    ),
    RayCastSensorCfg(
      name="stairs_ground",
      frame=tuple(ObjRef(type="body", name=b, entity="robot")
                  for b in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK", "BODY")),
      pattern=GridPatternCfg(size=(0.0, 0.0), resolution=1.0), ray_alignment="world",
      max_distance=4.0, include_geom_groups=(0,),
    ),
    RayCastSensorCfg(
      name="stairs_soles",
      frame=tuple(ObjRef(type="body", name=b, entity="robot") for b in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")),
      pattern=GridPatternCfg(size=(0.18, 0.09), resolution=0.09), ray_alignment="base",
      max_distance=0.4, include_geom_groups=(0,),
    ),
    ContactSensorCfg(
      name="stairs_feet",
      primary=ContactMatch(mode="body", pattern=feet, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force", "pos", "normal", "tangent"),
      reduce="maxforce", num_slots=8, global_frame=True,
      history_length=cfg.decimation if FPEAK_SUB else 0,
    ),
    ContactSensorCfg(
      name="stairs_legs",
      primary=ContactMatch(mode="body", pattern=r"^[LR]_(KNEE_P|CROTCH_P)_LINK$", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"), reduce="netforce",
    ),
    ContactSensorCfg(
      name="stairs_body",
      primary=ContactMatch(mode="body", pattern=r"^(BODY|CHEST_Y_LINK|CHEST_P_LINK)$", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",), reduce="netforce",
    ),
  )

  if stage < 3:
    return
  # Command: re-anchored copy + stair spawns.
  m = cfg.commands["motion"]
  kw = {f.name: getattr(m, f.name) for f in _fields(m)}
  kw.setdefault("standing_start_prob", 0.0)
  if RL and _env("GHOST", "0") != "1":
    kw["debug_vis"] = False  # the BWC clip still plays inside the command (state host only): hide it
  cfg.commands["motion"] = StairsMotionCommandCfg(**kw, stairs_kinds=kinds, stairs_treads=treads)

  if stage < 4:
    return
  # Forward-then-zero direction command on stair envs, everywhere it is read.
  if not getattr(E, "_stairs_patched", False):
    E._reference_velocity_command = _command_wrapper(E._reference_velocity_command)
    E._stairs_patched = True
  for g in cfg.observations.values():
    for t in g.terms.values():
      if getattr(t.func, "__name__", "") == "_reference_velocity_command":
        t.func = E._reference_velocity_command

  for name, r in cfg.rewards.items():
    if (name.startswith("motion_") or name in _FLAT_ONLY) and not isinstance(r.func, type):
      r.func = _flat_only(r.func)
  for name in _FLAT_ONLY_TERMINATIONS:
    if name in cfg.terminations:
      cfg.terminations[name].func = _flat_only(cfg.terminations[name].func)

  w = lambda k, d: float(_env("W_" + k, d))  # noqa: E731
  if RL:
    for name in list(cfg.rewards):
      copy = COPY_FLAT and (name.startswith("motion_") or name in _FLAT_ONLY or name == "no_slip")
      if name not in _RL_KEEP and not name.endswith("_proximity") and not copy:
        del cfg.rewards[name]
    if not COPY_FLAT:
      for name in _FLAT_ONLY_TERMINATIONS:
        cfg.terminations.pop(name, None)
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    legs = SceneEntityCfg("robot", joint_names=(r"^[LR]_(CROTCH|KNEE|ANKLE)_.*",))
    cfg.rewards.update({
      "stairs_progress": RewardTermCfg(func=stairs_progress, weight=w("PROG", "30")),
      "stairs_stop": RewardTermCfg(func=stairs_stop, weight=w("STOP", "2"), params={"std": VEL_STD}),
      "stairs_stall": RewardTermCfg(func=stairs_stall, weight=w("STALL", "-2")),
      "stairs_overspeed": RewardTermCfg(func=stairs_overspeed, weight=w("OVERSPEED", "-10")),
      "stairs_fall_cost": RewardTermCfg(func=stairs_fall_cost, weight=w("FALL", "-30")),
      "stairs_upright": RewardTermCfg(func=envs_mdp.flat_orientation_l2, weight=w("UPRIGHT", "-2")),
      "stairs_bwc_jvel": RewardTermCfg(func=stairs_bwc_jvel, weight=w("BWC_JV", "0")),
      "stairs_bwc_ankle": RewardTermCfg(func=stairs_bwc_ankle, weight=w("BWC_ANKLE", "0")),
      "stairs_bwc_swing_foot": RewardTermCfg(func=stairs_bwc_swing_foot, weight=w("BWC_SWING", "0")),
      "stairs_bwc_cop": RewardTermCfg(func=stairs_bwc_cop, weight=w("BWC_COP", "0")),
      "stairs_joint_vel": RewardTermCfg(func=envs_mdp.joint_vel_l2, weight=w("JVEL", "-0.005"),
                                        params={"asset_cfg": legs}),
    })
    if w("AIR", "0") != 0:
      cfg.rewards["stairs_air"] = RewardTermCfg(func=stairs_air, weight=w("AIR", "0"))
    if w("CAD", "0") != 0:
      cfg.rewards["stairs_cadence"] = RewardTermCfg(func=stairs_cadence, weight=w("CAD", "0"))
    if w("LSWING", "0") != 0 and SWING_MAX > 0:
      cfg.rewards["stairs_long_swing"] = RewardTermCfg(func=stairs_long_swing, weight=w("LSWING", "0"))
    if w("STANCE", "0") != 0:
      cfg.rewards["stairs_stance"] = RewardTermCfg(func=stairs_stance, weight=w("STANCE", "0"))
    if FLOOR_STEP > 0:
      cfg.events["floor_step"] = EventTermCfg(func=_floor_step_fields, mode="startup")
    if TD_PUSH_FREE > 0 and "push_robot" in cfg.events:
      cfg.events["push_robot"].func = _push_marked(cfg.events["push_robot"].func)
    if w("TD", "0") != 0:
      cfg.rewards["stairs_touchdown"] = RewardTermCfg(func=stairs_touchdown, weight=w("TD", "0"))
    if w("IMP", "0") != 0:
      cfg.rewards["stairs_impact"] = RewardTermCfg(func=stairs_impact, weight=w("IMP", "0"))
    for k, f in (("TRUNK", stairs_trunk), ("VZ", stairs_vz), ("TRQ", stairs_torque), ("FCLEAR", stairs_feet_clear),
                 ("TREAD", stairs_tread), ("VINST", stairs_vinst), ("KNEE", stairs_knee_flex),
                 ("SAMETREAD", stairs_same_tread), ("HEADERR", stairs_heading_err), ("ROLL", stairs_roll),
                 ("STOPPOSE", stairs_stop_pose), ("RESTV", stairs_rest_speed), ("STILLSLIP", stairs_still_slip), ("OTRACK", stairs_otrack), ("HIKE", stairs_hike),
                 ("STEP", stairs_step), ("INPL", stairs_inplace), ("OPROG", stairs_oprog), ("SWINGH", stairs_swing_h),
                 ("VRATE", stairs_vrate), ("EDGEST", stairs_edge_stance), ("EDGESW", stairs_edge_swing), ("DEEP", stairs_deep), ("COMMIT", stairs_commit), ("CAPT", stairs_capture_single), ("SWINGK", stairs_swing_knee), ("FOOTBACK", stairs_foot_back), ("PDRIFT", stairs_posture_drift),
                 ("SOLEYAW", stairs_sole_yaw), ("HEADHOLD", stairs_headhold), ("SOLEFLAT", stairs_sole_flat), ("SKIM", stairs_skim),
                 ("RETR", stairs_retract), ("EVENFEET", stairs_even_feet), ("STEEP", stairs_steep)):
      if w(k, "0") != 0:
        cfg.rewards["stairs_" + k.lower()] = RewardTermCfg(func=f, weight=w(k, "0"))
    if FLIGHT_RELAX != 1.0:
      for name in FLIGHT_RELAX_TERMS:
        if name in cfg.rewards and not isinstance(cfg.rewards[name].func, type):
          cfg.rewards[name].func = _flight_relaxed(cfg.rewards[name].func)
    if w("JACC", "0") != 0:
      cfg.rewards["stairs_joint_acc"] = RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=w("JACC", "0"),
                                                      params={"asset_cfg": legs})
  else:
    cfg.rewards["stairs_lin_vel"] = RewardTermCfg(func=stairs_lin_vel, weight=w("VEL", "4"), params={"std": VEL_STD})
  cfg.rewards.update({
    "stairs_heading": RewardTermCfg(func=stairs_heading, weight=w("HEADING", "1"), params={"std": HEADING_STD}),
    "stairs_alive": RewardTermCfg(func=stairs_alive, weight=w("ALIVE", "3")),
    "stairs_arrival": RewardTermCfg(func=stairs_arrival, weight=w("ARRIVAL", "20")),
    "stairs_riser_kick": RewardTermCfg(func=stairs_riser_kick, weight=w("KICK", "-10")),
    "stairs_leg_contact": RewardTermCfg(func=stairs_leg_contact, weight=w("LEG", "-2")),
    "stairs_foot_tip": RewardTermCfg(func=stairs_foot_tip, weight=w("TIP", "-1")),
    "stairs_capture_point": RewardTermCfg(func=stairs_capture_point, weight=w("CP", "-2")),
    "stairs_static_balance": RewardTermCfg(func=stairs_static_balance, weight=w("STATIC", "0.5")),
  })
  if w("CLEAR", "0") != 0:
    cfg.rewards["stairs_swing_clearance"] = RewardTermCfg(func=stairs_swing_clearance, weight=w("CLEAR", "0"))
  if w("FOOTHOLD", "0") != 0:
    cfg.rewards["stairs_foothold"] = RewardTermCfg(func=stairs_foothold, weight=w("FOOTHOLD", "0"))
  if w("OVERHANG", "0") != 0:
    cfg.rewards["stairs_overhang"] = RewardTermCfg(func=stairs_overhang, weight=w("OVERHANG", "0"))
  if w("DS", "0") != 0:
    cfg.rewards["stairs_double_support"] = RewardTermCfg(func=stairs_double_support, weight=w("DS", "0"))
  if w("TEACHER", "0") != 0:
    cfg.rewards["stairs_teacher_match"] = RewardTermCfg(func=stairs_teacher_match, weight=w("TEACHER", "0"))
  cfg.terminations["stairs_fall"] = TerminationTermCfg(func=stairs_fall)
  if RL and ONE_LEG_T > 0:
    cfg.terminations["stairs_one_leg"] = TerminationTermCfg(func=stairs_one_leg)
  if SAT_T > 0:
    cfg.terminations["stairs_saturation"] = TerminationTermCfg(func=stairs_saturation)
  if EPISODE_S > 0:
    cfg.terminations["time_out"].func = stairs_time_out
  if cfg.curriculum is None:
    cfg.curriculum = {}
  cfg.curriculum["stairs_levels"] = CurriculumTermCfg(func=stairs_levels)
  assert not (WSCHED and AUTO), "WSCHED and AUTO both set"
  if WSCHED or AUTO:
    cfg.curriculum["w_sched"] = CurriculumTermCfg(func=w_sched)

  scan = dict(func=envs_mdp.height_scan, params={"sensor_name": "stairs_scan", "offset": SCAN_OFFSET},
              clip=(-1.0, 1.0))
  cfg.observations["actor"].terms["height_scan"] = ObservationTermCfg(
    **scan, noise=None if play or SCAN_NOISE == 0 else Unoise(n_min=-SCAN_NOISE, n_max=SCAN_NOISE))
  if not play and (SCAN_DX or SCAN_DYAW or SCAN_DZ or SCAN_FIELD or SCAN_GAIN or any(SCAN_JIT)):
    cfg.observations["actor"].terms["height_scan"].func = uncertain_scan
  assert not (SCAN_MIKI and WRONG_P > 0), "SCAN_MIKI and WRONG_P both set"
  if not play and SCAN_MIKI:
    cfg.observations["actor"].terms["height_scan"].func = miki_scan
  if not play and WRONG_P > 0:
    cfg.observations["actor"].terms["height_scan"].func = wrong_scan
  if EDGES:
    cfg.observations["actor"].terms["height_scan"].func = _edge_scan(cfg.observations["actor"].terms["height_scan"].func)
  from mjlab.tasks.tracking.config.rhps1 import vision_map

  if vision_map.VIS:
    # Student: the actor reads the onboard map, the critic keeps the exact scan. Head held pitched down.
    cfg.scene.sensors = cfg.scene.sensors + (vision_map.camera_sensor_cfg(),)
    cfg.observations["actor"].terms["height_scan"] = ObservationTermCfg(func=vision_map.vision_scan)
  if vision_map.HEAD_HOLD:
    rob = cfg.scene.entities["robot"]
    rob.init_state = dataclasses.replace(
      rob.init_state, joint_pos={**rob.init_state.joint_pos, "HEAD_P": vision_map.HEAD_P})
  from mjlab.tasks.tracking.config.rhps1 import depth_student

  if depth_student.DEPTH:
    depth_student.apply(cfg, play=play)
  cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(**scan)
  cfg.observations["critic"].terms["stairs_state"] = ObservationTermCfg(func=stairs_state)
  if CRITIC_CMD:
    cfg.observations["critic"].terms["stairs_cmd"] = ObservationTermCfg(func=stairs_critic_cmd)
  if RL and COPY_FLAT:
    # Copy tiles get exactly slot 18's term set (tardis: copy + RL guards on the same tiles negotiates instead of
    # copying, e.g. the 1.6 s cadence against the BWC's ~1 s step): every RL-only term acts on stair envs only.
    for name, r in cfg.rewards.items():
      copy = name.startswith("motion_") or name in _FLAT_ONLY or name == "no_slip"
      if not copy and name not in _RL_KEEP and not name.endswith("_proximity") and not isinstance(r.func, type):
        r.func = _stairs_mask(r.func)
  if RL and not COPY_FLAT:
    # Same widths so the walking checkpoint loads; the reference means nothing here.
    for k in ("command", "motion_anchor_pos_b", "motion_anchor_ori_b"):
      t = cfg.observations["critic"].terms.get(k)
      if t is not None:
        t.func = _zeroed(t.func)
  from .learner import apply_critic

  for n in PUSH_FREE_TERMS if TD_PUSH_FREE > 0 and not play else ():
    if isinstance(cfg.rewards[n].func, type):
      raise ValueError(f"PUSH_FREE_TERMS: {n} keeps a state, it cannot be switched off")
    cfg.rewards[n].func = _push_free(cfg.rewards[n].func)
  apply_critic(cfg)
  from . import pushes

  pushes.apply(cfg, play=play)

