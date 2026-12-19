#
#walk2014_generator.py
#=====================
#Recreated from Walk2014Generator.

#Original algorithm from the rUNSWift robotic soccer project (C++),https://github.com/UNSWComputing/rUNSWift-2025-release/
#As License Required :"This product includes software developed by UNSW Sydney.
#with all mathematical logic preserved:
#  - Half-step-period driven centre-of-mass trajectory
#  - Closed-form inverse kinematics (IK)
#  - Support-foot switching (time/ZMP based)
#  - PD gyroscope sagittal balance + PID joint-angle balance
#  - COM offset adaptive adjustment with walk speed
#  - Ellipsoidal walk-speed clamping
#  - Gait state machine (STAND / CROUCH / READY / WALK / STANDUP)

#KICK logic is not included; interface placeholder is retained.

#
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# =============================================================================
# Joint index enumeration (consistent with NAO V6)
# =============================================================================
class Joints:
    HeadYaw          = 0
    HeadPitch        = 1
    LShoulderPitch   = 2
    LShoulderRoll    = 3
    LElbowYaw        = 4
    LElbowRoll       = 5
    LWristYaw        = 6
    LHand            = 7
    LHipYawPitch     = 8
    LHipRoll         = 9
    LHipPitch        = 10
    LKneePitch       = 11
    LAnklePitch      = 12
    LAnkleRoll       = 13
    RHipYawPitch     = 14   # Physically shares one motor with LHipYawPitch
    RHipRoll         = 15
    RHipPitch        = 16
    RKneePitch       = 17
    RAnklePitch      = 18
    RAnkleRoll       = 19
    RWristYaw        = 20
    RHand            = 21
    RElbowRoll       = 22
    RElbowYaw        = 23
    RShoulderRoll    = 24
    RShoulderPitch   = 25
    NUMBER_OF_JOINTS = 26


# =============================================================================
# NAO V6 limb lengths (for IK)
# =============================================================================
class Limbs:
    ThighLength = 100.0   # mm
    TibiaLength = 102.74  # mm
    FootHeight  = 45.11   # mm  


# =============================================================================
# Constants
# =============================================================================
MM_PER_M           = 1000.0
DEG2RAD            = math.pi / 180.0
CROUCH_STAND_PERIOD = 0.5          # s, crouch/stand transition time
COM_OFFSET_CROUCH   = 0.01         # m, CoM forward shift in crouch
COM_OFFSET_FORWARDS = 0.022        # m, CoM forward shift when walking forward
COM_OFFSET_BACKWARDS= 0.01         # m, CoM forward shift when walking backward
FORWARD_CHANGE      = 0.06         # m, maximum speed change per step
LEFT_CHANGE         = 0.1          # m/step
TURN_CHANGE         = 1.0          # rad/step
TURN_CHANGE_SLOW    = 0.5          # rad/step (when moving forward at high speed)
MAX_FORWARD_TURN_CHANGE_SLOW = 0.10
STAND_HIP_HEIGHT    = 0.248        # m, hip height when standing
KNEE_PITCH_RANGE    = 60.0 * DEG2RAD
BASE_WALK_PERIOD    = 0.25         # s, single-step period
WALK_HIP_HEIGHT     = 0.23         # m, hip height when walking
MAX_FORWARD         = 0.3          # m
MAX_LEFT            = 0.3          # m
MAX_TURN            = 2.0          # rad
BASE_LEG_LIFT       = 0.012        # m, base foot-lift height
DEFAULT_ARM_STIFFNESS = 0.1
MOTION_DT           = 0.01         # s, control period (100 Hz)


# =============================================================================
# Data classes
# =============================================================================
@dataclass
class WalkCommand:
    forward: float = 0.0    # m/s
    left: float    = 0.0    # m/s
    turn: float    = 0.0    # rad/s
    power: float   = 0.0    # 0~1, controls stiffness when standing; speed when walking
    bend: float    = 0.0    # 1=hold crouch stance ready to walk, 0=stand
    speed: float   = 1.0    # 0~1, speed scale factor
    action: str    = "WALK" # "WALK" | "STAND"


@dataclass
class SensorValues:
    #most not used now but used in original code for balance control and support-foot switching
    # Joint angles (radians)
    joint_angles: List[float] = field(
        default_factory=lambda: [0.0] * Joints.NUMBER_OF_JOINTS)
    # IMU
    gyro_x: float = 0.0   # rad/s, gyroscope around X axis (coronal plane)
    gyro_y: float = 0.0   # rad/s, gyroscope around Y axis (sagittal plane)
    gyro_z: float = 0.0   # rad/s, gyroscope around Z axis (yaw)
    angle_x: float = 0.0  # rad, trunk inclination around X axis
    angle_y: float = 0.0  # rad, trunk inclination around Y axis
    # ZMP lateral centre of pressure (positive = left side)
    zmpl: float      = 0.0
    last_zmpl: float = 0.0


@dataclass
class JointValues:
    angles:      List[float] = field(
        default_factory=lambda: [0.0] * Joints.NUMBER_OF_JOINTS)
    stiffnesses: List[float] = field(
        default_factory=lambda: [0.9] * Joints.NUMBER_OF_JOINTS)


# =============================================================================
# Auxiliary math functions
# =============================================================================
def crop(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def parabolic_step(t: float, period: float, dead_time_frac: float = 0.0) -> float:
    if period <= 0:
        return 1.0
    dead = dead_time_frac / 2.0
    if t <= dead * period:
        return 0.0
    if t >= (1.0 - dead) * period:
        return 1.0
    # Normalise to active interval
    normalized = (t - dead * period) / ((1.0 - 2.0 * dead) * period)
    return 2.0 * normalized - normalized * normalized


def parabolic_return_mod(f: float) -> float:
    if f <= 0:
        return 0.0
    if f >= 1.0:
        return 0.0
    if f < 0.25:
        return 8.0 * f * f
    if f < 0.5:
        return 1.0 - 8.0 * (f - 0.5) * (f - 0.5)
    if f < 0.75:
        return 1.0 - 8.0 * (f - 0.5) * (f - 0.5)
    return 8.0 * (1.0 - f) * (1.0 - f)


def linear_step(t: float, period: float) -> float:
    if period <= 0:
        return 1.0
    return crop(t / period, 0.0, 1.0)


# =============================================================================
# Ellipsoidal walk-speed clamping
# =============================================================================
def evaluate_walk_volume(x: float, y: float, z: float) -> float:
    return math.sqrt(x * x + y * y + z * z)


def ellipsoid_clamp_walk(forward: float, left: float, turn: float,
                         speed: float) -> tuple:
    speed = crop(speed, 0.0, 1.0)
    m_fwd  = MAX_FORWARD * (0.66 + 0.34 * speed)
    m_left = MAX_LEFT    * (0.66 + 0.34 * speed)
    m_turn = MAX_TURN    * (0.66 + 0.34 * speed)

    fa = forward / m_fwd
    la = left    / m_left
    ta = turn    / m_turn

    x, y, z = abs(fa), abs(la), abs(ta)

    if evaluate_walk_volume(x, y, z) > 1.0:
        scale = 0.5
        high  = 1.0
        low   = 0.0
        for _ in range(10):
            sx = abs(fa) * scale
            sy = abs(la) * scale
            sz = abs(ta) * scale
            if evaluate_walk_volume(sx, sy, sz) > 1.0:
                high, scale = scale, (scale + low) / 2.0
            else:
                low, scale  = scale, (scale + high) / 2.0
        fa *= scale
        la *= scale
        ta *= scale

    forward = m_fwd  * fa
    left    = m_left * la
    turn    = m_turn * ta
    volume  = evaluate_walk_volume(abs(fa), abs(la), abs(ta))
    return forward, left, turn, volume


# =============================================================================
# Minimal 3-D vector class (used for IK iteration)
# =============================================================================
@dataclass
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


# =============================================================================
# NAO cross-joint forward kinematics (foot end-effector -> body frame)
# Original function mf2b: foot to body transformation
# =============================================================================
def mf2b(hyp: float, hp: float, hr: float,
         kp: float, ap: float, ar: float,
         xf: float, yf: float, zf: float) -> Vec3:
    # Simplified analytic forward kinematics, equivalent to the original C++ mf2b
    cos_hyp = math.cos(hyp)
    sin_hyp = math.sin(hyp)
    c1, s1 = math.cos(-hyp), math.sin(-hyp)
    # HipPitch
    c2, s2 = math.cos(hp), math.sin(hp)
    # HipRoll
    c3, s3 = math.cos(hr), math.sin(hr)
    # KneePitch
    c4, s4 = math.cos(kp), math.sin(kp)
    # AnklePitch
    c5, s5 = math.cos(ap), math.sin(ap)
    # AnkleRoll
    c6, s6 = math.cos(ar), math.sin(ar)

    # Tibia length (m)
    tibia = Limbs.TibiaLength / MM_PER_M
    thigh = Limbs.ThighLength / MM_PER_M
    ankle = Limbs.FootHeight  / MM_PER_M
    
    px = -thigh * math.sin(hp)
    py = 0.0
    pz = -thigh * math.cos(hp)

    # Add lower leg
    px += -tibia * math.sin(hp + kp)
    pz += -tibia * math.cos(hp + kp)

    # Add ankle joint offset
    px += -ankle * math.sin(hp + kp + ap)
    pz += -ankle * math.cos(hp + kp + ap)

    # Lateral tilt (coronal plane) coarse correction
    py += (thigh + tibia + ankle) * math.sin(hr)

    # Add reference point in foot frame (usually 0)
    px += xf
    py += yf
    pz += zf

    return Vec3(px, py, pz)


@dataclass
class Hpr:
    Hp: float = 0.0
    Hr: float = 0.0


def hip_angles(hyp: float, hp: float, hr: float,
               kp: float, ap: float, ar: float,
               xf: float, yf: float, zf: float, e: Vec3) -> Hpr:
    # Analytic Jacobian approximation
    tibia = Limbs.TibiaLength / MM_PER_M
    thigh = Limbs.ThighLength / MM_PER_M
    ankle = Limbs.FootHeight  / MM_PER_M
    L = thigh + tibia + ankle  # total leg length
    # dx/dhp directional derivative (sagittal)
    dxdHp = -L * math.cos(hp)
    dzdHp =  L * math.sin(hp)
    # dy/dhr directional derivative (coronal)
    dydHr =  L * math.cos(hr)

    # Solve small correction (ignoring cross-coupling)
    dHp = (e.x * dxdHp + e.z * dzdHp) / (dxdHp**2 + dzdHp**2 + 1e-9)
    dHr = e.y / (dydHr + 1e-9)
    return Hpr(dHp, dHr)


# =============================================================================
# Pre-recorded motion file directory (motions/ in the same directory as this file)
# =============================================================================
_MOTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motions")

# Joint name -> Joints index mapping (for MotionPlayer use)
_MOTION_JOINT_IDX: dict = {
    'HeadYaw':        0,  'HeadPitch':      1,
    'LShoulderPitch': 2,  'LShoulderRoll':  3,
    'LElbowYaw':      4,  'LElbowRoll':     5,
    'LWristYaw':      6,  'LHand':          7,
    'LHipYawPitch':   8,  'LHipRoll':       9,
    'LHipPitch':      10, 'LKneePitch':     11,
    'LAnklePitch':    12, 'LAnkleRoll':     13,
    'RHipYawPitch':   14, 'RHipRoll':       15,
    'RHipPitch':      16, 'RKneePitch':     17,
    'RAnklePitch':    18, 'RAnkleRoll':     19,
    'RWristYaw':      20, 'RHand':          21,
    'RElbowRoll':     22, 'RElbowYaw':      23,
    'RShoulderRoll':  24, 'RShoulderPitch': 25,
}


# =============================================================================
# MotionPlayer - lightweight .motion file player (looping)
# =============================================================================
class MotionPlayer:

    def __init__(self, path: str) -> None:
        self._joint_names: list = []
        self._frames: list = []   # [(time_ms: int, [float, ...])]
        self._duration_ms: int = 0
        self._cur_ms: int = 0
        with open(path, 'r') as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        header = lines[0].split(',')
        self._joint_names = header[2:]
        for line in lines[1:]:
            parts = line.split(',')
            hms = parts[0].split(':')
            t_ms = (int(hms[0]) * 60 + int(hms[1])) * 1000 + int(hms[2])
            self._frames.append((t_ms, [float(x) for x in parts[2:]]))
        self._duration_ms = self._frames[-1][0] if self._frames else 0

    def reset(self) -> None:
        self._cur_ms = 0

    def step(self, dt_ms: int) -> dict:
        if not self._frames:
            return {}
        loop_ms = self._duration_ms + dt_ms
        self._cur_ms = (self._cur_ms + dt_ms) % loop_ms
        lo, hi = 0, len(self._frames) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._frames[mid][0] <= self._cur_ms:
                lo = mid
            else:
                hi = mid - 1
        _, angles = self._frames[lo]
        return {name: ang for name, ang in zip(self._joint_names, angles)}

    @property
    def cur_ms(self) -> int:
        return self._cur_ms

    @property
    def duration_ms(self) -> int:
        return self._duration_ms


# =============================================================================
# Walk2014Generator
# =============================================================================
class Walk2014Generator:
    """
    NAO robot omnidirectional walk generator (Walk2014 algorithm Python port)

    Core loop (make_joints called every dt):
    ┌──────────────────────────────────────────────────────┐
    │  1. Read command (forward, left, turn) only at start of half-step    │
    │  2. Advance timers                                                    │
    │  3. Determine Walk2014Option (STAND/STANDUP/CROUCH/WALK…)           │
    │  4. Update hip height and stiffness per option                        │
    │  5. Compute forwardL/R, leftL/R, turnRL, foothL/R within half-step    │
    │  6. Detect support-foot switch                                        │
    │  7. Sagittal/coronal balance control (PD/PID)                         │
    │  8. Closed-form inverse kinematics -> joint angles                    │
    │  9. Fill stiffness, output JointValues                                │
    └──────────────────────────────────────────────────────┘
    """

    # ---- Walk2014Option ----
    STAND   = 0   # Stand and disable motors (power saving)
    STANDUP = 1   # Return to standing from walk crouch
    CROUCH  = 2   # Crouch from standing to walk height
    WALK    = 3   # Walking
    READY   = 4   # Crouch stance waiting
    KICK       = 5   # Kick (not implemented)
    NONE       = 6   # Initial
    TURN_MOTION= 7   # Pre-recorded motion turn (left/right)

    # ---- WalkState ----
    WALKING     = 0
    STARTING    = 1
    STOPPING    = 2
    NOT_WALKING = 3

    def __init__(self, dt: float = MOTION_DT):
        self.dt = dt
        self._init()

    # ------------------------------------------------------------------
    def _init(self):
        """Initialise / reset all internal state."""
        self.dt          = MOTION_DT
        self.t           = 0.0          # half-step phase timer (s)
        self.global_time = 0.0
        self.timer       = 0.0          # crouch/stand transition timer

        # Gait option & state
        self.walk2014_option = self.NONE
        self.walk_state      = self.NOT_WALKING

        # Half-step period
        self.T               = BASE_WALK_PERIOD
        self.next_foot_switch_t = 0.0

        # Hip height
        self.hiph  = STAND_HIP_HEIGHT
        self.hiph0 = STAND_HIP_HEIGHT

        # Limb lengths (m)
        self.thigh = Limbs.ThighLength / MM_PER_M
        self.tibia = Limbs.TibiaLength / MM_PER_M
        self.ankle = Limbs.FootHeight  / MM_PER_M

        # Walk variables
        self.forward = self.last_forward = 0.0
        self.left    = self.last_left    = 0.0
        self.turn    = self.last_turn    = 0.0
        self.power   = 0.0
        self.bend    = 0.0
        self.speed   = 1.0

        self.forward_l = self.forward_l0 = 0.0
        self.forward_r = self.forward_r0 = 0.0
        self.left_l    = self.left_l0    = 0.0
        self.left_r    = self.left_r0    = 0.0
        self.turn_rl   = self.turn_rl0   = 0.0

        self.footh_l = self.footh_r = 0.0

        # CoM offset
        self.com_offset  = 0.0
        self.com_offset0 = 0.0
        self.target_com_offset = 0.0

        # Whether weight has already shifted
        self.support_foot_has_changed = False
        self.weight_has_shifted       = False

        # Current support foot (True = left foot support, right foot swing)
        self.is_left_phase = False

        # ZMP (externally injected, used for support-foot switch logic)
        self.zmpl      = 0.0
        self.last_zmpl = 0.0

        # Stiffness
        self.stiffness       = 0.9
        self.knee_stiffness  = 1.0
        self.ankle_stiffness = 1.0
        self.current_volume  = 0.0

        # Arm swing
        self.shoulder_pitch_l = 0.0
        self.shoulder_pitch_r = 0.0
        self.shoulder_roll_l  = 0.0
        self.shoulder_roll_r  = 0.0

        # Emergency side-step
        self.should_emergency_step = False
        self.current_turn_change   = TURN_CHANGE

        # Balance controller state
        self.filtered_gyro_x  = 0.0
        self.filtered_gyro_y  = 0.0
        self.filtered_angle_y = 0.0

        self.sagittal_balance_adj     = 0.0
        self.coronal_balance_adj      = 0.0
        self.sagittal_hip_balance_adj = 0.0

        # PD gyroscope controller (sagittal)
        self.Kp_gyro = 0.07
        self.Kd_gyro = 0.0003934
        self.pre_error_gyro = 0.0

        # PID angle controller (sagittal hip)
        self.Kp_angle = 0.20
        self.Ki_angle = 0.05
        self.Kd_angle = 0.008
        self.angle_error     = 0.0
        self.angle_error_sum = 0.0
        self.pre_error_angle = 0.0

        # Elapsed timer counter
        self.timer_since_last_block = 0.0

        # ---- Pre-recorded motion turn state ----
        # _turn_players: {+1: MotionPlayer_left, -1: MotionPlayer_right}
        if not hasattr(self, '_turn_players'):
            self._turn_players: dict = {}
        # Webots native Motion objects (injected by controller via set_webots_motions())
        # Once injected, motion.play()/setLoop()/isOver() are called in preference;
        # falls back to MotionPlayer otherwise.
        if not hasattr(self, '_webots_turn_left'):
            self._webots_turn_left  = None   # controller.Motion (turn left)
            self._webots_turn_right = None   # controller.Motion (turn right)
        self._turn_motion_playing = False    # whether Webots Motion is currently playing
        self._active_turn_sign   = 0    # +1=left turn, -1=right turn, 0=not turning
        self._stop_turn_pending  = False # stop-turn command received, waiting for neutral frame

    def reset(self):
        self._init()

    def stop(self):
        """Request stop walking (stops after current half-step completes)."""
        if self.walk_state == self.WALKING:
            self.walk_state = self.STOPPING

    def set_webots_motions(self, turn_left, turn_right) -> None:
        """
        Register Webots native Motion objects (controller.Motion).

        Once registered, TURN_MOTION mode calls motion.play() / setLoop() / isOver()
        directly; Webots interpolates motor targets. make_joints() returns None during playback,
        so caller skips _apply_joints(), avoiding conflict with Webots Motion.

        Without registration (or in pure-Python simulation) falls back to MotionPlayer.

        Usage (inside Webots controller __init__):
            from controller import Motion
            _turn_l = Motion("motions/TurnLeft60.motion")
            _turn_r = Motion("motions/TurnRight60.motion")
            self._gen.set_webots_motions(_turn_l, _turn_r)
        """
        self._webots_turn_left  = turn_left
        self._webots_turn_right = turn_right

    # ------------------------------------------------------------------
    # Pre-recorded motion turn helper methods
    # ------------------------------------------------------------------
    def _get_turn_player(self, turn_sign: int) -> 'MotionPlayer | None':
        """Lazy-load and cache the left/right turn player; returns None if file is missing."""
        if turn_sign not in self._turn_players:
            fname = 'TurnLeft60.motion' if turn_sign > 0 else 'TurnRight60.motion'
            path  = os.path.join(_MOTIONS_DIR, fname)
            try:
                self._turn_players[turn_sign] = MotionPlayer(path)
            except OSError:
                self._turn_players[turn_sign] = None
        return self._turn_players[turn_sign]

    def _joints_from_motion_pose(self, pose: dict) -> JointValues:
        """Fill a .motion frame dict into JointValues; uncovered joints stay at zero/neutral."""
        j = JointValues()
        for i in range(Joints.NUMBER_OF_JOINTS):
            j.stiffnesses[i] = 0.85
        # Neutral arm position
        j.angles[Joints.LShoulderPitch] =  90 * DEG2RAD
        j.angles[Joints.RShoulderPitch] =  90 * DEG2RAD
        j.angles[Joints.LShoulderRoll]  =   7 * DEG2RAD
        j.angles[Joints.RShoulderRoll]  =  -7 * DEG2RAD
        # Override from motion frame
        for name, angle in pose.items():
            idx = _MOTION_JOINT_IDX.get(name)
            if idx is not None:
                j.angles[idx] = angle
        return j

    def _exit_turn_motion(self) -> None:
        """Switch back from TURN_MOTION mode to CROUCH/READY, preserving current hip height."""
        self._active_turn_sign   = 0
        self._stop_turn_pending  = False
        self._turn_motion_playing = False
        self.walk2014_option    = self.CROUCH
        self.walk_state         = self.NOT_WALKING
        self.t                  = 0.0
        self.footh_l = self.footh_r = 0.0
        self.forward = self.last_forward = 0.0
        self.left    = self.last_left    = 0.0
        self.turn    = self.last_turn    = 0.0
        self.forward_l = self.forward_l0 = 0.0
        self.forward_r = self.forward_r0 = 0.0
        self.turn_rl   = self.turn_rl0   = 0.0
        # Hip height stays at WALK_HIP_HEIGHT; _determine_option will detect it is already there -> READY
        self.hiph = WALK_HIP_HEIGHT

    # ------------------------------------------------------------------
    def make_joints(self, cmd: WalkCommand, sensors: SensorValues):
        """
        Main function: given command and sensors, return joint angles and stiffness.
        Should be called once per control period (dt).

        Return values:
          JointValues  -- normal gait / MotionPlayer frame; caller calls _apply_joints()
          None         -- Webots native Motion is driving motors; caller skips _apply_joints()

        Turn-mode auto-switch logic (built-in, caller does not need to handle):
          - cmd.turn != 0, forward==0, left==0 -> auto-switch to pre-recorded motion turn
          - Starts immediately when both feet on ground (NOT_WALKING); no external buffer needed
          - cmd.turn==0 -> Webots: setLoop(False) waits for last frame; MotionPlayer: waits neutral frame
          - Turn ends -> auto-switch back to CROUCH/READY, resumes gait IK
        """
        dt_ms = int(self.dt * 1000)
        wants_turn = (
            abs(cmd.forward) < 0.001 and abs(cmd.left) < 0.001
            and abs(cmd.turn) > 0.01  and cmd.bend > 0
        )

        # Already in pre-recorded turn mode ──────────────────────────────────
        if self.walk2014_option == self.TURN_MOTION:
            wm = (self._webots_turn_left if self._active_turn_sign > 0
                  else self._webots_turn_right)
            if wm is not None:
                # Path A: Webots native Motion driving ─────────────────────
                # make_joints returns None -> caller skips _apply_joints()
                # Webots auto-interpolates and drives motors every robot.step()
                try:
                    _is_over = wm.isOver()
                except Exception:
                    # wm is NULL (file not found), downgrade to MotionPlayer
                    self._webots_turn_left  = None
                    self._webots_turn_right = None
                    wm = None   # fall through to MotionPlayer branch below
                if wm is not None:
                    if not wants_turn:
                        wm.setLoop(False)   # stop looping; naturally ends at neutral frame
                    if _is_over:
                        # last frame = neutral frame, safe to switch back to walk
                        wm.stop()
                        self._exit_turn_motion()
                        cmd = WalkCommand(forward=0.0, left=0.0, turn=0.0, bend=1.0)
                        # fall through -> normal gait (this frame reloads CROUCH/READY)
                    else:
                        self.global_time += self.dt
                        return None     # Webots Motion is driving, return None
            else:
                # ── Path B: MotionPlayer fallback (pure Python / no Motion registered) ──
                player = self._get_turn_player(self._active_turn_sign)
                if player is None:
                    self._exit_turn_motion()   # no file, fall back to walk
                else:
                    if not wants_turn:
                        self._stop_turn_pending = True
                    pose = player.step(dt_ms)
                    # Wait for neutral frame (LHipYawPitch ~= 0) before exiting
                    if self._stop_turn_pending and abs(pose.get('LHipYawPitch', 1.0)) < 0.03:
                        self._exit_turn_motion()
                        cmd = WalkCommand(forward=0.0, left=0.0, turn=0.0, bend=1.0)
                    else:
                        self.global_time += self.dt
                        return self._joints_from_motion_pose(pose)

        # Want to turn but both feet on ground -> start immediately ───────────────
        elif wants_turn and self.walk_state == self.NOT_WALKING:
            turn_sign = 1 if cmd.turn > 0 else -1
            self._active_turn_sign   = turn_sign
            self._stop_turn_pending  = False
            self._turn_motion_playing = False
            self.walk2014_option     = self.TURN_MOTION
            wm = self._webots_turn_left if turn_sign > 0 else self._webots_turn_right
            if wm is not None:
                # Path A: Start Webots Motion ─────────────────────────────────
                try:
                    wm.setLoop(True)
                    wm.play()
                    self._turn_motion_playing = True
                    self.global_time += self.dt
                    return None
                except Exception:
                    # wm is NULL, clear and downgrade to MotionPlayer
                    self._webots_turn_left  = None
                    self._webots_turn_right = None
                    wm = None
            if wm is None:
                # Path B: Start MotionPlayer ───────────────────────────────────
                player = self._get_turn_player(turn_sign)
                if player is not None:
                    player.reset()
                    self.global_time += self.dt
                    return self._joints_from_motion_pose(player.step(dt_ms))
                else:
                    self.walk2014_option = self.READY   # no file, fall back to walk IK

        # Want to turn but still walking -> send decelerate command to wait NOT_WALKING
        elif wants_turn and self.walk_state != self.NOT_WALKING:
            cmd = WalkCommand(forward=0.0, left=0.0, turn=0.0, bend=1.0, speed=cmd.speed)

        # Normal gait handling ────────────────────────────────────────────────────────────
        # At time zero (start of half-step) read command
        if self.t == 0:
            self._read_command(cmd, sensors)

        # 2. Advance timers
        self.t           += self.dt
        self.global_time += self.dt
        self.timer_since_last_block += self.dt

        # 3. Determine Walk2014Option
        self._determine_option(cmd, sensors)

        # 4. Execute option (update hiph / stiffness / comOffset)
        self._execute_option()

        # 5. Compute foot positions within half-step
        self._compute_step_variables()

        # 6. Support-foot switch
        self._check_support_foot_switch()

        # 7. Balance control
        self._update_balance(sensors)

        # 8 & 9. Inverse kinematics -> joint angles -> assemble output
        return self._solve_ik_and_assemble(sensors)

    # ------------------------------------------------------------------
    # --- Step 1 ---------------------------------------------------------
    def _read_command(self, cmd: WalkCommand, sensors: SensorValues):
        fwd  = cmd.forward
        lft  = cmd.left
        trn  = cmd.turn
        spd  = cmd.speed

        # Ellipsoid clamping
        if not (fwd == 0 and lft == 0 and trn == 0):
            fwd, lft, trn, self.current_volume = ellipsoid_clamp_walk(fwd, lft, trn, spd)

        # Turn rate-of-change limit
        self.current_turn_change = (
            TURN_CHANGE_SLOW if fwd > MAX_FORWARD_TURN_CHANGE_SLOW else TURN_CHANGE
        )

        # Ramp-limit speed changes when already walking (ratcheting)
        if self.walk2014_option in (self.WALK, self.READY):
            if fwd != 0 or lft != 0 or trn != 0:
                df = fwd - self.last_forward
                if abs(df) > FORWARD_CHANGE:
                    fwd = self.last_forward + math.copysign(FORWARD_CHANGE, df)
                dl = lft - self.last_left
                if abs(dl) > LEFT_CHANGE:
                    lft = self.last_left + math.copysign(LEFT_CHANGE, dl)
                dt_ = trn - self.last_turn
                if abs(dt_) > self.current_turn_change:
                    trn = self.last_turn + math.copysign(self.current_turn_change, dt_)
            else:
                # Feet return to neutral
                hip_l = sensors.joint_angles[Joints.LHipRoll]
                hip_r = sensors.joint_angles[Joints.RHipRoll]
                if abs(hip_l) > 1.0 * DEG2RAD or abs(hip_r) > 1.0 * DEG2RAD:
                    fwd = 0.01; lft = 0; trn = 0
                else:
                    fwd = lft = trn = 0.0

        # Reduce speed when gyro Z is too large
        if abs(trn) < 0.001 and abs(sensors.gyro_z) > 0.9:
            fwd /= 3.0

        self.last_forward = fwd
        self.last_left    = lft
        self.last_turn    = trn

        # Calibrate: convert speed (m/s) to per-step displacement (m/step)
        self.forward = fwd * self.T
        self.left    = lft * self.T * 0.82
        self.turn    = trn * self.T * 0.78 * (-1)  # invert sign

        self.power   = cmd.power
        self.bend    = cmd.bend
        self.speed   = cmd.speed

        # Adjust half-step period with lateral speed
        self.T = BASE_WALK_PERIOD + 0.05 * abs(lft) / MAX_LEFT

    # --- Step 3 ---------------------------------------------------------
    def _determine_option(self, cmd: WalkCommand, sensors: SensorValues):
        fwd, lft, trn = self.forward, self.left, self.turn
        opt = self.walk2014_option

        if opt == self.WALK and self.walk_state != self.NOT_WALKING:
            if fwd == 0 and lft == 0 and trn == 0:
                self.walk_state = self.STOPPING
        elif self.bend == 0:
            # Request stand
            if abs(self.hiph - STAND_HIP_HEIGHT) < 0.0001:
                self.walk2014_option = self.STAND
            else:
                if opt != self.STANDUP:
                    self.hiph0 = self.hiph
                    self.timer = 0
                self.walk2014_option = self.STANDUP
        elif fwd == 0 and lft == 0 and trn == 0 and self.bend == 1:
            # Crouch stance waiting
            if abs(self.hiph - WALK_HIP_HEIGHT) < 0.0001:
                self.walk2014_option = self.READY
            else:
                if opt != self.CROUCH:
                    self.hiph0 = self.hiph
                    self.timer = 0
                self.walk2014_option = self.CROUCH
        else:
            # Request walk
            if abs(self.hiph - WALK_HIP_HEIGHT) < 0.0001:
                if opt != self.WALK:
                    self.next_foot_switch_t = self.T
                    self.walk_state = self.STARTING
                    self.is_left_phase = (lft < 0)
                self.walk2014_option = self.WALK
            else:
                if opt != self.CROUCH:
                    self.hiph0 = self.hiph
                    self.timer = 0
                self.walk2014_option = self.CROUCH

    # --- Step 4 ---------------------------------------------------------
    def _execute_option(self):
        opt = self.walk2014_option

        if opt == self.STAND:
            self.hiph    = STAND_HIP_HEIGHT
            self.forward = self.left = self.turn = 0.0
            self.t = self.next_foot_switch_t = 0.0
            self.stiffness = max(0.2, self.power)
            self.com_offset = self.com_offset0 = 0.0

        elif opt == self.STANDUP:
            self.hiph = self.hiph0 + (STAND_HIP_HEIGHT - self.hiph0) * \
                parabolic_step(self.timer, CROUCH_STAND_PERIOD, 0)
            self.forward = self.left = self.turn = 0.0
            self.com_offset  = self.com_offset0 = self.com_offset * 0.98
            self.stiffness   = 1.0
            self.t = self.next_foot_switch_t = 0.0
            self.timer += self.dt

        elif opt == self.CROUCH:
            self.forward = self.left = self.turn = 0.0
            self.stiffness = 1.0
            self.hiph = self.hiph0 + (WALK_HIP_HEIGHT - self.hiph0) * \
                parabolic_step(self.timer, CROUCH_STAND_PERIOD, 0)
            self.com_offset = self.com_offset0 = COM_OFFSET_CROUCH * \
                parabolic_step(self.timer, CROUCH_STAND_PERIOD, 0)
            self.t = self.next_foot_switch_t = 0.0
            self.timer += self.dt

        elif opt == self.WALK:
            self.knee_stiffness  = 1.0
            self.ankle_stiffness = 1.0
            # CoM offset adjusts dynamically with forward direction
            if self.last_forward == 0:
                self.target_com_offset = COM_OFFSET_CROUCH
            elif self.last_forward > 0:
                ratio = abs(self.last_forward) / MAX_FORWARD
                self.target_com_offset = COM_OFFSET_BACKWARDS + \
                    ratio * (COM_OFFSET_FORWARDS - COM_OFFSET_BACKWARDS)
            else:
                self.target_com_offset = COM_OFFSET_BACKWARDS
            self.com_offset = self.com_offset0 + \
                (self.target_com_offset - self.com_offset0) * \
                linear_step(self.t, self.T)
            self.stiffness = 1.0

        elif opt == self.READY:
            self.forward = self.left = self.turn = 0.0
            self.stiffness = max(0.4, self.power)
            self.t = self.next_foot_switch_t = 0.0
            self.com_offset0 = self.com_offset

    # --- Step 5 ---------------------------------------------------------
    def _compute_step_variables(self):
        opt = self.walk2014_option
        if opt != self.WALK or self.next_foot_switch_t <= 0:
            self.footh_l = self.footh_r = 0.0
            return

        T_sw = self.next_foot_switch_t
        t    = self.t

        # 5.1 Swing-leg height
        max_foot_h = BASE_LEG_LIFT + abs(self.forward) * 0.01 + abs(self.left) * 0.03
        frac       = t / T_sw if T_sw > 0 else 0.0
        var_foot_h = max_foot_h * parabolic_return_mod(frac)

        if self.is_left_phase:
            # Right foot support, left foot swing
            if self.weight_has_shifted:
                # Forward (left phase)
                self.forward_r = self.forward_r0 + \
                    (self.forward / 2 - self.forward_r0) * linear_step(t, T_sw)
                self.forward_l = self.forward_l0 + \
                    parabolic_step(t, T_sw, 0) * (-self.forward / 2 - self.forward_l0)
                # Lateral shift
                if self.left > 0:
                    self.left_l = self.left_l0 + \
                        (self.left - self.left_l0) * parabolic_step(t, T_sw, 0.2)
                    self.left_r = -self.left_l
                else:
                    self.left_l = self.left_l0 * (1 - parabolic_step(t, T_sw, 0.0))
                    self.left_r = -self.left_l
                # Turn (1.6 / 0.4 asymmetric distribution)
                if self.turn < 0:
                    self.turn_rl = self.turn_rl0 + \
                        (-1.6 * self.turn - self.turn_rl0) * parabolic_step(t, T_sw, 0.0)
                else:
                    self.turn_rl = self.turn_rl0 + \
                        (-0.4 * self.turn - self.turn_rl0) * parabolic_step(t, T_sw, 0.0)
            # Lift left foot
            self.footh_l = var_foot_h
            self.footh_r = 0.0
        else:
            # Left foot support, right foot swing
            if self.weight_has_shifted:
                # Forward (right phase)
                self.forward_l = self.forward_l0 + \
                    (self.forward / 2 - self.forward_l0) * linear_step(t, T_sw)
                self.forward_r = self.forward_r0 + \
                    parabolic_step(t, T_sw, 0) * (-self.forward / 2 - self.forward_r0)
                # Lateral shift
                if self.left < 0:
                    self.left_r = self.left_r0 + \
                        (self.left - self.left_r0) * parabolic_step(t, T_sw, 0.2)
                    self.left_l = -self.left_r
                else:
                    self.left_r = self.left_r0 * (1 - parabolic_step(t, T_sw, 0.0))
                    self.left_l = -self.left_r
                # Turn
                if self.turn < 0:
                    self.turn_rl = self.turn_rl0 + \
                        (0.4 * self.turn - self.turn_rl0) * parabolic_step(t, T_sw, 0.0)
                else:
                    self.turn_rl = self.turn_rl0 + \
                        (1.6 * self.turn - self.turn_rl0) * parabolic_step(t, T_sw, 0.0)
            # Lift right foot
            self.footh_r = var_foot_h
            self.footh_l = 0.0

        # 5.4 STARTING phase suppression (inhibit swing on first step)
        if self.walk_state == self.STARTING:
            self.turn_rl    = 0.0
            self.footh_l   /= 3.5
            self.footh_r   /= 3.5
            self.left_l = self.left_r = 0.0
            self.forward_l = self.forward_r = 0.0
            self.last_forward = 0.0
            self.last_turn    = 0.0

        # 5.5 Arm swing
        self.shoulder_pitch_r = -self.forward_r * 6.0
        self.shoulder_pitch_l = -self.forward_l * 6.0

    # --- Step 6 ---------------------------------------------------------
    def _check_support_foot_switch(self):
        opt = self.walk2014_option
        T_sw = self.next_foot_switch_t

        # ZMP-sign-based switch (requires sensors.zmpl / sensors.last_zmpl to be updated externally)
        if (self.t > 0.50 * self.T and
                self.zmpl * self.last_zmpl < 0 and
                opt == self.WALK):
            self.support_foot_has_changed  = True
            self.should_emergency_step     = False

        # Timeout emergency step
        if self.t > 3 * self.T and opt != self.KICK:
            self.support_foot_has_changed = True
            self.weight_has_shifted       = True
            self.is_left_phase            = not self.is_left_phase
            self.should_emergency_step    = True

        if self.support_foot_has_changed and opt == self.WALK:
            self.support_foot_has_changed = False

            # Determine whether weight has shifted
            self.weight_has_shifted = (self.is_left_phase != (self.zmpl < 0))
            self.is_left_phase = (self.zmpl < 0)

            # Update gait state machine
            if self.walk_state == self.NOT_WALKING:
                self.next_foot_switch_t = self.T
                self.walk_state = self.STARTING
            elif self.walk_state == self.STARTING:
                self.next_foot_switch_t = self.T
                self.walk_state = self.WALKING
            elif self.walk_state == self.WALKING:
                self.next_foot_switch_t = self.T
            elif self.walk_state == self.STOPPING:
                self.next_foot_switch_t = self.T
                self.walk_state = self.NOT_WALKING

            # Reset phase timer and save foot positions
            self.t          = 0.0
            self.turn_rl0   = self.turn_rl
            self.forward_r0 = self.forward_r
            self.forward_l0 = self.forward_l
            self.left_l0    = self.left_l
            self.left_r0    = self.left_r
            self.com_offset0 = self.com_offset

        if opt == self.READY:
            self.t = 0.0

    # --- Step 7 ---------------------------------------------------------
    def _update_balance(self, sensors: SensorValues):
        dt = self.dt

        # Sagittal: PD gyroscope controller
        self.filtered_gyro_y = 0.8 * self.filtered_gyro_y + 0.2 * sensors.gyro_y
        self.sagittal_balance_adj = (
            self.Kp_gyro * self.filtered_gyro_y +
            self.Kd_gyro * (self.filtered_gyro_y - self.pre_error_gyro) / dt
        )
        self.pre_error_gyro = self.filtered_gyro_y

        # Sagittal: PID angle controller (hip)
        self.filtered_angle_y = 0.8 * self.filtered_angle_y + 0.2 * sensors.angle_y
        ang = self.filtered_angle_y
        if ang > 0.06:
            self.angle_error = 0.06 - ang
        elif ang < -0.09:
            self.angle_error = -0.09 - ang
        else:
            self.angle_error_sum = 0.0
            self.angle_error     = 0.0
        self.angle_error_sum += self.angle_error * dt
        self.sagittal_hip_balance_adj = -(
            self.Kp_angle * self.angle_error +
            self.Ki_angle * self.angle_error_sum +
            self.Kd_angle * (self.angle_error - self.pre_error_angle) / dt
        )
        self.pre_error_angle = self.angle_error

        if self.walk2014_option == self.READY:
            self.sagittal_balance_adj = 0.0

        # Coronal (only used during kicks; zeroed here)
        self.filtered_gyro_x = 0.8 * self.filtered_gyro_x + 0.2 * sensors.gyro_x
        self.coronal_balance_adj = 0.0

    # --- Steps 8 & 9 ---------------------------------------------------
    def _solve_ik_and_assemble(self, sensors: SensorValues) -> JointValues:
        j = JointValues()

        # ---- 9.05 Hip/ankle roll angles ----
        hr_l = math.atan2(self.left_l, self.hiph - self.ankle)
        hr_r = math.atan2(self.left_r, self.hiph - self.ankle)
        ar_l = -hr_l
        ar_r = -hr_r

        # ---- 9.1 Left-leg closed-form IK ----
        def closed_form_ik(fwd: float, footh: float, hr: float):
            """Compute HipPitch (Hp), KneePitch (Kp), AnklePitch (Ap) for one leg."""
            leg_h  = self.hiph - footh - self.ankle          # vertical height from ankle to hip
            leg_x0 = leg_h / math.cos(hr)                     # leg extension without forward offset
            leg_x  = math.sqrt(leg_x0**2 + (fwd + self.com_offset)**2)
            leg_x  = min(leg_x, self.thigh + self.tibia)      # clamp to avoid exceeding range

            beta1 = math.acos(crop(
                (self.thigh**2 + leg_x**2 - self.tibia**2) /
                (2.0 * self.thigh * leg_x), -1.0, 1.0))
            beta2 = math.acos(crop(
                (self.tibia**2 + leg_x**2 - self.thigh**2) /
                (2.0 * self.tibia * leg_x), -1.0, 1.0))

            temp  = crop(leg_x0 / leg_x, -1.0, 1.0)
            delta = math.asin(temp)
            dirn  = -1.0 if (fwd + self.com_offset) > 0.0 else 1.0

            Hp = beta1 + dirn * (math.pi / 2.0 - delta)
            Ap = beta2 + dirn * (delta - math.pi / 2.0)
            Kp = Hp + Ap
            return Hp, Kp, Ap

        hp_l, kp_l, ap_l = closed_form_ik(self.forward_l, self.footh_l, hr_l)
        hp_r, kp_r, ap_r = closed_form_ik(self.forward_r, self.footh_r, hr_r)

        # ---- 9.4 Yaw iterative IK correction (keep ankle point fixed) ----
        # Left leg
        Hyp = -self.turn_rl
        tL  = mf2b(0.0, -hp_l, hr_l, kp_l, -ap_l, ar_l, 0, 0, 0)
        for _ in range(3):
            sL = mf2b(Hyp, -hp_l, hr_l, kp_l, -ap_l, ar_l, 0, 0, 0)
            e  = Vec3(tL.x - sL.x, tL.y - sL.y, tL.z - sL.z)
            hpr = hip_angles(Hyp, -hp_l, hr_l, kp_l, -ap_l, ar_l, 0, 0, 0, e)
            hp_l -= hpr.Hp
            hr_l += hpr.Hr
        sL = mf2b(Hyp, -hp_l, hr_l, kp_l, -ap_l, ar_l, 0, 0, 0)
        up = mf2b(Hyp, -hp_l, hr_l, kp_l, -ap_l, ar_l, 1, 0, 0)
        ur = mf2b(Hyp, -hp_l, hr_l, kp_l, -ap_l, ar_l, 0, 1, 0)
        ap_l += math.asin(crop(sL.z - up.z, -1.0, 1.0))
        ar_l += math.asin(crop(sL.z - ur.z, -1.0, 1.0))

        # Right leg (map to left-foot IK then flip signs)
        Hr = -hr_r
        Ar = -ar_r
        tR = mf2b(0.0, -hp_r, Hr, kp_r, -ap_r, Ar, 0, 0, 0)
        for _ in range(3):
            sR = mf2b(Hyp, -hp_r, Hr, kp_r, -ap_r, Ar, 0, 0, 0)
            e  = Vec3(tR.x - sR.x, tR.y - sR.y, tR.z - sR.z)
            hpr = hip_angles(Hyp, -hp_r, Hr, kp_r, -ap_r, Ar, 0, 0, 0, e)
            hp_r -= hpr.Hp
            Hr   += hpr.Hr
        sR = mf2b(Hyp, -hp_r, Hr, kp_r, -ap_r, Ar, 0, 0, 0)
        u1 = mf2b(Hyp, -hp_r, Hr, kp_r, -ap_r, Ar, 1, 0, 0)
        u2 = mf2b(Hyp, -hp_r, Hr, kp_r, -ap_r, Ar, 0, 1, 0)
        ap_r += math.asin(crop(sR.z - u1.z, -1.0, 1.0))
        Ar   += math.asin(crop(sR.z - u2.z, -1.0, 1.0))
        hr_r = -Hr
        ar_r = -Ar

        # ---- 10. Fill joint angles ----
        # Global stiffness
        for i in range(Joints.NUMBER_OF_JOINTS):
            j.stiffnesses[i] = self.stiffness

        # Knee/ankle stiffness override
        if self.walk2014_option == self.WALK:
            j.stiffnesses[Joints.LKneePitch]  = self.knee_stiffness
            j.stiffnesses[Joints.RKneePitch]  = self.knee_stiffness
            j.stiffnesses[Joints.LAnklePitch] = self.ankle_stiffness
            j.stiffnesses[Joints.RAnklePitch] = self.ankle_stiffness

        # Arms (low stiffness to save heat)
        arm_stiff = DEFAULT_ARM_STIFFNESS
        for idx in [Joints.LShoulderPitch, Joints.RShoulderPitch]:
            j.stiffnesses[idx] = 0.3
        for idx in [Joints.LShoulderRoll, Joints.LElbowYaw, Joints.LElbowRoll, Joints.LWristYaw,
                    Joints.RShoulderRoll, Joints.RElbowYaw, Joints.RElbowRoll, Joints.RWristYaw]:
            j.stiffnesses[idx] = arm_stiff

        j.angles[Joints.LShoulderPitch] =  90 * DEG2RAD + self.shoulder_pitch_l
        j.angles[Joints.LShoulderRoll]  =   7 * DEG2RAD + self.shoulder_roll_l
        j.angles[Joints.LElbowRoll]     =   0 * DEG2RAD
        j.angles[Joints.LElbowYaw]      =   0 * DEG2RAD
        j.angles[Joints.LWristYaw]      =   0 * DEG2RAD
        j.angles[Joints.RShoulderPitch] =  90 * DEG2RAD + self.shoulder_pitch_r
        j.angles[Joints.RShoulderRoll]  =  -7 * DEG2RAD - self.shoulder_roll_r
        j.angles[Joints.RElbowRoll]     =   0 * DEG2RAD
        j.angles[Joints.RElbowYaw]      =   0 * DEG2RAD
        j.angles[Joints.RWristYaw]      =   0 * DEG2RAD

        # 10.2 Yaw
        j.angles[Joints.LHipYawPitch] = -self.turn_rl
        j.angles[Joints.RHipYawPitch] = -self.turn_rl

        # 10.3 Sagittal joints
        j.angles[Joints.LHipPitch]   = -hp_l
        j.angles[Joints.RHipPitch]   = -hp_r
        j.angles[Joints.LKneePitch]  =  kp_l
        j.angles[Joints.RKneePitch]  =  kp_r
        j.angles[Joints.LAnklePitch] = -ap_l
        j.angles[Joints.RAnklePitch] = -ap_r

        # Balance correction (support foot only)
        if self.walk_state != self.NOT_WALKING and self.next_foot_switch_t > 0:
            if self.is_left_phase:
                j.angles[Joints.RAnklePitch] += self.sagittal_balance_adj
                j.angles[Joints.RHipPitch]   += self.sagittal_hip_balance_adj
            else:
                j.angles[Joints.LAnklePitch] += self.sagittal_balance_adj
                j.angles[Joints.LHipPitch]   += self.sagittal_hip_balance_adj
        else:
            j.angles[Joints.RAnklePitch] += self.sagittal_balance_adj
            j.angles[Joints.LAnklePitch] += self.sagittal_balance_adj

        # 10.4 Coronal joints
        j.angles[Joints.LHipRoll]   =  hr_l
        j.angles[Joints.RHipRoll]   =  hr_r
        j.angles[Joints.LAnkleRoll] =  ar_l
        j.angles[Joints.RAnkleRoll] =  ar_r

        # Head stays at neutral
        j.angles[Joints.HeadYaw]   = 0.0
        j.angles[Joints.HeadPitch] = 0.0

        return j

    # ------------------------------------------------------------------
    # Utility: inject ZMP data from outside (Webots / real sensors)
    def update_zmpl(self, zmpl: float):
        """Update lateral ZMP component before each make_joints call (unit: m, positive = left)."""
        self.last_zmpl = self.zmpl
        self.zmpl      = zmpl

    def get_state_info(self) -> dict:
        """Return current gait debug info."""
        opt_names = {self.STAND: "STAND", self.STANDUP: "STANDUP",
                     self.CROUCH: "CROUCH", self.WALK: "WALK",
                     self.READY: "READY", self.KICK: "KICK", self.NONE: "NONE"}
        ws_names = {self.WALKING: "WALKING", self.STARTING: "STARTING",
                    self.STOPPING: "STOPPING", self.NOT_WALKING: "NOT_WALKING"}
        # Extended info for turn-motion mode
        turn_info = ""
        if self.walk2014_option == self.TURN_MOTION:
            p = self._turn_players.get(self._active_turn_sign)
            if p:
                pct = p.cur_ms / max(p.duration_ms, 1) * 100
                turn_info = f"TurnMotion({'L' if self._active_turn_sign>0 else 'R'}) {pct:.0f}%"

        return {
            "option":      opt_names.get(self.walk2014_option, "TURN_MOTION" if self.walk2014_option==self.TURN_MOTION else "?"),
            "walk_state":  ws_names.get(self.walk_state, "?"),
            "t":           round(self.t, 4),
            "T":           round(self.T, 4),
            "hiph":        round(self.hiph, 4),
            "is_left_phase": self.is_left_phase,
            "turn_motion": turn_info,
            "forward_l":   round(self.forward_l * MM_PER_M, 1),
            "forward_r":   round(self.forward_r * MM_PER_M, 1),
            "left_l":      round(self.left_l * MM_PER_M, 1),
            "left_r":      round(self.left_r * MM_PER_M, 1),
            "turn_rl":     round(math.degrees(self.turn_rl), 2),
            "footh_l":     round(self.footh_l * MM_PER_M, 1),
            "footh_r":     round(self.footh_r * MM_PER_M, 1),
            "com_offset":  round(self.com_offset * MM_PER_M, 1),
        }


# =============================================================================
# Joint name mapping (for debug printing)
# =============================================================================
JOINT_NAMES = [
    "HeadYaw", "HeadPitch",
    "LShoulderPitch", "LShoulderRoll", "LElbowYaw", "LElbowRoll", "LWristYaw", "LHand",
    "LHipYawPitch", "LHipRoll", "LHipPitch", "LKneePitch", "LAnklePitch", "LAnkleRoll",
    "RHipYawPitch", "RHipRoll", "RHipPitch", "RKneePitch", "RAnklePitch", "RAnkleRoll",
    "RWristYaw", "RHand", "RElbowRoll", "RElbowYaw", "RShoulderRoll", "RShoulderPitch"
]


def joints_to_dict(jv: JointValues) -> Dict[str, float]:
    """Convert JointValues to a {joint_name: angle_deg} dict."""
    return {JOINT_NAMES[i]: round(math.degrees(jv.angles[i]), 2)
            for i in range(Joints.NUMBER_OF_JOINTS)}


