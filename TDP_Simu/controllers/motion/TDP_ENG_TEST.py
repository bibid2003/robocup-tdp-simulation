"""
TDP_ENG_TEST.py
===============
Webots NAO Controller - Walk2014Generator test sequence

Test sequence (driven by InputManager):
  Phase 1  WALK_FORWARD_1  Walk forward at 0.2 m/s for 5 s
  Phase 2  TURN_1          Turn left 50 deg (IMU live tracking, 1 deg precision)
  Phase 3  TURN_2          Turn right 15 deg (IMU live tracking, 1 deg precision)
  Phase 4  WALK_FORWARD_2  Walk forward at 0.3 m/s for 5 s
  Phase 5  STAND           Stop and stand

Usage:
  Set the controller field on the Webots robot node to point to this file,
  or copy this file to controllers/TDP_ENG_TEST/ in your Webots project.

Dependencies:
  - Webots Python API (controller module)
  - walk2014_generator.py (same directory)
"""
from __future__ import annotations

import math
import os
import sys
from typing import List, Optional

# ---------------------------------------------------------------------------
# Path setup: ensure walk2014_generator in same directory is importable
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from walk2014_generator import (
    Walk2014Generator,
    WalkCommand,
    SensorValues,
    JointValues,
    Joints,
    JOINT_NAMES,
    MOTION_DT,
    DEG2RAD,
)

# ---------------------------------------------------------------------------
# Test sequence parameters
# ---------------------------------------------------------------------------
PHASE_WALK_1_DURATION: float = 5.0    # s, forward phase 1
PHASE_WALK_1_SPEED:    float = 0.20   # m/s
PHASE_TURN1_DEGREES:   float = +50.0  # deg, turn left 50 deg°
PHASE_TURN2_DEGREES:   float = -15.0  # deg, turn right 15 deg°
PHASE_TURN_TIMEOUT:    float = 15.0   # s, per-turn safety timeout
PHASE_WALK_2_DURATION: float = 5.0    # s, forward phase 2
PHASE_WALK_2_SPEED:    float = 0.30   # m/s

TURN_LEFT_SPEED:    float = 1.5     # rad/s (turn speed magnitude; direction from sign of angle)
WALK_SPEED:         float = 1.0     # speed scale factor (0~1)

LOG_INTERVAL: float = 0.5           # log print interval (s)

# ---------------------------------------------------------------------------
# Phase constants
# ---------------------------------------------------------------------------
PHASE_INIT   = "INIT"
PHASE_WALK_1 = "WALK_FORWARD_1"
PHASE_TURN_1 = "TURN_1"
PHASE_TURN_2 = "TURN_2"
PHASE_WALK_2 = "WALK_FORWARD_2"
PHASE_STAND  = "STAND"
PHASE_DONE   = "DONE"

# ---------------------------------------------------------------------------
# NAO V6 joint device names (Webots device names, aligned with Joints enum)
# Order fully aligned with walk2014_generator.Joints enumeration
# ---------------------------------------------------------------------------
NAO_JOINT_DEVICE_NAMES: List[str] = [
    "HeadYaw",           # 0
    "HeadPitch",         # 1
    "LShoulderPitch",    # 2
    "LShoulderRoll",     # 3
    "LElbowYaw",         # 4
    "LElbowRoll",        # 5
    "LWristYaw",         # 6
    "LHand",             # 7
    "LHipYawPitch",      # 8
    "LHipRoll",          # 9
    "LHipPitch",         # 10
    "LKneePitch",        # 11
    "LAnklePitch",       # 12
    "LAnkleRoll",        # 13
    "RHipYawPitch",      # 14
    "RHipRoll",          # 15
    "RHipPitch",         # 16
    "RKneePitch",        # 17
    "RAnklePitch",       # 18
    "RAnkleRoll",        # 19
    "RWristYaw",         # 20
    "RHand",             # 21
    "RElbowRoll",        # 22
    "RElbowYaw",         # 23
    "RShoulderRoll",     # 24
    "RShoulderPitch",    # 25
]

# Webots motor stiffness: use setVelocity + setPosition to emulate stiffness control
# When direct stiffness is unsupported, use 100% velocity instead
MOTOR_MAX_VELOCITY: float = 4.0   # rad/s -- Webots NAO maxVelocity=4.16174, with headroom

# Optional device names absent in some NAO models (skip getDevice to avoid Webots WARNING)
_OPTIONAL_DEVICES: set = {"LHand", "RHand"}


# ===========================================================================
# InputManager - high-level command manager
# ===========================================================================
class InputManager:
    """
    Control Walk2014Generator with intuitive commands:

      walk(speed)              Walk forward at given speed (m/s)
      rotate(degrees[, speed]) Rotate precise angle (1 deg precision, IMU tracking)
      stop()                   Enter IDLE (stand) immediately

    Call update(dt) every control cycle to obtain a WalkCommand.
    """

    _MODE_IDLE   = "IDLE"
    _MODE_WALK   = "WALK"
    _MODE_ROTATE = "ROTATE"

    def __init__(self, imu=None) -> None:
        self._imu  = imu
        self._mode = self._MODE_IDLE
        # WALK
        self._walk_speed = 0.0
        # ROTATE
        self._rotate_target_deg  = 0.0
        self._rotate_done_deg    = 0.0
        self._rotate_turn_speed  = 0.0
        self._prev_yaw           = 0.0

    # ------------------------------------------------------------------
    def _get_yaw(self) -> float:
        """IMU yaw (radians); returns 0 when no IMU is available."""
        if self._imu is not None:
            try:
                return self._imu.getRollPitchYaw()[2]
            except Exception:
                pass
        return 0.0

    @staticmethod
    def _wrap_delta(d: float) -> float:
        """(−π, π]。"""
        while d >  math.pi: d -= 2 * math.pi
        while d < -math.pi: d += 2 * math.pi
        return d

    # ------------------------------------------------------------------
    def walk(self, forward_speed: float) -> None:
        """Switch to constant forward-speed walk mode."""
        self._mode       = self._MODE_WALK
        self._walk_speed = forward_speed
        print(f"[InputManager] WALK   speed={forward_speed:+.3f} m/s")

    def rotate(self, degrees: float, turn_speed: float = TURN_LEFT_SPEED) -> None:
        """
        Rotate by an exact angle.
          degrees   : target angle (positive = left / CCW, negative = right / CW)
          turn_speed: rotation speed magnitude (rad/s); direction set by sign of degrees
        """
        self._mode             = self._MODE_ROTATE
        self._rotate_target_deg = float(degrees)
        self._rotate_done_deg   = 0.0
        self._rotate_turn_speed = abs(turn_speed) * (1.0 if degrees >= 0 else -1.0)
        self._prev_yaw          = self._get_yaw()
        print(f"[InputManager] ROTATE target={degrees:+.1f}°  speed={turn_speed:.2f} rad/s")

    def stop(self) -> None:
        """Switch to IDLE (stand)."""
        self._mode = self._MODE_IDLE

    # ------------------------------------------------------------------
    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_done(self) -> bool:
        return self._mode == self._MODE_IDLE

    @property
    def rotate_done_deg(self) -> float:
        return self._rotate_done_deg

    @property
    def rotate_target_deg(self) -> float:
        return self._rotate_target_deg

    @property
    def rotate_remaining_deg(self) -> float:
        return self._rotate_target_deg - self._rotate_done_deg

    # ------------------------------------------------------------------
    def update(self, dt: float) -> WalkCommand:
        """
        Called once per control cycle; returns a WalkCommand.
        Also updates the rotation counter from IMU yaw difference.
        """
        if self._mode == self._MODE_WALK:
            return WalkCommand(forward=self._walk_speed, left=0.0, turn=0.0,
                               bend=1.0, speed=WALK_SPEED)

        elif self._mode == self._MODE_ROTATE:
            # -- IMU differential accumulation --
            cur_yaw = self._get_yaw()
            delta_rad = self._wrap_delta(cur_yaw - self._prev_yaw)
            self._prev_yaw     = cur_yaw
            self._rotate_done_deg += math.degrees(delta_rad)

            remaining = self._rotate_target_deg - self._rotate_done_deg

            # Done check: within 1 deg tolerance OR overshoot detected
            done = (abs(remaining) < 1.0 or
                    (self._rotate_target_deg * self._rotate_done_deg > 0 and
                     abs(self._rotate_done_deg) >= abs(self._rotate_target_deg)))
            if done:
                err = self._rotate_done_deg - self._rotate_target_deg
                print(f"[InputManager] ROTATE done  "
                      f"accum={self._rotate_done_deg:+.1f} deg  "
                      f"target={self._rotate_target_deg:+.1f} deg  "
                      f"err={err:+.1f} deg")
                self._mode = self._MODE_IDLE
                return WalkCommand(forward=0.0, left=0.0, turn=0.0, bend=1.0)

            return WalkCommand(forward=0.0, left=0.0,
                               turn=self._rotate_turn_speed,
                               bend=1.0, speed=WALK_SPEED)

        else:  # IDLE
            return WalkCommand(forward=0.0, left=0.0, turn=0.0, power=0.5, bend=0.0)


# ===========================================================================
# TDPEngTest - main controller class
# ===========================================================================
class TDPEngTest:
    """
    TDP_ENG_TEST Webots controller.

    Three-layer architecture:
      Behaviour (BehaviourSequence) -> Planning (PhaseRunner) -> Execution (Walk2014 + Webots API)
    """

    def __init__(self, robot) -> None:
        self.robot = robot
        self._timestep = int(robot.getBasicTimeStep())
        self._dt = self._timestep / 1000.0          # control period (s)

        # Walk2014Generator requires a fixed dt
        self._gen = Walk2014Generator(dt=self._dt)
        # Note: turn motions are managed inside the generator; caller only sends WalkCommand

        # Try to register Webots native Motion objects (only valid inside Webots)
        # If not registered, the generator automatically falls back to MotionPlayer
        try:
            from controller import Motion as _Motion  # type: ignore
            # Webots controller working directory is the controller folder,
            # standard Webots project layout: controllers/<name>/ -> ../../motions/
            # also try relative path in same dir (if controller lives directly in dividedMovement/)
            _rel  = '../../motions/'
            _abs  = os.path.join(_HERE, 'motions') + os.sep
            # Try order: relative path (standard Webots project) then absolute path (dev debug)
            _turn_l = _turn_r = None
            for _base in (_rel, _abs):
                try:
                    _tl = _Motion(_base + 'TurnLeft60.motion')
                    _tr = _Motion(_base + 'TurnRight60.motion')
                    # When Webots Motion fails to load it returns NULL; isOver() raises an exception
                    # Use isOver() to probe whether the Motion object is valid
                    _ = _tl.isOver()
                    _turn_l, _turn_r = _tl, _tr
                    print(f"  [Motion] Path OK: {_base}TurnLeft/Right60.motion")
                    break
                except Exception:
                    continue
            if _turn_l is not None:
                self._gen.set_webots_motions(_turn_l, _turn_r)
                print("  [Motion] Webots native Motion API registered")
            else:
                print("  [Motion] All paths invalid, falling back to MotionPlayer")
        except Exception:
            print("  [Motion] Falling back to MotionPlayer (pure-Python simulation mode)")

        # Webots devices
        self._motors      = self._init_motors()
        self._pos_sensors = self._init_position_sensors()
        self._imu         = self._init_imu()
        self._gyro        = self._init_gyro()

        # InputManager: created after IMU is initialised
        self._input_mgr = InputManager(imu=self._imu)

        # Internal state
        self._phase          = PHASE_INIT
        self._phase_timer    = 0.0
        self._sim_time       = 0.0
        self._log_timer      = 0.0
        self._zmpl_estimate  = 0.0   # simple ZMP simulation (direction follows support foot)

        print("=" * 60)
        print("  TDP_ENG_TEST Controller  –  Walk2014Generator")
        print("  Sequence: 0.2 m/s forward 5s -> turn left 50 deg -> turn right 15 deg -> 0.3 m/s forward 5s -> stand")
        print(f"  Webots timestep = {self._timestep} ms  (dt = {self._dt:.4f} s)")
        print("=" * 60)

    # ------------------------------------------------------------------
    # Webots device initialisation
    # ------------------------------------------------------------------
    def _init_motors(self):
        """Initialise all leg/arm joint motors; return list of motor objects."""
        motors = []
        for name in NAO_JOINT_DEVICE_NAMES:
            if name in _OPTIONAL_DEVICES:
                motors.append(None)
                continue
            try:
                m = self.robot.getDevice(name)
                if m is not None:
                    m.setVelocity(MOTOR_MAX_VELOCITY)
                motors.append(m)
            except Exception:
                motors.append(None)
        return motors

    def _init_position_sensors(self):
        """Initialise position sensors (for reading back joint angles)."""
        sensors = []
        for name in NAO_JOINT_DEVICE_NAMES:
            if name in _OPTIONAL_DEVICES:
                sensors.append(None)
                continue
            try:
                s = self.robot.getDevice(name + "S")   # Webots NAO convention: sensor name = motor name + 'S'
                if s is not None:
                    s.enable(self._timestep)
                sensors.append(s)
            except Exception:
                sensors.append(None)
        return sensors

    def _init_imu(self):
        """Initialise inertial unit (for attitude angles)."""
        try:
            imu = self.robot.getDevice("inertial unit")
            if imu is None:
                imu = self.robot.getDevice("InertialUnit")
            if imu is not None:
                imu.enable(self._timestep)
            return imu
        except Exception:
            return None

    def _init_gyro(self):
        """Initialise gyroscope (for angular velocity)."""
        try:
            gyro = self.robot.getDevice("gyro")
            if gyro is None:
                gyro = self.robot.getDevice("Gyro")
            if gyro is not None:
                gyro.enable(self._timestep)
            return gyro
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Sensor reading
    # ------------------------------------------------------------------
    def _read_sensors(self) -> SensorValues:
        sv = SensorValues()

        # Read joint angles
        for i, s in enumerate(self._pos_sensors):
            if s is not None:
                try:
                    sv.joint_angles[i] = s.getValue()
                except Exception:
                    pass

        # Read IMU (roll, pitch, yaw)
        if self._imu is not None:
            try:
                rpy = self._imu.getRollPitchYaw()
                sv.angle_x = rpy[0]   # roll  -> coronal tilt angle
                sv.angle_y = rpy[1]   # pitch -> sagittal tilt angle
            except Exception:
                pass

        # Read gyroscope (wx, wy, wz)
        if self._gyro is not None:
            try:
                gxyz = self._gyro.getValues()
                sv.gyro_x = gxyz[0]
                sv.gyro_y = gxyz[1]
                sv.gyro_z = gxyz[2]
            except Exception:
                pass

        # ZMP estimate: simulate from current support foot direction of gait generator
        # Real robot should read FSR; simple simulation here to drive support foot switching
        sv.zmpl      = self._zmpl_estimate
        sv.last_zmpl = -self._zmpl_estimate   # opposite direction to current -> triggers support foot switch
        return sv

    # ------------------------------------------------------------------
    # Joint angle output
    # ------------------------------------------------------------------
    def _apply_joints(self, jv: JointValues) -> None:
        """Write joint angles from Walk2014Generator output to Webots motors."""
        for i, motor in enumerate(self._motors):
            if motor is None:
                continue
            try:
                angle = jv.angles[i]
                stiff = jv.stiffnesses[i]
                motor.setVelocity(max(0.1, stiff) * MOTOR_MAX_VELOCITY)
                motor.setPosition(angle)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # ZMP simulation update (every step)
    # ------------------------------------------------------------------
    def _update_zmpl(self) -> None:
        """
        Simple ZMP simulation: flip sign when t > 0.5*T to drive support foot switching.
        Replace with FSR readings on a real robot.
        """
        T  = self._gen.T if self._gen.T > 0 else 0.25
        t  = self._gen.t
        # Flip ZMP after half of the step phase
        # Convention: zmpl < 0 -> CoM leans right -> right foot support -> is_left_phase=True (left foot swings)
        #        zmpl > 0 -> CoM leans left  -> left foot support  -> is_left_phase=False (right foot swings)
        # First half: keep current support-foot signal; second half: flip to trigger switch
        if t > 0.5 * T:
            # Flip: drive is_left_phase to the opposite side
            self._zmpl_estimate =  0.03 if self._gen.is_left_phase else -0.03
        else:
            # Hold: maintain zmpl direction for current support foot
            self._zmpl_estimate = -0.03 if self._gen.is_left_phase else  0.03
        self._gen.update_zmpl(self._zmpl_estimate)

    # ------------------------------------------------------------------
    # Phase management
    # ------------------------------------------------------------------
    def _make_command(self) -> WalkCommand:
        """Delegate to InputManager to obtain a WalkCommand for the current mode."""
        return self._input_mgr.update(self._dt)

    def _advance_phase(self) -> None:
        phase = self._phase
        if phase == PHASE_INIT:
            self._phase       = PHASE_WALK_1
            self._phase_timer = 0.0
            self._input_mgr.walk(PHASE_WALK_1_SPEED)
            print(f"\n[TDP_ENG_TEST] >> WALK_FORWARD_1  speed={PHASE_WALK_1_SPEED:.2f} m/s  target={PHASE_WALK_1_DURATION:.1f}s")

        elif phase == PHASE_WALK_1:
            if self._phase_timer >= PHASE_WALK_1_DURATION:
                self._phase       = PHASE_TURN_1
                self._phase_timer = 0.0
                self._input_mgr.rotate(PHASE_TURN1_DEGREES, TURN_LEFT_SPEED)
                print(f"\n[TDP_ENG_TEST] >> TURN_1  target={PHASE_TURN1_DEGREES:+.1f}°  timeout={PHASE_TURN_TIMEOUT:.1f}s")

        elif phase == PHASE_TURN_1:
            if self._input_mgr.is_done or self._phase_timer >= PHASE_TURN_TIMEOUT:
                if self._phase_timer >= PHASE_TURN_TIMEOUT and not self._input_mgr.is_done:
                    print(f"\n[TDP_ENG_TEST] WARN: TURN_1 timeout")
                    self._input_mgr.stop()
                self._phase       = PHASE_TURN_2
                self._phase_timer = 0.0
                self._input_mgr.rotate(PHASE_TURN2_DEGREES, TURN_LEFT_SPEED)
                print(f"\n[TDP_ENG_TEST] >> TURN_2  target={PHASE_TURN2_DEGREES:+.1f}°  timeout={PHASE_TURN_TIMEOUT:.1f}s")

        elif phase == PHASE_TURN_2:
            if self._input_mgr.is_done or self._phase_timer >= PHASE_TURN_TIMEOUT:
                if self._phase_timer >= PHASE_TURN_TIMEOUT and not self._input_mgr.is_done:
                    print(f"\n[TDP_ENG_TEST] WARN: TURN_2 timeout")
                    self._input_mgr.stop()
                self._phase       = PHASE_WALK_2
                self._phase_timer = 0.0
                self._input_mgr.walk(PHASE_WALK_2_SPEED)
                print(f"\n[TDP_ENG_TEST] >> WALK_FORWARD_2  speed={PHASE_WALK_2_SPEED:.2f} m/s  target={PHASE_WALK_2_DURATION:.1f}s")

        elif phase == PHASE_WALK_2:
            if self._phase_timer >= PHASE_WALK_2_DURATION:
                self._phase       = PHASE_STAND
                self._phase_timer = 0.0
                self._input_mgr.stop()
                print("\n[TDP_ENG_TEST] >> STAND  sequence done, standing...")

        elif phase == PHASE_STAND:
            if self._phase_timer >= 2.0:
                self._phase = PHASE_DONE
                print("\n[TDP_ENG_TEST] [OK] All phases complete.")

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    def _log(self) -> None:
        self._log_timer += self._dt
        if self._log_timer < LOG_INTERVAL:
            return
        self._log_timer = 0.0

        info = self._gen.get_state_info()
        turn_str = f"  [{info['turn_motion']}]" if info.get('turn_motion') else ""

        # Show IMU progress during turn phases
        rot_str = ""
        if self._phase in (PHASE_TURN_1, PHASE_TURN_2):
            mgr = self._input_mgr
            rot_str = (f"  ROT {mgr.rotate_done_deg:+5.1f}°/"
                       f"{mgr.rotate_target_deg:+.1f}°"
                       f"(rem {mgr.rotate_remaining_deg:+.1f} deg)")

        print(
            f"[{self._sim_time:6.2f}s] "
            f"phase={self._phase:<16} "
            f"phase_t={self._phase_timer:5.2f}s  "
            f"walk={info['option']:<12} "
            f"ws={info['walk_state']:<12} "
            f"hiph={info['hiph']:.3f}m  "
            f"fwdL={info['forward_l']:+5.1f}mm  "
            f"ftL={info['footh_l']:4.1f}mm  ftR={info['footh_r']:4.1f}mm"
            f"{rot_str}{turn_str}"
        )

    # ------------------------------------------------------------------
    # Single-step execution (called every simulation step)
    # ------------------------------------------------------------------
    def step(self) -> bool:
        """
        Execute one simulation step.
        Returns True to continue running, False when the sequence is finished.
        """
        if self._phase == PHASE_DONE:
            return False

        # Advance timers
        self._sim_time   += self._dt
        self._phase_timer += self._dt

        # Read sensors
        sensors = self._read_sensors()

        # ZMP simulation (gait mode only; generator skips this during turn mode)
        self._update_zmpl()

        # Generate command: generator detects turn!=0 internally and switches to turn mode
        cmd = self._make_command()
        jv  = self._gen.make_joints(cmd, sensors)
        # jv is None when Webots native Motion is driving motors; skip _apply_joints
        if jv is not None:
            self._apply_joints(jv)

        # Check phase advance
        self._advance_phase()

        # Logging
        self._log()

        return True

    # ------------------------------------------------------------------
    # Main loop (blocking)
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Webots main loop: blocks until sequence is complete or simulation ends."""
        while self.robot.step(self._timestep) != -1:
            running = self.step()
            if not running:
                # After sequence finishes, keep executing stand posture until simulation ends
                sensors = self._read_sensors()
                stand_cmd = WalkCommand(bend=0.0, power=0.5)
                jv = self._gen.make_joints(stand_cmd, sensors)
                self._apply_joints(jv)


# ===========================================================================
# Webots entry point
# ===========================================================================
if __name__ == "__main__":
    try:
        from controller import Robot  # type: ignore  # Webots Python API
    except ImportError:
        # ---- Standalone simulation mode (no Webots) ----
        print("[TDP_ENG_TEST] Webots controller module not found; entering pure-Python simulation mode.")
        print("              Validates Walk2014Generator logic only; no real motors driven.\n")

        class _FakeMotor:
            def __init__(self, name):
                self.name = name
            def setVelocity(self, v): pass
            def setPosition(self, p): pass

        class _FakeSensor:
            def __init__(self): self._v = 0.0
            def enable(self, ts): pass
            def getValue(self): return self._v

        class _FakeIMU:
            def enable(self, ts): pass
            def getRollPitchYaw(self): return (0.0, 0.0, 0.0)

        class _FakeGyro:
            def enable(self, ts): pass
            def getValues(self): return (0.0, 0.0, 0.0)

        class _FakeRobot:
            def getBasicTimeStep(self): return 10       # 10 ms → 100 Hz
            def getDevice(self, name):
                if name == "inertial unit": return _FakeIMU()
                if name == "gyro":          return _FakeGyro()
                if name.endswith("S"):      return _FakeSensor()
                return _FakeMotor(name)
            def step(self, ts): return 0                # never returns -1 (externally controlled)

        robot = _FakeRobot()
        ctrl  = TDPEngTest(robot)

        total_time = (PHASE_WALK_1_DURATION
                      + PHASE_TURN_TIMEOUT * 2   # both turns end by timeout in simulation
                      + PHASE_WALK_2_DURATION + 2.5)
        steps      = int(total_time / ctrl._dt)

        print(f"Simulation total {total_time:.1f}s  {steps} steps\n")
        for _ in range(steps):
            running = ctrl.step()
            if not running:
                break

        print("\n[TDP_ENG_TEST] Simulation complete.")
        sys.exit(0)

    # ---- Normal Webots mode ----
    robot = Robot()
    ctrl  = TDPEngTest(robot)
    ctrl.run()
