import json
import math
from controller import Robot, Motion
from common.Pose2D import Pose2D
from common.constants import STANDUP_COOLDOWN, STANDUP_TILT_THRESHOLD, SONAR_OBSTACLE_DIST
#credit to https://github.com/mtzor/NaoRoboticFootball



class Player(Robot):
    
    UNKNOWN = float('inf')  # Equivalent to NaoCam.UNKNOWN
    
    def __init__(self, player_id, team_id):
        super().__init__()
        self.player_id = player_id
        self.team_id = team_id
        self.robot_name = self.getName()  # e.g., "NAO(0)"
        self.SIMULATION_STEP = int(self.getBasicTimeStep())  # Simulation step in milliseconds
        
        # World state from supervisor
        self.world = None
        self.my_pose = None
        self.ball_pos = None
        
        # Load motion files
        self.backwards_motion = Motion('../../motions/Backwards.motion')
        self.forwards_motion = Motion('../../motions/Forwards.motion')
        self.forwards50_motion = Motion('../../motions/Forwards50.motion')
        self.side_step_right_motion = Motion('../../motions/SideStepRight.motion')
        self.side_step_left_motion = Motion('../../motions/SideStepLeft.motion')
        self.shoot_motion = Motion('../../motions/Shoot.motion')
        self.stand_up_from_front_motion = Motion('../../motions/StandUpFromFront.motion')
        self.turn_left_60_motion = Motion('../../motions/TurnLeft60.motion')
        self.turn_right_60_motion = Motion('../../motions/TurnRight60.motion')
        self.turn_left_40_motion = Motion('../../motions/TurnLeft40.motion')
        self.turn_right_40_motion = Motion('../../motions/TurnRight40.motion')
        self.turn_left_180_motion = Motion('../../motions/TurnLeft180.motion')
        
        # Initialize devices
        self._init_devices()

        self.ignore_sonar = False
        self.ignore_bumpers = False
        self.last_standup_time = -1e9
        self.standup_cooldown = STANDUP_COOLDOWN
        self.bumped_left = False
        self.bumped_right = False
        self.is_close_left = False
        self.is_close_right = False
        
    def _init_devices(self):
        # Accelerometer
        self.accelerometer = self.getDevice("accelerometer")
        self.accelerometer.enable(self.SIMULATION_STEP)
        
        # Gyro
        self.gyro = self.getDevice("gyro")
        self.gyro.enable(self.SIMULATION_STEP)
        
        # Inertial unit
        self.inertial_unit = self.getDevice("inertial unit")
        self.inertial_unit.enable(self.SIMULATION_STEP)
        
        # Sonar sensors
        self.sonar_right = self.getDevice("Sonar/Right")
        self.sonar_right.enable(self.SIMULATION_STEP)
        self.sonar_left = self.getDevice("Sonar/Left")
        self.sonar_left.enable(self.SIMULATION_STEP)
        
        # Head motors
        self.head_yaw = self.getDevice("HeadYaw")
        self.head_pitch = self.getDevice("HeadPitch")
        
        # LEDs
        self.chest_led = self.getDevice("ChestBoard/Led")
        self.right_eye_led = self.getDevice("Face/Led/Right")
        self.left_eye_led = self.getDevice("Face/Led/Left")
        self.right_foot_led = self.getDevice("RFoot/Led")
        self.left_foot_led = self.getDevice("LFoot/Led")
        
        # Set initial LED colors
        self.right_eye_led.set(0x2222ff)
        self.left_eye_led.set(0x2222ff)
        
        # Foot bumpers
        self.rf_bumper_right = self.getDevice("RFoot/Bumper/Right")
        self.rf_bumper_right.enable(self.SIMULATION_STEP)
        self.rf_bumper_left = self.getDevice("RFoot/Bumper/Left")
        self.rf_bumper_left.enable(self.SIMULATION_STEP)
        self.lf_bumper_right = self.getDevice("LFoot/Bumper/Right")
        self.lf_bumper_right.enable(self.SIMULATION_STEP)
        self.lf_bumper_left = self.getDevice("LFoot/Bumper/Left")
        self.lf_bumper_left.enable(self.SIMULATION_STEP)
        
        # Foot force sensors
        self.fsr = [
            self.getDevice("RFsr"),
            self.getDevice("LFsr")
        ]
        for sensor in self.fsr:
            sensor.enable(self.SIMULATION_STEP)
    
    def update_world_state(self):
        cd = self.getCustomData()
        if cd:
            try:
                self.world = json.loads(cd)
                found = False
                robots = self.world.get("robots", {})
                for try_name in [self.robot_name,
                                 self.robot_name.replace("(", "").replace(")", ""),
                                 f"NAO{self.team_id * 4 + self.player_id}"]:
                    if try_name in robots:
                        robot_data = robots[try_name]
                        pos = robot_data["pos"]
                        facing = robot_data["facing"]
                        self.my_pose = Pose2D(pos[0], pos[1], facing)
                        self.ball_pos = self.world["ball"]
                        found = True
                        break
                if not found and not hasattr(self, "_name_warn_printed"):
                    self._name_warn_printed = True
                    print(f"[{self.robot_name}] WARNING: not found in world robots dict!")
                return True
            except Exception as e:
                self.world = None
        return False


    #2.23
    def get_phase(self):
        """
        Get current match phase from Supervisor world data.
        Returns None if world data is not yet available.
        """
        if self.world is None:
            return None
        return self.world.get("phase", None)

    def get_ball_direction(self):
        if self.my_pose is None or self.ball_pos is None:
            return self.UNKNOWN
        
        # Calculate angle from robot to ball
        dx = self.ball_pos[0] - self.my_pose.x
        dy = self.ball_pos[1] - self.my_pose.y
        ball_angle = math.atan2(dy, dx)
        
        # Relative to robot's facing direction
        relative_angle = ball_angle - self.my_pose.theta
        # Normalize to [-pi, pi]
        while relative_angle > math.pi:
            relative_angle -= 2.0 * math.pi
        while relative_angle < -math.pi:
            relative_angle += 2.0 * math.pi
        
        return relative_angle
    
    def get_ball_distance(self):
        if self.my_pose is None or self.ball_pos is None:
            return self.UNKNOWN
        
        dx = self.ball_pos[0] - self.my_pose.x
        dy = self.ball_pos[1] - self.my_pose.y
        return math.hypot(dx, dy)
    
    def play_motion(self, motion):
        self.bumped_left = False
        self.bumped_right = False
        self.is_close_left = False
        self.is_close_right = False

        motion.play()

        no_interrupt = (motion == self.shoot_motion or
                        motion == self.stand_up_from_front_motion)

        while not motion.isOver():
            self.step(self.SIMULATION_STEP)
            self.update_world_state()

            if not self.ignore_bumpers:
                self.bumped_left = (self.lf_bumper_right.getValue() == 1 or
                                   self.lf_bumper_left.getValue() == 1)
                self.bumped_right = (self.rf_bumper_right.getValue() == 1 or
                                    self.rf_bumper_left.getValue() == 1)
            else:
                self.bumped_left = False
                self.bumped_right = False

            if not self.ignore_sonar:
                self.is_close_right = self.sonar_right.getValue() < SONAR_OBSTACLE_DIST
                self.is_close_left = self.sonar_left.getValue() < SONAR_OBSTACLE_DIST
            else:
                self.is_close_right = False
                self.is_close_left = False

            if not no_interrupt:
                if (self.bumped_left or self.bumped_right or
                        self.is_close_left or self.is_close_right):
                    break

        if not motion.isOver():
            no_stop = (motion == self.side_step_right_motion or
                       motion == self.side_step_left_motion or
                       motion == self.shoot_motion or
                       motion == self.stand_up_from_front_motion)
            if not no_stop:
                motion.stop()

                if self.is_close_left:
                    self.play_motion(self.side_step_right_motion)
                elif self.is_close_right:
                    self.play_motion(self.side_step_left_motion)
                elif self.bumped_right:
                    self.play_motion(self.side_step_left_motion)
                elif self.bumped_left:
                    self.play_motion(self.side_step_right_motion)
    
    def is_fallen(self):
        """Return True if the robot is tipped beyond the threshold."""
        rpy = self.inertial_unit.getRollPitchYaw()
        roll = float(rpy[0])
        pitch = float(rpy[1])
        return (abs(roll) > STANDUP_TILT_THRESHOLD) or (abs(pitch) > STANDUP_TILT_THRESHOLD)

    def _get_fall_direction(self):
        """Return 'front', 'back', or 'side' based on inertial readings."""
        rpy = self.inertial_unit.getRollPitchYaw()
        roll = float(rpy[0])
        pitch = float(rpy[1])
        if abs(pitch) >= abs(roll):
            return "front" if pitch > 0 else "back"
        return "side"

    def get_up_if_necessary(self):
        """
        If the robot is tipped over, attempt recovery.
        For front falls: play StandUpFromFront directly.
        For back/side falls: try TurnLeft180 to roll onto front, then
        StandUpFromFront.  The supervisor safety net will reset the robot
        if these attempts fail after several seconds.
        Returns True while actively performing recovery.
        """
        if self.getTime() < 1.0:
            return False

        if not self.is_fallen():
            return False

        now = self.getTime()
        if (now - float(self.last_standup_time)) < float(self.standup_cooldown):
            return False

        if not self.stand_up_from_front_motion.isOver():
            return False

        direction = self._get_fall_direction()

        if direction == "front":
            self.play_motion(self.stand_up_from_front_motion)
        else:
            self.play_motion(self.turn_left_180_motion)
            for _ in range(5):
                self.step(self.SIMULATION_STEP)
            if self.is_fallen():
                self.play_motion(self.stand_up_from_front_motion)

        self.last_standup_time = self.getTime()
        return True

    def track_ball_with_head(self):
        """Point the head toward the ball so the robot visually tracks it."""
        ball_dir = self.get_ball_direction()
        if ball_dir == self.UNKNOWN:
            self.head_yaw.setPosition(0.0)
            self.head_pitch.setPosition(0.0)
            return
        yaw = self.clamp(float(ball_dir), -2.0, 2.0)
        self.head_yaw.setPosition(yaw)
        ball_dist = self.get_ball_distance()
        if ball_dist != self.UNKNOWN and ball_dist < 1.0:
            self.head_pitch.setPosition(0.35)
        else:
            self.head_pitch.setPosition(0.10)

    def face_ball(self):
        """Turn the robot's whole body to face the ball -- like a real
        player watching the game when not actively running somewhere."""
        ball_dir = self.get_ball_direction()
        if ball_dir == self.UNKNOWN:
            return
        if abs(ball_dir) < 0.8:
            return
        if abs(ball_dir) > 2.5:
            self.play_motion(self.turn_left_180_motion)
        elif abs(ball_dir) > 0.85:
            if ball_dir > 0:
                self.play_motion(self.turn_left_60_motion)
            else:
                self.play_motion(self.turn_right_60_motion)
        elif ball_dir > 0:
            self.play_motion(self.turn_left_40_motion)
        else:
            self.play_motion(self.turn_right_40_motion)

    def run_step(self):
        """Advance one simulation step, refresh world state, and return step() result."""
        r = self.step(self.SIMULATION_STEP)
        self.update_world_state()
        self.track_ball_with_head()
        return r
    
    def sleep_steps(self, steps):
        for _ in range(steps):
            self.step(self.SIMULATION_STEP)
    
    @staticmethod
    def clamp(value, min_val, max_val):
        return max(min_val, min(value, max_val))
    
    @staticmethod
    def normalize_angle(angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle
    
    def run(self):
        raise NotImplementedError("Subclasses must implement run()")