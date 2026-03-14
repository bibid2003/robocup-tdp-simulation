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
        
        # Collision detection state
        self.ignore_sonar = False  # when True, sonar avoidance is disabled (useful when approaching ball)
        self.last_standup_time = -1e9
        self.standup_cooldown = STANDUP_COOLDOWN  # seconds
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
                if not hasattr(self, "_debug_worldstate_printed"):
                    self._debug_worldstate_printed = True
                    print("WORLD STATE RECEIVED keys:", self.world.keys())
                    print("PHASE:", self.world.get("phase", None))
                    print("BALL:", self.world.get("ball", None))
                if self.robot_name in self.world["robots"]:
                    robot_data = self.world["robots"][self.robot_name]
                    pos = robot_data["pos"]
                    facing = robot_data["facing"]
                    self.my_pose = Pose2D(pos[0], pos[1], facing)
                    self.ball_pos = self.world["ball"]
                    #print(f"Updated world state for {self.robot_name}")
                
                return True
            except Exception as e:
                print(f"Error parsing world data: {e}")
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
        
        # Play motion until complete or obstacle detected
        while not motion.isOver():
            self.step(self.SIMULATION_STEP)
            self.update_world_state()
            
            # Check bumpers
            self.bumped_left = (self.lf_bumper_right.getValue() == 1 or 
                               self.lf_bumper_left.getValue() == 1)
            self.bumped_right = (self.rf_bumper_right.getValue() == 1 or 
                                self.rf_bumper_left.getValue() == 1)
            
            # Check sonar (optionally ignored when approaching ball)
            if not self.ignore_sonar:
                self.is_close_right = self.sonar_right.getValue() < SONAR_OBSTACLE_DIST
                self.is_close_left = self.sonar_left.getValue() < SONAR_OBSTACLE_DIST
            else:
                self.is_close_right = False
                self.is_close_left = False
            
            # Stop if obstacle detected (but never interrupt shoot/stand-up)
            if (motion != self.shoot_motion and motion != self.stand_up_from_front_motion):
                if (self.bumped_left or self.bumped_right or self.is_close_left or self.is_close_right):
                    break
        
        # Handle collision avoidance
        if not motion.isOver():
            # Don't stop side step, shoot, or stand-up motions
            if (motion != self.side_step_right_motion and 
                motion != self.side_step_left_motion and 
                motion != self.shoot_motion and 
                motion != self.stand_up_from_front_motion):
                motion.stop()
                
                # Collision avoidance maneuvers
                if self.is_close_left:
                    print("Close Left - avoiding")
                    self.play_motion(self.backwards_motion)
                    self.play_motion(self.side_step_right_motion)
                elif self.is_close_right:
                    print("Close Right - avoiding")
                    self.play_motion(self.backwards_motion)
                    self.play_motion(self.side_step_left_motion)
                elif self.bumped_right and motion != self.shoot_motion:
                    print("Bumped Left - avoiding")
                    self.play_motion(self.side_step_left_motion)
                elif self.bumped_left and motion != self.shoot_motion:
                    print("Bumped Right - avoiding")
                    self.play_motion(self.side_step_right_motion)
    
    def get_up_if_necessary(self):
        """
        If the robot is tipped over, play the stand-up motion.

        The previous condition compared against pi, which never triggers because
        roll/pitch are typically within [-pi, pi]. We use a practical threshold
        and a cooldown to avoid spamming the motion.
        """
        rpy = self.inertial_unit.getRollPitchYaw()
        roll = float(rpy[0])
        pitch = float(rpy[1])

        tipped = (abs(roll) > STANDUP_TILT_THRESHOLD) or (abs(pitch) > STANDUP_TILT_THRESHOLD)
        if not tipped:
            return

        now = self.getTime()
        if (now - float(self.last_standup_time)) < float(self.standup_cooldown):
            return

        # Only trigger if no motion is currently running
        if self.stand_up_from_front_motion.isOver():
            self.play_motion(self.stand_up_from_front_motion)
            self.last_standup_time = now
            # Optional debug:
            # print(f"[P{self.player_id}] StandUp triggered (roll={roll:.2f}, pitch={pitch:.2f})")

    def run_step(self):
        """Advance one simulation step, refresh world state, and return step() result."""
        r = self.step(self.SIMULATION_STEP)
        self.update_world_state()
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