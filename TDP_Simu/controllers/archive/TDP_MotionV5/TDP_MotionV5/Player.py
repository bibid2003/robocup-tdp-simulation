import json
import math
from controller import Robot, Motion
from pose2d import Pose2D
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
            
            # Check sonar
            self.is_close_right = self.sonar_right.getValue() < 0.4
            self.is_close_left = self.sonar_left.getValue() < 0.4
            
            # Stop if obstacle detected
            if (self.bumped_left or self.bumped_right or 
                self.is_close_left or self.is_close_right):
                break
        
        # Handle collision avoidance
        if not motion.isOver():
            # Don't stop side step or shoot motions
            if (motion != self.side_step_right_motion and 
                motion != self.side_step_left_motion and 
                motion != self.shoot_motion):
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
        rpy = self.inertial_unit.getRollPitchYaw()
        # If significantly tilted, try to get up
        if abs(rpy[0]) > 3.142 or abs(rpy[1]) > 3.142:
            self.play_motion(self.stand_up_from_front_motion)
            print("Trying to get up!")
    
    def run_step(self):
        self.step(self.SIMULATION_STEP)
        self.update_world_state()
    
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
