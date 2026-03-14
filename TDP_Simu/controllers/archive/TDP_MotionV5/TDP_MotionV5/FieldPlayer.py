import math
from Player import Player
#credit to https://github.com/mtzor/NaoRoboticFootball



class FieldPlayer(Player):
    
    def __init__(self, player_id, team_id):
        super().__init__(player_id, team_id)
        
        # Goal direction tracking (interpolated)
        self.goal_dir = 0.0
        self.prev_dist = 0.0
        self.search_times = 0
        
        # Move arms along body
        left_shoulder_pitch = self.getDevice("LShoulderPitch")
        left_shoulder_pitch.setPosition(1.5)
        right_shoulder_pitch = self.getDevice("RShoulderPitch")
        right_shoulder_pitch.setPosition(1.5)
        
        self.is_blue_team = None
        self.goal_x = 6.5  # Will be updated from world data
    
    def get_goal_direction(self):
        if self.my_pose is None:
            return self.UNKNOWN
        
        
        # Blue team attacks positive x goal, Red attacks negative x
        goal_x = self.goal_x if self.team_id == 2 else -self.goal_x
        goal_y = 0.0  # Goal center
        
        # Calculate angle from robot to goal
        dx = goal_x - self.my_pose.x
        dy = goal_y - self.my_pose.y
        goal_angle = math.atan2(dy, dx)
        
        # Relative to robot's facing
        relative_angle = goal_angle - self.my_pose.theta
        return self.normalize_angle(relative_angle)
    
    def turn_body_rel(self, angle):
        if angle > 0.7:
            self.turn_right_60()
        elif angle < -0.7:
            self.turn_left_60()
        elif angle > 0.3:
            self.turn_right_40()
        elif angle < -0.3:
            self.turn_left_40()
    
    def turn_right_60(self):
        self.play_motion(self.turn_right_60_motion)  # 59.2 degrees
        self.goal_dir = self.normalize_angle(self.goal_dir - 1.033)
    
    def turn_left_60(self):
        self.play_motion(self.turn_left_60_motion)  # 59.2 degrees
        self.goal_dir = self.normalize_angle(self.goal_dir + 1.033)
    
    def turn_right_40(self):
        self.play_motion(self.turn_right_40_motion)  # 39.7 degrees
        self.goal_dir = self.normalize_angle(self.goal_dir - 0.693)
    
    def turn_left_40(self):
        self.play_motion(self.turn_left_40_motion)  # 39.7 degrees
        self.goal_dir = self.normalize_angle(self.goal_dir + 0.693)
    
    def turn_left_180(self):
        self.play_motion(self.turn_left_180_motion)  # 163.6 degrees
        self.goal_dir = self.normalize_angle(self.goal_dir + 2.855)
    
    def shoot(self):
        ball_dist = self.get_ball_distance()
        
        # Approach ball if too far
        if ball_dist > 0.3:
            self.play_motion(self.forwards_motion)
        
        if ball_dist > 0.44:
            self.play_motion(self.forwards_motion)
        
        # Shoot
        self.play_motion(self.shoot_motion)
        print(f"Previous Distance: {self.prev_dist}, Ball Distance: {ball_dist}")
        
        # If ball didn't move much, try moving forward
        if abs(ball_dist - self.prev_dist) < 0.03:
            self.play_motion(self.forwards_motion)
        
        self.prev_dist = ball_dist
    
    def run_step(self):
        super().run_step()
        # Update goal direction from supervisor data
        goal_dir_current = self.get_goal_direction()
        if goal_dir_current != self.UNKNOWN:
            self.goal_dir = goal_dir_current
    
    def run(self):     
        while self.step(self.SIMULATION_STEP)!=-1:
            self.run_step()
            self.get_up_if_necessary()
            
            self.search_times = 0
            
            # Ball found - get current state
            ball_dir = self.get_ball_direction()
            ball_dist = self.get_ball_distance()
            
            # Close to ball - fine positioning and shooting
            if ball_dist < 0.5:
                if ball_dir < -0.17:
                    self.play_motion(self.side_step_left_motion)
                elif ball_dir > 0.15:
                    self.play_motion(self.side_step_right_motion)
                elif self.goal_dir < -0.35:
                    self.turn_left_40()
                elif self.goal_dir > 0.35:
                    self.turn_right_40()
                else:
                    self.shoot()
            else:
                go_dir = self.normalize_angle(ball_dir - self.goal_dir)
                
                # Limit turning away from ball
                if go_dir < ball_dir - 0.5:
                    go_dir = ball_dir - 0.5
                elif go_dir > ball_dir + 0.5:
                    go_dir = ball_dir + 0.5
                
                go_dir = self.normalize_angle(go_dir)
                
                # Turn towards target direction
                self.turn_body_rel(go_dir)
                
                # Move forward (slow if close, fast if far)
                if ball_dist < 0.6:
                    self.play_motion(self.forwards_motion)
                else:
                    self.play_motion(self.forwards50_motion)
