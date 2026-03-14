from common.player_base import Player
#credit to https://github.com/mtzor/NaoRoboticFootball



class GoalKeeper(Player):

    
    def __init__(self, player_id, team_id):
        super().__init__(player_id, team_id)
        
        # Track side-step count to maintain position
        self.right_steps_count = 0
        
        # Move arms to goalkeeper position
        left_shoulder_roll = self.getDevice("LShoulderRoll")
        right_shoulder_roll = self.getDevice("RShoulderRoll")
        left_shoulder_roll.setPosition(1.32)
        right_shoulder_roll.setPosition(-1.32)
    
    def step_right(self):
        self.play_motion(self.side_step_right_motion)
        self.right_steps_count += 1
    
    def step_left(self):
        self.play_motion(self.side_step_left_motion)
        self.right_steps_count -= 1
    
    def run(self):
        self.step(self.SIMULATION_STEP)
        self.step(self.SIMULATION_STEP)
        
        while True:
            self.get_up_if_necessary()


            #2.23
            # --- Phase Gate ---------------------------------------------------------
            # Continuously monitor the match phase.
            # Goalkeeper behaviour is active only during "PLAY".
            # During non-PLAY phases, remain idle and wait for
            # Supervisor to transition the game state.
            self.run_step()
            phase = self.world.get("phase") if self.world else None
            if phase != "PLAY":
                continue

            #2.23
            # Wait until ball data is available
            while self.get_ball_direction() == self.UNKNOWN:
                self.get_up_if_necessary()
                #if self.get_ball_direction() != self.UNKNOWN:
                #    break
                # Keep updating world state
                self.run_step()

                # --- Ball availability + Phase check -----------------------------------
                # Wait until valid ball data is available.
                # While waiting, keep updating world state and monitor phase.
                # If phase changes (e.g., goal/reset), immediately exit loop
                # to prevent unintended behaviour execution.
                phase = self.world.get("phase") if self.world else None
                if phase != "PLAY":
                    break

                if self.get_ball_direction() != self.UNKNOWN:
                    break
            
            ball_dir = self.get_ball_direction()
            ball_dist = self.get_ball_distance()
            
            # Ball is close and in front: try to kick it
            if ball_dist < 0.8 and -0.15 < ball_dir < 0.15:
                self.play_motion(self.forwards50_motion)
                
                # Move backwards to goal
                for _ in range(5):
                    self.play_motion(self.backwards_motion)
            
            # Ball is within 2 meters: track it with side steps
            elif ball_dist < 2.0:
                if ball_dir > 0.1 and self.right_steps_count < 8:
                    self.step_right()
                elif ball_dir < -0.1 and self.right_steps_count > -8:
                    self.step_left()
            
            # Ball is far: return to center of goal
            else:
                if self.right_steps_count < 0:
                    self.step_right()
                elif self.right_steps_count > 0:
                    self.step_left()
            
            self.run_step()
