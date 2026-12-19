import math
from common.player_base import Player
from common.constants import (GK_CLEAR_RANGE, GK_LATERAL_LIMIT, GK_RUSH_DIST,
                               GK_MAX_SIDE_STEPS, GOAL_X)


class GoalKeeper(Player):

    def __init__(self, player_id, team_id):
        super().__init__(player_id, team_id)

        self.right_steps_count = 0
        self._goal_x = -GOAL_X if team_id == 0 else GOAL_X
        self._prev_ball_x = None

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

    def _ball_approaching_goal(self):
        """Return True if ball is moving toward our goal along X."""
        if self.ball_pos is None:
            return False
        bx = float(self.ball_pos[0])
        if self._prev_ball_x is None:
            self._prev_ball_x = bx
            return False
        moving_toward = False
        if self.team_id == 0:
            moving_toward = bx < self._prev_ball_x
        else:
            moving_toward = bx > self._prev_ball_x
        self._prev_ball_x = bx
        return moving_toward

    def _ball_in_penalty_area(self):
        """Check if ball is roughly in our penalty area."""
        if self.ball_pos is None:
            return False
        bx = float(self.ball_pos[0])
        if self.team_id == 0:
            return bx < -(GOAL_X - 2.5)
        else:
            return bx > (GOAL_X - 2.5)

    def _world_ball_lateral_offset(self):
        """Return lateral offset of ball relative to our goal center.

        Uses world-state positions when available for better accuracy
        than sensor-based direction alone.
        """
        if self.ball_pos is not None and self.my_pose is not None:
            return float(self.ball_pos[1]) - self.my_pose.y
        return None

    def run(self):
        while self.run_step() != -1:
            if self.get_up_if_necessary():
                continue

            phase = self.world.get("phase") if self.world else None

            if phase != "PLAY":
                if self.right_steps_count < 0:
                    self.step_right()
                elif self.right_steps_count > 0:
                    self.step_left()
                else:
                    self.face_ball()
                continue

            ball_dir = self.get_ball_direction()
            ball_dist = self.get_ball_distance()

            if ball_dir == self.UNKNOWN or ball_dist == self.UNKNOWN:
                self.face_ball()
                continue

            approaching = self._ball_approaching_goal()
            in_penalty = self._ball_in_penalty_area()

            if in_penalty and approaching and ball_dist < GK_RUSH_DIST:
                if ball_dist < GK_CLEAR_RANGE and -0.20 < ball_dir < 0.20:
                    self.play_motion(self.forwards50_motion)
                    self.play_motion(self.backwards_motion)
                    continue
                lat = self._world_ball_lateral_offset()
                if lat is not None:
                    if lat > 0.08 and self.right_steps_count < GK_MAX_SIDE_STEPS:
                        self.step_right()
                        self.step_right()
                    elif lat < -0.08 and self.right_steps_count > -GK_MAX_SIDE_STEPS:
                        self.step_left()
                        self.step_left()
                continue

            if ball_dist < GK_CLEAR_RANGE and -0.15 < ball_dir < 0.15:
                self.play_motion(self.forwards50_motion)
                self.play_motion(self.backwards_motion)
                self.play_motion(self.backwards_motion)

            elif ball_dist < GK_RUSH_DIST:
                lat = self._world_ball_lateral_offset()
                if lat is not None:
                    if lat > 0.08 and self.right_steps_count < GK_MAX_SIDE_STEPS:
                        self.step_right()
                    elif lat < -0.08 and self.right_steps_count > -GK_MAX_SIDE_STEPS:
                        self.step_left()
                elif ball_dir > 0.1 and self.right_steps_count < GK_MAX_SIDE_STEPS:
                    self.step_right()
                elif ball_dir < -0.1 and self.right_steps_count > -GK_MAX_SIDE_STEPS:
                    self.step_left()

            else:
                if self.right_steps_count < 0:
                    self.step_right()
                elif self.right_steps_count > 0:
                    self.step_left()
                else:
                    self.face_ball()
