import math
from common.constants import DEFENDER_INTERCEPT_ENTER, DEFENDER_INTERCEPT_KICK, DEFENDER_HOME_THRESHOLD

class DefenderFSM:
    HOME = 0
    TRACK = 1
    INTERCEPT = 2
    CLEAR = 3
    RETURN = 4

    def __init__(self, home_position, goal_position, midfield_x=0.0):
        self.state = self.HOME
        self.home_position = home_position
        self.goal_position = goal_position
        self.midfield_x = midfield_x
        self.defend_side = 1 if self.goal_position[0] > self.midfield_x else -1
        self.intercept_enter_dist = DEFENDER_INTERCEPT_ENTER
        self.intercept_kick_dist = DEFENDER_INTERCEPT_KICK
        self.home_reached_threshold = DEFENDER_HOME_THRESHOLD
        self.target_position = home_position
        self.action = "IDLE"
        self.just_kicked = False

    def update(self, ball_pos, my_pos):
        if self.state == self.HOME:
            if self.ball_in_defensive_half(ball_pos):
                self.state = self.TRACK
        elif self.state == self.TRACK:
            if not self.ball_in_defensive_half(ball_pos):
                self.state = self.RETURN
            elif self.distance(my_pos, ball_pos) < self.intercept_enter_dist:
                self.state = self.INTERCEPT
        elif self.state == self.INTERCEPT:
            if self.distance(my_pos, ball_pos) < self.intercept_kick_dist:
                self.state = self.CLEAR
                self.just_kicked = False
        elif self.state == self.CLEAR:
            self.state = self.RETURN
        elif self.state == self.RETURN:
            if self.at_position(my_pos, self.home_position):
                self.state = self.HOME

        if self.state == self.HOME:
            self.target_position = self.home_position
            self.action = "MOVE"
        elif self.state == self.TRACK:
            self.target_position = self.compute_track_position(ball_pos)
            self.action = "MOVE"
        elif self.state == self.INTERCEPT:
            self.target_position = ball_pos
            self.action = "MOVE"
        elif self.state == self.CLEAR:
            if not self.just_kicked:
                self.target_position = ball_pos
                self.action = "KICK"
                self.just_kicked = True
            else:
                self.state = self.RETURN
                self.action = "MOVE"
                self.target_position = self.home_position
        elif self.state == self.RETURN:
            self.target_position = self.home_position
            self.action = "MOVE"

        return self.target_position, self.action, self.state

    def ball_in_defensive_half(self, ball_pos):
        return (ball_pos[0] - self.midfield_x) * self.defend_side > 0.0

    def compute_track_position(self, ball_pos):
        target_x = (ball_pos[0] + self.goal_position[0]) / 2.0
        target_y = (ball_pos[1] + self.goal_position[1]) / 2.0
        if (target_x - self.midfield_x) * self.defend_side < 0.0:
            target_x = self.midfield_x + (0.2 * self.defend_side)
        return (target_x, target_y)

    def distance(self, p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def at_position(self, current, target):
        return self.distance(current, target) < self.home_reached_threshold
