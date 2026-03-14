import math
from common.player_base import Player
from behaviour.defender_fsm import DefenderFSM

class DynamicFieldPlayer(Player):
    def __init__(self, player_id, team_id):
        super().__init__(player_id, team_id)
        self.turn_thresh = 0.35
        self.arrive_thresh = 0.25
        self.kick_dist = 0.45
        self.kick_angle = 0.25
        self._fsm_inited = False
        self.fsm = None
        self.role = "COVER"
        self.last_kick_time = -1e9
        self.kick_cooldown = 1.0  # seconds (avoid repeated air-kicks)

    def _get_assigned(self):
        if not self.world:
            return None, None, None, None, None
        roles = self.world.get("roles", {})
        targets = self.world.get("targets", {})
        owner = self.world.get("ball_owner", None)
        owner_until = self.world.get("owner_until", 0.0)
        keep_out = self.world.get("keep_out", 1.0)
        r = roles.get(self.robot_name)
        if r is None:
            r = roles.get(self.robot_name.replace("(", "").replace(")", ""))
        if r is None:
            r = roles.get(f"NAO{self.team_id*4 + self.player_id}")
        t = targets.get(self.robot_name)
        if t is None:
            t = targets.get(self.robot_name.replace("(", "").replace(")", ""))
        if t is None:
            t = targets.get(f"NAO{self.team_id*4 + self.player_id}")
        return r, t, owner, owner_until, keep_out

    def _go_to_target(self, tx, ty):
        if self.my_pose is None:
            return
        dx = tx - self.my_pose.x
        dy = ty - self.my_pose.y
        dist = math.hypot(dx, dy)
        target_angle = math.atan2(dy, dx)
        rel = self.normalize_angle(target_angle - self.my_pose.theta)
        if abs(rel) > self.turn_thresh:
            if rel > 0:
                self.play_motion(self.turn_left_40_motion)
            else:
                self.play_motion(self.turn_right_40_motion)
            return
        if dist > self.arrive_thresh:
            self.play_motion(self.forwards_motion)


    def _ball_in_kick_zone(self):
        """Return (ok, dist, rel_angle, forward, lateral) using world ball_pos and my_pose."""
        if self.ball_pos is None or self.my_pose is None:
            return (False, self.UNKNOWN, 0.0, 0.0, 0.0)
        dx = float(self.ball_pos[0] - self.my_pose.x)
        dy = float(self.ball_pos[1] - self.my_pose.y)
        dist = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        rel = self.normalize_angle(ang - self.my_pose.theta)
        # coordinates in robot frame
        forward = dist * math.cos(rel)
        lateral = dist * math.sin(rel)
        # kick zone: ball must be in front and near centerline
        # tighter kick zone to avoid air-kicks / unstable kicks
        ok = (0.20 <= forward <= 0.42) and (abs(lateral) <= 0.09) and (abs(rel) <= 0.22)
        return (ok, dist, rel, forward, lateral)


    def _striker_step(self):
        ok, dist, rel, forward, lateral = self._ball_in_kick_zone()

        # approaching the ball: ignore sonar so we don't treat the ball as an obstacle
        # but keep some obstacle avoidance when far away
        self.ignore_sonar = (dist != self.UNKNOWN and dist < 0.9)

        now = self.world.get("t", 0.0)
        if ok and (now - float(self.last_kick_time)) >= float(self.kick_cooldown):
            # brief settle step, then re-check (ball might have moved)
            self.sleep_steps(1)
            ok2, dist2, rel2, forward2, lateral2 = self._ball_in_kick_zone()
            if ok2:
                self.play_motion(self.shoot_motion)
                self.last_kick_time = now
            self.ignore_sonar = False
            return

        # otherwise: go to ball position
        tx, ty = float(self.ball_pos[0]), float(self.ball_pos[1])
        self._go_to_target(tx, ty)

    def _init_defender_fsm(self):
        if self._fsm_inited:
            return
        goal_x = None
        if self.world and "goal_x" in self.world:
            gx = self.world["goal_x"]
            if isinstance(gx, (list, tuple)):
                goal_x = float(gx[self.team_id])
            else:
                goal_x = float(gx)
                if self.team_id == 1:
                    goal_x = -goal_x
        if goal_x is None:
            goal_x = 6.5 if self.team_id == 0 else -6.5
        own_goal = (goal_x, 0.0)
        home_x = goal_x * (2.2 / 6.5)
        home_y = -0.8 if self.player_id in (1,3) else 0.8
        home = (home_x, home_y)
        self.fsm = DefenderFSM(home_position=home, goal_position=own_goal, midfield_x=0.0)
        self._goal_x = goal_x  # remember for defensive-half checks
        self._fsm_inited = True

    def _defender_step(self, keep_out, owner, owner_until):
        self._init_defender_fsm()
        my_pos = (self.my_pose.x, self.my_pose.y)
        ball_pos = (self.ball_pos[0], self.ball_pos[1])
        bd = self.get_ball_distance()
        now = self.world.get("t", 0.0)
        defensive_half = False
        try:
            gx = getattr(self, '_goal_x', None)
            if gx is not None:
                defensive_half = (ball_pos[0] * float(gx) > 0.0)
        except Exception:
            defensive_half = False
        if (owner is not None and owner != self.robot_name and now < owner_until and bd < keep_out and (not defensive_half)):
            if self.fsm:
                tx, ty = self.fsm.home_position
                self._go_to_target(tx, ty)
            return
        target, action, state = self.fsm.update(ball_pos, my_pos)
        if action == "KICK":
            ok, dist, rel, forward, lateral = self._ball_in_kick_zone()
            now = self.world.get("t", 0.0)
            if ok and (now - float(self.last_kick_time)) >= float(self.kick_cooldown):
                self.ignore_sonar = True
                self.sleep_steps(1)
                ok2, *_ = self._ball_in_kick_zone()
                if ok2:
                    self.play_motion(self.shoot_motion)
                    self.last_kick_time = now
                self.ignore_sonar = False
            else:
                self._go_to_target(target[0], target[1])

    def _cover_step(self, target, keep_out, owner, owner_until):
        bd = self.get_ball_distance()
        now = self.world.get("t", 0.0)
        defensive_half = False
        try:
            gx = getattr(self, '_goal_x', None)
            if gx is not None:
                defensive_half = (ball_pos[0] * float(gx) > 0.0)
        except Exception:
            defensive_half = False
        if (owner is not None and owner != self.robot_name and now < owner_until and bd < keep_out and (not defensive_half)):
            if target:
                self._go_to_target(target[0], target[1])
            return
        if target:
            self._go_to_target(target[0], target[1])

    def run(self):
        while self.run_step() != -1:
            self.get_up_if_necessary()
            if not self.world:
                continue
            phase = self.world.get("phase")
            if phase != "PLAY":
                continue
            if self.ball_pos is None or self.my_pose is None:
                continue
            role, target, owner, owner_until, keep_out = self._get_assigned()
            if role:
                self.role = role
            if self.role == "STRIKER":
                self._striker_step()
            elif self.role == "DEFENDER":
                self._defender_step(keep_out, owner, owner_until)
            else:
                self._cover_step(target, keep_out, owner, owner_until)