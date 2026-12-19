import math
import os
from common.player_base import Player
from common.Pose2D import Pose2D
from common.constants import (GOAL_X, TURN_THRESHOLD, ARRIVE_THRESHOLD,
                               STRIKER_KICK_DIST, STRIKER_KICK_ANGLE,
                               STRIKER_KICK_FWD_MIN, STRIKER_KICK_FWD_MAX,
                               STRIKER_KICK_LAT_MAX, STRIKER_KICK_REL_MAX,
                               PLAYER_KICK_COOLDOWN)
from behaviour.defender_fsm import DefenderFSM
from planning.path_planner import build_waypoints

USE_TACTICAL_ADVISOR = os.environ.get("USE_TACTICAL_ADVISOR", "0") == "1"


class DynamicFieldPlayer(Player):
    def __init__(self, player_id, team_id):
        super().__init__(player_id, team_id)
        self.turn_thresh = TURN_THRESHOLD
        self.arrive_thresh = ARRIVE_THRESHOLD
        self.kick_dist = STRIKER_KICK_DIST
        self.kick_angle = STRIKER_KICK_ANGLE
        self._fsm_inited = False
        self.fsm = None
        self.role = "COVER"
        self.last_kick_time = -1e9
        self.kick_cooldown = PLAYER_KICK_COOLDOWN
        self._advisor = None
        self._advisor_loaded = False
        self._goal_x = -GOAL_X if team_id == 0 else GOAL_X

    def _load_advisor(self):
        if self._advisor_loaded:
            return
        self._advisor_loaded = True
        if not USE_TACTICAL_ADVISOR:
            return
        try:
            from behaviour import tactical_advisor
            self._advisor = tactical_advisor
        except Exception:
            self._advisor = None

    def _get_opponent_goal_xy(self):
        """Return (x, y) of opponent goal center for approach-from-behind calculation."""
        goal_x = GOAL_X if self.team_id == 0 else -GOAL_X
        if self.world and "goal_x" in self.world:
            gx = self.world["goal_x"]
            if isinstance(gx, (list, tuple)):
                goal_x = float(gx[1 - self.team_id])
            else:
                goal_x = float(gx)
                if self.team_id == 1:
                    goal_x = -goal_x
        return (goal_x, 0.0)

    def _get_other_robot_positions(self):
        """Return list of (x, y) for ALL other robots (teammates + opponents)."""
        if not self.world or "robots" not in self.world:
            return []
        robots = self.world["robots"]
        others = []
        my_names = {self.robot_name, self.robot_name.replace("(", "").replace(")", "")}
        for rid, r in robots.items():
            if rid in my_names:
                continue
            others.append((float(r["pos"][0]), float(r["pos"][1])))
        return others

    def _get_opponent_positions(self):
        """Return list of (x, y) for opponent robots from world state."""
        if not self.world or "robots" not in self.world:
            return []
        robots = self.world["robots"]
        opponents = []
        for rid, r in robots.items():
            if rid == self.robot_name or rid == self.robot_name.replace("(", "").replace(")", ""):
                continue
            s = rid.replace("NAO", "").replace("(", "").replace(")", "")
            if not s.isdigit():
                continue
            idx = int(s)
            if self.team_id == 0 and idx >= 4:
                opponents.append((float(r["pos"][0]), float(r["pos"][1])))
            elif self.team_id == 1 and idx < 4:
                opponents.append((float(r["pos"][0]), float(r["pos"][1])))
        return opponents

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

    def _go_to_target(self, tx, ty, avoid_others=True):
        if self.my_pose is None:
            return
        dx = tx - self.my_pose.x
        dy = ty - self.my_pose.y
        dist = math.hypot(dx, dy)

        if avoid_others and dist > 0.5:
            all_others = self._get_other_robot_positions()
            if all_others:
                waypoints = build_waypoints(
                    self.my_pose,
                    (tx, ty),
                    obstacles=all_others,
                    avoid_radius=0.45,
                    sidestep=0.45,
                )
                if waypoints:
                    dx = waypoints[0][0] - self.my_pose.x
                    dy = waypoints[0][1] - self.my_pose.y
                    dist = math.hypot(dx, dy)

        if dist < self.arrive_thresh:
            return

        target_angle = math.atan2(dy, dx)
        rel = self.normalize_angle(target_angle - self.my_pose.theta)

        if abs(rel) > self.turn_thresh:
            if abs(rel) > 2.5:
                self.play_motion(self.turn_left_180_motion)
            elif abs(rel) > 0.85:
                if rel > 0:
                    self.play_motion(self.turn_left_60_motion)
                else:
                    self.play_motion(self.turn_right_60_motion)
            else:
                if rel > 0:
                    self.play_motion(self.turn_left_40_motion)
                else:
                    self.play_motion(self.turn_right_40_motion)
            return

        if dist > 0.35:
            self.play_motion(self.forwards50_motion)
            if dist > 2.5 and abs(rel) < 0.25:
                self.play_motion(self.forwards50_motion)
        else:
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
        ok = (STRIKER_KICK_FWD_MIN <= forward <= STRIKER_KICK_FWD_MAX) and (abs(lateral) <= STRIKER_KICK_LAT_MAX) and (abs(rel) <= STRIKER_KICK_REL_MAX)
        return (ok, dist, rel, forward, lateral)


    def _striker_step(self):
        ok, dist, rel, forward, lateral = self._ball_in_kick_zone()
        now = self.world.get("t", 0.0)
        bx, by = float(self.ball_pos[0]), float(self.ball_pos[1])

        close_to_ball = (dist != self.UNKNOWN and dist < 1.0)
        self.ignore_sonar = close_to_ball
        self.ignore_bumpers = close_to_ball

        # ── ZONE 1: In kick zone → kick immediately ─────────────────
        if ok and (now - float(self.last_kick_time)) >= float(self.kick_cooldown):
            self._load_advisor()
            if self._advisor is not None:
                ball = (bx, by)
                striker = (self.my_pose.x, self.my_pose.y)
                opps = self._get_opponent_positions()
                defender = opps[0] if opps else (0, 0)
                decision = self._advisor.should_shoot_or_pass(
                    ball, striker, defender)
                if decision == "REPOSITION":
                    sx, sz, _ = self._advisor.suggest_shot_position(
                        ball, striker, defender)
                    self._go_to_target(sx, sz, avoid_others=False)
                    self._reset_striker_flags()
                    return
            self.play_motion(self.shoot_motion)
            self.last_kick_time = now
            self._reset_striker_flags()
            return

        # ── ZONE 2: Very close (< 0.6m) → face ball, walk into it ──
        if dist != self.UNKNOWN and dist < 0.6:
            if abs(rel) > 0.55:
                if rel > 0:
                    self.play_motion(self.turn_left_40_motion)
                else:
                    self.play_motion(self.turn_right_40_motion)
            else:
                self.play_motion(self.forwards_motion)
            self._reset_striker_flags()
            return

        # ── ZONE 3: Medium (0.6–2.0m) → approach from behind goal ──
        if dist != self.UNKNOWN and dist < 2.0:
            goal_xy = self._get_opponent_goal_xy()
            gx, gy = goal_xy[0], goal_xy[1]
            dx_gb = bx - gx
            dy_gb = by - gy
            len_gb = math.hypot(dx_gb, dy_gb)
            if len_gb > 1e-6:
                ux = dx_gb / len_gb
                uy = dy_gb / len_gb
                tx = bx + ux * 0.35
                ty = by + uy * 0.35
            else:
                tx, ty = bx, by
            if abs(rel) < 0.5:
                self.play_motion(self.forwards50_motion)
            else:
                self._go_to_target(tx, ty, avoid_others=False)
            self._reset_striker_flags()
            return

        # ── ZONE 4: Far (> 2.0m) → sprint to ball with avoidance ───
        target_angle = math.atan2(by - self.my_pose.y, bx - self.my_pose.x)
        far_rel = self.normalize_angle(target_angle - self.my_pose.theta)
        if abs(far_rel) < 0.35:
            self.play_motion(self.forwards50_motion)
            if dist > 3.0:
                self.play_motion(self.forwards50_motion)
        else:
            self._go_to_target(bx, by, avoid_others=True)
        self._reset_striker_flags()

    def _reset_striker_flags(self):
        self.ignore_sonar = False
        self.ignore_bumpers = False

    def _init_defender_fsm(self):
        if self._fsm_inited:
            return
        own_goal_x = self._goal_x
        own_goal = (own_goal_x, 0.0)
        home_x = own_goal_x * (2.2 / GOAL_X)
        home_y = -0.8 if self.player_id in (1, 3) else 0.8
        home = (home_x, home_y)
        self.fsm = DefenderFSM(home_position=home, goal_position=own_goal, midfield_x=0.0)
        self._fsm_inited = True

    def _defender_step(self, keep_out, owner, owner_until,
                       supervisor_target=None):
        self._init_defender_fsm()
        my_pos = (self.my_pose.x, self.my_pose.y)
        ball_pos = (self.ball_pos[0], self.ball_pos[1])
        bd = self.get_ball_distance()
        now = self.world.get("t", 0.0)
        defensive_half = False
        gx = getattr(self, '_goal_x', None)
        if gx is not None:
            defensive_half = (ball_pos[0] * float(gx) > 0.0)

        if (owner is not None and owner != self.robot_name
                and now < owner_until and bd < keep_out
                and (not defensive_half)):
            dest = supervisor_target or self.fsm.home_position
            dx_h = dest[0] - self.my_pose.x
            dy_h = dest[1] - self.my_pose.y
            if math.hypot(dx_h, dy_h) > self.arrive_thresh:
                self._go_to_target(dest[0], dest[1])
            else:
                self.face_ball()
            return

        if not defensive_half and supervisor_target:
            self.fsm.home_position = (supervisor_target[0],
                                      supervisor_target[1])

        target, action, state = self.fsm.update(ball_pos, my_pos)
        if action == "KICK":
            ok, dist, rel, forward, lateral = self._ball_in_kick_zone()
            if ok and (now - float(self.last_kick_time)) >= float(self.kick_cooldown):
                self.ignore_sonar = True
                self.ignore_bumpers = True
                self.play_motion(self.shoot_motion)
                self.last_kick_time = now
                self.ignore_sonar = False
                self.ignore_bumpers = False
            elif bd < 0.6:
                self.ignore_sonar = True
                self.ignore_bumpers = True
                if abs(rel) > 0.55:
                    if rel > 0:
                        self.play_motion(self.turn_left_40_motion)
                    else:
                        self.play_motion(self.turn_right_40_motion)
                else:
                    self.play_motion(self.forwards_motion)
                self.ignore_sonar = False
                self.ignore_bumpers = False
            else:
                self._go_to_target(target[0], target[1], avoid_others=False)
        elif target:
            dx_t = target[0] - self.my_pose.x
            dy_t = target[1] - self.my_pose.y
            if math.hypot(dx_t, dy_t) > self.arrive_thresh:
                near_ball = (bd < 1.5)
                self._go_to_target(target[0], target[1],
                                   avoid_others=(not near_ball))
            else:
                self.face_ball()
        else:
            self.face_ball()

    def _cover_step(self, target, keep_out, owner, owner_until):
        if target:
            dx = target[0] - self.my_pose.x
            dy = target[1] - self.my_pose.y
            if math.hypot(dx, dy) > self.arrive_thresh:
                self._go_to_target(target[0], target[1])
            else:
                self.face_ball()
        else:
            self.face_ball()

    def run(self):
        while self.run_step() != -1:
            if self.get_up_if_necessary():
                continue
            if not self.world or self.my_pose is None:
                continue

            phase = self.world.get("phase")
            role, target, owner, owner_until, keep_out = self._get_assigned()
            if role:
                self.role = role

            if phase != "PLAY":
                if target:
                    dx = target[0] - self.my_pose.x
                    dy = target[1] - self.my_pose.y
                    if math.hypot(dx, dy) > self.arrive_thresh:
                        self._go_to_target(target[0], target[1])
                    else:
                        self.face_ball()
                else:
                    self.face_ball()
                continue

            if self.ball_pos is None:
                continue

            if self.role == "STRIKER":
                self._striker_step()
            elif self.role == "DEFENDER":
                self._defender_step(keep_out, owner, owner_until,
                                    supervisor_target=target)
            else:
                self._cover_step(target, keep_out, owner, owner_until)