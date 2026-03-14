from controller import Supervisor
import json
import math

class SoccerSupervisor(Supervisor):
    def __init__(self):
        super().__init__()
        self.ts = int(self.getBasicTimeStep())
        self.ball_node = self.getFromDef("BALL")
        if self.ball_node is None:
            raise RuntimeError("DEF BALL not found in world")
        self.ball_t = self.ball_node.getField("translation")
        self.robots = {}
        for i in range(8):
            rid = f"NAO{i}"
            node = self.getFromDef(rid)
            if node is not None:
                self.robots[rid] = {
                    "id": i,
                    "team_id": 0 if i < 4 else 1,
                    "player_id": i % 4,
                    "node": node,
                    "translation": node.getField("translation"),
                    "rotation": node.getField("rotation"),
                    "customData": node.getField("customData"),
                }
        if not self.robots:
            raise RuntimeError("No NAO robots found (expected DEF NAO0..NAO7)")
        self.init_ball = self.ball_t.getSFVec3f()
        self.init_robots = {
            rid: {"t": r["translation"].getSFVec3f(), "rot": r["rotation"].getSFRotation()}
            for rid, r in self.robots.items()
        }
        self.score = {"left": 0, "right": 0}
        self.phase = "KICKOFF"
        self.kickoff_timer = 1.5

        # Match clock (2 halves)
        self.half = 1
        self.half_duration = 5 * 60.0  # seconds
        self.break_duration = 10.0  # seconds
        self.half_start_time = self.getTime()  # will be reset on kickoff -> PLAY
        self.break_start_time = None
        self.goal_x = 6.6
        self.goal_z_half = 1.0
        self.half_length_x = 7.0
        self.half_width_z = 5.0
        self.striker = {0: None, 1: None}
        self.last_switch = {0: 0.0, 1: 0.0}
        self.ball_owner = None
        self.owner_until = 0.0
        self.switch_margin = 0.25
        self.min_hold = 1.5
        self.owner_radius = 0.55
        self.owner_hold = 2.5
        self.keep_out = 1.4
        # Supervisor-assisted kick (makes the match playable even if motion kick is weak)
        self.kick_cooldown = 1.8  # seconds per robot
        self.last_kick_time = {rid: -1e9 for rid in self.robots.keys()}
        # NOTE: too much ball speed (or kicking while ball intersects the body) can knock robots down.
        # We keep it moderate and "nudge" the ball slightly in front of the striker before applying velocity.
        self.kick_speed = 1.2  # m/s soft assist speed (natural)
        self.kick_speed_cap = 1.6  # hard cap on ball horizontal speed
        self.enable_recovery = False  # disabled for natural match (robots use stand-up motions)

        # Anti-fall recovery (teleport-style stand-up, keeps match flowing)
        self.fallen_since = {rid: None for rid in self.robots.keys()}
        self.last_recover = {rid: -1e9 for rid in self.robots.keys()}
        self.recover_delay = 1.0     # seconds lying before we recover
        self.recover_cooldown = 2.5  # seconds between recoveries
        self.max_falls_per_episode = 6
        self._reset_positions(kickoff=True)

    @staticmethod
    def xz(vec3):
        x, _, z = vec3
        return [float(x), float(z)]

    @staticmethod
    def yaw_from_rotation(rot):
        ax, ay, az, angle = rot
        if abs(ay) < 1e-6:
            return 0.0
        return float(angle if ay >= 0 else -angle)

    @staticmethod
    def d2(a, b):
        return math.hypot(a[0]-b[0], a[1]-b[1])

    def _reset_positions(self, kickoff=False):
        self.ball_t.setSFVec3f(list(self.init_ball))
        for rid, r in self.robots.items():
            init = self.init_robots[rid]
            r["translation"].setSFVec3f(list(init["t"]))
            r["rotation"].setSFRotation(list(init["rot"]))
        if kickoff:
            self.phase = "KICKOFF"
            self.kickoff_timer = 1.5
            self.half_start_time = self.getTime()
            self.ball_owner = None
            self.owner_until = 0.0
            self.striker = {0: None, 1: None}
            self.last_switch = {0: self.getTime(), 1: self.getTime()}

    def _check_goal_or_out(self):
        bx, by, bz = self.ball_t.getSFVec3f()
        if bx > self.goal_x and abs(bz) < self.goal_z_half:
            self.score["left"] += 1
            self.phase = "GOAL_LEFT"
            self._reset_positions(kickoff=True)
            return
        if bx < -self.goal_x and abs(bz) < self.goal_z_half:
            self.score["right"] += 1
            self.phase = "GOAL_RIGHT"
            self._reset_positions(kickoff=True)
            return
        if abs(bx) > self.half_length_x or abs(bz) > self.half_width_z:
            self.phase = "OUT"
            self._reset_positions(kickoff=True)
            return

    def _names_for(self, rid, node):
        try:
            name_field = node.getField("name")
            name = name_field.getSFString()
        except Exception:
            name = rid
        clean = name.replace("(", "").replace(")", "")
        return [rid, name, clean]

    def _home_pos(self, team_id, player_id):
        sign = 1.0 if team_id == 0 else -1.0
        if player_id == 1:
            return (2.2*sign, -0.8)
        if player_id == 2:
            return (2.2*sign, 0.8)
        return (2.6*sign, 0.0)

    def _cover_pos(self, team_id, ball):
        sign = 1.0 if team_id == 0 else -1.0
        bx, by = ball
        tx = bx - (1.2*sign)
        if sign > 0 and tx < 0.0:
            tx = 0.2
        if sign < 0 and tx > 0.0:
            tx = -0.2
        ty = 1.6 if by >= 0 else -1.6
        return (tx, ty)

    def _select_striker(self, team_id, ball, robot_states, t):
        candidates = [r for r in robot_states if r["team_id"] == team_id and r["player_id"] != 0]
        if not candidates:
            return None
        distances = []
        for r in candidates:
            d = self.d2(r["pos"], ball)
            distances.append((d, r))
        distances.sort(key=lambda x: x[0])
        best = distances[0][1]
        cur = self.striker[team_id]
        if cur is None:
            self.striker[team_id] = best["rid"]
            self.last_switch[team_id] = t
            return self.striker[team_id]
        if self.ball_owner is not None and t < self.owner_until:
            if self.ball_owner in [c["rid"] for c in candidates]:
                self.striker[team_id] = self.ball_owner
                return self.striker[team_id]
        cur_state = next((r for r in candidates if r["rid"] == cur), None)
        if cur_state is None:
            self.striker[team_id] = best["rid"]
            self.last_switch[team_id] = t
            return self.striker[team_id]
        if (t - self.last_switch[team_id]) < self.min_hold:
            return cur
        cur_d = self.d2(cur_state["pos"], ball)
        best_d = distances[0][0]
        if (cur_d - best_d) > self.switch_margin:
            self.striker[team_id] = best["rid"]
            self.last_switch[team_id] = t
        return self.striker[team_id]

    def _assign_roles(self, t, ball, robot_states):
        roles = {}
        targets = {}
        if self.phase != "PLAY":
            for r in robot_states:
                rid = r["rid"]
                team_id = r["team_id"]
                pid = r["player_id"]
                role = "GK" if pid == 0 else "COVER"
                for k in r["keys"]:
                    roles[k] = role
                    if role != "GK":
                        targets[k] = self._home_pos(team_id, pid)
            self.ball_owner = None
            self.owner_until = 0.0
            return roles, targets

        if self.ball_owner is not None and t >= self.owner_until:
            self.ball_owner = None
            self.owner_until = 0.0

        for team_id in (0, 1):
            striker_rid = self._select_striker(team_id, ball, robot_states, t)
            team_players = [r for r in robot_states if r["team_id"] == team_id]
            gk = next((r for r in team_players if r["player_id"] == 0), None)
            field = [r for r in team_players if r["player_id"] != 0]
            striker_state = next((r for r in field if r["rid"] == striker_rid), None)
            if striker_state is not None:
                if self.d2(striker_state["pos"], ball) < self.owner_radius:
                    if self.ball_owner != striker_rid:
                        self.ball_owner = striker_rid
                        self.owner_until = t + self.owner_hold
                for k in striker_state["keys"]:
                    roles[k] = "STRIKER"
                    targets[k] = ball
            remaining = [r for r in field if r["rid"] != striker_rid]
            defender = None
            if remaining:
                homes = [(self.d2(r["pos"], self._home_pos(team_id, r["player_id"])), r) for r in remaining]
                homes.sort(key=lambda x: x[0])
                defender = homes[0][1]
                for k in defender["keys"]:
                    roles[k] = "DEFENDER"
            for r in remaining:
                if defender is not None and r["rid"] == defender["rid"]:
                    targets_for = self._home_pos(team_id, r["player_id"])
                    for k in r["keys"]:
                        targets[k] = targets_for
                else:
                    for k in r["keys"]:
                        roles[k] = "COVER"
                        targets[k] = self._cover_pos(team_id, ball)
            if gk is not None:
                for k in gk["keys"]:
                    roles[k] = "GK"
        return roles, targets

    @staticmethod
    def _norm_angle(a):
        while a > math.pi:
            a -= 2.0 * math.pi
        while a < -math.pi:
            a += 2.0 * math.pi
        return a

    @staticmethod
    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def _try_supervisor_kick(self, t, ball, robot_states):
        """
        Natural-looking, *safe* supervisor kick assist.

        Key goals:
        - Never lift the ball (no Y edits) to avoid destabilizing robots.
        - Apply a *soft* impulse only when the ball is clearly in front of the striker.
        - Avoid applying a kick when the ball is interpenetrating the robot (separation nudge on XZ only).
        """
        for team_id in (0, 1):
            striker_rid = self.striker.get(team_id)
            if striker_rid is None:
                continue
            striker_state = next((r for r in robot_states if r["rid"] == striker_rid), None)
            if striker_state is None:
                continue

            # Cooldown per striker to prevent rapid-fire impulses
            last_k = float(self.last_kick_time.get(striker_rid, -1e9))
            if (t - last_k) < float(self.kick_cooldown):
                continue

            sx, sz = striker_state["pos"]
            bx, bz = ball
            dx = bx - sx
            dz = bz - sz
            dist = math.hypot(dx, dz)

            # Must be close enough to be a "kick", but not so close that the ball is inside the robot
            if dist > 0.55 or dist < 0.22:
                continue

            facing = float(striker_state.get("facing", 0.0))

            # Ball must be in front of the striker (in striker frame)
            # forward component > 0 means "ahead"
            forward = math.cos(facing) * dx + math.sin(facing) * dz
            lateral = -math.sin(facing) * dx + math.cos(facing) * dz
            if forward < 0.18:
                continue
            if abs(lateral) > 0.15:
                continue

            # Must be roughly facing opponent goal (keeps the match coherent)
            goal_x = self.goal_x if team_id == 0 else -self.goal_x
            ang_to_goal = math.atan2(0.0 - sz, goal_x - sx)
            rel = abs(self._norm_angle(ang_to_goal - facing))
            if rel > 0.85:  # ~49 degrees
                continue

            # Direction toward goal with gentle lateral bias (prevents constant straight-line pinball)
            dir_x = math.cos(ang_to_goal)
            dir_z = math.sin(ang_to_goal)
            offz = self.clamp(bz - sz, -0.35, 0.35)
            dir_z += 0.20 * offz
            n = math.hypot(dir_x, dir_z)
            if n < 1e-6:
                continue
            dir_x /= n
            dir_z /= n

            # Separation nudge (XZ only) to avoid hard collision impulses when ball is too close
            bx3 = self.ball_t.getSFVec3f()
            curr_y = float(bx3[1])
            sep_dx = bx3[0] - (sx)
            sep_dz = bx3[2] - (sz)
            sep_d = math.hypot(sep_dx, sep_dz)
            # If the ball is too close (or intersecting), only separate it this step.
            # Applying velocity while intersecting can create a strong collision impulse and knock robots down.
            if sep_d < 0.26:
                if sep_d < 1e-6:
                    away_x, away_z = dir_x, dir_z
                else:
                    away_x, away_z = sep_dx / sep_d, sep_dz / sep_d
                nudged = [float(bx3[0] + away_x * 0.18), curr_y, float(bx3[2] + away_z * 0.18)]
                self.ball_t.setSFVec3f(nudged)
                try:
                    self.ball_node.resetPhysics()
                except Exception:
                    pass
                self.last_kick_time[striker_rid] = t  # start cooldown
                return

            # Apply a soft velocity assist and cap current speed to keep it natural
            v = self.ball_node.getVelocity()
            curr_vx, curr_vz = float(v[0]), float(v[2])
            curr_speed = math.hypot(curr_vx, curr_vz)
            # Soft kick speed target
            target = float(self.kick_speed)
            # Blend: don't instantly jump to target if ball already moving fast
            if curr_speed < target:
                add = (target - curr_speed)
            else:
                add = 0.0

            new_vx = curr_vx + float(dir_x) * add
            new_vz = curr_vz + float(dir_z) * add
            # Absolute cap
            cap = float(self.kick_speed_cap)
            speed2 = math.hypot(new_vx, new_vz)
            if speed2 > cap and speed2 > 1e-6:
                new_vx = new_vx / speed2 * cap
                new_vz = new_vz / speed2 * cap

            self.ball_node.setVelocity([new_vx, 0.0, new_vz, 0.0, 0.0, 0.0])

            self.last_kick_time[striker_rid] = t
            self.ball_owner = striker_rid
            self.owner_until = t + self.owner_hold

    def _is_fallen(self, rot):
        """Heuristic: upright NAO rotates mostly around Y axis; fallen has X/Z axis component."""
        ax, ay, az, angle = rot
        if abs(ay) < 0.65 and (abs(ax) > 0.25 or abs(az) > 0.25):
            return True
        if abs(angle) > 1.2 and (abs(ax) > 0.2 or abs(az) > 0.2):
            return True
        return False

    def _recover_fallen(self, t):
        """
        Recovery is handled by each robot's controller (StandUp motion).
        We avoid supervisor teleport-style recovery because it looks glitchy.
        """
        return

    def _broadcast_customdata(self):
        t = float(self.getTime())
        ball = self.xz(self.ball_t.getSFVec3f())
        robot_states = []
        world = {
            "ball": ball,
            "robots": {},
            "score": self.score,
            "phase": self.phase,
            "goal_x": self.goal_x,
            "t": t,
            "keep_out": self.keep_out,
            "ball_owner": None,
            "owner_until": 0.0,
            "roles": {},
            "targets": {}
            ,"half": int(self.half)
            ,"time_in_half": float(max(0.0, t - float(self.half_start_time)))
            ,"half_duration": float(self.half_duration)
        }
        for rid, r in self.robots.items():
            node = r["node"]
            keys = self._names_for(rid, node)
            pos = self.xz(r["translation"].getSFVec3f())
            facing = self.yaw_from_rotation(r["rotation"].getSFRotation())
            for k in keys:
                world["robots"][k] = {"pos": pos, "facing": facing}
            robot_states.append({
                "rid": rid,
                "team_id": r["team_id"],
                "player_id": r["player_id"],
                "pos": pos,
                "facing": facing,
                "keys": keys
            })
        roles, targets = self._assign_roles(t, ball, robot_states)

        # After striker selection, try an assisted kick
        if self.phase == "PLAY":
            self._try_supervisor_kick(t, ball, robot_states)
        world["roles"] = roles
        world["targets"] = targets
        world["ball_owner"] = self.ball_owner
        world["owner_until"] = float(self.owner_until)
        payload = json.dumps(world, separators=(",", ":"))
        for rid, r in self.robots.items():
            r["customData"].setSFString(payload)

    def run(self):
        while self.step(self.ts) != -1:
            # Keep the match flowing: recover robots that stay fallen.
            self._recover_fallen(float(self.getTime()))

            if self.kickoff_timer > 0:
                self.kickoff_timer -= self.ts / 1000.0
                if self.kickoff_timer <= 0:
                    self.kickoff_timer = 0.0
                    self.phase = "PLAY"
                    self.half_start_time = self.getTime()

            # Match clock state machine
            if self.phase == "PLAY":
                t = float(self.getTime())
                if (t - float(self.half_start_time)) >= self.half_duration:
                    if self.half == 1:
                        self.phase = "HALF_TIME"
                        self.break_start_time = t
                    else:
                        self.phase = "FINISHED"

            if self.phase == "HALF_TIME":
                t = float(self.getTime())
                if self.break_start_time is None:
                    self.break_start_time = t
                if (t - float(self.break_start_time)) >= self.break_duration:
                    self.half = 2
                    self.break_start_time = None
                    self._reset_positions(kickoff=True)
                    # kickoff will transition to PLAY automatically

            if self.phase == "PLAY":
                self._check_goal_or_out()
            self._broadcast_customdata()

robot = SoccerSupervisor()
robot.run()
