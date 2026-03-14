import os, sys
import json
import math
import zlib
from datetime import datetime

_CONTROLLERS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _CONTROLLERS_DIR not in sys.path:
    sys.path.insert(0, _CONTROLLERS_DIR)
from common.constants import (GOAL_X, GOAL_Z_HALF, HALF_LENGTH_X, HALF_WIDTH_Z,
                               HALF_DURATION, BREAK_DURATION, KICKOFF_TIMER,
                               KICK_COOLDOWN, KICK_SPEED, KICK_SPEED_CAP,
                               OWNER_RADIUS, OWNER_HOLD, KEEP_OUT,
                               SWITCH_MARGIN, MIN_HOLD, ROBOT_Y,
                               EPISODE_START_DELAY)
from controller import Supervisor


def _repo_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


class SoccerSupervisor(Supervisor):

    # ── initialisation ──────────────────────────────────────────────
    def __init__(self):
        super().__init__()
        self.ts = int(self.getBasicTimeStep())

        # Ball
        self.ball_node = self.getFromDef("BALL")
        if self.ball_node is None:
            raise RuntimeError("DEF BALL not found in world")
        self.ball_t = self.ball_node.getField("translation")

        # Robots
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
            rid: {"t": r["translation"].getSFVec3f(),
                  "rot": r["rotation"].getSFRotation()}
            for rid, r in self.robots.items()
        }

        # Score / phase
        self.score = {"left": 0, "right": 0}
        self.phase = "KICKOFF"
        self.kickoff_timer = KICKOFF_TIMER

        # Match clock
        self.half = 1
        self.half_duration = HALF_DURATION
        self.break_duration = BREAK_DURATION
        self.half_start_time = self.getTime()
        self.break_start_time = None

        # Pitch
        self.goal_x = GOAL_X
        self.goal_z_half = GOAL_Z_HALF
        self.half_length_x = HALF_LENGTH_X
        self.half_width_z = HALF_WIDTH_Z

        # Role assignment
        self.striker = {0: None, 1: None}
        self.last_switch = {0: 0.0, 1: 0.0}
        self.ball_owner = None
        self.owner_until = 0.0
        self.switch_margin = SWITCH_MARGIN
        self.min_hold = MIN_HOLD
        self.owner_radius = OWNER_RADIUS
        self.owner_hold = OWNER_HOLD
        self.keep_out = KEEP_OUT

        # Supervisor-assisted kick
        self.kick_cooldown = KICK_COOLDOWN
        self.last_kick_time = {rid: -1e9 for rid in self.robots}
        self.kick_speed = KICK_SPEED
        self.kick_speed_cap = KICK_SPEED_CAP

        # ── Data-collection mode ────────────────────────────────────
        self.data_collection_mode = os.environ.get("DATA_COLLECTION_MODE", "0") == "1"
        self.scenarios = []
        self.scenario_idx = 0
        self.current_scenario = None

        # Episode tracking (active in data-collection mode)
        self.episode_id = 0
        self.episode_start_time = None
        self.in_episode = False
        self.last_end_time = -1e9
        self.log_path = os.path.join(_repo_root(), "game_stats.log")

        if self.data_collection_mode:
            self._load_scenarios()
            self._prepare_log_file()
            if self.scenarios:
                self._apply_scenario(self.scenarios[0])

        self._reset_positions(kickoff=True)

    # ── helpers ─────────────────────────────────────────────────────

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
        return math.hypot(a[0] - b[0], a[1] - b[1])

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

    # ── scenario loading ────────────────────────────────────────────

    def _load_scenarios(self):
        cfg_path = os.path.join(_repo_root(), "scenario_config.json")
        if not os.path.isfile(cfg_path):
            print(f"[SUPERVISOR] scenario_config.json not found at {cfg_path}")
            return

        with open(cfg_path, "r") as f:
            data = json.load(f)

        scenarios = data.get("scenarios", [])

        # Environment-variable filters
        filt_ts = os.environ.get("SCENARIO_FILTER_TEAM_SIZES", "")
        filt_fi = os.environ.get("SCENARIO_FILTER_FORMATION_IDS", "")
        filt_id = os.environ.get("SCENARIO_FILTER_IDS", "")

        if filt_ts:
            allowed = {int(x.strip()) for x in filt_ts.split(",") if x.strip()}
            scenarios = [s for s in scenarios if s.get("team_size") in allowed]
        if filt_fi:
            allowed = {int(x.strip()) for x in filt_fi.split(",") if x.strip()}
            scenarios = [s for s in scenarios if s.get("formation_id") in allowed]
        if filt_id:
            substr = filt_id.strip()
            scenarios = [s for s in scenarios if substr in s.get("scenario_id", "")]

        self.scenarios = scenarios
        self.scenario_idx = 0
        print(f"[SUPERVISOR] Loaded {len(self.scenarios)} scenarios"
              f" (filters: ts={filt_ts!r} fi={filt_fi!r} id={filt_id!r})")

    def _apply_scenario(self, scenario):
        self.current_scenario = scenario
        ball = scenario.get("ball")
        if ball:
            self.ball_t.setSFVec3f([float(ball[0]), float(ball[1]), float(ball[2])])
            self.init_ball = self.ball_t.getSFVec3f()
            try:
                self.ball_node.resetPhysics()
            except Exception:
                pass

        robots_cfg = scenario.get("robots", {})
        active_rids = set()
        for rid, cfg in robots_cfg.items():
            if rid not in self.robots:
                continue
            active_rids.add(rid)
            r = self.robots[rid]
            t = cfg.get("t", [0, ROBOT_Y, 0])
            rot = cfg.get("rot", [0, 1, 0, 0])
            r["translation"].setSFVec3f([float(t[0]), float(t[1]), float(t[2])])
            r["rotation"].setSFRotation([float(rot[0]), float(rot[1]),
                                         float(rot[2]), float(rot[3])])
            try:
                r["node"].resetPhysics()
            except Exception:
                pass
            self.init_robots[rid] = {
                "t": r["translation"].getSFVec3f(),
                "rot": r["rotation"].getSFRotation()
            }

        # Bench unused robots far off-field
        for rid in self.robots:
            if rid not in active_rids:
                self.robots[rid]["translation"].setSFVec3f([20.0, ROBOT_Y, 0.0])
                try:
                    self.robots[rid]["node"].resetPhysics()
                except Exception:
                    pass

    def _advance_scenario(self):
        if not self.scenarios:
            return
        self.scenario_idx = (self.scenario_idx + 1) % len(self.scenarios)
        self._apply_scenario(self.scenarios[self.scenario_idx])

    # ── episode logging ─────────────────────────────────────────────

    def _prepare_log_file(self):
        if not os.path.isfile(self.log_path):
            return
        try:
            if os.path.getsize(self.log_path) <= 0:
                return
        except Exception:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base, ext = os.path.splitext(self.log_path)
        rotated = f"{base}_{ts}{ext}"
        try:
            os.replace(self.log_path, rotated)
        except Exception:
            pass

    def _compute_episode_features(self):
        ball = self.xz(self.ball_t.getSFVec3f())
        bx, bz = ball

        team0, team1 = [], []
        for r in self.robots.values():
            if r["player_id"] == 0:
                continue
            pos = self.xz(r["translation"].getSFVec3f())
            if r["team_id"] == 0:
                team0.append(pos)
            else:
                team1.append(pos)

        def nearest_to_ball(players):
            if not players:
                return ball
            return min(players, key=lambda p: self.d2(p, ball))

        striker = nearest_to_ball(team0)
        defender = nearest_to_ball(team1)

        tm_others = [p for p in team0 if p != striker]
        nearest_tm = min((self.d2(striker, p) for p in tm_others), default=0.0)
        nearest_op = min((self.d2(striker, p) for p in team1), default=0.0)
        angle_goal = math.atan2(0.0 - bz, self.goal_x - bx)

        if team0:
            xs = [p[0] for p in team0]
            zs = [p[1] for p in team0]
            formation_w = max(xs) - min(xs)
            formation_h = max(zs) - min(zs)
        else:
            formation_w = formation_h = 0.0

        sc = self.current_scenario or {}
        team_size = sc.get("team_size", min(len(team0), len(team1)))
        formation_id = sc.get("formation_id", 0)
        seed = sc.get("seed", 0)
        scenario_id = sc.get("scenario_id", "live_match")
        scenario_hash = zlib.crc32(scenario_id.encode("utf-8")) & 0xFFFFFFFF

        return {
            "ball_x": bx, "ball_z": bz,
            "striker_x": striker[0], "striker_z": striker[1],
            "defender_x": defender[0], "defender_z": defender[1],
            "team_size": team_size, "formation_id": formation_id,
            "seed": seed, "nearest_tm": nearest_tm, "nearest_op": nearest_op,
            "angle_goal": angle_goal,
            "formation_w": formation_w, "formation_h": formation_h,
            "scenario_hash": scenario_hash, "scenario_id": scenario_id,
        }

    def _log_episode_start(self):
        feats = self._compute_episode_features()
        line = (
            f"EPISODE_START,{self.episode_id},"
            f"{feats['ball_x']:.4f},{feats['ball_z']:.4f},"
            f"{feats['striker_x']:.4f},{feats['striker_z']:.4f},"
            f"{feats['defender_x']:.4f},{feats['defender_z']:.4f},"
            f"{int(feats['team_size'])},{int(feats['formation_id'])},{int(feats['seed'])},"
            f"{feats['nearest_tm']:.4f},{feats['nearest_op']:.4f},"
            f"{feats['angle_goal']:.6f},{feats['formation_w']:.4f},{feats['formation_h']:.4f},"
            f"{int(feats['scenario_hash'])},{feats['scenario_id']}"
        )
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _log_episode_end(self, outcome, elapsed):
        line = f"EPISODE_END,{self.episode_id},{outcome},{elapsed:.4f}"
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    # ── position resets ─────────────────────────────────────────────

    def _reset_positions(self, kickoff=False):
        self.ball_t.setSFVec3f(list(self.init_ball))
        for rid, r in self.robots.items():
            init = self.init_robots[rid]
            r["translation"].setSFVec3f(list(init["t"]))
            r["rotation"].setSFRotation(list(init["rot"]))
        if kickoff:
            self.phase = "KICKOFF"
            self.kickoff_timer = KICKOFF_TIMER
            self.half_start_time = self.getTime()
            self.ball_owner = None
            self.owner_until = 0.0
            self.striker = {0: None, 1: None}
            self.last_switch = {0: self.getTime(), 1: self.getTime()}

    # ── goal / out detection ────────────────────────────────────────

    def _check_goal_or_out(self):
        bx, by, bz = self.ball_t.getSFVec3f()
        outcome = None
        if bx > self.goal_x and abs(bz) < self.goal_z_half:
            self.score["left"] += 1
            self.phase = "GOAL_LEFT"
            outcome = "GOAL_LEFT"
        elif bx < -self.goal_x and abs(bz) < self.goal_z_half:
            self.score["right"] += 1
            self.phase = "GOAL_RIGHT"
            outcome = "GOAL_RIGHT"
        elif abs(bx) > self.half_length_x or abs(bz) > self.half_width_z:
            self.phase = "OUT"
            outcome = "OUT"

        if outcome is not None:
            if self.data_collection_mode and self.in_episode:
                elapsed = float(self.getTime()) - float(self.episode_start_time)
                self._log_episode_end(outcome, elapsed)
                self.in_episode = False
                self.last_end_time = float(self.getTime())
                self._advance_scenario()
            self._reset_positions(kickoff=True)

    # ── role assignment (unchanged logic) ───────────────────────────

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
            return (2.2 * sign, -0.8)
        if player_id == 2:
            return (2.2 * sign, 0.8)
        return (2.6 * sign, 0.0)

    def _cover_pos(self, team_id, ball):
        sign = 1.0 if team_id == 0 else -1.0
        bx, by = ball
        tx = bx - (1.2 * sign)
        if sign > 0 and tx < 0.0:
            tx = 0.2
        if sign < 0 and tx > 0.0:
            tx = -0.2
        ty = 1.6 if by >= 0 else -1.6
        return (tx, ty)

    def _select_striker(self, team_id, ball, robot_states, t):
        candidates = [r for r in robot_states
                      if r["team_id"] == team_id and r["player_id"] != 0]
        if not candidates:
            return None
        distances = sorted([(self.d2(r["pos"], ball), r) for r in candidates],
                           key=lambda x: x[0])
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
                homes = [(self.d2(r["pos"], self._home_pos(team_id, r["player_id"])), r)
                         for r in remaining]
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

    # ── supervisor-assisted kick (unchanged logic) ──────────────────

    def _try_supervisor_kick(self, t, ball, robot_states):
        for team_id in (0, 1):
            striker_rid = self.striker.get(team_id)
            if striker_rid is None:
                continue
            striker_state = next((r for r in robot_states if r["rid"] == striker_rid), None)
            if striker_state is None:
                continue
            last_k = float(self.last_kick_time.get(striker_rid, -1e9))
            if (t - last_k) < float(self.kick_cooldown):
                continue
            sx, sz = striker_state["pos"]
            bx, bz = ball
            dx = bx - sx
            dz = bz - sz
            dist = math.hypot(dx, dz)
            if dist > 0.55 or dist < 0.22:
                continue
            facing = float(striker_state.get("facing", 0.0))
            forward = math.cos(facing) * dx + math.sin(facing) * dz
            lateral = -math.sin(facing) * dx + math.cos(facing) * dz
            if forward < 0.18:
                continue
            if abs(lateral) > 0.15:
                continue
            goal_x = self.goal_x if team_id == 0 else -self.goal_x
            ang_to_goal = math.atan2(0.0 - sz, goal_x - sx)
            rel = abs(self._norm_angle(ang_to_goal - facing))
            if rel > 0.85:
                continue
            dir_x = math.cos(ang_to_goal)
            dir_z = math.sin(ang_to_goal)
            offz = self.clamp(bz - sz, -0.35, 0.35)
            dir_z += 0.20 * offz
            n = math.hypot(dir_x, dir_z)
            if n < 1e-6:
                continue
            dir_x /= n
            dir_z /= n
            bx3 = self.ball_t.getSFVec3f()
            curr_y = float(bx3[1])
            sep_dx = bx3[0] - sx
            sep_dz = bx3[2] - sz
            sep_d = math.hypot(sep_dx, sep_dz)
            if sep_d < 0.26:
                if sep_d < 1e-6:
                    away_x, away_z = dir_x, dir_z
                else:
                    away_x, away_z = sep_dx / sep_d, sep_dz / sep_d
                nudged = [float(bx3[0] + away_x * 0.18), curr_y,
                          float(bx3[2] + away_z * 0.18)]
                self.ball_t.setSFVec3f(nudged)
                try:
                    self.ball_node.resetPhysics()
                except Exception:
                    pass
                self.last_kick_time[striker_rid] = t
                return
            v = self.ball_node.getVelocity()
            curr_vx, curr_vz = float(v[0]), float(v[2])
            curr_speed = math.hypot(curr_vx, curr_vz)
            target_spd = float(self.kick_speed)
            add = max(0.0, target_spd - curr_speed)
            new_vx = curr_vx + float(dir_x) * add
            new_vz = curr_vz + float(dir_z) * add
            cap = float(self.kick_speed_cap)
            speed2 = math.hypot(new_vx, new_vz)
            if speed2 > cap and speed2 > 1e-6:
                new_vx = new_vx / speed2 * cap
                new_vz = new_vz / speed2 * cap
            self.ball_node.setVelocity([new_vx, 0.0, new_vz, 0.0, 0.0, 0.0])
            self.last_kick_time[striker_rid] = t
            self.ball_owner = striker_rid
            self.owner_until = t + self.owner_hold

    # ── broadcast ───────────────────────────────────────────────────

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
            "targets": {},
            "half": int(self.half),
            "time_in_half": float(max(0.0, t - float(self.half_start_time))),
            "half_duration": float(self.half_duration),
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
                "keys": keys,
            })
        roles, targets = self._assign_roles(t, ball, robot_states)
        if self.phase == "PLAY":
            self._try_supervisor_kick(t, ball, robot_states)
        world["roles"] = roles
        world["targets"] = targets
        world["ball_owner"] = self.ball_owner
        world["owner_until"] = float(self.owner_until)
        payload = json.dumps(world, separators=(",", ":"))
        for rid, r in self.robots.items():
            r["customData"].setSFString(payload)

    # ── data-collection episode management ──────────────────────────

    def _update_data_collection(self):
        now = float(self.getTime())
        if self.in_episode:
            return
        if (now - self.last_end_time) >= EPISODE_START_DELAY and self.phase == "PLAY":
            self.episode_id += 1
            self.episode_start_time = now
            self._log_episode_start()
            self.in_episode = True

    # ── main loop ───────────────────────────────────────────────────

    def run(self):
        while self.step(self.ts) != -1:
            if self.kickoff_timer > 0:
                self.kickoff_timer -= self.ts / 1000.0
                if self.kickoff_timer <= 0:
                    self.kickoff_timer = 0.0
                    self.phase = "PLAY"
                    self.half_start_time = self.getTime()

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

            if self.phase == "PLAY":
                self._check_goal_or_out()

            if self.data_collection_mode:
                self._update_data_collection()

            self._broadcast_customdata()


robot = SoccerSupervisor()
robot.run()
