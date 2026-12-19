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
                               EPISODE_START_DELAY,
                               FALLEN_HEIGHT_THRESHOLD, FALLEN_RECOVERY_TIMEOUT)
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
        self.data_collection_mode = True  # Forced on for 4v4 center session
        self.scenarios = []
        self.scenario_idx = 0
        self.current_scenario = None

        # Episode tracking (active in data-collection mode)
        self.episode_id = 0
        self.episode_start_time = None
        self.in_episode = False
        self.last_end_time = -1e9
        self.log_path = os.path.join(_repo_root(), "game_stats.log")
        self.max_episodes = 100  # Auto-stop after 100 episodes
        self.completed_episodes = 0
        self.stop_requested = False

        # Episode timeout: if an episode runs longer than this, force-end it
        self.episode_timeout = 600.0  # 600 seconds = 10 minutes max

        # Periodic physics reset: every N episodes, reset all robot physics
        self.physics_reset_interval = 10  # Reset every 10 episodes

        # ── Live aggression tracking ────────────────────────────────
        self._aggr_prev_striker_dist = None   # previous striker-to-ball distance
        self._aggr_approach_sum = 0.0         # cumulative approach distance (closer)
        self._aggr_kick_count = 0             # supervisor kick count this episode
        self._aggr_fwd_push_sum = 0.0         # sum of team-0 avg-x each step
        self._aggr_fwd_push_n = 0             # step count for push avg
        self._aggr_close_engage = 0           # steps where any robot < 0.5m from opponent
        self._aggr_possession_steps = 0       # steps where ball_owner is set
        self._aggr_steps = 0                  # total steps in episode

        if self.data_collection_mode:
            self._load_scenarios()
            self._prepare_log_file()
            if self.scenarios:
                self._apply_scenario(self.scenarios[0])
                print(f"[SUPERVISOR] Auto-run: {self.max_episodes} episodes, "
                      f"timeout={self.episode_timeout}s, "
                      f"physics reset every {self.physics_reset_interval} episodes")

        self.fall_start = {rid: None for rid in self.robots}

        self._reset_positions(kickoff=True)

    # ── helpers ─────────────────────────────────────────────────────

    @staticmethod
    def xz(vec3):
        """Extract 2D field position from Webots vec3 (Z-up: X=along, Y=across, Z=up)."""
        x, y, z = vec3
        return [float(x), float(y)]

    @staticmethod
    def _read_max_episodes():
        raw = os.environ.get("MAX_EPISODES", "").strip()
        if not raw:
            return None
        try:
            value = int(raw)
        except ValueError:
            return None
        return value if value > 0 else None

    def _request_stop(self, reason):
        if self.stop_requested:
            return
        self.stop_requested = True
        print(f"[SUPERVISOR] Stopping simulation: {reason}")
        try:
            self.simulationSetMode(self.SIMULATION_MODE_PAUSE)
        except Exception:
            try:
                self.simulationQuit(0)
            except Exception:
                pass

    @staticmethod
    def yaw_from_rotation(rot):
        """Extract yaw from Webots axis-angle using Rodrigues' rotation of [1,0,0]."""
        ax, ay, az, angle = rot
        c = math.cos(angle)
        s = math.sin(angle)
        t = 1.0 - c
        fx = c + ax * ax * t
        fy = ax * ay * t + az * s
        return math.atan2(fy, fx)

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

        # Environment-variable filters (Hardcoded for this session)
        filt_ts = "3"  # Force team_size = 3 (4v4)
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
            t = cfg.get("t", [0, 0, ROBOT_Y])
            rot = cfg.get("rot", [0, 0, 1, 0])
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
                self.robots[rid]["translation"].setSFVec3f([20.0, 0.0, ROBOT_Y])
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
        # Compute aggression summary values
        steps = max(self._aggr_steps, 1)
        avg_fwd_push = self._aggr_fwd_push_sum / max(self._aggr_fwd_push_n, 1)
        possession_pct = self._aggr_possession_steps / steps
        close_engage_pct = self._aggr_close_engage / steps

        line = (
            f"EPISODE_END,{self.episode_id},{outcome},{elapsed:.4f},"
            f"{self._aggr_approach_sum:.4f},{self._aggr_kick_count},"
            f"{avg_fwd_push:.4f},{close_engage_pct:.4f},"
            f"{possession_pct:.4f}"
        )
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass
        self.completed_episodes += 1
        if self.max_episodes is not None and self.completed_episodes >= self.max_episodes:
            self._request_stop(f"MAX_EPISODES reached ({self.completed_episodes})")

    # ── position resets ─────────────────────────────────────────────

    def _reset_positions(self, kickoff=False):
        self.ball_t.setSFVec3f(list(self.init_ball))
        for rid, r in self.robots.items():
            init = self.init_robots[rid]
            r["translation"].setSFVec3f(list(init["t"]))
            r["rotation"].setSFRotation(list(init["rot"]))
            self.fall_start[rid] = None
        if kickoff:
            self.phase = "KICKOFF"
            self.kickoff_timer = KICKOFF_TIMER
            self.half_start_time = self.getTime()
            self.ball_owner = None
            self.owner_until = 0.0
            self.striker = {0: None, 1: None}
            self.last_switch = {0: self.getTime(), 1: self.getTime()}

    # ── goal / out detection ────────────────────────────────────────

    def _full_physics_reset(self):
        """Reset physics on all robots and ball to clear accumulated errors."""
        try:
            self.ball_node.resetPhysics()
        except Exception:
            pass
        for rid, r in self.robots.items():
            try:
                r["node"].resetPhysics()
            except Exception:
                pass
            self.fall_start[rid] = None

    def _check_goal_or_out(self):
        bx, by, bz = self.ball_t.getSFVec3f()
        # Z-up: bx=along field, by=lateral, bz=height
        outcome = None
        if bx > self.goal_x and abs(by) < self.goal_z_half:
            self.score["left"] += 1
            self.phase = "GOAL_LEFT"
            outcome = "GOAL_LEFT"
        elif bx < -self.goal_x and abs(by) < self.goal_z_half:
            self.score["right"] += 1
            self.phase = "GOAL_RIGHT"
            outcome = "GOAL_RIGHT"
        elif abs(bx) > self.half_length_x or abs(by) > self.half_width_z:
            self.phase = "OUT"
            outcome = "OUT"

        if outcome is not None:
            if self.data_collection_mode and self.in_episode:
                elapsed = float(self.getTime()) - float(self.episode_start_time)
                self._log_episode_end(outcome, elapsed)
                self.in_episode = False
                self.last_end_time = float(self.getTime())
                self._advance_scenario()
                # Periodic physics reset every N episodes
                if self.completed_episodes % self.physics_reset_interval == 0:
                    print(f"[SUPERVISOR] Physics reset after {self.completed_episodes} episodes")
                    self._full_physics_reset()
            self._reset_positions(kickoff=True)

    # ── fallen-robot recovery ────────────────────────────────────────

    def _recover_fallen_robots(self):
        """Reset any robot that has been on the ground too long.

        Checks each robot's Z-height.  If it stays below the fallen
        threshold for longer than the timeout, the supervisor stands the
        robot back up at its current XY with the team's default facing
        direction.  This guarantees recovery from back-falls and
        side-falls where StandUpFromFront cannot help.
        """
        now = float(self.getTime())
        for rid, r in self.robots.items():
            pos = r["translation"].getSFVec3f()
            height = float(pos[2])

            if height < FALLEN_HEIGHT_THRESHOLD:
                if self.fall_start[rid] is None:
                    self.fall_start[rid] = now
                elif (now - self.fall_start[rid]) >= FALLEN_RECOVERY_TIMEOUT:
                    team_id = r["team_id"]
                    facing_angle = math.pi if team_id == 1 else 0.0
                    r["translation"].setSFVec3f([float(pos[0]),
                                                 float(pos[1]),
                                                 float(ROBOT_Y)])
                    r["rotation"].setSFRotation([0.0, 0.0, 1.0, facing_angle])
                    try:
                        r["node"].resetPhysics()
                    except Exception:
                        pass
                    self.fall_start[rid] = None
            else:
                self.fall_start[rid] = None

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
        sign = -1.0 if team_id == 0 else 1.0
        if player_id == 1:
            return (2.2 * sign, -0.8)
        if player_id == 2:
            return (2.2 * sign, 0.8)
        return (2.6 * sign, 0.0)

    def _cover_pos(self, team_id, player_id, ball):
        attack_dir = 1.0 if team_id == 0 else -1.0
        bx, by = ball

        our_striker = self.striker.get(team_id)
        we_attack = (self.ball_owner is not None
                     and self.ball_owner == our_striker)

        if we_attack:
            if player_id == 3:
                tx = bx + 1.8 * attack_dir
            else:
                tx = bx + 0.8 * attack_dir
        else:
            tx = bx - 1.5 * attack_dir

        goal_limit = 5.5 * attack_dir
        own_limit = -1.0 * attack_dir
        lo, hi = min(own_limit, goal_limit), max(own_limit, goal_limit)
        tx = self.clamp(tx, lo, hi)

        lateral_offsets = {1: -1.8, 2: 1.8, 3: 0.0}
        base_lat = lateral_offsets.get(player_id, 0.0)
        ty = base_lat + by * 0.35
        ty = self.clamp(ty, -3.5, 3.5)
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
                    our_striker_rid = self.striker.get(team_id)
                    we_attack = (self.ball_owner is not None
                                 and self.ball_owner == our_striker_rid)
                    if we_attack:
                        ad = 1.0 if team_id == 0 else -1.0
                        hx, hy = self._home_pos(team_id, r["player_id"])
                        push_x = ball[0] - 2.0 * ad
                        mid_x = (hx + push_x) / 2.0
                        g_lim = 4.0 * ad
                        o_lim = -2.5 * ad
                        lo, hi = min(o_lim, g_lim), max(o_lim, g_lim)
                        mid_x = self.clamp(mid_x, lo, hi)
                        targets_for = (mid_x, hy)
                    else:
                        targets_for = self._home_pos(team_id, r["player_id"])
                    for k in r["keys"]:
                        targets[k] = targets_for
                else:
                    for k in r["keys"]:
                        roles[k] = "COVER"
                        targets[k] = self._cover_pos(team_id, r["player_id"], ball)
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
            if dist > 0.65 or dist < 0.15:
                continue
            facing = float(striker_state.get("facing", 0.0))
            forward = math.cos(facing) * dx + math.sin(facing) * dz
            lateral = -math.sin(facing) * dx + math.cos(facing) * dz
            if forward < 0.12:
                continue
            if abs(lateral) > 0.25:
                continue
            goal_x = self.goal_x if team_id == 0 else -self.goal_x
            ang_to_goal = math.atan2(0.0 - sz, goal_x - sx)
            rel = abs(self._norm_angle(ang_to_goal - facing))
            if rel > 1.2:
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
            # Z-up: [0]=X along, [1]=Y lateral, [2]=Z height
            sep_dx = bx3[0] - sx
            sep_dy = bx3[1] - sz
            sep_d = math.hypot(sep_dx, sep_dy)
            if sep_d < 0.26:
                if sep_d < 1e-6:
                    away_x, away_y = dir_x, dir_z
                else:
                    away_x, away_y = sep_dx / sep_d, sep_dy / sep_d
                nudged = [float(bx3[0] + away_x * 0.18),
                          float(bx3[1] + away_y * 0.18),
                          float(bx3[2])]
                self.ball_t.setSFVec3f(nudged)
                try:
                    self.ball_node.resetPhysics()
                except Exception:
                    pass
                self.last_kick_time[striker_rid] = t
                return
            v = self.ball_node.getVelocity()
            # Z-up: v[0]=vx along, v[1]=vy lateral, v[2]=vz up
            curr_vx, curr_vy = float(v[0]), float(v[1])
            curr_speed = math.hypot(curr_vx, curr_vy)
            target_spd = float(self.kick_speed)
            add = max(0.0, target_spd - curr_speed)
            new_vx = curr_vx + float(dir_x) * add
            new_vy = curr_vy + float(dir_z) * add
            cap = float(self.kick_speed_cap)
            speed2 = math.hypot(new_vx, new_vy)
            if speed2 > cap and speed2 > 1e-6:
                new_vx = new_vx / speed2 * cap
                new_vy = new_vy / speed2 * cap
            self.ball_node.setVelocity([new_vx, new_vy, 0.0, 0.0, 0.0, 0.0])
            self.last_kick_time[striker_rid] = t
            self.ball_owner = striker_rid
            self.owner_until = t + self.owner_hold
            if self.data_collection_mode and self.in_episode:
                self._aggr_kick_count += 1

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

    def _reset_aggression(self):
        """Reset all aggression accumulators for a new episode."""
        self._aggr_prev_striker_dist = None
        self._aggr_approach_sum = 0.0
        self._aggr_kick_count = 0
        self._aggr_fwd_push_sum = 0.0
        self._aggr_fwd_push_n = 0
        self._aggr_close_engage = 0
        self._aggr_possession_steps = 0
        self._aggr_steps = 0

    def _update_aggression_tracking(self):
        """Called every timestep while in_episode to accumulate aggression metrics."""
        if not self.in_episode:
            return
        self._aggr_steps += 1

        ball = self.xz(self.ball_t.getSFVec3f())
        team0, team1 = [], []
        for r in self.robots.values():
            if r["player_id"] == 0:
                continue
            pos = self.xz(r["translation"].getSFVec3f())
            if r["team_id"] == 0:
                team0.append(pos)
            else:
                team1.append(pos)

        # 1. Striker approach tracking
        if team0:
            striker = min(team0, key=lambda p: self.d2(p, ball))
            striker_dist = self.d2(striker, ball)
            if self._aggr_prev_striker_dist is not None:
                delta = self._aggr_prev_striker_dist - striker_dist
                if delta > 0:  # moving closer = aggressive
                    self._aggr_approach_sum += delta
            self._aggr_prev_striker_dist = striker_dist

        # 2. Forward push (avg X of team0, higher = more aggressive)
        if team0:
            avg_x = sum(p[0] for p in team0) / len(team0)
            self._aggr_fwd_push_sum += avg_x
            self._aggr_fwd_push_n += 1

        # 3. Close engagement (any team0 robot within 0.5m of any team1 robot)
        engaged = False
        for p0 in team0:
            for p1 in team1:
                if self.d2(p0, p1) < 0.5:
                    engaged = True
                    break
            if engaged:
                break
        if engaged:
            self._aggr_close_engage += 1

        # 4. Ball possession
        if self.ball_owner is not None:
            self._aggr_possession_steps += 1

    def _update_data_collection(self):
        if self.stop_requested:
            return
        now = float(self.getTime())

        # Check episode timeout (prevents stuck episodes)
        if self.in_episode:
            elapsed = now - float(self.episode_start_time)
            if elapsed >= self.episode_timeout:
                print(f"[SUPERVISOR] Episode {self.episode_id} TIMEOUT after {elapsed:.1f}s")
                self._log_episode_end("TIMEOUT", elapsed)
                self.in_episode = False
                self.last_end_time = now
                self._advance_scenario()
                if self.completed_episodes % self.physics_reset_interval == 0:
                    print(f"[SUPERVISOR] Physics reset after {self.completed_episodes} episodes")
                    self._full_physics_reset()
                self._reset_positions(kickoff=True)
            return

        if (now - self.last_end_time) >= EPISODE_START_DELAY and self.phase == "PLAY":
            self.episode_id += 1
            self.episode_start_time = now
            self._reset_aggression()
            self._log_episode_start()
            self.in_episode = True
            print(f"[SUPERVISOR] Episode {self.episode_id} started "
                  f"({self.completed_episodes}/{self.max_episodes} completed)")

    # ── main loop ───────────────────────────────────────────────────

    def run(self):
        while self.step(self.ts) != -1:
            if self.stop_requested:
                break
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

            self._recover_fallen_robots()

            if self.data_collection_mode:
                self._update_data_collection()
                self._update_aggression_tracking()

            self._broadcast_customdata()


robot = SoccerSupervisor()
robot.run()
