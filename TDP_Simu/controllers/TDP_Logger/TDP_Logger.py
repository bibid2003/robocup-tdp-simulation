import os
import sys
_CONTROLLERS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _CONTROLLERS_DIR not in sys.path:
    sys.path.insert(0, _CONTROLLERS_DIR)
from common.constants import (GOAL_X, GOAL_Z_HALF, HALF_LENGTH_X, HALF_WIDTH_Z,
                               EPISODE_START_DELAY)
from controller import Supervisor
import json
import math
from datetime import datetime
import zlib

APPROACH_THRESHOLD = 0.5
STRIKER_APPROACH_WINDOW = 4.0
AGGRESSION_NEAR_BALL_DIST = 0.6


def _repo_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


class LoggerSupervisor(Supervisor):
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

        # Pitch constants (match supervisor)
        self.goal_x = GOAL_X
        self.goal_z_half = GOAL_Z_HALF
        self.half_length_x = HALF_LENGTH_X
        self.half_width_z = HALF_WIDTH_Z

        # Scenario config
        self._scenario_metadata = self._load_scenario_config()

        # Logging
        self.log_path = os.path.join(_repo_root(), "game_stats.log")
        self._prepare_log_file(self.log_path)
        self.aggression_log_path = os.path.join(_repo_root(), "aggression_stats.log")
        self._prepare_log_file(self.aggression_log_path)
        self.episode_id = 0
        self.episode_start_time = None
        self.in_episode = False
        self.last_end_time = -1e9
        self.start_delay = EPISODE_START_DELAY
        self.max_episodes = 100
        self.completed_episodes = 0
        self.episode_timeout = 600.0  # 10 min max per episode

        # Behavior evaluation tracking per episode
        self._approach_time_striker = -1.0
        self._approach_time_defender = -1.0
        self._approach_time_gk = -1.0

        # Aggression metrics (per-episode accumulators)
        self._striker_prev_pos = None
        self._striker_dist_sum = 0.0
        self._striker_speed_samples = 0
        self._time_near_ball = 0.0
        self._time_attacking_half = 0.0

    def _load_scenario_config(self):
        """Load scenario_config.json and return metadata for matching. Returns list of scenario dicts."""
        cfg_path = os.path.join(_repo_root(), "scenario_config.json")
        try:
            with open(cfg_path, "r") as f:
                data = json.load(f)
            return data.get("scenarios", [])
        except Exception:
            return []

    def _match_scenario_metadata(self, team_size, formation_id_hint=0):
        """Find best-matching scenario from config. Returns (scenario_id, formation_id, team_size, seed)."""
        if not self._scenario_metadata:
            return ("logger_run", 0, team_size, 0)
        for sc in self._scenario_metadata:
            if sc.get("team_size") == team_size:
                return (
                    sc.get("scenario_id", "unknown"),
                    int(sc.get("formation_id", 0)),
                    int(sc.get("team_size", team_size)),
                    int(sc.get("seed", 0)),
                )
        sc = self._scenario_metadata[0]
        return (
            sc.get("scenario_id", "logger_run"),
            int(sc.get("formation_id", 0)),
            int(sc.get("team_size", 1)),
            int(sc.get("seed", 0)),
        )

    @staticmethod
    def _prepare_log_file(log_path):
        """Rotate existing log file automatically before writing a new run."""
        if not os.path.isfile(log_path):
            return
        try:
            if os.path.getsize(log_path) <= 0:
                return
        except Exception:
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base, ext = os.path.splitext(log_path)
        rotated = f"{base}_{ts}{ext}"
        try:
            os.replace(log_path, rotated)
        except Exception:
            pass

    @staticmethod
    def xz(vec3):
        """Extract 2D field position from Webots vec3 (Z-up: X=along, Y=across, Z=up)."""
        x, y, z = vec3
        return [float(x), float(y)]

    @staticmethod
    def d2(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _ball_pos(self):
        return self.xz(self.ball_t.getSFVec3f())

    def _team_positions(self, team_id):
        out = []
        for r in self.robots.values():
            if r["team_id"] != team_id:
                continue
            if r["player_id"] == 0:
                continue
            out.append(self.xz(r["translation"].getSFVec3f()))
        return out

    def _goalkeeper_position(self, team_id):
        """Return (x,z) of goalkeeper for team_id, or None if not found."""
        for r in self.robots.values():
            if r["team_id"] == team_id and r["player_id"] == 0:
                return self.xz(r["translation"].getSFVec3f())
        return None

    def _nearest_to_ball(self, players, ball):
        if not players:
            return None
        dlist = [(self.d2(p, ball), p) for p in players]
        dlist.sort(key=lambda x: x[0])
        return dlist[0][1]

    def _nearest_distance(self, origin, others):
        if not others:
            return 0.0
        return min(self.d2(origin, p) for p in others)

    def _update_approach_tracking(self, ball, elapsed):
        """Track first time striker, defender, goalkeeper get within APPROACH_THRESHOLD of ball."""
        team0 = self._team_positions(0)
        team1 = self._team_positions(1)
        gk_pos = self._goalkeeper_position(0)

        striker = self._nearest_to_ball(team0, ball) if team0 else None
        defender = self._nearest_to_ball(team1, ball) if team1 else None

        if striker is not None and self._approach_time_striker < 0:
            if self.d2(striker, ball) <= APPROACH_THRESHOLD:
                self._approach_time_striker = elapsed
        if defender is not None and self._approach_time_defender < 0:
            if self.d2(defender, ball) <= APPROACH_THRESHOLD:
                self._approach_time_defender = elapsed
        if gk_pos is not None and self._approach_time_gk < 0:
            if self.d2(gk_pos, ball) <= APPROACH_THRESHOLD:
                self._approach_time_gk = elapsed

    def _compute_features(self):
        ball = self._ball_pos()
        bx, bz = ball

        team0 = self._team_positions(0)
        team1 = self._team_positions(1)

        striker = self._nearest_to_ball(team0, ball) or ball
        defender = self._nearest_to_ball(team1, ball) or ball

        tm_others = [p for p in team0 if p != striker]
        nearest_tm = self._nearest_distance(striker, tm_others)
        nearest_op = self._nearest_distance(striker, team1)

        angle_goal = math.atan2(0.0 - bz, self.goal_x - bx)

        if team0:
            xs = [p[0] for p in team0]
            zs = [p[1] for p in team0]
            formation_w = max(xs) - min(xs)
            formation_h = max(zs) - min(zs)
        else:
            formation_w = 0.0
            formation_h = 0.0

        team_size = min(len(team0), len(team1))
        scenario_id, formation_id, team_size, seed = self._match_scenario_metadata(team_size)
        scenario_hash = zlib.crc32(scenario_id.encode("utf-8")) & 0xFFFFFFFF

        return {
            "ball_x": bx,
            "ball_z": bz,
            "striker_x": striker[0],
            "striker_z": striker[1],
            "defender_x": defender[0],
            "defender_z": defender[1],
            "team_size": team_size,
            "formation_id": formation_id,
            "seed": seed,
            "nearest_tm": nearest_tm,
            "nearest_op": nearest_op,
            "angle_goal": angle_goal,
            "formation_w": formation_w,
            "formation_h": formation_h,
            "scenario_id": scenario_id,
            "scenario_hash": scenario_hash,
        }

    def _log_start(self):
        feats = self._compute_features()
        line = (
            f"EPISODE_START,{self.episode_id},"
            f"{feats['ball_x']:.4f},{feats['ball_z']:.4f},"
            f"{feats['striker_x']:.4f},{feats['striker_z']:.4f},"
            f"{feats['defender_x']:.4f},{feats['defender_z']:.4f},"
            f"{int(feats['team_size'])},{int(feats['formation_id'])},{int(feats['seed'])},"  # noqa: E501
            f"{feats['nearest_tm']:.4f},{feats['nearest_op']:.4f},"
            f"{feats['angle_goal']:.6f},{feats['formation_w']:.4f},{feats['formation_h']:.4f},"
            f"{int(feats['scenario_hash'])},{feats['scenario_id']}"
        )
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _log_end(self, outcome, elapsed):
        striker_approach_pass = 1 if (
            self._approach_time_striker >= 0 and
            self._approach_time_striker <= STRIKER_APPROACH_WINDOW
        ) else 0

        def _fmt(t):
            return f"{t:.4f}" if t >= 0 else "-1"

        at_striker = self._approach_time_striker
        at_defender = self._approach_time_defender
        at_gk = self._approach_time_gk
        line = (
            f"EPISODE_END,{self.episode_id},{outcome},{elapsed:.4f},"
            f"{striker_approach_pass},{_fmt(at_striker)},{_fmt(at_defender)},{_fmt(at_gk)}"
        )
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

        self._log_aggression_end(outcome, elapsed)

    def _check_outcome(self, ball):
        bx, bz = ball
        if bx > self.goal_x and abs(bz) < self.goal_z_half:
            return "GOAL_LEFT"
        if bx < -self.goal_x and abs(bz) < self.goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > self.half_length_x or abs(bz) > self.half_width_z:
            return "OUT"
        return None

    def _reset_aggression(self):
        self._striker_prev_pos = None
        self._striker_dist_sum = 0.0
        self._striker_speed_samples = 0
        self._time_near_ball = 0.0
        self._time_attacking_half = 0.0

    def _update_aggression(self, ball, dt):
        team0 = self._team_positions(0)
        striker = self._nearest_to_ball(team0, ball) if team0 else None
        if striker is None:
            return

        if self._striker_prev_pos is not None:
            self._striker_dist_sum += self.d2(striker, self._striker_prev_pos)
            self._striker_speed_samples += 1
        self._striker_prev_pos = striker

        if self.d2(striker, ball) <= AGGRESSION_NEAR_BALL_DIST:
            self._time_near_ball += dt

        if ball[0] > 0.0:
            self._time_attacking_half += dt

    def _log_aggression_end(self, outcome, elapsed):
        avg_speed = 0.0
        if self._striker_speed_samples > 0:
            avg_speed = self._striker_dist_sum / (self._striker_speed_samples * (self.ts / 1000.0))
        line = (
            f"EPISODE_AGGRESSION,{self.episode_id},{outcome},{elapsed:.4f},"
            f"{avg_speed:.4f},{self._time_near_ball:.4f},{self._time_attacking_half:.4f},"
            f"{self._approach_time_striker:.4f}"
        )
        try:
            with open(self.aggression_log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def run(self):
        while self.step(self.ts) != -1:
            if self.completed_episodes >= self.max_episodes:
                print(f"[LOGGER] Stopping: {self.completed_episodes} episodes completed")
                try:
                    self.simulationSetMode(self.SIMULATION_MODE_PAUSE)
                except Exception:
                    pass
                break

            now = float(self.getTime())
            ball = self._ball_pos()
            outcome = self._check_outcome(ball)

            if self.in_episode:
                elapsed = now - float(self.episode_start_time)

                # Episode timeout check
                if elapsed >= self.episode_timeout:
                    print(f"[LOGGER] Episode {self.episode_id} TIMEOUT after {elapsed:.1f}s")
                    self._log_end("TIMEOUT", elapsed)
                    self.in_episode = False
                    self.last_end_time = now
                    self._approach_time_striker = -1.0
                    self._approach_time_defender = -1.0
                    self._approach_time_gk = -1.0
                    self._reset_aggression()
                    self.completed_episodes += 1
                elif outcome is not None:
                    self._update_approach_tracking(ball, elapsed)
                    self._update_aggression(ball, self.ts / 1000.0)
                    self._log_end(outcome, elapsed)
                    self.in_episode = False
                    self.last_end_time = now
                    self._approach_time_striker = -1.0
                    self._approach_time_defender = -1.0
                    self._approach_time_gk = -1.0
                    self._reset_aggression()
                    self.completed_episodes += 1
                else:
                    self._update_approach_tracking(ball, elapsed)
                    self._update_aggression(ball, self.ts / 1000.0)
            else:
                if (now - self.last_end_time) >= self.start_delay:
                    self.episode_id += 1
                    self.episode_start_time = now
                    self._approach_time_striker = -1.0
                    self._approach_time_defender = -1.0
                    self._approach_time_gk = -1.0
                    self._reset_aggression()
                    self._log_start()
                    self.in_episode = True
                    print(f"[LOGGER] Episode {self.episode_id} started "
                          f"({self.completed_episodes}/{self.max_episodes} done)")


robot = LoggerSupervisor()
robot.run()
