from controller import Supervisor
import json
import math
import os
from datetime import datetime
import zlib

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
        self.goal_x = 6.6
        self.goal_z_half = 1.0
        self.half_length_x = 7.0
        self.half_width_z = 5.0

        # Logging
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        self.log_path = os.path.join(repo_root, "game_stats.log")
        self._prepare_log_file(self.log_path)
        self.episode_id = 0
        self.episode_start_time = None
        self.in_episode = False
        self.last_end_time = -1e9
        self.start_delay = 0.5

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
        x, _, z = vec3
        return [float(x), float(z)]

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
        formation_id = 0
        seed = 0
        scenario_id = "logger_run"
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

    def _log_end(self, outcome, elapsed):
        line = f"EPISODE_END,{self.episode_id},{outcome},{elapsed:.4f}"
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _check_outcome(self, ball):
        bx, bz = ball
        if bx > self.goal_x and abs(bz) < self.goal_z_half:
            return "GOAL_LEFT"
        if bx < -self.goal_x and abs(bz) < self.goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > self.half_length_x or abs(bz) > self.half_width_z:
            return "OUT"
        return None

    def run(self):
        while self.step(self.ts) != -1:
            now = float(self.getTime())
            ball = self._ball_pos()
            outcome = self._check_outcome(ball)

            if self.in_episode:
                if outcome is not None:
                    elapsed = now - float(self.episode_start_time)
                    self._log_end(outcome, elapsed)
                    self.in_episode = False
                    self.last_end_time = now
            else:
                if (now - self.last_end_time) >= self.start_delay:
                    self.episode_id += 1
                    self.episode_start_time = now
                    self._log_start()
                    self.in_episode = True


robot = LoggerSupervisor()
robot.run()
