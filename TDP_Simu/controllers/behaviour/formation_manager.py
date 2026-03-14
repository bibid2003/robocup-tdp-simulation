"""
Formation Manager -- adjusts team formation dynamically based on game state.

Supports wide and compact formations with model-driven selection when
a tactical advisor model is available.
"""

import math
import os
import sys

_CONTROLLERS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _CONTROLLERS_DIR not in sys.path:
    sys.path.insert(0, _CONTROLLERS_DIR)

from common.constants import GOAL_X, PITCH_X_HALF, PITCH_Z_HALF


FORMATIONS = {
    0: {
        "name": "wide",
        "offsets": {
            1: (-2.2, -1.8),
            2: (-2.2, 1.8),
            3: (-0.5, 0.0),
        },
    },
    1: {
        "name": "compact",
        "offsets": {
            1: (-1.5, -0.6),
            2: (-1.5, 0.6),
            3: (-0.3, 0.0),
        },
    },
}


class FormationManager:

    def __init__(self, team_id, team_size=3):
        self.team_id = team_id
        self.team_size = team_size
        self.current_formation = 0
        self._sign = -1.0 if team_id == 0 else 1.0
        self._advisor = None
        self._advisor_loaded = False

    def _load_advisor(self):
        if self._advisor_loaded:
            return
        self._advisor_loaded = True
        try:
            from behaviour.tactical_advisor import evaluate_position
            self._advisor = evaluate_position
        except Exception:
            self._advisor = None

    def select_formation(self, ball, score_diff=0):
        """Choose formation based on game state.

        Heuristic:
        - Losing or ball in own half → compact (defensive)
        - Winning or ball in opponent half → wide (attacking)
        """
        bx = ball[0]
        in_own_half = (bx * self._sign) > 0

        if score_diff < 0 or in_own_half:
            self.current_formation = 1
        else:
            self.current_formation = 0

        # If advisor available, check if switching improves goal probability
        self._load_advisor()
        if self._advisor is not None:
            try:
                prob_current, _ = self._advisor(
                    ball, ball, (0, 0), formation_id=self.current_formation)
                alt = 1 - self.current_formation
                prob_alt, _ = self._advisor(
                    ball, ball, (0, 0), formation_id=alt)
                if prob_alt > prob_current + 0.05:
                    self.current_formation = alt
            except Exception:
                pass

        return self.current_formation

    def get_positions(self, ball, formation_id=None):
        """Return dict of player_id -> (x, y) home positions for field players.

        Positions are relative to the ball, clamped to the pitch.
        """
        fid = formation_id if formation_id is not None else self.current_formation
        form = FORMATIONS.get(fid, FORMATIONS[0])
        positions = {}
        bx, bz = ball

        for pid, (dx, dz) in form["offsets"].items():
            if pid > self.team_size:
                continue
            x = bx + dx * self._sign
            z = bz + dz
            x = max(-PITCH_X_HALF + 0.5, min(PITCH_X_HALF - 0.5, x))
            z = max(-PITCH_Z_HALF + 0.5, min(PITCH_Z_HALF - 0.5, z))
            positions[pid] = (x, z)

        return positions
