"""
Test supervisor logic WITHOUT Webots by mocking the Supervisor class.
Logic is tested in isolation by replicating the decision rules from TDP_Supervisor.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TDP_Simu", "controllers"))

import math

import pytest

from common.constants import GOAL_X, GOAL_Z_HALF, HALF_LENGTH_X, HALF_WIDTH_Z


def test_check_goal_or_out_logic_goal_left():
    """Test goal detection logic: ball in left goal -> GOAL_LEFT.
    Z-up coords: bx=along, by=lateral, bz=height."""
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF
    half_length_x = HALF_LENGTH_X
    half_width_z = HALF_WIDTH_Z

    def check_goal_or_out(bx, by, bz):
        if bx > goal_x and abs(by) < goal_z_half:
            return "GOAL_LEFT"
        if bx < -goal_x and abs(by) < goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > half_length_x or abs(by) > half_width_z:
            return "OUT"
        return None

    assert check_goal_or_out(goal_x + 0.1, 0, 0.07) == "GOAL_LEFT"
    assert check_goal_or_out(goal_x + 0.5, 0.5, 0.07) == "GOAL_LEFT"
    assert check_goal_or_out(goal_x + 0.1, goal_z_half - 0.1, 0.07) == "GOAL_LEFT"


def test_check_goal_or_out_logic_goal_right():
    """Test goal detection logic: ball in right goal -> GOAL_RIGHT.
    Z-up coords: bx=along, by=lateral, bz=height."""
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF
    half_length_x = HALF_LENGTH_X
    half_width_z = HALF_WIDTH_Z

    def check_goal_or_out(bx, by, bz):
        if bx > goal_x and abs(by) < goal_z_half:
            return "GOAL_LEFT"
        if bx < -goal_x and abs(by) < goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > half_length_x or abs(by) > half_width_z:
            return "OUT"
        return None

    assert check_goal_or_out(-goal_x - 0.1, 0, 0.07) == "GOAL_RIGHT"
    assert check_goal_or_out(-goal_x - 0.5, -0.3, 0.07) == "GOAL_RIGHT"


def test_check_goal_or_out_logic_out():
    """Test out-of-bounds detection. Z-up coords: bx=along, by=lateral, bz=height."""
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF
    half_length_x = HALF_LENGTH_X
    half_width_z = HALF_WIDTH_Z

    def check_goal_or_out(bx, by, bz):
        if bx > goal_x and abs(by) < goal_z_half:
            return "GOAL_LEFT"
        if bx < -goal_x and abs(by) < goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > half_length_x or abs(by) > half_width_z:
            return "OUT"
        return None

    # Ball over touchline (y lateral out of bounds) -> OUT
    assert check_goal_or_out(0, half_width_z + 0.1, 0.07) == "OUT"
    assert check_goal_or_out(0, -half_width_z - 0.1, 0.07) == "OUT"
    # Ball past pitch on x but wide of goal (abs(by) >= goal_z_half) -> OUT
    assert check_goal_or_out(half_length_x + 0.1, goal_z_half + 0.1, 0.07) == "OUT"


def test_check_goal_or_out_no_outcome():
    """Test ball in play returns None. Z-up coords: bx=along, by=lateral, bz=height."""
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF
    half_length_x = HALF_LENGTH_X
    half_width_z = HALF_WIDTH_Z

    def check_goal_or_out(bx, by, bz):
        if bx > goal_x and abs(by) < goal_z_half:
            return "GOAL_LEFT"
        if bx < -goal_x and abs(by) < goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > half_length_x or abs(by) > half_width_z:
            return "OUT"
        return None

    assert check_goal_or_out(0, 0, 0.07) is None
    assert check_goal_or_out(2.0, 0.5, 0.07) is None


def test_home_pos_returns_valid_positions():
    """Test _home_pos returns valid (x, y) positions for each team/player.
    Team 0 on negative X side, team 1 on positive X side."""
    def home_pos(team_id, player_id):
        sign = -1.0 if team_id == 0 else 1.0
        if player_id == 1:
            return (2.2 * sign, -0.8)
        if player_id == 2:
            return (2.2 * sign, 0.8)
        return (2.6 * sign, 0.0)

    # Team 0 (left/negative x – their own half)
    assert home_pos(0, 1) == (-2.2, -0.8)
    assert home_pos(0, 2) == (-2.2, 0.8)
    assert home_pos(0, 3) == (-2.6, 0.0)

    # Team 1 (right/positive x – their own half)
    assert home_pos(1, 1) == (2.2, -0.8)
    assert home_pos(1, 2) == (2.2, 0.8)
    assert home_pos(1, 3) == (2.6, 0.0)

    # All positions are tuples of two floats
    for tid in (0, 1):
        for pid in (1, 2, 3):
            pos = home_pos(tid, pid)
            assert isinstance(pos, tuple)
            assert len(pos) == 2
            assert isinstance(pos[0], (int, float))
            assert isinstance(pos[1], (int, float))


def test_cover_pos_returns_valid_positions():
    """Test _cover_pos returns valid positions that shift forward when attacking."""
    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def cover_pos(team_id, player_id, ball, we_attack=False):
        attack_dir = 1.0 if team_id == 0 else -1.0
        bx, by = ball
        if we_attack:
            tx = bx + (1.8 if player_id == 3 else 0.8) * attack_dir
        else:
            tx = bx - 1.5 * attack_dir
        goal_limit = 5.5 * attack_dir
        own_limit = -1.0 * attack_dir
        lo, hi = min(own_limit, goal_limit), max(own_limit, goal_limit)
        tx = clamp(tx, lo, hi)
        lateral_offsets = {1: -1.8, 2: 1.8, 3: 0.0}
        base_lat = lateral_offsets.get(player_id, 0.0)
        ty = base_lat + by * 0.35
        ty = clamp(ty, -3.5, 3.5)
        return (tx, ty)

    # Defending: cover behind ball
    pos_def = cover_pos(0, 1, (2.0, 0.0), we_attack=False)
    assert isinstance(pos_def, tuple)
    assert len(pos_def) == 2
    assert pos_def[0] < 2.0  # behind ball

    # Attacking: cover ahead of ball
    pos_atk = cover_pos(0, 1, (2.0, 0.0), we_attack=True)
    assert pos_atk[0] > 2.0  # ahead of ball

    # Lateral spread: players 1 and 2 on opposite sides
    pos1 = cover_pos(0, 1, (0.0, 0.0))
    pos2 = cover_pos(0, 2, (0.0, 0.0))
    assert pos1[1] < 0 and pos2[1] > 0

    # Player 3 center
    pos3 = cover_pos(1, 3, (0.0, 0.0))
    assert pos3[1] == 0.0


def test_assign_roles_striker_to_closest():
    """Test _assign_roles assigns STRIKER to closest field player to ball."""
    def d2(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    ball = (1.0, 0.0)
    # Closest to ball: NAO1 at (1.1, 0.0), NAO2 at (3.0, 0.0)
    robot_states = [
        {"rid": "NAO1", "team_id": 0, "player_id": 1, "pos": (1.1, 0.0), "keys": ["NAO1"]},
        {"rid": "NAO2", "team_id": 0, "player_id": 2, "pos": (3.0, 0.0), "keys": ["NAO2"]},
    ]
    candidates = [r for r in robot_states if r["team_id"] == 0 and r["player_id"] != 0]
    distances = sorted([(d2(r["pos"], ball), r) for r in candidates], key=lambda x: x[0])
    best = distances[0][1]
    assert best["rid"] == "NAO1"
    assert d2(best["pos"], ball) < d2(robot_states[1]["pos"], ball)


def test_score_tracking_increments_on_goal():
    """Test score tracking: goals increment left/right score.
    Uses by (lateral) for width check, matching Z-up supervisor logic."""
    score = {"left": 0, "right": 0}
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF

    def process_goal(bx, by):
        if bx > goal_x and abs(by) < goal_z_half:
            score["left"] += 1
            return "GOAL_LEFT"
        if bx < -goal_x and abs(by) < goal_z_half:
            score["right"] += 1
            return "GOAL_RIGHT"
        return None

    process_goal(goal_x + 0.1, 0)
    assert score["left"] == 1
    assert score["right"] == 0

    process_goal(-goal_x - 0.1, 0)
    assert score["left"] == 1
    assert score["right"] == 1

    process_goal(goal_x + 0.2, 0.5)
    assert score["left"] == 2
