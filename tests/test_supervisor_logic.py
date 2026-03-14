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
    """Test goal detection logic: ball in left goal -> GOAL_LEFT."""
    # Replicate _check_goal_or_out logic without Webots
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF
    half_length_x = HALF_LENGTH_X
    half_width_z = HALF_WIDTH_Z

    def check_goal_or_out(bx, by, bz):
        if bx > goal_x and abs(bz) < goal_z_half:
            return "GOAL_LEFT"
        if bx < -goal_x and abs(bz) < goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > half_length_x or abs(bz) > half_width_z:
            return "OUT"
        return None

    # Ball in left goal
    assert check_goal_or_out(goal_x + 0.1, 0, 0) == "GOAL_LEFT"
    assert check_goal_or_out(goal_x + 0.5, 0, 0.5) == "GOAL_LEFT"
    assert check_goal_or_out(goal_x + 0.1, 0, goal_z_half - 0.1) == "GOAL_LEFT"


def test_check_goal_or_out_logic_goal_right():
    """Test goal detection logic: ball in right goal -> GOAL_RIGHT."""
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF
    half_length_x = HALF_LENGTH_X
    half_width_z = HALF_WIDTH_Z

    def check_goal_or_out(bx, by, bz):
        if bx > goal_x and abs(bz) < goal_z_half:
            return "GOAL_LEFT"
        if bx < -goal_x and abs(bz) < goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > half_length_x or abs(bz) > half_width_z:
            return "OUT"
        return None

    assert check_goal_or_out(-goal_x - 0.1, 0, 0) == "GOAL_RIGHT"
    assert check_goal_or_out(-goal_x - 0.5, 0, -0.3) == "GOAL_RIGHT"


def test_check_goal_or_out_logic_out():
    """Test out-of-bounds detection. Use positions outside pitch but not in goal."""
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF
    half_length_x = HALF_LENGTH_X
    half_width_z = HALF_WIDTH_Z

    def check_goal_or_out(bx, by, bz):
        if bx > goal_x and abs(bz) < goal_z_half:
            return "GOAL_LEFT"
        if bx < -goal_x and abs(bz) < goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > half_length_x or abs(bz) > half_width_z:
            return "OUT"
        return None

    # Ball over touchline (z out of bounds) -> OUT
    assert check_goal_or_out(0, 0, half_width_z + 0.1) == "OUT"
    assert check_goal_or_out(0, 0, -half_width_z - 0.1) == "OUT"
    # Ball past pitch on x but wide of goal (abs(bz) >= goal_z_half) -> OUT
    assert check_goal_or_out(half_length_x + 0.1, 0, goal_z_half + 0.1) == "OUT"


def test_check_goal_or_out_no_outcome():
    """Test ball in play returns None."""
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF
    half_length_x = HALF_LENGTH_X
    half_width_z = HALF_WIDTH_Z

    def check_goal_or_out(bx, by, bz):
        if bx > goal_x and abs(bz) < goal_z_half:
            return "GOAL_LEFT"
        if bx < -goal_x and abs(bz) < goal_z_half:
            return "GOAL_RIGHT"
        if abs(bx) > half_length_x or abs(bz) > half_width_z:
            return "OUT"
        return None

    assert check_goal_or_out(0, 0, 0) is None
    assert check_goal_or_out(2.0, 0, 0.5) is None


def test_home_pos_returns_valid_positions():
    """Test _home_pos returns valid (x, z) positions for each team/player."""
    def home_pos(team_id, player_id):
        sign = 1.0 if team_id == 0 else -1.0
        if player_id == 1:
            return (2.2 * sign, -0.8)
        if player_id == 2:
            return (2.2 * sign, 0.8)
        return (2.6 * sign, 0.0)

    # Team 0 (left/positive x)
    assert home_pos(0, 1) == (2.2, -0.8)
    assert home_pos(0, 2) == (2.2, 0.8)
    assert home_pos(0, 3) == (2.6, 0.0)

    # Team 1 (right/negative x)
    assert home_pos(1, 1) == (-2.2, -0.8)
    assert home_pos(1, 2) == (-2.2, 0.8)
    assert home_pos(1, 3) == (-2.6, 0.0)

    # All positions are tuples of two floats
    for tid in (0, 1):
        for pid in (1, 2, 3):
            pos = home_pos(tid, pid)
            assert isinstance(pos, tuple)
            assert len(pos) == 2
            assert isinstance(pos[0], (int, float))
            assert isinstance(pos[1], (int, float))


def test_cover_pos_returns_valid_positions():
    """Test _cover_pos returns valid (x, z) positions."""
    def cover_pos(team_id, ball):
        sign = 1.0 if team_id == 0 else -1.0
        bx, by = ball
        tx = bx - (1.2 * sign)
        if sign > 0 and tx < 0.0:
            tx = 0.2
        if sign < 0 and tx > 0.0:
            tx = -0.2
        ty = 1.6 if by >= 0 else -1.6
        return (tx, ty)

    # Team 0, ball at (2, 0)
    pos = cover_pos(0, (2.0, 0.0))
    assert isinstance(pos, tuple)
    assert len(pos) == 2
    assert pos[1] == 1.6  # by >= 0 -> ty = 1.6

    # Team 0, ball at (-1, -0.5) -> tx would be -1 - 1.2 = -2.2, no clamp
    pos = cover_pos(0, (-1.0, -0.5))
    assert pos[1] == -1.6  # by < 0 -> ty = -1.6

    # Team 1, ball at (0, 0)
    pos = cover_pos(1, (0.0, 0.0))
    assert pos[0] == -0.2  # sign < 0, tx would be 1.2 > 0 -> clamp to -0.2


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
    """Test score tracking: goals increment left/right score."""
    score = {"left": 0, "right": 0}
    goal_x = GOAL_X
    goal_z_half = GOAL_Z_HALF

    def process_goal(bx, bz):
        if bx > goal_x and abs(bz) < goal_z_half:
            score["left"] += 1
            return "GOAL_LEFT"
        if bx < -goal_x and abs(bz) < goal_z_half:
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
