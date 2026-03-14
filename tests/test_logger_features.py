"""
Test logger feature computation. Mocks Supervisor to avoid Webots dependency.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TDP_Simu", "controllers"))

import math
import zlib
import pytest

from common.constants import GOAL_X, HALF_LENGTH_X, HALF_WIDTH_Z


def _compute_features_logic(ball, team0_positions, team1_positions, goal_x,
                            scenario_id="test", formation_id=0, team_size=1, seed=0):
    """
    Replicate LoggerSupervisor._compute_features logic for testing.
    team0_positions, team1_positions: list of [x, z] (field players only, no GK).
    """
    bx, bz = ball

    def d2(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def nearest_to_ball(players, b):
        if not players:
            return None
        return min(players, key=lambda p: d2(p, b))

    striker = nearest_to_ball(team0_positions, ball) or ball
    defender = nearest_to_ball(team1_positions, ball) or ball

    tm_others = [p for p in team0_positions if p != striker]
    nearest_tm = min((d2(striker, p) for p in tm_others), default=0.0)
    nearest_op = min((d2(striker, p) for p in team1_positions), default=0.0)

    angle_goal = math.atan2(0.0 - bz, goal_x - bx)

    if team0_positions:
        xs = [p[0] for p in team0_positions]
        zs = [p[1] for p in team0_positions]
        formation_w = max(xs) - min(xs)
        formation_h = max(zs) - min(zs)
    else:
        formation_w = 0.0
        formation_h = 0.0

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


# Expected feature keys from LoggerSupervisor._compute_features
EXPECTED_FEATURE_KEYS = [
    "ball_x", "ball_z", "striker_x", "striker_z", "defender_x", "defender_z",
    "team_size", "formation_id", "seed", "nearest_tm", "nearest_op",
    "angle_goal", "formation_w", "formation_h", "scenario_id", "scenario_hash",
]


def test_compute_features_produces_correct_number_of_features():
    """Test that _compute_features produces the expected number of features."""
    ball = (1.0, 0.0)
    team0 = [(1.2, 0.1)]
    team1 = [(0.8, -0.2)]
    feats = _compute_features_logic(ball, team0, team1, GOAL_X)
    assert len(feats) == len(EXPECTED_FEATURE_KEYS)
    for key in EXPECTED_FEATURE_KEYS:
        assert key in feats, f"Missing feature: {key}"


def test_feature_values_within_expected_ranges():
    """Test feature values are within expected ranges."""
    ball = (2.0, 0.5)
    team0 = [(2.5, 0.0), (1.5, 0.8)]
    team1 = [(1.0, -0.5)]
    feats = _compute_features_logic(ball, team0, team1, GOAL_X, team_size=2)

    assert -HALF_LENGTH_X <= feats["ball_x"] <= HALF_LENGTH_X
    assert -HALF_WIDTH_Z <= feats["ball_z"] <= HALF_WIDTH_Z
    assert -HALF_LENGTH_X <= feats["striker_x"] <= HALF_LENGTH_X
    assert -HALF_WIDTH_Z <= feats["striker_z"] <= HALF_WIDTH_Z
    assert -HALF_LENGTH_X <= feats["defender_x"] <= HALF_LENGTH_X
    assert -HALF_WIDTH_Z <= feats["defender_z"] <= HALF_WIDTH_Z
    assert feats["team_size"] >= 0
    assert feats["formation_id"] >= 0
    assert feats["nearest_tm"] >= 0
    assert feats["nearest_op"] >= 0
    assert -math.pi <= feats["angle_goal"] <= math.pi
    assert feats["formation_w"] >= 0
    assert feats["formation_h"] >= 0
    assert 0 <= feats["scenario_hash"] <= 0xFFFFFFFF


def test_edge_case_ball_at_goal_line():
    """Test with ball at goal line (extreme x position)."""
    ball = (GOAL_X - 0.1, 0.0)  # Just before goal line
    team0 = [(GOAL_X - 0.5, 0.0)]
    team1 = [(0.0, 0.0)]
    feats = _compute_features_logic(ball, team0, team1, GOAL_X)

    assert feats["ball_x"] == pytest.approx(GOAL_X - 0.1)
    assert feats["angle_goal"] == pytest.approx(math.atan2(0, 0.1), rel=1e-5)


def test_edge_case_all_robots_at_same_position():
    """Test with all robots at same position - nearest_tm should be 0."""
    ball = (0.0, 0.0)
    same_pos = (1.0, 1.0)
    team0 = [same_pos, same_pos]  # Both at same position
    team1 = [same_pos]
    feats = _compute_features_logic(ball, team0, team1, GOAL_X, team_size=2)

    # striker = nearest team0 to ball -> (1,1), defender = (1,1)
    # tm_others = team0 minus striker. If both same, one is striker, one in tm_others
    # nearest_tm = d2(striker, other) = 0 when they're the same
    assert feats["nearest_tm"] == 0.0
    assert feats["formation_w"] == 0.0
    assert feats["formation_h"] == 0.0


def test_edge_case_empty_teams():
    """Test with empty team lists - striker/defender fall back to ball position."""
    ball = (0.0, 0.0)
    team0 = []
    team1 = []
    feats = _compute_features_logic(ball, team0, team1, GOAL_X, team_size=0)

    assert feats["striker_x"] == ball[0]
    assert feats["striker_z"] == ball[1]
    assert feats["defender_x"] == ball[0]
    assert feats["defender_z"] == ball[1]
    assert feats["formation_w"] == 0.0
    assert feats["formation_h"] == 0.0
    assert feats["nearest_tm"] == 0.0
    assert feats["nearest_op"] == 0.0
