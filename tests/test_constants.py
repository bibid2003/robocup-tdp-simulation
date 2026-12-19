"""
Tests for common.constants - pitch geometry, robot parameters, and timing.
"""
import pytest
from common import constants


def test_all_constants_are_numeric():
    """Verify all exported constants are numeric (int or float)."""
    numeric_attrs = [
        "PITCH_X_HALF", "PITCH_Z_HALF", "HALF_LENGTH_X", "HALF_WIDTH_Z",
        "GOAL_X", "GOAL_Z_HALF",
        "ROBOT_Y", "BALL_Y", "GK_X", "FIELD_X",
        "STRIKER_KICK_DIST", "STRIKER_KICK_ANGLE", "STRIKER_KICK_FWD_MIN",
        "STRIKER_KICK_FWD_MAX", "STRIKER_KICK_LAT_MAX", "STRIKER_KICK_REL_MAX",
        "DEFENDER_INTERCEPT_ENTER", "DEFENDER_INTERCEPT_KICK", "DEFENDER_HOME_THRESHOLD",
        "GK_CLEAR_RANGE", "GK_LATERAL_LIMIT", "GK_RUSH_DIST", "GK_MAX_SIDE_STEPS",
        "TURN_THRESHOLD", "ARRIVE_THRESHOLD",
        "HALF_DURATION", "BREAK_DURATION", "KICKOFF_TIMER",
        "KICK_COOLDOWN", "KICK_SPEED", "KICK_SPEED_CAP", "OWNER_RADIUS",
        "OWNER_HOLD", "KEEP_OUT", "SWITCH_MARGIN", "MIN_HOLD",
        "STANDUP_COOLDOWN", "STANDUP_TILT_THRESHOLD", "SONAR_OBSTACLE_DIST",
        "PLAYER_KICK_COOLDOWN", "EPISODE_START_DELAY",
    ]
    for name in numeric_attrs:
        val = getattr(constants, name)
        assert isinstance(val, (int, float)), f"{name}={val!r} is not numeric"


def test_goal_x_beyond_pitch_half():
    """Goal line must be beyond pitch half (GOAL_X > PITCH_X_HALF)."""
    assert constants.GOAL_X > constants.PITCH_X_HALF


def test_half_duration_positive():
    """HALF_DURATION must be positive."""
    assert constants.HALF_DURATION > 0


def test_kick_thresholds_positive():
    """All kick-related thresholds must be positive."""
    kick_thresholds = [
        constants.STRIKER_KICK_DIST,
        constants.STRIKER_KICK_ANGLE,
        constants.STRIKER_KICK_FWD_MIN,
        constants.STRIKER_KICK_FWD_MAX,
        constants.STRIKER_KICK_LAT_MAX,
        constants.STRIKER_KICK_REL_MAX,
        constants.DEFENDER_INTERCEPT_KICK,
        constants.KICK_COOLDOWN,
        constants.KICK_SPEED,
        constants.KICK_SPEED_CAP,
        constants.PLAYER_KICK_COOLDOWN,
    ]
    for val in kick_thresholds:
        assert val > 0, f"Kick threshold {val} must be positive"
