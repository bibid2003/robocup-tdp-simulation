"""
Tests for DefenderFSM in the RoboCup NAO TDP_Simu project.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TDP_Simu", "controllers"))

import pytest
from behaviour.defender_fsm import DefenderFSM


@pytest.fixture
def defender_fsm():
    """Defender defending positive-x half (goal at x=6, midfield at 0)."""
    home = (2.0, 0.0)
    goal = (6.0, 0.0)
    return DefenderFSM(home_position=home, goal_position=goal, midfield_x=0.0)


def test_initial_state_is_home(defender_fsm):
    """Test that DefenderFSM starts in HOME state."""
    assert defender_fsm.state == DefenderFSM.HOME


def test_home_to_track_when_ball_enters_defensive_half(defender_fsm):
    """Test HOME -> TRACK transition when ball enters defensive half."""
    # Ball in defensive half (x > 0 for this defender)
    ball_pos = (1.0, 0.0)
    my_pos = (2.0, 0.0)
    defender_fsm.update(ball_pos, my_pos)
    assert defender_fsm.state == DefenderFSM.TRACK


def test_track_to_intercept_when_ball_gets_close(defender_fsm):
    """Test TRACK -> INTERCEPT when ball gets within intercept distance."""
    defender_fsm.state = DefenderFSM.TRACK
    # Ball close to defender (within DEFENDER_INTERCEPT_ENTER = 1.5)
    ball_pos = (2.2, 0.0)
    my_pos = (2.0, 0.0)
    defender_fsm.update(ball_pos, my_pos)
    assert defender_fsm.state == DefenderFSM.INTERCEPT


def test_intercept_to_clear_when_ball_within_kick_range(defender_fsm):
    """Test INTERCEPT -> CLEAR when ball is within kick range."""
    defender_fsm.state = DefenderFSM.INTERCEPT
    # Ball within kick distance (DEFENDER_INTERCEPT_KICK = 0.3)
    ball_pos = (2.05, 0.0)
    my_pos = (2.0, 0.0)
    defender_fsm.update(ball_pos, my_pos)
    assert defender_fsm.state == DefenderFSM.CLEAR


def test_clear_to_return_after_kick(defender_fsm):
    """Test CLEAR -> RETURN after kick (CLEAR transitions to RETURN on each update)."""
    defender_fsm.state = DefenderFSM.CLEAR
    defender_fsm.just_kicked = False
    ball_pos = (2.05, 0.0)
    my_pos = (2.5, 0.0)  # Not at home, so we stay in RETURN after transition
    defender_fsm.update(ball_pos, my_pos)
    assert defender_fsm.state == DefenderFSM.RETURN


def test_return_to_home_when_back_at_home_position(defender_fsm):
    """Test RETURN -> HOME when robot reaches home position."""
    defender_fsm.state = DefenderFSM.RETURN
    ball_pos = (1.0, 0.0)
    my_pos = (2.0, 0.0)  # At home (within DEFENDER_HOME_THRESHOLD = 0.2)
    defender_fsm.update(ball_pos, my_pos)
    assert defender_fsm.state == DefenderFSM.HOME


def test_update_returns_target_action_state(defender_fsm):
    """Test that update() returns (target, action, state)."""
    ball_pos = (1.0, 0.0)
    my_pos = (2.0, 0.0)
    result = defender_fsm.update(ball_pos, my_pos)
    assert isinstance(result, tuple)
    assert len(result) == 3
    target, action, state = result
    assert isinstance(target, (tuple, list))
    assert len(target) >= 2
    assert action in ("IDLE", "MOVE", "KICK")
    assert state in (DefenderFSM.HOME, DefenderFSM.TRACK, DefenderFSM.INTERCEPT,
                     DefenderFSM.CLEAR, DefenderFSM.RETURN)
