"""
Tests for build_waypoints in the RoboCup NAO TDP_Simu path planner.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TDP_Simu", "controllers"))

import pytest
from common.Pose2D import Pose2D
from planning.path_planner import build_waypoints


def test_direct_path_no_obstacles_returns_target():
    """Test direct path with no obstacles returns [target]."""
    pose = Pose2D(0.0, 0.0, 0.0)
    target = (3.0, 2.0)
    result = build_waypoints(pose, target, obstacles=None)
    assert result == [target]


def test_empty_obstacles_returns_target():
    """Test with empty obstacles list returns [target]."""
    pose = Pose2D(0.0, 0.0, 0.0)
    target = (3.0, 2.0)
    result = build_waypoints(pose, target, obstacles=[])
    assert result == [target]


def test_obstacle_on_direct_path_returns_avoidance_waypoints():
    """Test with obstacle on the direct path returns avoidance waypoints."""
    pose = Pose2D(0.0, 0.0, 0.0)
    target = (2.0, 0.0)
    # Obstacle at (1.0, 0.0) - directly on the path
    obstacles = [(1.0, 0.0)]
    result = build_waypoints(
        pose, target, obstacles=obstacles,
        avoid_radius=0.35, sidestep=0.35
    )
    assert len(result) == 2
    assert result[-1] == target
    # First waypoint should be a sidestep (left or right of start)
    assert result[0] != target


def test_obstacle_far_from_path_returns_target():
    """Test with obstacle far from path returns [target] (no avoidance needed)."""
    pose = Pose2D(0.0, 0.0, 0.0)
    target = (3.0, 0.0)
    # Obstacle far to the side
    obstacles = [(1.5, 5.0)]
    result = build_waypoints(
        pose, target, obstacles=obstacles,
        avoid_radius=0.35, sidestep=0.35
    )
    assert result == [target]


def test_edge_case_start_equals_target():
    """Test edge case: start == target."""
    pose = Pose2D(1.0, 1.0, 0.0)
    target = (1.0, 1.0)
    result = build_waypoints(pose, target, obstacles=[])
    assert result == [target]
