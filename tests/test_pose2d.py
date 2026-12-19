"""
Tests for common.Pose2D - 2D pose with x, y, theta.
"""
import pytest
from common.Pose2D import Pose2D


def test_pose2d_creation_with_x_y_theta():
    """Pose2D stores x, y, theta correctly."""
    p = Pose2D(1.5, 2.0, 0.5)
    assert p.x == 1.5
    assert p.y == 2.0
    assert p.theta == 0.5


def test_pose2d_attribute_access():
    """Pose2D attributes are readable and writable."""
    p = Pose2D(3.0, 4.0, 1.0)
    assert p.x == 3.0
    assert p.y == 4.0
    assert p.theta == 1.0
    p.x = 5.0
    p.y = 6.0
    p.theta = 0.0
    assert p.x == 5.0
    assert p.y == 6.0
    assert p.theta == 0.0


def test_pose2d_default_theta_zero():
    """Pose2D defaults theta to 0 when not specified."""
    p = Pose2D(1.0, 2.0)
    assert p.theta == 0.0


def test_pose2d_defaults_all_zero():
    """Pose2D with no args has x=0, y=0, theta=0."""
    p = Pose2D()
    assert p.x == 0.0
    assert p.y == 0.0
    assert p.theta == 0.0


def test_pose2d_equality_same_values():
    """Two Pose2D instances with same x, y, theta have equal attributes."""
    p1 = Pose2D(1.0, 2.0, 0.3)
    p2 = Pose2D(1.0, 2.0, 0.3)
    assert p1.x == p2.x
    assert p1.y == p2.y
    assert p1.theta == p2.theta


def test_pose2d_coerces_to_float():
    """Pose2D coerces x, y, theta to float."""
    p = Pose2D(1, 2, 3)
    assert p.x == 1.0
    assert p.y == 2.0
    assert p.theta == 3.0
    assert isinstance(p.x, float)
    assert isinstance(p.y, float)
    assert isinstance(p.theta, float)
