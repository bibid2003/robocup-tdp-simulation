"""
Tests for generate_scenarios.py scenario generation.
"""
import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TDP_Simu", "controllers"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from generate_scenarios import build_scenarios
from common.constants import PITCH_X_HALF, PITCH_Z_HALF, BALL_Y


class TestGenerateScenarios(unittest.TestCase):
    """Test scenario generation from generate_scenarios.py."""

    def test_generated_scenarios_have_required_keys(self):
        """Test that each scenario has required keys: scenario_id, ball, robots, team_size, formation_id, seed."""
        scenarios = build_scenarios(
            team_sizes=[1, 2],
            grid_x=2,
            grid_z=2,
            seed=42,
            shuffle=False,
        )
        required_keys = {"scenario_id", "ball", "robots", "team_size", "formation_id", "seed"}
        for scenario in scenarios:
            for key in required_keys:
                self.assertIn(key, scenario, f"Scenario missing required key: {key}")

    def test_ball_positions_within_pitch_bounds(self):
        """Test that ball positions are within pitch bounds (Z-up: [X, Y_lateral, Z_height])."""
        scenarios = build_scenarios(
            team_sizes=[1, 2, 3],
            grid_x=5,
            grid_z=3,
            seed=42,
            shuffle=False,
        )
        for scenario in scenarios:
            ball = scenario["ball"]
            self.assertEqual(len(ball), 3)
            ball_x, ball_y, ball_z = ball[0], ball[1], ball[2]
            self.assertGreaterEqual(ball_x, -PITCH_X_HALF, f"Ball X {ball_x} below lower bound")
            self.assertLessEqual(ball_x, PITCH_X_HALF, f"Ball X {ball_x} above upper bound")
            self.assertGreaterEqual(ball_y, -PITCH_Z_HALF, f"Ball Y {ball_y} below lower bound")
            self.assertLessEqual(ball_y, PITCH_Z_HALF, f"Ball Y {ball_y} above upper bound")
            self.assertEqual(ball_z, BALL_Y, "Ball Z (height) should match BALL_Y constant")

    def test_robot_positions_within_pitch_bounds(self):
        """Test that robot positions are within pitch bounds (Z-up: [X, Y_lateral, Z_height])."""
        scenarios = build_scenarios(
            team_sizes=[1],
            grid_x=2,
            grid_z=2,
            seed=42,
            shuffle=False,
        )
        for scenario in scenarios:
            robots = scenario["robots"]
            self.assertIsInstance(robots, dict)
            for rid, data in robots.items():
                self.assertIn("t", data)
                pos = data["t"]
                self.assertEqual(len(pos), 3)
                x, y, z = pos[0], pos[1], pos[2]
                self.assertGreaterEqual(x, -PITCH_X_HALF - 1.0, f"Robot {rid} X {x} out of bounds")
                self.assertLessEqual(x, PITCH_X_HALF + 1.0, f"Robot {rid} X {x} out of bounds")
                self.assertGreaterEqual(y, -PITCH_Z_HALF - 2.0, f"Robot {rid} Y {y} out of bounds")
                self.assertLessEqual(y, PITCH_Z_HALF + 2.0, f"Robot {rid} Y {y} out of bounds")

    def test_expected_number_of_scenarios(self):
        """Test that the expected number of scenarios is generated."""
        team_sizes = [1, 2, 3]
        grid_x, grid_z = 5, 3
        expected = len(team_sizes) * 2 * grid_x * grid_z  # 2 formations (0, 1)
        scenarios = build_scenarios(
            team_sizes=team_sizes,
            grid_x=grid_x,
            grid_z=grid_z,
            seed=42,
            shuffle=False,
        )
        self.assertEqual(len(scenarios), expected, f"Expected {expected} scenarios, got {len(scenarios)}")

    def test_scenarios_with_jitter_still_in_bounds(self):
        """Test that jittered scenarios keep ball within pitch bounds (Z-up: [X, Y_lateral, Z_height])."""
        scenarios = build_scenarios(
            team_sizes=[1],
            grid_x=3,
            grid_z=2,
            seed=42,
            shuffle=False,
            jitter=True,
            jitter_scale=0.1,
        )
        for scenario in scenarios:
            ball = scenario["ball"]
            ball_x, ball_y = ball[0], ball[1]
            self.assertGreaterEqual(ball_x, -PITCH_X_HALF + 0.5)
            self.assertLessEqual(ball_x, PITCH_X_HALF - 0.5)
            self.assertGreaterEqual(ball_y, -PITCH_Z_HALF + 0.5)
            self.assertLessEqual(ball_y, PITCH_Z_HALF - 0.5)


if __name__ == "__main__":
    unittest.main()
