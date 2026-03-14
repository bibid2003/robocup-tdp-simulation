"""
Tests for tactical_advisor.py ML-based tactical decisions.
"""
import sys
import os
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TDP_Simu", "controllers"))

from common.constants import PITCH_X_HALF, PITCH_Z_HALF


class TestTacticalAdvisor(unittest.TestCase):
    """Test tactical advisor functions."""

    def _import_advisor(self):
        """Import tactical_advisor with path set up."""
        import behaviour.tactical_advisor as ta
        return ta

    def test_evaluate_position_returns_tuple(self):
        """Test evaluate_position returns (float, float) tuple."""
        ta = self._import_advisor()
        ball = (0.0, 0.0)
        striker = (-2.0, 0.0)
        defender = (2.0, 0.0)
        result = ta.evaluate_position(ball, striker, defender)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        prob, time_est = result
        self.assertIsInstance(prob, float)
        self.assertIsInstance(time_est, float)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertGreaterEqual(time_est, 1.0)

    def test_suggest_shot_position_returns_within_bounds(self):
        """Test suggest_shot_position returns (x, z, prob) within pitch bounds."""
        ta = self._import_advisor()
        ball = (0.0, 0.0)
        striker = (-2.0, 0.0)
        defender = (2.0, 0.0)
        x, z, prob = ta.suggest_shot_position(ball, striker, defender)
        self.assertIsInstance(x, float)
        self.assertIsInstance(z, float)
        self.assertIsInstance(prob, float)
        self.assertGreaterEqual(x, -PITCH_X_HALF)
        self.assertLessEqual(x, PITCH_X_HALF)
        self.assertGreaterEqual(z, -PITCH_Z_HALF)
        self.assertLessEqual(z, PITCH_Z_HALF)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_should_shoot_or_pass_returns_valid_action(self):
        """Test should_shoot_or_pass returns 'SHOOT' or 'REPOSITION'."""
        ta = self._import_advisor()
        ball = (0.0, 0.0)
        striker = (-2.0, 0.0)
        defender = (2.0, 0.0)
        result = ta.should_shoot_or_pass(ball, striker, defender)
        self.assertIn(result, ("SHOOT", "REPOSITION"))

    def test_fallback_behavior_no_models_loaded(self):
        """Test with no models loaded (fallback behavior)."""
        ta = self._import_advisor()
        with patch.object(ta, "_try_load"):
            # Ensure models are None for fallback
            ta._goal_model = None
            ta._time_model = None
            prob, time_est = ta.evaluate_position((0.0, 0.0), (-2.0, 0.0), (2.0, 0.0))
            self.assertEqual(prob, 0.5)
            self.assertEqual(time_est, 120.0)

    def test_should_shoot_or_pass_fallback_reposition(self):
        """Test should_shoot_or_pass returns REPOSITION when prob < threshold (fallback)."""
        ta = self._import_advisor()
        with patch.object(ta, "_try_load"):
            ta._goal_model = None
            ta._time_model = None
            result = ta.should_shoot_or_pass(
                (0.0, 0.0), (-2.0, 0.0), (2.0, 0.0),
                shoot_threshold=0.55
            )
            self.assertEqual(result, "REPOSITION")


if __name__ == "__main__":
    unittest.main()
