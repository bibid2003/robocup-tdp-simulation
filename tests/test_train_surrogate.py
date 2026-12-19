"""
Tests for train_surrogate.py log parsing.
"""
import sys
import os
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TDP_Simu", "controllers"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from train_surrogate import parse_log, LOG_TO_FEATURE, FEATURE_COLS


class TestParseLog(unittest.TestCase):
    """Test parse_log() with various log formats."""

    def test_parse_log_valid_episode_start_end(self):
        """Test parse_log with valid EPISODE_START + EPISODE_END lines."""
        log_content = """EPISODE_START,1,1.5,0.2,-2.0,0.0,2.0,0.5,3,0,42,1.2,1.8,0.5,4.0,3.0,12345,scenario_abc
EPISODE_END,1,GOAL_LEFT,12.5
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(log_content)
            f.flush()
            df = parse_log(f.name)
        os.unlink(f.name)

        self.assertFalse(df.empty)
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertEqual(row["episode_id"], 1)
        self.assertEqual(row["Ball_X"], 1.5)
        self.assertEqual(row["Ball_Z"], 0.2)
        self.assertEqual(row["Striker_X"], -2.0)
        self.assertEqual(row["Striker_Z"], 0.0)
        self.assertEqual(row["Defender_X"], 2.0)
        self.assertEqual(row["Defender_Z"], 0.5)
        self.assertEqual(row["outcome"], "GOAL_LEFT")
        self.assertEqual(row["time_elapsed"], 12.5)
        self.assertEqual(row["is_goal"], 1)

    def test_parse_log_multiple_episodes(self):
        """Test parse_log with multiple complete episodes."""
        log_content = """EPISODE_START,1,0.0,0.0,-3.0,0.0,3.0,0.0,1,0,1,1.0,1.0,0.0,2.0,2.0,111,id1
EPISODE_END,1,GOAL_RIGHT,8.0
EPISODE_START,2,1.0,1.0,-2.5,0.5,2.5,0.5,2,1,2,1.5,1.5,0.3,3.0,2.5,222,id2
EPISODE_END,2,TIMEOUT,30.0
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(log_content)
            f.flush()
            df = parse_log(f.name)
        os.unlink(f.name)

        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]["outcome"], "GOAL_RIGHT")
        self.assertEqual(df.iloc[0]["is_goal"], 1)
        self.assertEqual(df.iloc[1]["outcome"], "TIMEOUT")
        self.assertEqual(df.iloc[1]["is_goal"], 0)

    def test_parse_log_missing_fields_skips_malformed(self):
        """Test that malformed lines are skipped gracefully."""
        log_content = """EPISODE_START,1,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0
EPISODE_END,1,GOAL_LEFT,10.0
EPISODE_START,2,not_a_number,0.0,-2.0,0.0,2.0,0.0
EPISODE_END,2,GOAL_LEFT,5.0
EPISODE_START,3,1.0,0.0,-2.0,0.0,2.0,0.0
EPISODE_END,999,GOAL_LEFT,5.0
EPISODE_START,4,1.0,0.0,-2.0,0.0,2.0,0.0
EPISODE_END,4,GOAL_LEFT,5.0
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(log_content)
            f.flush()
            df = parse_log(f.name)
        os.unlink(f.name)

        # Episode 1: valid
        # Episode 2: EPISODE_START has invalid float -> skipped, EPISODE_END for 2 has no matching start -> skipped
        # Episode 3: EPISODE_END for 999 has no matching start -> skipped
        # Episode 4: valid
        self.assertEqual(len(df), 2)
        self.assertIn(1, df["episode_id"].values)
        self.assertIn(4, df["episode_id"].values)

    def test_parse_log_empty_file(self):
        """Test parse_log with empty log file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write("")
            f.flush()
            df = parse_log(f.name)
        os.unlink(f.name)

        self.assertTrue(df.empty)
        self.assertEqual(len(df), 0)

    def test_parse_log_nonexistent_file(self):
        """Test parse_log with non-existent file returns empty DataFrame."""
        df = parse_log("/nonexistent/path/game_stats.log")
        self.assertTrue(df.empty)

    def test_parsed_data_has_correct_columns(self):
        """Test that parsed DataFrame has expected columns."""
        log_content = """EPISODE_START,1,1.0,0.0,-2.0,0.0,2.0,0.0,3,0,42,1.0,1.0,0.0,4.0,3.0,123,sc1
EPISODE_END,1,GOAL_LEFT,10.0
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(log_content)
            f.flush()
            df = parse_log(f.name)
        os.unlink(f.name)

        expected_start_cols = [
            "episode_id", "Ball_X", "Ball_Z", "Striker_X", "Striker_Z",
            "Defender_X", "Defender_Z", "Team_Size", "Formation_ID", "Scenario_Seed",
            "Nearest_TM", "Nearest_OP", "Angle_Goal", "Formation_W", "Formation_H",
            "Scenario_ID"
        ]
        expected_end_cols = ["outcome", "time_elapsed", "is_goal"]
        for col in expected_start_cols + expected_end_cols:
            self.assertIn(col, df.columns, f"Missing column: {col}")

    def test_parse_log_minimal_episode_start(self):
        """Test EPISODE_START with minimal 8 fields (optional fields missing)."""
        log_content = """EPISODE_START,1,1.0,0.0,-2.0,0.0,2.0,0.0
EPISODE_END,1,GOAL_LEFT,5.0
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(log_content)
            f.flush()
            df = parse_log(f.name)
        os.unlink(f.name)

        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertEqual(row["Ball_X"], 1.0)
        self.assertEqual(row["Ball_Z"], 0.0)
        self.assertEqual(row["outcome"], "GOAL_LEFT")


if __name__ == "__main__":
    unittest.main()
