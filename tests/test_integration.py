"""
End-to-end integration tests for RoboCup NAO project.
No Webots needed. Uses tempfile for temporary files and cleans up after tests.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TDP_Simu", "controllers"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import tempfile
import shutil

import pytest

from generate_scenarios import build_scenarios, parse_team_sizes
from train_surrogate import (
    parse_log,
    load_all_logs,
    train_models,
    FEATURE_COLS,
    resolve_log_files,
)


# ---------------------------------------------------------------------------
#  Test: generate scenarios -> verify JSON is valid and loadable
# ---------------------------------------------------------------------------

def test_generate_scenarios_json_valid_and_loadable():
    """Generate scenarios, write to temp JSON, verify valid and loadable."""
    scenarios = build_scenarios(
        team_sizes=[1, 2],
        grid_x=2,
        grid_z=2,
        seed=42,
        shuffle=False,
    )
    payload = {"seed": 42, "shuffle": False, "scenarios": scenarios}

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        tmp_path = f.name
    try:
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2)

        with open(tmp_path, "r") as f:
            loaded = json.load(f)

        assert "scenarios" in loaded
        assert len(loaded["scenarios"]) == len(scenarios)
        for sc in loaded["scenarios"]:
            assert "scenario_id" in sc
            assert "ball" in sc
            assert "robots" in sc
            assert len(sc["ball"]) == 3
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
#  Test: write sample log data -> parse with train_surrogate -> verify feature extraction
# ---------------------------------------------------------------------------

def test_log_parse_and_feature_extraction():
    """Write sample log data, parse with parse_log, verify feature extraction."""
    sample_log = """EPISODE_START,1,1.5,0.2,1.2,0.1,0.8,-0.3,2,0,42,0.5,1.2,0.3,0.8,0.6,12345,ts1_f0_gx0_gz0_s42
EPISODE_END,1,GOAL_LEFT,3.5
EPISODE_START,2,-1.0,-0.5,-1.5,-0.4,-0.9,0.2,1,1,43,0.4,0.9,-0.2,0.5,0.4,12346,ts1_f1_gx1_gz1_s43
EPISODE_END,2,OUT,5.2
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
        tmp_path = f.name
        f.write(sample_log)
    try:
        df = parse_log(tmp_path)
        assert len(df) == 2
        assert "ball_x" not in df.columns  # parse_log returns raw column names
        assert "Ball_X" in df.columns or "ball_x" in df.columns

        # load_all_logs renames to FEATURE_COLS
        df_renamed = load_all_logs([tmp_path])
        for col in FEATURE_COLS:
            assert col in df_renamed.columns, f"Missing feature column: {col}"
        assert "outcome" in df_renamed.columns
        assert "time_elapsed" in df_renamed.columns
        assert "is_goal" in df_renamed.columns
        assert df_renamed["is_goal"].sum() == 1  # one GOAL_LEFT
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
#  Test: full pipeline - create sample log -> train model -> verify model files -> load -> predict
# ---------------------------------------------------------------------------

def test_full_pipeline_train_predict():
    """Full pipeline: create sample log -> train model -> verify files -> load -> predict."""
    # Create sample log with enough variety for training (need both classes)
    lines = []
    for i in range(1, 21):
        bx = 1.0 + (i % 5) * 0.5
        bz = (i % 3 - 1) * 0.5
        outcome = "GOAL_LEFT" if i % 2 == 0 else "OUT"
        elapsed = 2.0 + (i % 3) * 1.5
        lines.append(
            f"EPISODE_START,{i},{bx:.4f},{bz:.4f},1.0,0.0,0.5,0.0,2,0,42,0.5,1.0,0.3,0.8,0.6,{1000+i},scenario_{i}\n"
            f"EPISODE_END,{i},{outcome},{elapsed:.4f}\n"
        )
    sample_log = "".join(lines)

    tmp_dir = tempfile.mkdtemp()
    log_path = os.path.join(tmp_dir, "sample.log")
    out_dir = os.path.join(tmp_dir, "models")
    try:
        with open(log_path, "w") as f:
            f.write(sample_log)

        df = load_all_logs([log_path])
        assert len(df) == 20
        assert df["is_goal"].nunique() >= 2  # need both classes

        clf, reg, metadata = train_models(df, do_tuning=False)

        # Save models
        os.makedirs(out_dir, exist_ok=True)
        import joblib
        goal_path = os.path.join(out_dir, "goal_model_test.joblib")
        time_path = os.path.join(out_dir, "time_model_test.joblib")
        joblib.dump(clf, goal_path)
        joblib.dump(reg, time_path)

        assert os.path.isfile(goal_path)
        assert os.path.isfile(time_path)

        clf_loaded = joblib.load(goal_path)
        reg_loaded = joblib.load(time_path)

        X = df[FEATURE_COLS].fillna(0.0).values
        pred_cls = clf_loaded.predict(X)
        pred_reg = reg_loaded.predict(X)

        assert len(pred_cls) == len(df)
        assert all(p in (0, 1) for p in pred_cls)
        assert len(pred_reg) == len(df)
        assert all(0 <= p <= 30 for p in pred_reg)  # elapsed typically 2-8 s
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_resolve_log_files():
    """Test resolve_log_files with temp files."""
    with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as f:
        p1 = f.name
    with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as f:
        p2 = f.name
    try:
        resolved = resolve_log_files(f"{p1},{p2}")
        assert len(resolved) == 2
        assert p1 in resolved or os.path.abspath(p1) in resolved
    finally:
        os.unlink(p1)
        os.unlink(p2)
