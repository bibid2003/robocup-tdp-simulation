#!/usr/bin/env python3
"""
============================================================================
Phase 2 — train_surrogate.py
ML Surrogate Model Training for RoboCup Statistical Analysis
ENG5325 Robotics TDP — Team 3
============================================================================
This script runs OUTSIDE Webots.  It reads the game_stats.log produced by
the DATA_COLLECTION mode in TDP_Supervisor.py (Phase 1), trains two
Random Forest models, and saves them for heatmap generation (Phase 3).

Usage:
    python train_surrogate.py                       # default log path
    python train_surrogate.py path/to/game_stats.log

Dependencies:
    pip install pandas scikit-learn joblib
============================================================================
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_absolute_error, r2_score
import joblib
import zlib


# ---------------------------------------------------------------------------
#  1. Parse game_stats.log
# ---------------------------------------------------------------------------

def parse_log(log_path):
    """
    Read game_stats.log and match EPISODE_START lines with their
    corresponding EPISODE_END lines by episode_id.

    Expected formats (written by TDP_Supervisor.py Phase 1):
        EPISODE_START,<id>,<ball_x>,<ball_z>,<striker_x>,<striker_z>,<defender_x>,<defender_z>,
            <team_size>,<formation_id>,<seed>,<nearest_tm>,<nearest_op>,<angle_goal>,<formation_w>,<formation_h>,
            <scenario_hash>,<scenario_id>
        EPISODE_END,<id>,<outcome>,<elapsed_seconds>

    Returns a pandas DataFrame with one row per completed episode.
    """
    starts = {}   # episode_id -> dict of start fields
    records = []  # completed (start + end matched) episodes

    if not os.path.isfile(log_path):
        print(f"[ERROR] Log file not found: {log_path}")
        return pd.DataFrame()

    with open(log_path, "r") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split(",")

            try:
                if parts[0] == "EPISODE_START" and len(parts) >= 8:
                    eid = int(parts[1])
                    scenario_id = str(parts[17]) if len(parts) > 17 else "unknown"
                    if len(parts) > 16:
                        scenario_hash = float(parts[16])
                    else:
                        scenario_hash = float(zlib.crc32(scenario_id.encode("utf-8")) & 0xFFFFFFFF)
                    starts[eid] = {
                        "episode_id":    eid,
                        "Ball_X":        float(parts[2]),
                        "Ball_Z":        float(parts[3]),
                        "Striker_X":     float(parts[4]),
                        "Striker_Z":     float(parts[5]),
                        "Defender_X":    float(parts[6]),
                        "Defender_Z":    float(parts[7]),
                        "Team_Size":     float(parts[8]) if len(parts) > 8 else 0.0,
                        "Formation_ID":  float(parts[9]) if len(parts) > 9 else 0.0,
                        "Scenario_Seed": float(parts[10]) if len(parts) > 10 else 0.0,
                        "Nearest_TM":    float(parts[11]) if len(parts) > 11 else 0.0,
                        "Nearest_OP":    float(parts[12]) if len(parts) > 12 else 0.0,
                        "Angle_Goal":    float(parts[13]) if len(parts) > 13 else 0.0,
                        "Formation_W":   float(parts[14]) if len(parts) > 14 else 0.0,
                        "Formation_H":   float(parts[15]) if len(parts) > 15 else 0.0,
                        "Scenario_ID":   scenario_hash,
                    }

                elif parts[0] == "EPISODE_END" and len(parts) >= 4:
                    eid = int(parts[1])
                    outcome = parts[2]
                    elapsed = float(parts[3])
                    if eid in starts:
                        row = dict(starts[eid])
                        row["outcome"] = outcome
                        row["time_elapsed"] = elapsed
                        row["is_goal"] = 1 if outcome in ("GOAL_LEFT", "GOAL_RIGHT") else 0
                        records.append(row)
                    else:
                        print(f"  [WARN] line {line_no}: EPISODE_END for "
                              f"unknown episode {eid}, skipping.")

            except (ValueError, IndexError) as exc:
                print(f"  [WARN] line {line_no}: malformed — {exc}")
                continue

    df = pd.DataFrame(records)
    return df


# ---------------------------------------------------------------------------
#  2. Train Random Forest models
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "Ball_X", "Ball_Z",
    "Striker_X", "Striker_Z",
    "Defender_X", "Defender_Z",
    "Team_Size", "Formation_ID", "Scenario_Seed",
    "Nearest_TM", "Nearest_OP",
    "Angle_Goal",
    "Formation_W", "Formation_H",
    "Scenario_ID",
]


def train_models(df):
    """
    Train:
        1. RandomForestClassifier  — predicts is_goal (binary)
        2. RandomForestRegressor   — predicts time_elapsed (seconds)

    Returns (classifier, regressor) and prints reports.
    """

    X = df[FEATURE_COLS].fillna(0.0).values
    y_cls = df["is_goal"].values
    y_reg = df["time_elapsed"].values

    # Stratified split only if both classes have >= 2 examples
    min_class_count = pd.Series(y_cls).value_counts().min()
    stratify_col = y_cls if (len(pd.Series(y_cls).unique()) > 1 and min_class_count >= 2) else None
    
    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = \
        train_test_split(X, y_cls, y_reg, test_size=0.2,
                         random_state=42, stratify=stratify_col)

    # --- Classifier (goal / no goal) ---
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_cls_train)
    y_cls_pred = clf.predict(X_test)

    print("=" * 60)
    print("  GOAL CLASSIFIER — Classification Report")
    print("=" * 60)
    print(classification_report(y_cls_test, y_cls_pred,
                                labels=[0, 1],
                                target_names=["No Goal", "Goal"],
                                zero_division=0))

    # --- Regressor (time to score) ---
    reg = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1,
    )
    reg.fit(X_train, y_reg_train)
    y_reg_pred = reg.predict(X_test)

    print("=" * 60)
    print("  TIME REGRESSOR — Metrics")
    print("=" * 60)
    print(f"  MAE  = {mean_absolute_error(y_reg_test, y_reg_pred):.3f} s")
    print(f"  R²   = {r2_score(y_reg_test, y_reg_pred):.3f}")
    print()

    # --- Feature importances ---
    print("=" * 60)
    print("  FEATURE IMPORTANCES")
    print("=" * 60)
    print(f"  {'Feature':<14} {'Classifier':>12} {'Regressor':>12}")
    print("  " + "-" * 40)
    for fname, imp_c, imp_r in sorted(
            zip(FEATURE_COLS, clf.feature_importances_, reg.feature_importances_),
            key=lambda x: x[1], reverse=True):
        print(f"  {fname:<14} {imp_c:>12.4f} {imp_r:>12.4f}")
    print()

    return clf, reg


# ---------------------------------------------------------------------------
#  3. Main
# ---------------------------------------------------------------------------

def main():
    # Determine log path
    if len(sys.argv) >= 2:
        log_path = sys.argv[1]
    else:
        # Default: game_stats.log in the same directory as this script
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "game_stats.log")

    print(f"[INFO] Reading log file: {log_path}")
    df = parse_log(log_path)

    if df.empty:
        print("[ERROR] No completed episodes found in the log file.")
        print("        Make sure you have run TDP_Supervisor.py with")
        print("        DATA_COLLECTION_MODE = True first.")
        sys.exit(1)

    print(f"[INFO] Parsed {len(df)} completed episodes.")
    print(f"       Goals: {df['is_goal'].sum()}  |  "
          f"Non-goals: {(df['is_goal'] == 0).sum()}")
    print()

    # Need at least 2 distinct classes for stratified split
    if df["is_goal"].nunique() < 2:
        print("[WARNING] Only one class present in data (all goals or all "
              "non-goals).  The classifier will still train but scores "
              "may not be meaningful.  Collect more data for better results.")
        # Avoid stratify crash — fall back to non-stratified split
        df_extra = df.iloc[:1].copy()
        df_extra["is_goal"] = 1 - df_extra["is_goal"].values[0]
        df = pd.concat([df, df_extra], ignore_index=True)

    clf, reg = train_models(df)

    # Save models
    out_dir = os.path.dirname(os.path.abspath(__file__))
    clf_path = os.path.join(out_dir, "goal_classifier.joblib")
    reg_path = os.path.join(out_dir, "time_regressor.joblib")

    joblib.dump(clf, clf_path)
    joblib.dump(reg, reg_path)

    print(f"[INFO] Classifier saved to: {clf_path}")
    print(f"[INFO] Regressor  saved to: {reg_path}")
    print("[DONE] Training complete. Run generate_analysis.py next.")


if __name__ == "__main__":
    main()
