#!/usr/bin/env python3
"""
============================================================================
Phase 2 — train_surrogate.py
ML Surrogate Model Training for RoboCup Statistical Analysis
ENG5325 Robotics TDP — Team 3
============================================================================
This script runs OUTSIDE Webots.  It reads game_stats.log (and optionally
other log files) produced by the DATA_COLLECTION mode in TDP_Supervisor.py
(Phase 1), trains two Random Forest models with proper ML methodology, and
saves them for heatmap generation (Phase 3).

Usage:
    python train_surrogate.py
    python train_surrogate.py --log-files game_stats.log,synthetic_game_stats.log
    python train_surrogate.py --log-files "*.log" --output-dir models/
    python train_surrogate.py --no-tuning

Dependencies:
    pip install pandas scikit-learn joblib matplotlib
============================================================================
"""

import argparse
import glob
import json
import os
import shutil
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
)
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import zlib

_CONTROLLERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TDP_Simu", "controllers")
if _CONTROLLERS not in sys.path:
    sys.path.insert(0, _CONTROLLERS)
from common.constants import GOAL_X


# ---------------------------------------------------------------------------
#  1. Parse game_stats.log
# ---------------------------------------------------------------------------

# Map log column names to FEATURE_COLS (lowercase)
LOG_TO_FEATURE = {
    "Ball_X": "ball_x",
    "Ball_Z": "ball_z",
    "Striker_X": "striker_x",
    "Striker_Z": "striker_z",
    "Defender_X": "defender_x",
    "Defender_Z": "defender_z",
    "Team_Size": "team_size",
    "Formation_ID": "formation_id",
    "Scenario_Seed": "seed",
    "Nearest_TM": "nearest_tm",
    "Nearest_OP": "nearest_op",
    "Angle_Goal": "angle_goal",
    "Formation_W": "formation_w",
    "Formation_H": "formation_h",
    "Scenario_ID": "scenario_hash",
}

FEATURE_COLS = [
    "ball_x", "ball_z", "striker_x", "striker_z", "defender_x", "defender_z",
    "team_size", "formation_id", "seed", "nearest_tm", "nearest_op",
    "angle_goal", "formation_w", "formation_h", "scenario_hash",
]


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
    starts = {}
    records = []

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
                        "episode_id": eid,
                        "Ball_X": float(parts[2]),
                        "Ball_Z": float(parts[3]),
                        "Striker_X": float(parts[4]),
                        "Striker_Z": float(parts[5]),
                        "Defender_X": float(parts[6]),
                        "Defender_Z": float(parts[7]),
                        "Team_Size": float(parts[8]) if len(parts) > 8 else 0.0,
                        "Formation_ID": float(parts[9]) if len(parts) > 9 else 0.0,
                        "Scenario_Seed": float(parts[10]) if len(parts) > 10 else 0.0,
                        "Nearest_TM": float(parts[11]) if len(parts) > 11 else 0.0,
                        "Nearest_OP": float(parts[12]) if len(parts) > 12 else 0.0,
                        "Angle_Goal": float(parts[13]) if len(parts) > 13 else 0.0,
                        "Formation_W": float(parts[14]) if len(parts) > 14 else 0.0,
                        "Formation_H": float(parts[15]) if len(parts) > 15 else 0.0,
                        "Scenario_ID": scenario_hash,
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


def resolve_log_files(log_files_arg, base_dir=None):
    """
    Resolve --log-files to a list of existing file paths.
    Accepts comma-separated list or glob pattern.
    Relative paths are resolved against base_dir (default: cwd).
    """
    if not log_files_arg:
        return []
    base_dir = base_dir or os.getcwd()
    parts = [p.strip() for p in log_files_arg.split(",") if p.strip()]
    resolved = []
    for p in parts:
        # Resolve relative paths against base_dir
        if not os.path.isabs(p) and not (len(p) > 1 and p[1] == ":"):
            search_path = os.path.join(base_dir, p)
        else:
            search_path = p
        if "*" in p or "?" in p:
            matches = glob.glob(search_path)
            if not matches and base_dir != os.getcwd():
                matches = glob.glob(p)
            resolved.extend(matches)
        else:
            if os.path.isfile(search_path):
                resolved.append(os.path.abspath(search_path))
            elif os.path.isfile(p):
                resolved.append(os.path.abspath(p))
    return sorted(set(resolved))


def load_all_logs(log_paths):
    """Parse multiple log files and concatenate into one DataFrame."""
    dfs = []
    for path in log_paths:
        df = parse_log(path)
        if not df.empty:
            dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    # Rename columns to FEATURE_COLS
    combined = combined.rename(columns=LOG_TO_FEATURE)
    return combined


# ---------------------------------------------------------------------------
#  2. Train Random Forest models with proper ML methodology
# ---------------------------------------------------------------------------

N_FOLDS = 5
RANDOM_STATE = 42

# Hyperparameter search spaces for RandomizedSearchCV
CLF_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [5, 10, 15, 20, None],
    "min_samples_split": [2, 4, 6, 10],
    "min_samples_leaf": [1, 2, 4],
}

REG_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [5, 10, 15, 20, None],
    "min_samples_split": [2, 4, 6, 10],
    "min_samples_leaf": [1, 2, 4],
}


def train_models(df, do_tuning=True):
    """
    Train:
        1. RandomForestClassifier — predicts is_goal (binary)
        2. RandomForestRegressor  — predicts time_elapsed (seconds)

    Uses 5-fold stratified cross-validation and optionally RandomizedSearchCV.
    Returns (clf, reg, metadata_dict).
    """
    X = df[FEATURE_COLS].fillna(0.0).values
    y_cls = df["is_goal"].values
    y_reg = df["time_elapsed"].values

    # Stratified 5-fold CV (or KFold when too few samples per class)
    n_samples = len(y_cls)
    min_class_count = pd.Series(y_cls).value_counts().min()
    n_splits = min(N_FOLDS, n_samples // 2)
    n_splits = max(2, n_splits)
    if min_class_count >= n_splits:
        cv_cls = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    else:
        cv_cls = KFold(n_splits=min(2, n_samples - 1) or 2, shuffle=True, random_state=RANDOM_STATE)
    cv_reg = KFold(n_splits=min(n_splits, n_samples - 1) or 2, shuffle=True, random_state=RANDOM_STATE)

    metadata = {
        "date": datetime.now().isoformat(),
        "data_size": len(df),
        "cv_scores_mean": {},
        "cv_scores_std": {},
        "best_params": {},
        "feature_importances": {},
    }

    # --- Classifier ---
    if do_tuning:
        clf_base = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
        search_clf = RandomizedSearchCV(
            clf_base,
            param_distributions=CLF_PARAM_DIST,
            n_iter=20,
            cv=cv_cls,
            scoring="accuracy",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
        )
        search_clf.fit(X, y_cls)
        clf = search_clf.best_estimator_
        metadata["best_params"]["classifier"] = search_clf.best_params_
        metadata["cv_scores_mean"]["classifier"] = float(search_clf.cv_results_["mean_test_score"].max())
        metadata["cv_scores_std"]["classifier"] = float(
            search_clf.cv_results_["std_test_score"][search_clf.best_index_]
        )
    else:
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        cv_scores = cross_val_score(clf, X, y_cls, cv=cv_cls, scoring="accuracy", n_jobs=-1)
        clf.fit(X, y_cls)
        metadata["cv_scores_mean"]["classifier"] = float(cv_scores.mean())
        metadata["cv_scores_std"]["classifier"] = float(cv_scores.std())
        metadata["best_params"]["classifier"] = {}

    metadata["feature_importances"]["classifier"] = {
        f: float(v) for f, v in zip(FEATURE_COLS, clf.feature_importances_)
    }

    # --- Regressor ---
    if do_tuning:
        reg_base = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
        search_reg = RandomizedSearchCV(
            reg_base,
            param_distributions=REG_PARAM_DIST,
            n_iter=20,
            cv=cv_reg,
            scoring="neg_mean_absolute_error",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
        )
        search_reg.fit(X, y_reg)
        reg = search_reg.best_estimator_
        metadata["best_params"]["regressor"] = search_reg.best_params_
        metadata["cv_scores_mean"]["regressor"] = float(-search_reg.best_score_)
        metadata["cv_scores_std"]["regressor"] = float(
            search_reg.cv_results_["std_test_score"][search_reg.best_index_]
        )
    else:
        reg = RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        cv_scores = cross_val_score(reg, X, y_reg, cv=cv_reg, scoring="neg_mean_absolute_error", n_jobs=-1)
        reg.fit(X, y_reg)
        metadata["cv_scores_mean"]["regressor"] = float(-cv_scores.mean())
        metadata["cv_scores_std"]["regressor"] = float(cv_scores.std())
        metadata["best_params"]["regressor"] = {}

    metadata["feature_importances"]["regressor"] = {
        f: float(v) for f, v in zip(FEATURE_COLS, reg.feature_importances_)
    }

    # --- Reports ---
    y_cls_pred = clf.predict(X)
    y_reg_pred = reg.predict(X)

    print("=" * 60)
    print("  GOAL CLASSIFIER — Classification Report (full data)")
    print("=" * 60)
    print(classification_report(y_cls, y_cls_pred,
                               labels=[0, 1],
                               target_names=["No Goal", "Goal"],
                               zero_division=0))
    print(f"  CV accuracy (mean ± std): {metadata['cv_scores_mean']['classifier']:.4f} ± "
          f"{metadata['cv_scores_std']['classifier']:.4f}")

    print("=" * 60)
    print("  TIME REGRESSOR — Metrics (full data)")
    print("=" * 60)
    print(f"  MAE  = {mean_absolute_error(y_reg, y_reg_pred):.3f} s")
    print(f"  R²   = {r2_score(y_reg, y_reg_pred):.3f}")
    print(f"  CV MAE (mean ± std): {metadata['cv_scores_mean']['regressor']:.4f} ± "
          f"{metadata['cv_scores_std']['regressor']:.4f} s")

    # --- Feature importance logging ---
    print("=" * 60)
    print("  FEATURE IMPORTANCES")
    print("=" * 60)
    print(f"  {'Feature':<14} {'Classifier':>12} {'Regressor':>12}")
    print("  " + "-" * 40)
    for fname in FEATURE_COLS:
        imp_c = metadata["feature_importances"]["classifier"][fname]
        imp_r = metadata["feature_importances"]["regressor"][fname]
        print(f"  {fname:<14} {imp_c:>12.4f} {imp_r:>12.4f}")
    print()

    return clf, reg, metadata


def compute_learning_curves(clf, reg, X, y_cls, y_reg, output_dir):
    """Compute and optionally plot learning curves (train/val accuracy at different sizes)."""
    n_samples = len(y_cls)
    if n_samples < 4:
        return {"train_sizes": [], "classifier": {}, "regressor": {}}
    train_sizes = np.linspace(0.1, 1.0, 10)
    n_splits = min(N_FOLDS, max(2, n_samples // 2))
    min_class = pd.Series(y_cls).value_counts().min()
    cv_cls = (
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        if min_class >= n_splits
        else KFold(n_splits=2, shuffle=True, random_state=RANDOM_STATE)
    )
    cv_reg = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    train_sizes_abs, train_scores_clf, val_scores_clf = learning_curve(
        clf, X, y_cls, train_sizes=train_sizes, cv=cv_cls, n_jobs=-1
    )
    _, train_scores_reg, val_scores_reg = learning_curve(
        reg, X, y_reg, train_sizes=train_sizes, cv=cv_reg, n_jobs=-1
    )

    # Use neg MAE for regressor (learning_curve uses score, higher is better)
    from sklearn.model_selection import cross_val_score
    # For regressor we want MAE, so we'll store -MAE as "score" for consistency
    # learning_curve returns R² by default for regressor - that's fine

    metadata_lc = {
        "train_sizes": train_sizes_abs.tolist(),
        "classifier": {
            "train_mean": train_scores_clf.mean(axis=1).tolist(),
            "train_std": train_scores_clf.std(axis=1).tolist(),
            "val_mean": val_scores_clf.mean(axis=1).tolist(),
            "val_std": val_scores_clf.std(axis=1).tolist(),
        },
        "regressor": {
            "train_mean": train_scores_reg.mean(axis=1).tolist(),
            "train_std": train_scores_reg.std(axis=1).tolist(),
            "val_mean": val_scores_reg.mean(axis=1).tolist(),
            "val_std": val_scores_reg.std(axis=1).tolist(),
        },
    }
    return metadata_lc


def save_confusion_matrix(clf, X, y_cls, output_path):
    """Save confusion matrix as PNG."""
    y_pred = clf.predict(X)
    cm = confusion_matrix(y_cls, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Goal", "Goal"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Confusion Matrix — Goal Classifier")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Confusion matrix saved to: {output_path}")


# ---------------------------------------------------------------------------
#  3. Main
# ---------------------------------------------------------------------------

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(
        description="Train ML surrogate models for RoboCup statistical analysis."
    )
    parser.add_argument(
        "log_path",
        nargs="?",
        default=None,
        help="Single log file path (legacy positional arg, overridden by --log-files)",
    )
    parser.add_argument(
        "--log-files",
        default="game_stats.log,synthetic_game_stats.log",
        help="Comma-separated list of log files or glob pattern. Default: game_stats.log,synthetic_game_stats.log",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory to save models and metadata. Default: models/",
    )
    parser.add_argument(
        "--no-tuning",
        action="store_true",
        help="Skip hyperparameter search for faster training.",
    )
    args = parser.parse_args()

    # Resolve log files: positional overrides --log-files if provided
    if args.log_path:
        log_paths = [os.path.abspath(args.log_path)] if os.path.isfile(args.log_path) else []
        if not log_paths and not os.path.isabs(args.log_path):
            alt = os.path.join(script_dir, args.log_path)
            if os.path.isfile(alt):
                log_paths = [os.path.abspath(alt)]
    else:
        log_paths = resolve_log_files(args.log_files, base_dir=script_dir)

    # If no paths resolved, try default files in script dir
    if not log_paths:
        for name in ["game_stats.log", "synthetic_game_stats.log"]:
            p = os.path.join(script_dir, name)
            if os.path.isfile(p):
                log_paths.append(p)
        if not log_paths:
            # Last resort: single default
            log_paths = [os.path.join(script_dir, "game_stats.log")]

    print(f"[INFO] Reading log files: {log_paths}")
    df = load_all_logs(log_paths)

    if df.empty:
        print("[ERROR] No completed episodes found in the log file(s).")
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
        df_extra = df.iloc[:1].copy()
        df_extra["is_goal"] = 1 - df_extra["is_goal"].values[0]
        df = pd.concat([df, df_extra], ignore_index=True)

    do_tuning = not args.no_tuning
    clf, reg, metadata = train_models(df, do_tuning=do_tuning)

    # Output directory
    out_dir = os.path.join(script_dir, args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Timestamp for versioning
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save versioned models
    goal_versioned = os.path.join(out_dir, f"goal_model_{ts}.joblib")
    time_versioned = os.path.join(out_dir, f"time_model_{ts}.joblib")
    joblib.dump(clf, goal_versioned)
    joblib.dump(reg, time_versioned)
    print(f"[INFO] Classifier saved to: {goal_versioned}")
    print(f"[INFO] Regressor  saved to: {time_versioned}")

    # Save latest copies (for backward compatibility / generate_analysis)
    goal_latest = os.path.join(out_dir, "goal_model_latest.joblib")
    time_latest = os.path.join(out_dir, "time_model_latest.joblib")
    shutil.copy2(goal_versioned, goal_latest)
    shutil.copy2(time_versioned, time_latest)
    print(f"[INFO] Latest copies: {goal_latest}, {time_latest}")

    # Learning curves
    X = df[FEATURE_COLS].fillna(0.0).values
    y_cls = df["is_goal"].values
    y_reg = df["time_elapsed"].values
    lc_meta = compute_learning_curves(clf, reg, X, y_cls, y_reg, out_dir)
    metadata["learning_curves"] = lc_meta

    # Confusion matrix
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    save_confusion_matrix(clf, X, y_cls, cm_path)

    # Save metadata JSON
    meta_path = os.path.join(out_dir, f"training_metadata_{ts}.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[INFO] Metadata saved to: {meta_path}")

    # Also save metadata for "latest" run
    meta_latest = os.path.join(out_dir, "training_metadata_latest.json")
    shutil.copy2(meta_path, meta_latest)

    print("[DONE] Training complete. Run generate_analysis.py next.")
    print("       (Update generate_analysis.py to load from models/goal_model_latest.joblib if needed)")


if __name__ == "__main__":
    main()
