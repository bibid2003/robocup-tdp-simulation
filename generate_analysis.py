#!/usr/bin/env python3
"""
============================================================================
Phase 3 — generate_analysis.py
Heatmap Generation for RoboCup Statistical Analysis
ENG5325 Robotics TDP — Team 3
============================================================================
This script runs OUTSIDE Webots.  It loads the trained Random Forest models
produced by train_surrogate.py (Phase 2) and generates pitch-overlay
heatmaps and analysis charts for the manager's statistical report.

Usage:
    python generate_analysis.py [options]

Options:
    --model-dir DIR    Directory containing .joblib models (default: models/)
    --output FILE      Output HTML report path (default: analysis_report.html)
    --log-file FILE    Log file for outcome analysis (game_stats.log format)

Outputs:
    analysis_report.html (HTML with embedded base64 PNG plots)

Dependencies:
    pip install numpy matplotlib joblib
============================================================================
"""

import argparse
import base64
import io
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import joblib

_CONTROLLERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TDP_Simu", "controllers")
if _CONTROLLERS not in sys.path:
    sys.path.insert(0, _CONTROLLERS)
from common.constants import PITCH_X_HALF, PITCH_Z_HALF, GOAL_X, GOAL_Z_HALF

# Default fixed positions for Striker and Defender when sweeping ball
DEFAULT_STRIKER = (2.0, 0.0)
DEFAULT_DEFENDER = (-2.0, 0.0)

# Defaults for team-play features (keep consistent with training)
DEFAULT_FORMATION_ID = 0
DEFAULT_SCENARIO_SEED = 0
DEFAULT_NEAREST_TM = 1.0
DEFAULT_NEAREST_OP = 1.5
DEFAULT_FORMATION_W = 1.2
DEFAULT_FORMATION_H = 0.8
DEFAULT_SCENARIO_ID = 0

GRID_X = 100
GRID_Z = 60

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


# ---------------------------------------------------------------------------
#  Helper: draw pitch markings
# ---------------------------------------------------------------------------

def draw_pitch(ax, title=""):
    """Draw a simplified top-down RoboCup pitch on the given axes."""
    ax.set_xlim(-PITCH_X_HALF - 0.5, PITCH_X_HALF + 0.5)
    ax.set_ylim(-PITCH_Z_HALF - 0.5, PITCH_Z_HALF + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("X  (pitch length, metres)")
    ax.set_ylabel("Z  (pitch width, metres)")
    ax.set_title(title, fontsize=13, fontweight="bold")

    # Pitch outline
    pitch_rect = patches.Rectangle(
        (-PITCH_X_HALF, -PITCH_Z_HALF),
        2 * PITCH_X_HALF, 2 * PITCH_Z_HALF,
        linewidth=1.5, edgecolor="white", facecolor="none"
    )
    ax.add_patch(pitch_rect)

    # Centre line
    ax.plot([0, 0], [-PITCH_Z_HALF, PITCH_Z_HALF], "w-", linewidth=1)

    # Centre circle
    centre_circle = plt.Circle((0, 0), 1.5, color="white",
                               fill=False, linewidth=1)
    ax.add_patch(centre_circle)

    # Goals
    for sign in (-1, 1):
        gx = sign * GOAL_X
        ax.plot([gx, gx], [-GOAL_Z_HALF, GOAL_Z_HALF],
                color="yellow", linewidth=3, solid_capstyle="round")

    # Mark default striker / defender positions
    ax.plot(*DEFAULT_STRIKER, "r^", markersize=10, label="Striker (fixed)",
            markeredgecolor="white", markeredgewidth=0.8)
    ax.plot(*DEFAULT_DEFENDER, "bs", markersize=10, label="Defender (fixed)",
            markeredgecolor="white", markeredgewidth=0.8)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.7)


# ---------------------------------------------------------------------------
#  Model loading
# ---------------------------------------------------------------------------

def find_model(model_dir, names):
    """Return first existing path from names."""
    for name in names:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            return path
    return None


def load_models(model_dir, script_dir):
    """Load goal classifier and time regressor from model_dir (with script_dir fallback)."""
    clf_names = ["goal_model_latest.joblib", "goal_model.joblib",
                 "goal_classifier.joblib"]
    reg_names = ["time_model_latest.joblib", "time_model.joblib",
                 "time_regressor.joblib"]

    search_dirs = [model_dir]
    if model_dir != script_dir:
        search_dirs.append(script_dir)

    clf_path = reg_path = None
    for d in search_dirs:
        if os.path.isdir(d) or d == script_dir:
            clf_path = find_model(d, clf_names)
            reg_path = find_model(d, reg_names)
            if clf_path and reg_path:
                break

    if not clf_path or not reg_path:
        raise FileNotFoundError(
            f"Models not found in {model_dir} (or {script_dir}). "
            f"Expected goal_model*.joblib and time_model*.joblib (or goal_classifier.joblib, time_regressor.joblib). "
            "Run train_surrogate.py first."
        )

    clf = joblib.load(clf_path)
    reg = joblib.load(reg_path)
    return clf, reg


# ---------------------------------------------------------------------------
#  Feature importance from metadata or model
# ---------------------------------------------------------------------------

def load_feature_importances(model_dir):
    """Load feature importances from metadata JSON or from models."""
    meta_paths = [
        os.path.join(model_dir, "training_metadata.json"),
        os.path.join(model_dir, "metadata.json"),
    ]
    for path in meta_paths:
        if os.path.isfile(path):
            try:
                with open(path, "r") as f:
                    meta = json.load(f)
                imp_clf = meta.get("classifier_importances") or meta.get("goal_importances")
                imp_reg = meta.get("regressor_importances") or meta.get("time_importances")
                names = meta.get("feature_names", FEATURE_COLS)
                if imp_clf is not None and imp_reg is not None:
                    return list(names), np.array(imp_clf), np.array(imp_reg)
                if imp_clf is not None:
                    return list(names), np.array(imp_clf), None
                if imp_reg is not None:
                    return list(names), None, np.array(imp_reg)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"[WARN] Could not parse {path}: {e}")
    return None


def get_importances_from_models(clf, reg):
    """Extract feature importances from loaded RandomForest models."""
    names = FEATURE_COLS
    imp_clf = getattr(clf, "feature_importances_", None)
    imp_reg = getattr(reg, "feature_importances_", None)
    return names, imp_clf, imp_reg


# ---------------------------------------------------------------------------
#  Log parsing for outcome analysis
# ---------------------------------------------------------------------------

def parse_log(log_path):
    """
    Parse game_stats.log into DataFrame-like structure.
    Returns list of dicts with Ball_X, Ball_Z, outcome, is_goal.
    """
    starts = {}
    records = []

    if not os.path.isfile(log_path):
        return records

    with open(log_path, "r") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split(",")

            try:
                if parts[0] == "EPISODE_START" and len(parts) >= 8:
                    eid = int(parts[1])
                    starts[eid] = {
                        "episode_id": eid,
                        "Ball_X": float(parts[2]),
                        "Ball_Z": float(parts[3]),
                        "Striker_X": float(parts[4]), "Striker_Z": float(parts[5]),
                        "Defender_X": float(parts[6]), "Defender_Z": float(parts[7]),
                        "Team_Size": float(parts[8]) if len(parts) > 8 else 1.0,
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
            except (ValueError, IndexError):
                continue

    return records


# ---------------------------------------------------------------------------
#  Plot generation
# ---------------------------------------------------------------------------

def fig_to_base64(fig, dpi=150):
    """Convert matplotlib figure to base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def build_grid_features(team_size):
    """Build feature matrix for grid sweep with given team_size."""
    xs = np.linspace(-PITCH_X_HALF, PITCH_X_HALF, GRID_X)
    zs = np.linspace(-PITCH_Z_HALF, PITCH_Z_HALF, GRID_Z)
    XX, ZZ = np.meshgrid(xs, zs)

    angle_goal = np.arctan2(0.0 - ZZ.ravel(), GOAL_X - XX.ravel())

    grid_flat = np.column_stack([
        XX.ravel(),
        ZZ.ravel(),
        np.full(XX.size, DEFAULT_STRIKER[0]),
        np.full(XX.size, DEFAULT_STRIKER[1]),
        np.full(XX.size, DEFAULT_DEFENDER[0]),
        np.full(XX.size, DEFAULT_DEFENDER[1]),
        np.full(XX.size, team_size),
        np.full(XX.size, DEFAULT_FORMATION_ID),
        np.full(XX.size, DEFAULT_SCENARIO_SEED),
        np.full(XX.size, DEFAULT_NEAREST_TM),
        np.full(XX.size, DEFAULT_NEAREST_OP),
        angle_goal,
        np.full(XX.size, DEFAULT_FORMATION_W),
        np.full(XX.size, DEFAULT_FORMATION_H),
        np.full(XX.size, DEFAULT_SCENARIO_ID),
    ])


    return XX, ZZ, grid_flat


def plot_goal_probability_heatmap(XX, ZZ, prob, title="Probability of Scoring from Ball Position"):
    """Generate goal probability heatmap figure."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("#2e7d32")
    im = ax.pcolormesh(XX, ZZ, prob, cmap="RdYlGn", shading="auto",
                       vmin=0.0, vmax=1.0, alpha=0.85)
    draw_pitch(ax, title=title)
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("P(Goal)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_time_to_score_heatmap(XX, ZZ, time_pred, title="Expected Time to Score (seconds)"):
    """Generate time-to-score heatmap figure."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("#2e7d32")
    im = ax.pcolormesh(XX, ZZ, time_pred, cmap="coolwarm_r",
                       shading="auto", alpha=0.85)
    draw_pitch(ax, title=title)
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("Time (s)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_feature_importance(names, imp_clf, imp_reg):
    """Generate feature importance bar chart."""
    n = len(names)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    if imp_clf is not None:
        ax.bar(x - width / 2, imp_clf, width, label="Goal classifier", color="steelblue")
    if imp_reg is not None:
        ax.bar(x + width / 2, imp_reg, width, label="Time regressor", color="coral", alpha=0.8)

    ax.set_ylabel("Importance")
    ax.set_title("Feature Importance")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_outcome_distribution(records):
    """Bar chart of outcome counts (GOAL_LEFT, GOAL_RIGHT, OUT, etc.)."""
    from collections import Counter
    outcomes = [r["outcome"] for r in records]
    counts = Counter(outcomes)
    labels = list(counts.keys())
    values = [counts[l] for l in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2ecc71" if "GOAL" in l else "#e74c3c" for l in labels]
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("Count")
    ax.set_title("Outcome Distribution (from log)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


def plot_scenario_failure_heatmap(records):
    """
    Heatmap: where do episodes end in OUT vs GOAL.
    For each grid cell, show empirical P(GOAL) from logged episodes.
    """
    if not records:
        return None

    xs = np.linspace(-PITCH_X_HALF, PITCH_X_HALF, GRID_X + 1)
    zs = np.linspace(-PITCH_Z_HALF, PITCH_Z_HALF, GRID_Z + 1)

    ball_x = np.array([r["Ball_X"] for r in records])
    ball_z = np.array([r["Ball_Z"] for r in records])
    is_goal = np.array([r["is_goal"] for r in records])

    # 2D histogram: sum of goals and total count per cell
    H_goal, _, _ = np.histogram2d(ball_x, ball_z, bins=[xs, zs], weights=is_goal)
    H_total, _, _ = np.histogram2d(ball_x, ball_z, bins=[xs, zs], weights=np.ones_like(ball_x))
    H_total = np.maximum(H_total, 1e-10)
    prob_goal = H_goal / H_total

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("#2e7d32")
    im = ax.pcolormesh(xs, zs, prob_goal.T, cmap="RdYlGn", shading="auto",
                       vmin=0.0, vmax=1.0, alpha=0.85)
    draw_pitch(ax, title="Empirical Goal Probability (from logged episodes)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("P(Goal)", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
#  HTML report
# ---------------------------------------------------------------------------

def build_html_report(plots):
    """Build HTML report with embedded base64 PNG images."""
    sections = []
    for title, b64 in plots:
        if b64 is None:
            continue
        sections.append(f"""
        <div class="section">
            <h2>{title}</h2>
            <img src="data:image/png;base64,{b64}" alt="{title}" />
        </div>
        """)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RoboCup Statistical Analysis Report</title>
    <style>
        body {{ font-family: 'Segoe UI', sans-serif; margin: 2rem; background: #1a1a2e; color: #eee; }}
        h1 {{ color: #4ade80; }}
        h2 {{ color: #94a3b8; margin-top: 2rem; }}
        .section {{ margin-bottom: 2rem; }}
        .section img {{ max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.3); }}
    </style>
</head>
<body>
    <h1>RoboCup Statistical Analysis Report</h1>
    <p>Generated by generate_analysis.py</p>
    {''.join(sections)}
</body>
</html>
"""
    return html


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate RoboCup analysis heatmaps and HTML report"
    )
    parser.add_argument(
        "--model-dir",
        default="models/",
        help="Directory containing .joblib models (default: models/)",
    )
    parser.add_argument(
        "--output",
        default="analysis_report.html",
        help="Output HTML report path (default: analysis_report.html)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Log file for outcome analysis (game_stats.log format)",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, args.model_dir) if not os.path.isabs(args.model_dir) else args.model_dir
    output_path = os.path.join(script_dir, args.output) if not os.path.isabs(args.output) else args.output

    # Resolve log path
    log_path = args.log_file
    if log_path is None:
        log_path = os.path.join(script_dir, "game_stats.log")
    elif not os.path.isabs(log_path):
        log_path = os.path.join(script_dir, log_path)

    plots = []

    # --- Load models ---
    print("[INFO] Loading trained models …")
    try:
        clf, reg = load_models(model_dir, script_dir)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    # --- Feature importances ---
    meta_imp = load_feature_importances(model_dir)
    if meta_imp:
        names, imp_clf, imp_reg = meta_imp
    else:
        names, imp_clf, imp_reg = get_importances_from_models(clf, reg)

    if imp_clf is not None or imp_reg is not None:
        fig = plot_feature_importance(names, imp_clf, imp_reg)
        plots.append(("Feature Importance", fig_to_base64(fig)))
        plt.close(fig)

    # --- Overall heatmaps (team_size=1) ---
    XX, ZZ, grid_flat = build_grid_features(team_size=1)
    print(f"[INFO] Predicting over {GRID_X}×{GRID_Z} = {grid_flat.shape[0]} grid points …")

    prob = clf.predict_proba(grid_flat)[:, 1].reshape(XX.shape)
    time_pred = reg.predict(grid_flat).reshape(XX.shape)

    fig1 = plot_goal_probability_heatmap(XX, ZZ, prob)
    plots.append(("Overall Goal Probability Heatmap", fig_to_base64(fig1)))
    plt.close(fig1)

    fig2 = plot_time_to_score_heatmap(XX, ZZ, time_pred)
    plots.append(("Overall Time-to-Score Heatmap", fig_to_base64(fig2)))
    plt.close(fig2)

    # --- Per-team-size heatmaps ---
    for team_size in [1, 2, 3]:
        XX_ts, ZZ_ts, grid_ts = build_grid_features(team_size=team_size)
        prob_ts = clf.predict_proba(grid_ts)[:, 1].reshape(XX_ts.shape)
        time_ts = reg.predict(grid_ts).reshape(XX_ts.shape)

        fig_goal = plot_goal_probability_heatmap(
            XX_ts, ZZ_ts, prob_ts,
            title=f"Goal Probability (Team Size = {team_size})"
        )
        plots.append((f"Goal Probability (Team Size = {team_size})", fig_to_base64(fig_goal)))
        plt.close(fig_goal)

    # --- Outcome analysis from log ---
    records = parse_log(log_path)
    if records:
        print(f"[INFO] Parsed {len(records)} episodes from log for outcome analysis.")

        fig_out = plot_outcome_distribution(records)
        plots.append(("Outcome Distribution", fig_to_base64(fig_out)))
        plt.close(fig_out)

        fig_fail = plot_scenario_failure_heatmap(records)
        if fig_fail is not None:
            plots.append(("Scenario Failure Heatmap (OUT vs GOAL)", fig_to_base64(fig_fail)))
            plt.close(fig_fail)
    else:
        print("[WARN] No log data for outcome analysis. Use --log-file to specify a log.")

    # --- Write HTML ---
    html = build_html_report(plots)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[INFO] Saved: {output_path}")
    print("[DONE] Analysis complete.")


if __name__ == "__main__":
    main()
