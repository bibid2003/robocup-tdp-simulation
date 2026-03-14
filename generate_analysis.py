#!/usr/bin/env python3
"""
============================================================================
Phase 3 — generate_analysis.py
Heatmap Generation for RoboCup Statistical Analysis
ENG5325 Robotics TDP — Team 3
============================================================================
This script runs OUTSIDE Webots.  It loads the trained Random Forest models
produced by train_surrogate.py (Phase 2) and generates two pitch-overlay
heatmaps for the manager's statistical report.

Usage:
    python generate_analysis.py

Outputs:
    heatmap_goal_probability.png
    heatmap_time_to_score.png

Dependencies:
    pip install numpy matplotlib seaborn joblib
============================================================================
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import joblib


# ---------------------------------------------------------------------------
#  Pitch dimensions (must match TDP_Supervisor.py)
# ---------------------------------------------------------------------------
PITCH_X_HALF = 6.5      # half-length along X
PITCH_Z_HALF = 4.5      # half-width along Z
GOAL_X = 6.6            # goal-line x
GOAL_Z_HALF = 1.0       # half-width of goal opening

# Default fixed positions for Striker and Defender when sweeping ball
DEFAULT_STRIKER = (2.0, 0.0)
DEFAULT_DEFENDER = (-2.0, 0.0)

# Defaults for team-play features (keep consistent with training)
DEFAULT_TEAM_SIZE = 1
DEFAULT_FORMATION_ID = 0
DEFAULT_SCENARIO_SEED = 0
DEFAULT_NEAREST_TM = 1.0
DEFAULT_NEAREST_OP = 1.5
DEFAULT_FORMATION_W = 1.2
DEFAULT_FORMATION_H = 0.8
DEFAULT_SCENARIO_ID = 0

GRID_RES = 120  # points per axis (120×120 = 14 400 predictions — fast)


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
#  Main
# ---------------------------------------------------------------------------

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    clf_path = os.path.join(script_dir, "goal_classifier.joblib")
    reg_path = os.path.join(script_dir, "time_regressor.joblib")

    if not os.path.isfile(clf_path) or not os.path.isfile(reg_path):
        print("[ERROR] Trained models not found.  Run train_surrogate.py first.")
        print(f"  Expected: {clf_path}")
        print(f"            {reg_path}")
        sys.exit(1)

    print("[INFO] Loading trained models …")
    clf = joblib.load(clf_path)
    reg = joblib.load(reg_path)

    # Build dense grid of ball positions
    xs = np.linspace(-PITCH_X_HALF, PITCH_X_HALF, GRID_RES)
    zs = np.linspace(-PITCH_Z_HALF, PITCH_Z_HALF, GRID_RES)
    XX, ZZ = np.meshgrid(xs, zs)

    # Feature matrix: Ball_X, Ball_Z, Striker_X, Striker_Z, Defender_X, Defender_Z,
    #                 Team_Size, Formation_ID, Scenario_Seed, Nearest_TM, Nearest_OP,
    #                 Angle_Goal, Formation_W, Formation_H, Scenario_ID
    angle_goal = np.arctan2(0.0 - ZZ.ravel(), GOAL_X - XX.ravel())

    grid_flat = np.column_stack([
        XX.ravel(),
        ZZ.ravel(),
        np.full(XX.size, DEFAULT_STRIKER[0]),
        np.full(XX.size, DEFAULT_STRIKER[1]),
        np.full(XX.size, DEFAULT_DEFENDER[0]),
        np.full(XX.size, DEFAULT_DEFENDER[1]),
        np.full(XX.size, DEFAULT_TEAM_SIZE),
        np.full(XX.size, DEFAULT_FORMATION_ID),
        np.full(XX.size, DEFAULT_SCENARIO_SEED),
        np.full(XX.size, DEFAULT_NEAREST_TM),
        np.full(XX.size, DEFAULT_NEAREST_OP),
        angle_goal,
        np.full(XX.size, DEFAULT_FORMATION_W),
        np.full(XX.size, DEFAULT_FORMATION_H),
        np.full(XX.size, DEFAULT_SCENARIO_ID),
    ])

    print(f"[INFO] Predicting over {GRID_RES}×{GRID_RES} = {XX.size} grid points …")

    # Goal probability (use predict_proba with class index 1 = goal)
    prob = clf.predict_proba(grid_flat)[:, 1].reshape(XX.shape)

    # Expected time to score
    time_pred = reg.predict(grid_flat).reshape(XX.shape)

    # --- Heatmap 1: Goal Probability ---
    fig1, ax1 = plt.subplots(figsize=(11, 7))
    ax1.set_facecolor("#2e7d32")
    im1 = ax1.pcolormesh(XX, ZZ, prob, cmap="RdYlGn", shading="auto",
                          vmin=0.0, vmax=1.0, alpha=0.85)
    draw_pitch(ax1, title="Probability of Scoring from Ball Position")
    cbar1 = fig1.colorbar(im1, ax=ax1, shrink=0.75, pad=0.02)
    cbar1.set_label("P(Goal)", fontsize=11)
    fig1.tight_layout()
    out1 = os.path.join(script_dir, "heatmap_goal_probability.png")
    fig1.savefig(out1, dpi=180)
    print(f"[INFO] Saved: {out1}")

    # --- Heatmap 2: Expected Time to Score ---
    fig2, ax2 = plt.subplots(figsize=(11, 7))
    ax2.set_facecolor("#2e7d32")
    im2 = ax2.pcolormesh(XX, ZZ, time_pred, cmap="coolwarm_r",
                          shading="auto", alpha=0.85)
    draw_pitch(ax2, title="Expected Time to Score (seconds)")
    cbar2 = fig2.colorbar(im2, ax=ax2, shrink=0.75, pad=0.02)
    cbar2.set_label("Time (s)", fontsize=11)
    fig2.tight_layout()
    out2 = os.path.join(script_dir, "heatmap_time_to_score.png")
    fig2.savefig(out2, dpi=180)
    print(f"[INFO] Saved: {out2}")

    plt.show()
    print("[DONE] Analysis complete.")


if __name__ == "__main__":
    main()
