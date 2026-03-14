#!/usr/bin/env python3
"""
============================================================================
Synthetic Training Data Generator for RoboCup Surrogate Model
ENG5325 Robotics TDP — Team 3
============================================================================
Generates synthetic game_stats.log compatible with train_surrogate.py using
a simplified physics model. Output format matches EPISODE_START/EPISODE_END
from the real TDP_Logger.

Usage:
    python generate_synthetic_data.py
    python generate_synthetic_data.py --count 10000 --out my_synthetic.log --seed 42

Features (15): ball_x, ball_z, striker_x, striker_z, defender_x, defender_z,
               team_size, formation_id, seed, nearest_tm, nearest_op,
               angle_goal, formation_w, formation_h, scenario_hash
============================================================================
"""

import argparse
import math
import os
import random
import sys
import zlib

_CONTROLLERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TDP_Simu", "controllers")
if _CONTROLLERS not in sys.path:
    sys.path.insert(0, _CONTROLLERS)
from common.constants import (
    PITCH_X_HALF,
    PITCH_Z_HALF,
    GOAL_X,
    GOAL_Z_HALF,
    ROBOT_Y,
    BALL_Y,
)


def _d2(ax, az, bx, bz):
    """Euclidean distance in XZ plane."""
    return math.hypot(bx - ax, bz - az)


def _angle_to_goal(bx, bz):
    """Angle from ball to goal (positive X)."""
    return math.atan2(0.0 - bz, GOAL_X - bx)


def generate_episode(episode_id, rng):
    """
    Generate one synthetic episode with 15 features and simulated outcome.
    Returns (episode_id, features_dict, outcome, elapsed_seconds).
    """
    # 1. Random ball position on pitch
    ball_x = rng.uniform(-PITCH_X_HALF, PITCH_X_HALF)
    ball_z = rng.uniform(-PITCH_Z_HALF, PITCH_Z_HALF)

    # 2. Striker 0.5–2.0 m from ball, random angle
    dist_striker = rng.uniform(0.5, 2.0)
    angle_striker = rng.uniform(0, 2 * math.pi)
    striker_x = ball_x + dist_striker * math.cos(angle_striker)
    striker_z = ball_z + dist_striker * math.sin(angle_striker)
    # Clamp to pitch
    striker_x = max(-PITCH_X_HALF, min(PITCH_X_HALF, striker_x))
    striker_z = max(-PITCH_Z_HALF, min(PITCH_Z_HALF, striker_z))

    # 3. Defender: either between ball and goal, or random
    if rng.random() < 0.6:
        # Between ball and goal (intercepting)
        t = rng.uniform(0.3, 0.9)
        defender_x = ball_x + t * (GOAL_X - ball_x) + rng.uniform(-0.5, 0.5)
        defender_z = ball_z + rng.uniform(-0.8, 0.8)
    else:
        defender_x = rng.uniform(-PITCH_X_HALF, PITCH_X_HALF)
        defender_z = rng.uniform(-PITCH_Z_HALF, PITCH_Z_HALF)
    defender_x = max(-PITCH_X_HALF, min(PITCH_X_HALF, defender_x))
    defender_z = max(-PITCH_Z_HALF, min(PITCH_Z_HALF, defender_z))

    # 4. Team/formation metadata
    team_size = rng.randint(1, 4)
    formation_id = rng.randint(0, 3)
    seed = rng.randint(0, 99999)

    # 5. nearest_tm, nearest_op — simulate other players
    n_tm = max(0, team_size - 1)
    n_op = team_size
    if n_tm > 0:
        tm_offsets = [(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(n_tm)]
        nearest_tm = min(
            _d2(striker_x, striker_z, striker_x + dx, striker_z + dz)
            for dx, dz in tm_offsets
        )
    else:
        nearest_tm = 0.0
    if n_op > 0:
        op_offsets = [(rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(n_op)]
        nearest_op = min(
            _d2(striker_x, striker_z, striker_x + dx, striker_z + dz)
            for dx, dz in op_offsets
        )
    else:
        nearest_op = 0.0

    # 6. angle_goal
    angle_goal = _angle_to_goal(ball_x, ball_z)

    # 7. formation_w, formation_h — spread of attacking team
    formation_w = rng.uniform(0.5, 3.0)
    formation_h = rng.uniform(0.5, 2.5)

    # 8. scenario_hash
    scenario_id = f"syn_{formation_id}_{team_size}_{seed}"
    scenario_hash = float(zlib.crc32(scenario_id.encode("utf-8")) & 0xFFFFFFFF)

    features = {
        "ball_x": ball_x,
        "ball_z": ball_z,
        "striker_x": striker_x,
        "striker_z": striker_z,
        "defender_x": defender_x,
        "defender_z": defender_z,
        "team_size": team_size,
        "formation_id": formation_id,
        "seed": seed,
        "nearest_tm": nearest_tm,
        "nearest_op": nearest_op,
        "angle_goal": angle_goal,
        "formation_w": formation_w,
        "formation_h": formation_h,
        "scenario_hash": scenario_hash,
        "scenario_id": scenario_id,
    }

    # Simulate outcome
    outcome, elapsed = _simulate_outcome(features, rng)
    return episode_id, features, outcome, elapsed


def _simulate_outcome(feats, rng):
    """
    Simplified physics: P(goal) increases when ball closer to goal,
    striker close to ball, defender far from ball-goal line, good angle.
    P(out) ~ 20% base rate. Time ∝ distance to goal.
    """
    bx, bz = feats["ball_x"], feats["ball_z"]
    sx, sz = feats["striker_x"], feats["striker_z"]
    dx, dz = feats["defender_x"], feats["defender_z"]

    dist_ball_goal = _d2(bx, bz, GOAL_X, 0)
    dist_striker_ball = _d2(sx, sz, bx, bz)
    angle_goal = feats["angle_goal"]

    # Defender distance from ball-goal line (perpendicular)
    # Line from ball to goal: param t in [0,1]
    gx, gz = GOAL_X, 0.0
    denom = (gx - bx) ** 2 + (gz - bz) ** 2
    if denom > 1e-6:
        t = ((dx - bx) * (gx - bx) + (dz - bz) * (gz - bz)) / denom
        t = max(0, min(1, t))
        proj_x = bx + t * (gx - bx)
        proj_z = bz + t * (gz - bz)
        defender_off_line = _d2(dx, dz, proj_x, proj_z)
    else:
        defender_off_line = _d2(dx, dz, bx, bz)

    # Goal probability factors (0–1)
    # Ball closer to goal -> higher P(goal)
    p_ball = 1.0 - min(1.0, dist_ball_goal / (2 * PITCH_X_HALF))
    # Striker close to ball -> higher P(goal)
    p_striker = max(0, 1.0 - dist_striker_ball / 2.0)
    # Defender far from line -> higher P(goal)
    p_defender = min(1.0, defender_off_line / 1.5)
    # Good angle (small |angle_goal|) -> higher P(goal)
    p_angle = max(0, 1.0 - abs(angle_goal) / (math.pi / 2))

    p_goal_raw = 0.4 * p_ball + 0.25 * p_striker + 0.2 * p_defender + 0.15 * p_angle
    p_goal_raw = max(0.05, min(0.85, p_goal_raw))

    # Base P(out) ~ 20%
    p_out_base = 0.20
    # Out more likely when ball near edges
    edge_factor = 1.0
    if abs(bz) > PITCH_Z_HALF * 0.7 or abs(bx) > PITCH_X_HALF * 0.8:
        edge_factor = 1.5
    p_out = min(0.5, p_out_base * edge_factor)

    # Remaining probability for "no goal, no out" (e.g. timeout) — treat as OUT for simplicity
    p_no_goal = 1.0 - p_goal_raw - p_out
    if p_no_goal < 0:
        p_out += p_no_goal
        p_no_goal = 0
    p_goal = p_goal_raw

    # Add noise
    noise = rng.gauss(0, 0.08)
    p_goal = max(0.02, min(0.95, p_goal + noise))
    p_out = max(0.05, min(0.45, p_out + rng.gauss(0, 0.03)))

    # Sample outcome
    r = rng.random()
    if r < p_goal:
        outcome = "GOAL_LEFT"
    elif r < p_goal + p_out:
        outcome = "OUT"
    else:
        outcome = "OUT"  # treat "no resolution" as OUT for training

    # Elapsed time: roughly proportional to distance to goal + noise
    base_time = 2.0 + dist_ball_goal * 0.8
    elapsed = base_time + rng.gauss(0, 1.5)
    elapsed = max(0.5, min(30.0, elapsed))

    return outcome, elapsed


def format_episode_start(episode_id, feats):
    """Format EPISODE_START line (17 fields after tag)."""
    return (
        f"EPISODE_START,{episode_id},"
        f"{feats['ball_x']:.4f},{feats['ball_z']:.4f},"
        f"{feats['striker_x']:.4f},{feats['striker_z']:.4f},"
        f"{feats['defender_x']:.4f},{feats['defender_z']:.4f},"
        f"{int(feats['team_size'])},{int(feats['formation_id'])},{int(feats['seed'])},"
        f"{feats['nearest_tm']:.4f},{feats['nearest_op']:.4f},"
        f"{feats['angle_goal']:.6f},{feats['formation_w']:.4f},{feats['formation_h']:.4f},"
        f"{int(feats['scenario_hash'])},{feats['scenario_id']}"
    )


def format_episode_end(episode_id, outcome, elapsed):
    """Format EPISODE_END line."""
    return f"EPISODE_END,{episode_id},{outcome},{elapsed:.4f}"


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic game_stats.log for surrogate model training"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=5000,
        help="Number of episodes to generate (default: 5000)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="synthetic_game_stats.log",
        help="Output log file path (default: synthetic_game_stats.log)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    if args.seed is not None:
        print(f"[INFO] Using seed: {args.seed}")

    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), out_path)

    goals = 0
    with open(out_path, "w") as f:
        for i in range(args.count):
            episode_id, feats, outcome, elapsed = generate_episode(i + 1, rng)
            if outcome in ("GOAL_LEFT", "GOAL_RIGHT"):
                goals += 1
            f.write(format_episode_start(episode_id, feats) + "\n")
            f.write(format_episode_end(episode_id, outcome, elapsed) + "\n")

    print(f"[INFO] Generated {args.count} episodes -> {out_path}")
    print(f"       Goals: {goals}  |  Non-goals: {args.count - goals}")
    print("[DONE] Run train_surrogate.py on this log to train models.")


if __name__ == "__main__":
    main()
