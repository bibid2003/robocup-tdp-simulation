#!/usr/bin/env python3
"""
Generate synthetic training data for 4v4 center-field scenarios.

Ball positions constrained to center zone (|x| < 2.0, |z| < 2.0).
Always team_size=3 (3 field players + 1 GK = 4v4).

Usage:
    python generate_4v4_center_synthetic.py
    python generate_4v4_center_synthetic.py --count 5000 --out synthetic_4v4_center.log --seed 500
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
from common.constants import PITCH_X_HALF, PITCH_Z_HALF, GOAL_X, GOAL_Z_HALF


# ── Center zone ─────────────────────────────────────────────────
CENTER_X_LO = -2.0
CENTER_X_HI = 2.0
CENTER_Z_LO = -2.0
CENTER_Z_HI = 2.0

TEAM_SIZE = 3  # 3 field players + 1 GK = 4v4


def _d2(ax, az, bx, bz):
    return math.hypot(bx - ax, bz - az)


def _angle_to_goal(bx, bz):
    return math.atan2(0.0 - bz, GOAL_X - bx)


def generate_episode(episode_id, rng):
    # Ball constrained to center zone
    ball_x = rng.uniform(CENTER_X_LO, CENTER_X_HI)
    ball_z = rng.uniform(CENTER_Z_LO, CENTER_Z_HI)

    # Striker 0.5–2.0 m from ball
    dist_s = rng.uniform(0.5, 2.0)
    ang_s = rng.uniform(0, 2 * math.pi)
    striker_x = max(-PITCH_X_HALF, min(PITCH_X_HALF,
                    ball_x + dist_s * math.cos(ang_s)))
    striker_z = max(-PITCH_Z_HALF, min(PITCH_Z_HALF,
                    ball_z + dist_s * math.sin(ang_s)))

    # Defender: 60% between ball and goal, 40% random
    if rng.random() < 0.6:
        t = rng.uniform(0.3, 0.9)
        defender_x = ball_x + t * (GOAL_X - ball_x) + rng.uniform(-0.5, 0.5)
        defender_z = ball_z + rng.uniform(-0.8, 0.8)
    else:
        defender_x = rng.uniform(-PITCH_X_HALF, PITCH_X_HALF)
        defender_z = rng.uniform(-PITCH_Z_HALF, PITCH_Z_HALF)
    defender_x = max(-PITCH_X_HALF, min(PITCH_X_HALF, defender_x))
    defender_z = max(-PITCH_Z_HALF, min(PITCH_Z_HALF, defender_z))

    team_size = TEAM_SIZE
    formation_id = rng.randint(0, 1)
    seed = rng.randint(0, 99999)

    # Nearest teammate / opponent distances
    n_tm = team_size - 1  # 2 other field players
    n_op = team_size      # 3 opponents
    tm_offsets = [(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(n_tm)]
    nearest_tm = min(_d2(striker_x, striker_z,
                         striker_x + dx, striker_z + dz)
                     for dx, dz in tm_offsets) if tm_offsets else 0.0
    op_offsets = [(rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(n_op)]
    nearest_op = min(_d2(striker_x, striker_z,
                         striker_x + dx, striker_z + dz)
                     for dx, dz in op_offsets) if op_offsets else 0.0

    angle_goal = _angle_to_goal(ball_x, ball_z)
    formation_w = rng.uniform(0.5, 3.0)
    formation_h = rng.uniform(0.5, 2.5)

    scenario_id = f"syn4v4c_{formation_id}_{seed}"
    scenario_hash = float(zlib.crc32(scenario_id.encode()) & 0xFFFFFFFF)

    feats = {
        "ball_x": ball_x, "ball_z": ball_z,
        "striker_x": striker_x, "striker_z": striker_z,
        "defender_x": defender_x, "defender_z": defender_z,
        "team_size": team_size, "formation_id": formation_id,
        "seed": seed, "nearest_tm": nearest_tm, "nearest_op": nearest_op,
        "angle_goal": angle_goal,
        "formation_w": formation_w, "formation_h": formation_h,
        "scenario_hash": scenario_hash, "scenario_id": scenario_id,
    }

    outcome, elapsed = _simulate_outcome(feats, rng)
    return episode_id, feats, outcome, elapsed


def _simulate_outcome(feats, rng):
    bx, bz = feats["ball_x"], feats["ball_z"]
    sx, sz = feats["striker_x"], feats["striker_z"]
    dx, dz = feats["defender_x"], feats["defender_z"]

    dist_ball_goal = _d2(bx, bz, GOAL_X, 0)
    dist_striker_ball = _d2(sx, sz, bx, bz)
    angle_goal = feats["angle_goal"]

    # Defender distance from ball-goal line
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

    p_ball = 1.0 - min(1.0, dist_ball_goal / (2 * PITCH_X_HALF))
    p_striker = max(0, 1.0 - dist_striker_ball / 2.0)
    p_defender = min(1.0, defender_off_line / 1.5)
    p_angle = max(0, 1.0 - abs(angle_goal) / (math.pi / 2))

    # Center-field specific: slightly lower base goal probability
    # (ball is further from goal at center)
    p_goal_raw = 0.35 * p_ball + 0.25 * p_striker + 0.22 * p_defender + 0.18 * p_angle
    p_goal_raw = max(0.05, min(0.80, p_goal_raw))

    p_out = min(0.40, 0.18 + rng.gauss(0, 0.03))
    noise = rng.gauss(0, 0.08)
    p_goal = max(0.02, min(0.90, p_goal_raw + noise))

    r = rng.random()
    if r < p_goal:
        outcome = rng.choice(["GOAL_LEFT", "GOAL_RIGHT"])
    else:
        outcome = "OUT"

    base_time = 3.0 + dist_ball_goal * 0.9
    elapsed = max(0.5, min(40.0, base_time + rng.gauss(0, 2.0)))
    return outcome, elapsed


def format_start(eid, f):
    return (
        f"EPISODE_START,{eid},"
        f"{f['ball_x']:.4f},{f['ball_z']:.4f},"
        f"{f['striker_x']:.4f},{f['striker_z']:.4f},"
        f"{f['defender_x']:.4f},{f['defender_z']:.4f},"
        f"{int(f['team_size'])},{int(f['formation_id'])},{int(f['seed'])},"
        f"{f['nearest_tm']:.4f},{f['nearest_op']:.4f},"
        f"{f['angle_goal']:.6f},{f['formation_w']:.4f},{f['formation_h']:.4f},"
        f"{int(f['scenario_hash'])},{f['scenario_id']}"
    )


def format_end(eid, outcome, elapsed):
    return f"EPISODE_END,{eid},{outcome},{elapsed:.4f}"


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic 4v4 center-field training data"
    )
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--out", default="synthetic_4v4_center.log")
    parser.add_argument("--seed", type=int, default=500)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), out_path)

    goals = 0
    with open(out_path, "w") as f:
        for i in range(args.count):
            eid, feats, outcome, elapsed = generate_episode(i + 1, rng)
            if "GOAL" in outcome:
                goals += 1
            f.write(format_start(eid, feats) + "\n")
            f.write(format_end(eid, outcome, elapsed) + "\n")

    print(f"[INFO] Generated {args.count} 4v4-center episodes -> {out_path}")
    print(f"       Goals: {goals}  |  Non-goals: {args.count - goals}")
    print(f"       Ball zone: x=[{CENTER_X_LO}, {CENTER_X_HI}], z=[{CENTER_Z_LO}, {CENTER_Z_HI}]")


if __name__ == "__main__":
    main()
