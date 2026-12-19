#!/usr/bin/env python3
"""
Generate scenario_config_4v4_center.json — 4v4 center-field scenarios only.

Ball positions constrained to the center zone (|x| < 2.0, |z| < 2.0).
Team size = 3 (3 field players + 1 GK = 4v4).
Both formations (wide=0, compact=1).

Usage:
    python generate_4v4_center_scenarios.py
    python generate_4v4_center_scenarios.py --grid-x 7 --grid-z 5 --seed 500
"""

import argparse
import json
import math
import random
import os
import sys

_CONTROLLERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TDP_Simu", "controllers")
if _CONTROLLERS not in sys.path:
    sys.path.insert(0, _CONTROLLERS)
from common.constants import BALL_Y, ROBOT_Y, GK_X, FIELD_X


# ── Center zone boundaries ──────────────────────────────────────
CENTER_X_LO = -2.0
CENTER_X_HI = 2.0
CENTER_Z_LO = -2.0
CENTER_Z_HI = 2.0


def linspace(lo, hi, n):
    if n <= 1:
        return [(lo + hi) * 0.5]
    step = (hi - lo) / float(n - 1)
    return [lo + i * step for i in range(n)]


def formation_offsets(formation_id):
    if int(formation_id) == 1:
        return [-0.5, 0.0, 0.5]   # compact
    return [-1.2, 0.0, 1.2]       # wide


def robot_rot(team_id):
    return [0.0, 0.0, 1.0, 0.0] if team_id == 0 else [0.0, 0.0, 1.0, math.pi]


def assign_team_positions(team_id, team_size, formation_id):
    sign = -1.0 if team_id == 0 else 1.0
    offsets = formation_offsets(formation_id)[:team_size]
    return [[sign * FIELD_X, y_off, ROBOT_Y] for y_off in offsets]


def add_team_robots(scenario, team_id, team_size, formation_id,
                    jitter_rng=None, jitter_scale=0.0):
    rid_base = 0 if team_id == 0 else 4
    rot = robot_rot(team_id)

    def _jitter(val):
        if jitter_rng and jitter_scale > 0:
            return val + jitter_rng.uniform(-jitter_scale, jitter_scale)
        return val

    # Goalkeeper
    gk_x = (-1.0 if team_id == 0 else 1.0) * GK_X
    scenario["robots"][f"NAO{rid_base}"] = {
        "t": [_jitter(gk_x), _jitter(0.0), ROBOT_Y],
        "rot": rot,
    }

    # Field players
    positions = assign_team_positions(team_id, team_size, formation_id)
    for i, pos in enumerate(positions):
        rid = f"NAO{rid_base + i + 1}"
        scenario["robots"][rid] = {
            "t": [_jitter(pos[0]), _jitter(pos[1]), ROBOT_Y],
            "rot": rot,
        }


def build_center_scenarios(grid_x, grid_z, seed, jitter_scale=0.15):
    scenarios = []
    rng = random.Random(seed)

    xs = linspace(CENTER_X_LO, CENTER_X_HI, grid_x)
    zs = linspace(CENTER_Z_LO, CENTER_Z_HI, grid_z)

    team_size = 3   # 3 field players + 1 GK = 4v4
    idx = 0

    for formation_id in (0, 1):
        for gx_i, bx in enumerate(xs):
            for gz_i, bz in enumerate(zs):
                scenario_seed = seed + idx
                jitter_rng = random.Random(scenario_seed)

                ball_x = bx + jitter_rng.uniform(-jitter_scale, jitter_scale)
                ball_z = bz + jitter_rng.uniform(-jitter_scale, jitter_scale)
                # Clamp to center zone
                ball_x = max(CENTER_X_LO + 0.1, min(CENTER_X_HI - 0.1, ball_x))
                ball_z = max(CENTER_Z_LO + 0.1, min(CENTER_Z_HI - 0.1, ball_z))

                scenario_id = f"4v4c_f{formation_id}_gx{gx_i}_gz{gz_i}_s{scenario_seed}"

                scenario = {
                    "scenario_id": scenario_id,
                    "team_size": team_size,
                    "include_goalkeeper": True,
                    "formation_id": formation_id,
                    "seed": scenario_seed,
                    "shuffle": True,
                    "ball": [float(ball_x), float(ball_z), BALL_Y],
                    "robots": {},
                }

                add_team_robots(scenario, 0, team_size, formation_id,
                                jitter_rng=jitter_rng, jitter_scale=jitter_scale)
                add_team_robots(scenario, 1, team_size, formation_id,
                                jitter_rng=jitter_rng, jitter_scale=jitter_scale)

                scenarios.append(scenario)
                idx += 1

    rng.shuffle(scenarios)
    return scenarios


def main():
    parser = argparse.ArgumentParser(
        description="Generate 4v4 center-field scenario config"
    )
    parser.add_argument("--out", default="scenario_config_4v4_center.json")
    parser.add_argument("--grid-x", type=int, default=7)
    parser.add_argument("--grid-z", type=int, default=5)
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--jitter-scale", type=float, default=0.15)
    args = parser.parse_args()

    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), out_path)

    scenarios = build_center_scenarios(
        args.grid_x, args.grid_z, args.seed, args.jitter_scale
    )

    payload = {"seed": args.seed, "shuffle": True, "scenarios": scenarios}

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[INFO] Wrote {len(scenarios)} 4v4-center scenarios to {out_path}")
    print(f"       Grid: {args.grid_x}x{args.grid_z} = {args.grid_x * args.grid_z} positions")
    print(f"       Formations: 2 (wide + compact)")
    print(f"       Ball zone: x=[{CENTER_X_LO}, {CENTER_X_HI}], z=[{CENTER_Z_LO}, {CENTER_Z_HI}]")


if __name__ == "__main__":
    main()
