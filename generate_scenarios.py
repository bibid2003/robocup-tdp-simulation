#!/usr/bin/env python3
"""
Generate a scenario_config.json with grid-based 1v1/2v2/3v3 setups.

Generates 5x3 grid ball positions for each of 3 team sizes (1,2,3) and 2 formations
(0=wide, 1=compact) = 90 scenarios minimum. Supports stratified sampling for pitch
zone coverage and optional jitter for positional noise.

Usage:
  python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 \
      --grid-x 5 --grid-z 3 --seed 42 --shuffle
  python generate_scenarios.py --jitter --jitter-scale 0.1
"""

import argparse
import json
import math
import random

import os as _os
import sys as _sys

_CONTROLLERS = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "TDP_Simu", "controllers")
if _CONTROLLERS not in _sys.path:
    _sys.path.insert(0, _CONTROLLERS)
from common.constants import PITCH_X_HALF, PITCH_Z_HALF, BALL_Y, ROBOT_Y, GK_X, FIELD_X


def linspace(lo, hi, n):
    """Return n evenly spaced values from lo to hi (inclusive)."""
    if n <= 1:
        return [(lo + hi) * 0.5]
    step = (hi - lo) / float(n - 1)
    return [lo + i * step for i in range(n)]


def formation_offsets(formation_id):
    """
    Formation 0 ("wide"): field players spread laterally.
    Formation 1 ("compact"): field players clustered near ball (tighter spread).
    """
    if int(formation_id) == 1:
        return [-0.5, 0.0, 0.5]  # compact
    return [-1.2, 0.0, 1.2]  # wide


def robot_rot(team_id):
    # Z-up: yaw rotation is around Z axis
    return [0.0, 0.0, 1.0, 0.0] if team_id == 0 else [0.0, 0.0, 1.0, math.pi]


def assign_team_positions(team_id, team_size, formation_id):
    """
    Assign field player positions. Formation 0 = wide (spread laterally).
    Formation 1 = compact (clustered with tighter lateral spread).
    Z-up coords: [X_along, Y_lateral, Z_height].
    """
    sign = -1.0 if team_id == 0 else 1.0
    offsets = formation_offsets(formation_id)[:team_size]
    return [[sign * FIELD_X, y_off, ROBOT_Y] for y_off in offsets]


def add_team_robots(scenario, team_id, team_size, formation_id, jitter_rng=None, jitter_scale=0.0):
    rid_base = 0 if team_id == 0 else 4
    rot = robot_rot(team_id)

    def _jitter(val, axis):
        if jitter_rng and jitter_scale > 0:
            return val + jitter_rng.uniform(-jitter_scale, jitter_scale)
        return val

    # Goalkeeper – Z-up: [X_along, Y_lateral, Z_height]
    gk_rid = f"NAO{rid_base}"
    gk_x = (-1.0 if team_id == 0 else 1.0) * GK_X
    scenario["robots"][gk_rid] = {
        "t": [_jitter(gk_x, "x"), _jitter(0.0, "y"), ROBOT_Y],
        "rot": rot,
    }

    # Field players – pos = [X, Y_lateral, Z_height]
    positions = assign_team_positions(team_id, team_size, formation_id)
    for i, pos in enumerate(positions):
        rid = f"NAO{rid_base + i + 1}"
        scenario["robots"][rid] = {
            "t": [_jitter(pos[0], "x"), _jitter(pos[1], "y"), ROBOT_Y],
            "rot": rot,
        }


def get_pitch_zone(x, z):
    """Classify a point into pitch zones for stratified sampling."""
    if x < -1.0:
        return "neg_x"
    if x > 1.0:
        return "pos_x"
    if abs(z) > PITCH_Z_HALF * 0.6:
        return "wings"
    if abs(x) < 1.0 and abs(z) < 1.0:
        return "center"
    if abs(x) > PITCH_X_HALF - 2.0:
        return "penalty"
    return "midfield"


def build_stratified_grid(grid_x, grid_z):
    """
    Build a 5x3 grid spanning -PITCH_X_HALF+1 to PITCH_X_HALF-1 (X)
    and -PITCH_Z_HALF+1 to PITCH_Z_HALF-1 (Z). Ensures coverage of all zones.
    """
    x_lo = -PITCH_X_HALF + 1
    x_hi = PITCH_X_HALF - 1
    z_lo = -PITCH_Z_HALF + 1
    z_hi = PITCH_Z_HALF - 1

    xs = linspace(x_lo, x_hi, grid_x)
    zs = linspace(z_lo, z_hi, grid_z)

    # Build grid points with zone labels for stratification verification
    points = []
    for ix, bx in enumerate(xs):
        for iz, bz in enumerate(zs):
            zone = get_pitch_zone(bx, bz)
            points.append((bx, bz, ix, iz, zone))
    return points


def build_scenarios(team_sizes, grid_x, grid_z, seed, shuffle, jitter=False, jitter_scale=0.1):
    scenarios = []
    rng = random.Random(seed)

    grid_points = build_stratified_grid(grid_x, grid_z)

    idx = 0
    for team_size in team_sizes:
        for formation_id in (0, 1):
            for bx, bz, gx, gz, _zone in grid_points:
                scenario_seed = seed + idx
                jitter_rng = random.Random(scenario_seed) if jitter else None

                # Apply jitter to ball position
                if jitter and jitter_scale > 0:
                    ball_x = bx + jitter_rng.uniform(-jitter_scale, jitter_scale)
                    ball_z = bz + jitter_rng.uniform(-jitter_scale, jitter_scale)
                    ball_x = max(-PITCH_X_HALF + 0.5, min(PITCH_X_HALF - 0.5, ball_x))
                    ball_z = max(-PITCH_Z_HALF + 0.5, min(PITCH_Z_HALF - 0.5, ball_z))
                else:
                    ball_x, ball_z = bx, bz

                scenario_id = f"ts{team_size}_f{formation_id}_gx{gx}_gz{gz}_s{scenario_seed}"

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

                add_team_robots(
                    scenario, 0, team_size, formation_id,
                    jitter_rng=jitter_rng, jitter_scale=jitter_scale if jitter else 0.0
                )
                add_team_robots(
                    scenario, 1, team_size, formation_id,
                    jitter_rng=jitter_rng, jitter_scale=jitter_scale if jitter else 0.0
                )

                scenarios.append(scenario)
                idx += 1

    if shuffle:
        rng.shuffle(scenarios)
    return scenarios


def parse_team_sizes(raw):
    out = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value not in (1, 2, 3):
            raise ValueError("team_size must be 1, 2, or 3")
        out.append(value)
    if not out:
        raise ValueError("team_sizes is empty")
    return out


def main():
    parser = argparse.ArgumentParser(description="Generate scenario_config.json")
    parser.add_argument("--out", default="scenario_config.json", help="Output path")
    parser.add_argument("--team-sizes", default="1,2,3", help="Comma list: 1,2,3")
    parser.add_argument("--grid-x", type=int, default=5, help="Grid points along X")
    parser.add_argument("--grid-z", type=int, default=3, help="Grid points along Z")
    parser.add_argument("--seed", type=int, default=42, help="Base seed")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle scenario order")
    parser.add_argument("--jitter", action="store_true", help="Add random positional noise per scenario")
    parser.add_argument("--jitter-scale", type=float, default=0.1, help="Max noise magnitude for jitter (default: 0.1)")
    args = parser.parse_args()

    team_sizes = parse_team_sizes(args.team_sizes)
    scenarios = build_scenarios(
        team_sizes,
        args.grid_x,
        args.grid_z,
        args.seed,
        args.shuffle,
        jitter=args.jitter,
        jitter_scale=args.jitter_scale,
    )

    payload = {
        "seed": args.seed,
        "shuffle": bool(args.shuffle),
        "scenarios": scenarios,
    }

    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote {len(scenarios)} scenarios to {args.out}")


if __name__ == "__main__":
    main()
