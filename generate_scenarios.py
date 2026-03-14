#!/usr/bin/env python3
"""
Generate a scenario_config.json with grid-based 1v1/2v2/4v4 setups.

Usage:
  python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 \
      --grid-x 5 --grid-z 3 --seed 42 --shuffle
"""

import argparse
import json
import math
import random

PITCH_X_HALF = 6.5
PITCH_Z_HALF = 4.5
BALL_Y = 0.05
ROBOT_Y = 0.33
GK_X = 4.7
FIELD_X = 2.0


def linspace(lo, hi, n):
    if n <= 1:
        return [(lo + hi) * 0.5]
    step = (hi - lo) / float(n - 1)
    return [lo + i * step for i in range(n)]


def formation_offsets(formation_id):
    if int(formation_id) == 1:
        return [-1.2, 0.0, 1.2]
    return [-0.6, 0.0, 0.6]


def robot_rot(team_id):
    return [0.0, 1.0, 0.0, 0.0] if team_id == 0 else [0.0, 1.0, 0.0, math.pi]


def assign_team_positions(team_id, team_size, formation_id):
    sign = -1.0 if team_id == 0 else 1.0
    offsets = formation_offsets(formation_id)[:team_size]
    positions = []
    for z in offsets:
        positions.append([sign * FIELD_X, ROBOT_Y, z])
    return positions


def add_team_robots(scenario, team_id, team_size, formation_id):
    rid_base = 0 if team_id == 0 else 4
    rot = robot_rot(team_id)

    # Goalkeeper
    gk_rid = f"NAO{rid_base}"
    scenario["robots"][gk_rid] = {
        "t": [(-1.0 if team_id == 0 else 1.0) * GK_X, ROBOT_Y, 0.0],
        "rot": rot,
    }

    # Field players
    positions = assign_team_positions(team_id, team_size, formation_id)
    for i, pos in enumerate(positions, start=1):
        rid = f"NAO{rid_base + i}"
        scenario["robots"][rid] = {"t": pos, "rot": rot}


def build_scenarios(team_sizes, grid_x, grid_z, seed, shuffle):
    scenarios = []
    rng = random.Random(seed)

    xs = linspace(-PITCH_X_HALF + 0.5, PITCH_X_HALF - 0.5, grid_x)
    zs = linspace(-PITCH_Z_HALF + 0.5, PITCH_Z_HALF - 0.5, grid_z)

    idx = 0
    for team_size in team_sizes:
        for formation_id in (0, 1):
            for ix, bx in enumerate(xs):
                for iz, bz in enumerate(zs):
                    scenario_id = f"{team_size + 0}v{team_size + 0}_f{formation_id}_x{ix}_z{iz}"
                    scenario = {
                        "scenario_id": scenario_id,
                        "team_size": team_size,
                        "include_goalkeeper": True,
                        "formation_id": formation_id,
                        "seed": seed + idx,
                        "shuffle": True,
                        "ball": [float(bx), BALL_Y, float(bz)],
                        "robots": {},
                    }
                    add_team_robots(scenario, 0, team_size, formation_id)
                    add_team_robots(scenario, 1, team_size, formation_id)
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
    args = parser.parse_args()

    team_sizes = parse_team_sizes(args.team_sizes)
    scenarios = build_scenarios(team_sizes, args.grid_x, args.grid_z, args.seed, args.shuffle)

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
