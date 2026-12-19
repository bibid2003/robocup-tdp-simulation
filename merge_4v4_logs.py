"""
Merge ALL 4v4 center scenario logs into a single folder:
  logs_4v4_center/
    game_stats_member5.log      — all game data (team_size=3 only)
    aggression_member5.log      — all aggression data

Episode IDs are renumbered sequentially 1..N.
"""
import os, glob

base = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(base, "logs_4v4_center")
os.makedirs(out_dir, exist_ok=True)

# ── 1. Merge game_stats logs ──────────────────────────────────────
game_files = sorted(glob.glob(os.path.join(base, "game_stats*.log")))
print(f"Scanning {len(game_files)} game_stats files ...")

all_pairs = []
for fpath in game_files:
    pending_start = None
    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("EPISODE_START"):
                parts = line.split(",")
                try:
                    team_size = int(parts[8])
                except (IndexError, ValueError):
                    pending_start = None
                    continue
                if team_size == 3:
                    pending_start = line
                else:
                    pending_start = None
            elif line.startswith("EPISODE_END") and pending_start is not None:
                all_pairs.append((pending_start, line))
                pending_start = None

# Write merged game stats
out_game = os.path.join(out_dir, "game_stats_member5.log")
with open(out_game, "w", encoding="utf-8") as f:
    for i, (start_line, end_line) in enumerate(all_pairs, 1):
        s_parts = start_line.split(",")
        s_parts[1] = str(i)
        f.write(",".join(s_parts) + "\n")
        e_parts = end_line.split(",")
        e_parts[1] = str(i)
        f.write(",".join(e_parts) + "\n")

print(f"  -> {out_game}")
print(f"     {len(all_pairs)} completed 4v4 episodes")

# ── 2. Merge aggression logs ─────────────────────────────────────
aggr_files = sorted(glob.glob(os.path.join(base, "aggression_stats*.log")))
# Also include the previously merged one if it exists
prev_aggr = os.path.join(base, "aggression_member5.log")
if os.path.isfile(prev_aggr) and prev_aggr not in aggr_files:
    aggr_files.append(prev_aggr)
print(f"\nScanning {len(aggr_files)} aggression files ...")

aggr_lines = []
seen = set()  # Deduplicate by (outcome, elapsed) tuple
for fpath in aggr_files:
    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("EPISODE_AGGRESSION"):
                parts = line.split(",")
                # Use outcome+elapsed+speed as dedup key
                key = (parts[2], parts[3], parts[4]) if len(parts) >= 5 else line
                if key not in seen:
                    seen.add(key)
                    aggr_lines.append(line)

# Write merged aggression
out_aggr = os.path.join(out_dir, "aggression_member5.log")
with open(out_aggr, "w", encoding="utf-8") as f:
    for i, line in enumerate(aggr_lines, 1):
        parts = line.split(",")
        parts[1] = str(i)
        f.write(",".join(parts) + "\n")

print(f"  -> {out_aggr}")
print(f"     {len(aggr_lines)} aggression records")

# ── Summary ──────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  MERGED INTO: {out_dir}")
print(f"{'='*55}")
print(f"  game_stats_member5.log  : {len(all_pairs):>4} episodes")
print(f"  aggression_member5.log  : {len(aggr_lines):>4} records")
print(f"{'='*55}")
