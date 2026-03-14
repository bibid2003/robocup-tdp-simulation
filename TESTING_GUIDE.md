# RoboCup Scenario Testing Guide

Step-by-step guide for running scenario-based simulations, collecting data, and running tests. All commands and environment variables reflect the **actual implemented** system.

---

## Prerequisites

- **Webots** R2025a (or compatible)
- **Python 3.10+** with dependencies: `pip install -r requirements.txt`
- Project root: directory containing `generate_scenarios.py`, `TDP_Simu/`, `tests/`

---

## Environment Variables

Set these **before** launching Webots (or the simulation process):

| Variable | Values | Description |
|----------|--------|-------------|
| `DATA_COLLECTION_MODE` | `0` (default), `1` | Enable scenario-driven data collection in TDP_Supervisor |
| `SCENARIO_FILTER_TEAM_SIZES` | e.g. `1,2,3` | Comma-separated team sizes to run (1, 2, or 3) |
| `SCENARIO_FILTER_FORMATION_IDS` | e.g. `0,1` | Comma-separated formation IDs (0=wide, 1=compact) |
| `SCENARIO_FILTER_IDS` | substring | Filter scenarios whose `scenario_id` contains this string |
| `USE_TACTICAL_ADVISOR` | `0` (default), `1` | Enable ML-based shoot/reposition in DynamicFieldPlayer |

### Windows PowerShell

```powershell
$env:DATA_COLLECTION_MODE="1"
$env:SCENARIO_FILTER_TEAM_SIZES="1,2"
$env:SCENARIO_FILTER_FORMATION_IDS="0"
$env:SCENARIO_FILTER_IDS="ts1"
$env:USE_TACTICAL_ADVISOR="1"
```

### Windows CMD

```cmd
set DATA_COLLECTION_MODE=1
set SCENARIO_FILTER_TEAM_SIZES=1,2
set SCENARIO_FILTER_FORMATION_IDS=0
set SCENARIO_FILTER_IDS=ts1
set USE_TACTICAL_ADVISOR=1
```

### Linux / macOS

```bash
export DATA_COLLECTION_MODE=1
export SCENARIO_FILTER_TEAM_SIZES=1,2
export SCENARIO_FILTER_FORMATION_IDS=0
export SCENARIO_FILTER_IDS=ts1
export USE_TACTICAL_ADVISOR=1
```

---

## Step-by-Step Workflow (Per Member)

### Step 1: Generate Scenarios

From project root:

```bash
python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 --grid-x 5 --grid-z 3 --seed 42 --shuffle
```

This creates `scenario_config.json` in the project root. All members should use the same file.

### Step 2: (Optional) Filter Your Subset

Set environment variables to run only your assigned scenarios. Example for Member A (1v1 only):

```powershell
$env:SCENARIO_FILTER_TEAM_SIZES="1"
$env:SCENARIO_FILTER_FORMATION_IDS="0,1"
```

### Step 3: Enable Data Collection

```powershell
$env:DATA_COLLECTION_MODE="1"
```

**Important:** This is an environment variable. Do **not** edit `TDP_Supervisor.py`.

### Step 4: Run Simulation

1. Open Webots
2. File → Open World → `TDP_Simu/worlds/Robotics_TDP_F1.wbt`
3. Press **Run** (or Simulate → Run)

The simulation writes `game_stats.log` at the project root. Existing logs are rotated to `game_stats_YYYYMMDD_HHMMSS.log` at startup.

### Step 5: Save Your Log (for merging)

Rename your log for later merge:

```powershell
Copy-Item game_stats.log game_stats_member1.log
```

### Step 6: Train Models (after collecting data)

```bash
python train_surrogate.py --log-files game_stats.log,synthetic_game_stats.log
```

### Step 7: Generate Analysis

```bash
python generate_analysis.py --log-file game_stats.log
```

Opens `analysis_report.html` in a browser to view heatmaps and metrics.

---

## Quick Reference Commands

All commands assume you are in the project root.

### Scenario Generation

```bash
python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 --grid-x 5 --grid-z 3 --seed 42 --shuffle
python generate_scenarios.py --jitter --jitter-scale 0.1
```

### Synthetic Data

```bash
python generate_synthetic_data.py --count 5000 --out synthetic_game_stats.log --seed 42
```

### Training

```bash
python train_surrogate.py
python train_surrogate.py --log-files game_stats.log,synthetic_game_stats.log --output-dir models/
python train_surrogate.py --no-tuning
```

### Analysis

```bash
python generate_analysis.py
python generate_analysis.py --model-dir models/ --output analysis_report.html --log-file game_stats.log
```

---

## Running Pytest Tests

Tests run **without Webots**. From project root:

```bash
pytest tests/ -v
```

Run specific test files:

```bash
pytest tests/test_integration.py -v
pytest tests/test_train_surrogate.py -v
pytest tests/test_generate_scenarios.py -v
pytest tests/test_tactical_advisor.py -v
pytest tests/test_supervisor_logic.py -v
pytest tests/test_defender_fsm.py -v
pytest tests/test_path_planner.py -v
pytest tests/test_pose2d.py -v
pytest tests/test_constants.py -v
pytest tests/test_logger_features.py -v
```

Run a single test:

```bash
pytest tests/test_integration.py::test_log_parse_and_feature_extraction -v
```

---

## Recommended Work Split (6 Members)

| Member | SCENARIO_FILTER_TEAM_SIZES | Focus |
|--------|----------------------------|-------|
| 1 | `1` | 1v1 center / near-goal |
| 2 | `1` | 1v1 sidelines |
| 3 | `2` | 2v2 center |
| 4 | `2` | 2v2 sidelines |
| 5 | `3` | 3v3 center |
| 6 | `3` | 3v3 sidelines + merge/QA |

---

## Troubleshooting

### No scenarios loaded

- Ensure `scenario_config.json` exists in project root
- Check `SCENARIO_FILTER_*` values match scenario fields (team_size 1–3, formation_id 0–1)

### Empty or missing game_stats.log

- Verify `DATA_COLLECTION_MODE=1` is set **before** starting Webots
- Ensure simulation runs long enough for at least one goal/out

### train_surrogate.py: "No completed episodes found"

- Log must contain matching EPISODE_START and EPISODE_END lines
- Run simulation until episodes complete (goal or ball out)

### Tactical advisor not affecting behavior

- Set `USE_TACTICAL_ADVISOR=1` before launching
- Ensure `models/goal_model_latest.joblib` and `models/time_model_latest.joblib` exist (run `train_surrogate.py` first)
