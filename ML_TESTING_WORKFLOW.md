# RoboCup ML Testing Workflow

This document describes the **actual implemented** ML pipeline for the RoboCup NAO simulation project: scenario generation, data collection, training, analysis, and tactical advisor integration.

---

## Overview

The ML workflow consists of six phases:

1. **Scenario generation** — `generate_scenarios.py` creates `scenario_config.json` with grid-based setups
2. **Synthetic data** — `generate_synthetic_data.py` produces synthetic logs for bootstrapping
3. **Data collection** — TDP_Supervisor (with `DATA_COLLECTION_MODE`) and TDP_Logger write `game_stats.log`
4. **Training** — `train_surrogate.py` trains Random Forest models with cross-validation
5. **Analysis** — `generate_analysis.py` produces HTML report with heatmaps
6. **Tactical advisor** — `DynamicFieldPlayer` uses trained models when `USE_TACTICAL_ADVISOR=1`

---

## Phase 1: Scenario Generation

**Script:** `generate_scenarios.py`

Generates `scenario_config.json` with grid-based 1v1, 2v2, and 3v3 setups.

### Modes

- **Grid:** Fixed 5×3 ball positions spanning the pitch (stratified by zone: neg_x, pos_x, wings, center, midfield, penalty)
- **Jitter:** Optional random positional noise per scenario (`--jitter --jitter-scale 0.1`)
- **Stratified:** Ensures coverage of all pitch zones via `build_stratified_grid()`

### Formations

- **Formation 0 (wide):** Field players at lateral offsets [-1.2, 0.0, 1.2]
- **Formation 1 (compact):** Field players at [-0.5, 0.0, 0.5]

### Usage

```bash
python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 --grid-x 5 --grid-z 3 --seed 42 --shuffle
python generate_scenarios.py --jitter --jitter-scale 0.1
```

### Output

- `scenario_config.json` with `scenarios` array
- Each scenario: `scenario_id`, `team_size`, `formation_id`, `seed`, `ball`, `robots`

---

## Phase 2: Synthetic Data Generation

**Script:** `generate_synthetic_data.py`

Generates synthetic `game_stats.log` using a simplified physics model. Output format matches EPISODE_START/EPISODE_END from real collection.

### Usage

```bash
python generate_synthetic_data.py
python generate_synthetic_data.py --count 10000 --out my_synthetic.log --seed 42
```

### Output

- `synthetic_game_stats.log` (default) or custom path
- Compatible with `train_surrogate.py` (same log format)

---

## Phase 3: Data Collection

### TDP_Supervisor (Scenario-Driven Collection)

**Controller:** `TDP_Simu/controllers/TDP_Supervisor/TDP_Supervisor.py`

Enable via **environment variable** (not code edit):

```powershell
$env:DATA_COLLECTION_MODE="1"
```

When enabled:

- Loads `scenario_config.json` from repo root
- Applies filters via env vars: `SCENARIO_FILTER_TEAM_SIZES`, `SCENARIO_FILTER_FORMATION_IDS`, `SCENARIO_FILTER_IDS`
- Applies scenario positions (ball + robots), benches unused robots off-field
- After each goal/out, logs episode and advances to next scenario
- Writes to `game_stats.log` at repo root

### TDP_Logger (Behavior Evaluation)

**Controller:** `TDP_Simu/controllers/TDP_Logger/TDP_Logger.py`

Runs alongside the Supervisor in the same world. Observes ball/robots and logs:

- Same EPISODE_START format as Supervisor
- **Extended EPISODE_END** with behavior metrics:
  - `STRIKER_APPROACH_PASS` (0/1): striker within 0.5 m of ball within 4 s
  - `approach_time_striker`, `approach_time_defender`, `approach_time_gk` (seconds, or `-1` if never reached)

Both controllers write to `game_stats.log`. `train_surrogate.py` parses either format (extra EPISODE_END fields are ignored).

### Log File Handling

- Existing non-empty `game_stats.log` is rotated to `game_stats_YYYYMMDD_HHMMSS.log` at startup

---

## EPISODE_START / EPISODE_END Format

### EPISODE_START (exact field order)

```
EPISODE_START,<episode_id>,<ball_x>,<ball_z>,<striker_x>,<striker_z>,<defender_x>,<defender_z>,
<team_size>,<formation_id>,<seed>,<nearest_tm>,<nearest_op>,<angle_goal>,<formation_w>,<formation_h>,
<scenario_hash>,<scenario_id>
```

| Field         | Type   | Description                                      |
|---------------|--------|--------------------------------------------------|
| episode_id    | int    | Episode identifier                               |
| ball_x, ball_z | float | Ball position (XZ plane)                         |
| striker_x, striker_z | float | Nearest attacker to ball                    |
| defender_x, defender_z | float | Nearest defender to ball                  |
| team_size     | int    | 1, 2, or 3 (field players per team)             |
| formation_id  | int    | 0=wide, 1=compact                               |
| seed          | int    | Scenario seed                                    |
| nearest_tm    | float  | Distance from striker to nearest teammate        |
| nearest_op    | float  | Distance from striker to nearest opponent        |
| angle_goal    | float  | Angle from ball to goal (radians)               |
| formation_w, formation_h | float | Formation width/height (m)              |
| scenario_hash | int    | CRC32 of scenario_id                            |
| scenario_id   | str    | e.g. `ts1_f0_gx0_gz0_s42`                       |

### EPISODE_END (TDP_Supervisor)

```
EPISODE_END,<episode_id>,<outcome>,<elapsed>
```

- `outcome`: `GOAL_LEFT`, `GOAL_RIGHT`, or `OUT`
- `elapsed`: seconds from episode start to termination

### EPISODE_END (TDP_Logger — extended)

```
EPISODE_END,<episode_id>,<outcome>,<elapsed>,<striker_approach_pass>,<at_striker>,<at_defender>,<at_gk>
```

- `striker_approach_pass`: 1 if striker reached ball within 4 s, else 0
- `at_striker`, `at_defender`, `at_gk`: first time (s) each role got within 0.5 m of ball, or `-1`

---

## Phase 4: Training

**Script:** `train_surrogate.py`

### Features (15)

`ball_x`, `ball_z`, `striker_x`, `striker_z`, `defender_x`, `defender_z`, `team_size`, `formation_id`, `seed`, `nearest_tm`, `nearest_op`, `angle_goal`, `formation_w`, `formation_h`, `scenario_hash`

### Models

1. **RandomForestClassifier** — predicts `is_goal` (1 if GOAL_LEFT/GOAL_RIGHT, else 0)
2. **RandomForestRegressor** — predicts `time_elapsed` (seconds)

### Methodology

- 5-fold stratified cross-validation (or KFold when class imbalance)
- Optional `RandomizedSearchCV` for hyperparameter tuning (disable with `--no-tuning`)
- Versioned outputs: `goal_model_YYYYMMDD_HHMMSS.joblib`, `time_model_YYYYMMDD_HHMMSS.joblib`
- Latest copies: `goal_model_latest.joblib`, `time_model_latest.joblib`
- Confusion matrix saved as `confusion_matrix.png`
- Metadata: `training_metadata_YYYYMMDD_HHMMSS.json`

### Usage

```bash
python train_surrogate.py
python train_surrogate.py --log-files game_stats.log,synthetic_game_stats.log
python train_surrogate.py --log-files "*.log" --output-dir models/
python train_surrogate.py --no-tuning
```

---

## Phase 5: Analysis

**Script:** `generate_analysis.py`

Loads trained models and generates an HTML report with embedded heatmaps.

### Outputs

- **Goal probability heatmap** — P(goal) over ball position grid
- **Time-to-score heatmap** — Expected seconds to score
- **Per-team-size heatmaps** — For team_size 1, 2, 3
- **Feature importance** — Bar chart from models
- **Outcome distribution** — From log (GOAL_LEFT, GOAL_RIGHT, OUT)
- **Scenario failure heatmap** — Empirical P(goal) from logged episodes

### Usage

```bash
python generate_analysis.py
python generate_analysis.py --model-dir models/ --output analysis_report.html --log-file game_stats.log
```

---

## Phase 6: Tactical Advisor Integration

**Controller:** `TDP_Simu/controllers/behaviour/DynamicFieldPlayer.py`

Enable via environment variable:

```powershell
$env:USE_TACTICAL_ADVISOR="1"
```

When enabled, the striker role:

- Loads `goal_model_latest.joblib` and `time_model_latest.joblib` from `models/` or repo root
- Calls `tactical_advisor.should_shoot_or_pass(ball, striker, defender)` before kicking
- If decision is `REPOSITION`, uses `suggest_shot_position()` to move to a better position before shooting
- If decision is `SHOOT`, proceeds with kick

---

## Environment Variables Reference

| Variable                     | Values   | Effect                                                |
|-----------------------------|----------|--------------------------------------------------------|
| `DATA_COLLECTION_MODE`      | `0`/`1`  | Enable scenario-driven collection in TDP_Supervisor   |
| `SCENARIO_FILTER_TEAM_SIZES`| e.g. `1,2` | Only run scenarios with these team sizes           |
| `SCENARIO_FILTER_FORMATION_IDS` | e.g. `0,1` | Only run these formation IDs                    |
| `SCENARIO_FILTER_IDS`       | substring | Filter scenarios whose scenario_id contains this   |
| `USE_TACTICAL_ADVISOR`      | `0`/`1`  | Enable ML-based shoot/reposition in DynamicFieldPlayer |

---

## End-to-End Workflow

```bash
# 1. Generate scenarios
python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 --grid-x 5 --grid-z 3 --seed 42 --shuffle

# 2. (Optional) Generate synthetic data for bootstrapping
python generate_synthetic_data.py --count 5000 --out synthetic_game_stats.log

# 3. Run simulation with data collection (in Webots, after setting env vars)
$env:DATA_COLLECTION_MODE="1"
# Open TDP_Simu/worlds/Robotics_TDP_F1.wbt, press Run

# 4. Train models
python train_surrogate.py --log-files game_stats.log,synthetic_game_stats.log

# 5. Generate analysis report
python generate_analysis.py --log-file game_stats.log

# 6. (Optional) Run with tactical advisor
$env:USE_TACTICAL_ADVISOR="1"
# Re-run simulation
```
