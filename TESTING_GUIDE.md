# RoboCup Scenario Testing Guide

This document explains the testing concepts, code architecture, key functions, and step-by-step workflow for running scenario-based simulations and collecting data for ML training. It is written so every team member can follow the same process without editing code.

## Concepts Used

### Scenario-driven testing
A scenario is a single, repeatable setup for the simulator, including:
- Team size (1v1, 2v2, 4v4)
- Formation (compact or wide)
- Ball start position
- Robot start positions
- Optional per-scenario seed and shuffle flags

Instead of randomizing everything, scenarios make experiments repeatable and comparable. Each scenario becomes an "episode" in the dataset.

### Episode logging
Each scenario run produces two log lines in `game_stats.log`:
- `EPISODE_START`: input features (ball and robot positions + team-play context)
- `EPISODE_END`: outcome label (goal/out) and duration

These logs are consumed by the training pipeline to build ML datasets.

### Team-play features
Beyond ball + striker + defender, the supervisor computes additional tactical context:
- `nearest_tm`: distance from striker to nearest teammate
- `nearest_op`: distance from striker to nearest opponent
- `angle_goal`: angle from ball to opponent goal
- `formation_w`, `formation_h`: formation width and height (spatial spread)
- `team_size`, `formation_id`, `scenario_id` (categorical context)

These features let the ML model learn how spacing and aggression affect results.

### Surrogate modeling
The ML model is a surrogate for tactical outcomes:
- Classifier predicts probability of scoring
- Regressor predicts time to score

This makes it easy to compare scenarios quickly without human inspection.

---

## Architecture Overview (Code Structure)

### Simulation and logging (Webots)
- `TDP_Simu/controllers/TDP_Supervisor/TDP_Supervisor.py`
  - Loads scenario config
  - Applies initial positions
  - Runs the match loop
  - Logs episodes and features

### Scenario generation
- `generate_scenarios.py`
  - Generates grid-based 1v1, 2v2, 4v4 scenario lists
  - Writes `scenario_config.json`

### Scenario configuration
- `scenario_config.json`
  - Shared scenario list used by all members
  - Optional filter block or environment filters for subsets

### Training (outside Webots)
- `train_surrogate.py`
  - Parses `game_stats.log`
  - Trains classifier + regressor
  - Saves models to `goal_classifier.joblib` and `time_regressor.joblib`

### Visualization (outside Webots)
- `generate_analysis.py`
  - Generates heatmaps for goal probability and time-to-score

---

## Key Functions (What They Do)

### Supervisor
- `_load_scenarios()`
  - Reads `scenario_config.json`
  - Applies global shuffle and per-scenario shuffle/seed overrides
  - Applies optional filters from config or environment

- `_apply_scenario(scenario)`
  - Sets ball and robot positions based on the scenario
  - Benches inactive robots off-field

- `_compute_episode_features()`
  - Extracts ball and robot state
  - Computes tactical features (nearest teammate/opponent, formation size, angle)
  - Produces scenario_id hash for categorical feature

- `_start_episode()` / `_end_episode()`
  - Writes `EPISODE_START` and `EPISODE_END` lines to log

### Training
- `parse_log()` (in `train_surrogate.py`)
  - Reads and matches episode starts with episode ends
  - Produces a structured dataset

- `train_models()`
  - Trains RandomForest classifier + regressor
  - Prints metrics and feature importances

---

## Team Workflow (Everyone Uses the Same Code)

### Shared baseline
1. Generate or update `scenario_config.json` using the generator.
2. Everyone uses the same file and codebase.
3. Each member runs a subset of scenarios via filters.
4. Logs are merged for training.

### Recommended division of work
- Member A: 1v1 scenarios (team size 1)
- Member B: 2v2 scenarios (team size 2)
- Member C: 4v4 scenarios (team size 3)
- Member D: Stress cases (ball near goal, compact formations)
- Member E: Wide formations and sideline cases
- Member F: Data QA + merging logs

---

## How Each Member Can Work Individually

### Step 1: Filter scenarios (no manual edits)
Set environment variables to select a subset of scenarios. Example:

Windows PowerShell:
```
$env:SCENARIO_FILTER_TEAM_SIZES="1"  # only 1v1
$env:SCENARIO_FILTER_FORMATION_IDS="0"
```

Optional ID substring filter:
```
$env:SCENARIO_FILTER_IDS="1v1_f0"
```

### Step 2: Enable data collection
In `TDP_Simu/controllers/TDP_Supervisor/TDP_Supervisor.py`, set:
- `DATA_COLLECTION_MODE = True`

### Step 3: Run simulation
Open the world:
- `TDP_Simu/worlds/Robotics_TDP_F1.wbt`

Run the simulation. It writes `game_stats.log` at the repo root.

### Step 4: Save log for your batch
Rename your log so it can be merged later:
- `game_stats_member1.log`

---

## Adjusting and Re-running (Iteration Loop)

1. Modify scenario generation parameters:
   - Change grid size
   - Change team sizes
   - Change formation ids
2. Regenerate scenarios using `generate_scenarios.py`
3. Re-run simulation and log new data
4. Re-train using `train_surrogate.py`
5. Re-generate heatmaps using `generate_analysis.py`
6. Compare results across scenario groups

---

## Why This Helps Optimize Test Scenarios and Aggression

### Aggression in robotics context
Aggression typically means:
- Faster approach to ball
- Tighter spacing and more direct shots
- Less hesitation in attack

### How features capture aggression
- `nearest_op` gets smaller as robots engage more aggressively
- `formation_w/h` changes with tighter or wider formations
- `angle_goal` reveals whether shots are forced from wide angles

### Practical benefits
- You can find which scenarios consistently fail
- You can see if aggressive behavior improves goal rate or causes more turnovers
- You can train models that predict when aggressive play is safe

---

## Quick Reference Commands

Generate scenarios:
```
python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 --grid-x 5 --grid-z 3 --seed 42 --shuffle
```

Train model:
```
python train_surrogate.py
```

Generate heatmaps:
```
python generate_analysis.py
```
