# RoboCup NAO Simulation — ML Pipeline

RoboCup NAO soccer simulation with an integrated ML pipeline for scenario-based data collection, surrogate model training, and tactical decision support.

---

## Project Overview

This project provides:

- **Webots simulation** of 4v4 NAO robot soccer (RoboCup rules)
- **Scenario-driven data collection** with configurable ball/robot positions
- **ML surrogate models** (Random Forest) for goal probability and time-to-score prediction
- **Tactical advisor** that uses trained models for shoot/reposition decisions
- **Analysis tools** for heatmaps and statistical reports

---

## Architecture

```mermaid
flowchart TB
    subgraph Generation
        GS[generate_scenarios.py]
        GSD[generate_synthetic_data.py]
        GS --> scenario_config
        GSD --> synthetic_log
    end

    subgraph Simulation["Simulation (Webots)"]
        SUP[TDP_Supervisor]
        LOG[TDP_Logger]
        DFP[DynamicFieldPlayer]
        GK[GoalKeeper]
        SUP --> game_stats
        LOG --> game_stats
    end

    subgraph Training["Training (Python)"]
        TS[train_surrogate.py]
        TS --> goal_model
        TS --> time_model
    end

    subgraph Analysis
        GA[generate_analysis.py]
        GA --> report
    end

    subgraph Tactical["Tactical Advisor"]
        TA[tactical_advisor.py]
        goal_model --> TA
        time_model --> TA
        TA --> DFP
    end

    scenario_config --> SUP
    game_stats --> TS
    synthetic_log --> TS
    goal_model --> GA
    time_model --> GA
    game_stats --> GA
```

---

## Directory Structure

```
Final/
├── generate_scenarios.py      # Scenario grid generator
├── generate_synthetic_data.py # Synthetic log generator
├── train_surrogate.py         # ML model training
├── generate_analysis.py       # Heatmap & HTML report
├── requirements.txt           # Python dependencies
├── scenario_config.json       # Generated scenario config
├── game_stats.log             # Data collection output
├── analysis_report.html       # Generated analysis report
├── ML_TESTING_WORKFLOW.md     # ML pipeline documentation
├── TESTING_GUIDE.md           # Step-by-step testing guide
├── tests/                     # Pytest tests (no Webots)
│   ├── test_integration.py
│   ├── test_train_surrogate.py
│   ├── test_generate_scenarios.py
│   ├── test_tactical_advisor.py
│   ├── test_supervisor_logic.py
│   ├── test_defender_fsm.py
│   ├── test_path_planner.py
│   ├── test_pose2d.py
│   ├── test_constants.py
│   └── test_logger_features.py
├── models/                    # Trained models (created by train_surrogate)
│   ├── goal_model_latest.joblib
│   ├── time_model_latest.joblib
│   └── training_metadata_*.json
└── TDP_Simu/
    ├── worlds/
    │   └── Robotics_TDP_F1.wbt   # Webots world
    ├── motions/                    # NAO motion files
    └── controllers/
        ├── TDP_Supervisor/         # Match control + data collection
        │   └── TDP_Supervisor.py
        ├── TDP_Logger/             # Episode logging + behavior metrics
        │   └── TDP_Logger.py
        ├── main_controller/        # Robot main controller
        ├── behaviour/
        │   ├── DynamicFieldPlayer.py  # Field player (striker/defender/cover)
        │   ├── GoalKeeper.py
        │   ├── tactical_advisor.py   # ML-based shoot/reposition
        │   ├── defender_fsm.py
        │   └── formation_manager.py
        ├── planning/
        │   └── path_planner.py
        └── common/
            ├── constants.py
            ├── player_base.py
            └── Pose2D.py
```

---

## Prerequisites

- **Webots** R2025a (or compatible)
- **Python 3.10+**
- **pip** for Python dependencies

---

## Setup

```bash
# Clone or extract project, then:
cd Final
pip install -r requirements.txt
```

---

## Quick Start

### 1. Run Simulation (no data collection)

1. Open Webots
2. File → Open World → `TDP_Simu/worlds/Robotics_TDP_F1.wbt`
3. Press **Run**

### 2. Generate Scenarios

```bash
python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 --grid-x 5 --grid-z 3 --seed 42 --shuffle
```

### 3. Collect Data

```powershell
$env:DATA_COLLECTION_MODE="1"
# Then run simulation in Webots
```

### 4. (Optional) Generate Synthetic Data

```bash
python generate_synthetic_data.py --count 5000 --out synthetic_game_stats.log
```

### 5. Train Models

```bash
python train_surrogate.py --log-files game_stats.log,synthetic_game_stats.log
```

### 6. Generate Analysis

```bash
python generate_analysis.py --log-file game_stats.log
```

Open `analysis_report.html` in a browser.

### 7. (Optional) Enable Tactical Advisor

```powershell
$env:USE_TACTICAL_ADVISOR="1"
# Re-run simulation — striker uses ML for shoot/reposition
```

---

## Testing

Run all tests (no Webots required):

```bash
pytest tests/ -v
```

Run specific test modules:

```bash
pytest tests/test_integration.py tests/test_train_surrogate.py -v
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_COLLECTION_MODE` | `0` | `1` = enable scenario-driven collection in TDP_Supervisor |
| `SCENARIO_FILTER_TEAM_SIZES` | (all) | Comma list: `1`, `2`, `3` |
| `SCENARIO_FILTER_FORMATION_IDS` | (all) | Comma list: `0` (wide), `1` (compact) |
| `SCENARIO_FILTER_IDS` | (none) | Substring filter on `scenario_id` |
| `USE_TACTICAL_ADVISOR` | `0` | `1` = use ML for shoot/reposition in DynamicFieldPlayer |

---

## Key File Descriptions

| File | Purpose |
|------|---------|
| `generate_scenarios.py` | Creates `scenario_config.json` with grid/jitter/stratified ball positions |
| `generate_synthetic_data.py` | Generates synthetic `game_stats.log` for bootstrapping |
| `train_surrogate.py` | Trains Random Forest classifier (goal) and regressor (time), saves to `models/` |
| `generate_analysis.py` | Loads models, produces HTML report with heatmaps |
| `TDP_Supervisor.py` | Match control, role assignment, scenario application, episode logging |
| `TDP_Logger.py` | Observes world, logs episodes with behavior metrics (approach times) |
| `DynamicFieldPlayer.py` | Field player behavior; uses tactical advisor when enabled |
| `GoalKeeper.py` | Goalkeeper behavior (rush, side-step, clear) |
| `tactical_advisor.py` | Loads trained models, provides `should_shoot_or_pass` and `suggest_shot_position` |
| `constants.py` | Pitch geometry, kick thresholds, timing constants |

---

## Documentation

- **[ML_TESTING_WORKFLOW.md](ML_TESTING_WORKFLOW.md)** — Full ML pipeline: scenario generation, data collection, training, analysis, tactical advisor
- **[TESTING_GUIDE.md](TESTING_GUIDE.md)** — Step-by-step testing workflow, environment variables, pytest commands

---

## License

See project license file.
