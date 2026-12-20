# RoboCup NAO Simulation with an ML Tactics Pipeline

A Webots simulation of 4v4 NAO humanoid robot football, plus a Python machine-learning pipeline. The pipeline generates test scenarios, logs every episode, trains surrogate models to predict goal probability and time-to-score, and feeds those predictions back to the striker as a shoot/reposition advisor.

Built for **ENG5325 Robotics Team Design Project** (Team 3), MSc Robotics and AI, University of Glasgow, 2026.

![Goal probability by ball start position](plots_4v4_center/03_ball_position_heatmap.png)

---

## Highlights

- **Full robot team in simulation:** striker, defender and cover roles via a dynamic field player, a goalkeeper (rush, side-step, clear), a formation manager and a defender finite-state machine.
- **Path planning** for robot navigation, bridged into the behaviour FSMs.
- **Scenario-driven data collection:** a Webots supervisor places the ball and robots from a generated scenario grid, runs each episode to a terminal outcome (goal or out) and logs features and results.
- **Surrogate models:** a Random Forest classifier (goal / no goal) and regressor (time-to-score), with cross-validation, learning curves and feature importances.
- **Tactical advisor:** the trained models are loaded at runtime so the striker can decide whether to shoot or reposition.
- **Statistical analysis:** 13 plots and a report covering outcome distributions, heatmaps, chi-squared, Welch's t-test and Mann-Whitney U tests, correlations and a composite "aggression" metric.
- **56 pytest tests** covering planning, FSMs, scenario generation, training and the tactical advisor. None of them need Webots.

---

## My Contributions

> **TODO (Bibid):** list the parts you built yourself, e.g. "Statistical analysis pipeline (`analyze_4v4_center.py`), 4v4 centre scenario generator, surrogate model training". This was a team project, so be specific.

**Team:** ENG5325 Team 3. Other contributors include [@ramu1021](https://github.com/ramu1021). *(Add teammates' names and roles.)*

---

## Results (4v4 centre scenarios)

These results come from **5,000 synthetic episodes** (`generate_4v4_center_synthetic.py`). They were used to build and test the pipeline end to end before collecting enough real Webots data.

| Metric | Value |
|---|---|
| Episodes | 5,000 (4,944 unique scenarios) |
| Goal rate | 56.6% |
| Goal rate: wide vs compact formation | 55.8% vs 57.3% (χ² p = 0.31, not significant) |
| Goal classifier: 5-fold CV accuracy | 56.5% ± 0.6% |
| Time-to-score regressor: CV mean absolute error | 1.62 s (episode time std dev 2.23 s) |

**What this shows:** the pipeline works end to end, but the classifier performs no better than always predicting "goal" (56.6%). It also scores 100% on training data, which is a clear sign of overfitting. The synthetic data carries very little signal, since every feature correlates with scoring at |r| < 0.08. The next step is to retrain on a larger set of real Webots episodes. An early real-data batch of 3v3 episodes is summarised in [`progress_report.md`](progress_report.md).

Full report: [`analysis_4v4_center_report.md`](analysis_4v4_center_report.md)

---

## Architecture

```mermaid
flowchart LR
    subgraph Generation
        GS[generate_scenarios.py] --> SC[scenario_config.json]
        GSD[generate_synthetic_data.py] --> SL[synthetic log]
    end
    subgraph Simulation["Webots simulation"]
        SUP[TDP_Supervisor] --> GL[game_stats.log]
        LOG[TDP_Logger] --> GL
        DFP[DynamicFieldPlayer]
        GK[GoalKeeper]
    end
    subgraph ML["Training & analysis"]
        TS[train_surrogate.py] --> M[goal + time models]
        GA[analyze / generate_analysis] --> R[reports & plots]
    end
    SC --> SUP
    GL --> TS
    SL --> TS
    GL --> GA
    M --> TA[tactical_advisor.py] --> DFP
```

---

## Tech Stack

**Simulation:** Webots R2025a, NAO robot, Python controllers
**ML and analysis:** Python, scikit-learn, pandas, NumPy, matplotlib, seaborn, joblib
**Testing:** pytest

---

## Repository Structure

```
├── generate_scenarios.py            # Scenario grid generator (grid / jitter / stratified)
├── generate_synthetic_data.py       # Synthetic episode logs for bootstrapping
├── generate_4v4_center_*.py         # 4v4 centre-zone scenario and synthetic generators
├── train_surrogate.py               # Random Forest training, CV, learning curves
├── analyze_4v4_center.py            # Statistical analysis and plots
├── generate_analysis.py             # Heatmaps and HTML report
├── merge_4v4_logs.py                # Combines episode logs
├── models/                          # Training metadata (model files are git-ignored)
├── tests/                           # 56 pytest tests (no Webots needed)
└── TDP_Simu/
    ├── worlds/Robotics_TDP_F1.wbt   # Webots world
    ├── motions/                     # NAO motion files
    └── controllers/
        ├── TDP_Supervisor/          # Match control, scenarios, episode logging
        ├── TDP_Logger/              # Feature and behaviour-metric logging
        ├── behaviour/               # Field player, goalkeeper, defender FSM, formations, tactical advisor
        ├── planning/                # Path planner and FSM bridge
        ├── motion/                  # Walk generator
        └── common/                  # Pose2D, constants, player base class
```

---

## Getting Started

**Requirements:** Webots R2025a and Python 3.10+

```bash
git clone https://github.com/bibid2003/robocup-tdp-simulation.git
cd robocup-tdp-simulation
pip install -r requirements.txt
```

**Run the simulation:** open `TDP_Simu/worlds/Robotics_TDP_F1.wbt` in Webots and press **Run**.

**Run the ML pipeline:**

```bash
# 1. Generate scenarios
python generate_scenarios.py --out scenario_config.json --team-sizes 1,2,3 --grid-x 5 --grid-z 3 --seed 42 --shuffle

# 2. Collect data: set this, then run the simulation in Webots
export DATA_COLLECTION_MODE=1          # Windows PowerShell: $env:DATA_COLLECTION_MODE="1"

# 3. (Optional) add synthetic data
python generate_synthetic_data.py --count 5000 --out synthetic_game_stats.log

# 4. Train the models
python train_surrogate.py --log-files game_stats.log,synthetic_game_stats.log

# 5. Produce the analysis report
python generate_analysis.py --log-file game_stats.log

# 6. Let the striker use the models
export USE_TACTICAL_ADVISOR=1
```

**Run the tests:**

```bash
pytest tests/ -v
```

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `DATA_COLLECTION_MODE` | `0` | `1` enables scenario-driven data collection |
| `SCENARIO_FILTER_TEAM_SIZES` | all | e.g. `1,2,3` |
| `SCENARIO_FILTER_FORMATION_IDS` | all | `0` wide, `1` compact |
| `SCENARIO_FILTER_IDS` | none | Substring filter on scenario ID |
| `USE_TACTICAL_ADVISOR` | `0` | `1` lets the striker use the ML models |

---

## Further Documentation

- [`ML_TESTING_WORKFLOW.md`](ML_TESTING_WORKFLOW.md): the full ML pipeline in detail
- [`TESTING_GUIDE.md`](TESTING_GUIDE.md): testing workflow
