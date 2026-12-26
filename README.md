# RoboCup NAO Simulation with an ML Tactics Pipeline

[![tests](https://github.com/bibid2003/robocup-tdp-simulation/actions/workflows/tests.yml/badge.svg)](https://github.com/bibid2003/robocup-tdp-simulation/actions/workflows/tests.yml)

A Webots simulation of 4v4 NAO humanoid robot football, plus a Python machine-learning pipeline. The pipeline generates test scenarios, logs every episode, trains surrogate models to predict goal probability and time-to-score, and feeds those predictions back to the striker as a shoot/reposition advisor.

A six-person team project for **ENG5325 Robotics Team Design Project** (Team 3), MSc Robotics and AI, University of Glasgow, 2026. My own part is described under [My Contributions](#my-contributions-bibid-biju-member-5).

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

## Team

ENG5325 Team 3 (six members): Ahmed Skaik, Akshaya B. Banda, Longyi Chen, Yi Yang, **Bibid Biju** and Bai Tao. The team split the work into simulation, behaviour software, motion control, role assignment and navigation, supervisor integration, and testing. Each member ran one or more of the eight test-scenario groups.

## My Contributions (Bibid Biju, Member 5)

I owned the **4v4 centre-field test scenario** and its full data and analysis pipeline:

- **Scenario generation:** wrote `generate_4v4_center_scenarios.py`. It builds 4v4 scenarios (3 field players + goalkeeper per side) with the ball confined to the centre zone (|x|, |z| < 2 m), across wide and compact formations, with fixed seeds so every run can be repeated.
- **Synthetic data:** wrote `generate_4v4_center_synthetic.py` to produce 5,000 episodes in the shared log format. This meant the ML pipeline could be built and tested before enough real Webots runs existed.
- **Real data collection:** ran and logged **123 real Webots episodes** for the 4v4 centre scenario, then merged the runs into one clean dataset with renumbered episodes (`merge_4v4_logs.py`).
- **Statistical analysis:** wrote `analyze_4v4_center.py`. It produces 13 analyses and plots: outcome distribution, goal rate by formation, ball-position heatmaps, time distributions, a correlation matrix, χ², Welch's t-test and Mann-Whitney U tests, and a 5-part weighted "aggression" score per episode. The results are in [`analysis_4v4_center_report.md`](analysis_4v4_center_report.md).

---

## Results

### Team-wide testing (from the final report)

More than **3,000 real Webots episodes** and **5,000 synthetic episodes** were collected across eight scenario groups (1v1, 2v2 and 4v4; centre, sideline, corner and defensive ball starts).

| Scenario | Real episodes | Goal rate | Timeout rate |
|---|---|---|---|
| 1v1 Centre | 2,400 | 38% | — |
| 2v2 Centre | 68 | 82% | 9% |
| 2v2 Sideline/Corner | 109 | 13% | 86% |
| **4v4 Centre (mine)** | **123** | **56%** | **30%** |
| 4v4 Corner | 75 | 84% | 0% |
| 4v4 Defensive | 49 | 55% | 35% |

**Main finding:** where the ball starts matters far more than formation or aggression. For example, 2v2 scored 82% from the centre but only 13% from the sideline with the same team setup. Formation had no statistically significant effect on goals (χ² p = 0.31), and neither did match duration (Welch's t-test p = 0.08, Mann-Whitney U p = 0.12).

### Surrogate model (4v4 centre, synthetic data)

| Metric | Value |
|---|---|
| Training episodes | 5,000 synthetic |
| Goal classifier: 5-fold CV accuracy | 56.5% ± 0.6% |
| Time-to-score regressor: CV mean absolute error | 1.62 s |

The classifier does no better than always predicting "goal" (56.6% of episodes), and it scores 100% on its training data, so it is overfitting. This fits the finding above: in centre-only scenarios, the features I logged carry very little signal (every feature correlates with scoring at |r| < 0.08). The model is a working pipeline, not yet a useful predictor. The next step is retraining on more real episodes from varied ball starts, and weighting real data above synthetic data.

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
