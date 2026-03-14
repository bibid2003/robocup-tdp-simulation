# RoboCup ML Data Collection Workflow (Supervisor-Independent)

This document is a complete guide for ML-friendly data collection and scenario testing without touching the main supervisor logic. It includes concepts, architecture, key functions, team workflow, individual steps, and an iteration loop. It also documents robust sampling strategies for more test cases.

---

## Testing Method Overview (Short Version)

### How testing is performed
- We define repeatable scenarios (ball + robot initial positions, team size, formation).
- Each scenario is run as an episode in simulation.
- A separate logger supervisor records features at episode start and the outcome at episode end.
- Logged episodes become the dataset for ML training and analysis.

### Tools and APIs used
- Webots Supervisor API (Python) to read world state.
- `TDP_Logger` controller to compute features and write `game_stats.log`.
- `generate_scenarios.py` to create `scenario_config.json` grids.
- `train_surrogate.py` (RandomForest models) to learn outcome/time prediction.
- `generate_analysis.py` to produce heatmaps and coverage views.

### How tests execute in the simulation
1) Open [TDP_Simu/worlds/Robotics_TDP_F1.wbt](TDP_Simu/worlds/Robotics_TDP_F1.wbt) in Webots.
2) Press Run/Play. Webots launches both the main Supervisor and LoggerSupervisor.
3) The logger cycles scenarios, logs `EPISODE_START/END` lines, and rotates old logs.
4) After the run, train models and generate analysis from `game_stats.log`.

---

## Concepts Used

### Scenario-driven testing
A scenario is a repeatable initial condition of the match (ball position, robot positions, team size, formation). Scenarios allow structured coverage and enable comparisons across runs.

### Episode logging
An episode is a single scenario run from start to termination (goal/out/time). Each episode yields input features and an outcome label for ML training.

### Behavior evaluation (pass/fail)
Each episode also records simple pass/fail behavior checks for each role. These are based on measurable distances and time thresholds.

### Team-play features
In addition to ball position, team-play features describe spatial context and tactical pressure: nearest teammates/opponents, formation width/height, and angle to goal.

### Surrogate modeling
We train ML models on logged episodes to predict outcomes (goal probability, time-to-score). This allows fast analysis and prioritization of difficult scenarios.

---

## Architecture Overview (Code Structure)

### Core simulation (unchanged)
- `TDP_Simu/controllers/TDP_Supervisor/TDP_Supervisor.py`
  - Runs match logic and role assignment
  - Must remain unchanged for stable gameplay

### Logger supervisor (added, separate)
- `TDP_Simu/controllers/TDP_Logger/TDP_Logger.py`
  - Reads world state (ball/robots)
  - Computes features
  - Writes `game_stats.log`
  - Must be read-only (no position changes, no controller logic changes)

### Scenario generator
- `generate_scenarios.py`
  - Generates scenario grids for 1v1/2v2/4v4
  - Outputs `scenario_config.json`

### Training and analysis
- `train_surrogate.py` (training)
- `generate_analysis.py` (heatmaps)

---

## Key Functions (What They Do)

### Logger supervisor (separate controller)
- `compute_features()`
  - Calculates distances, angles, formation metrics
- `start_episode()` / `end_episode()`
  - Writes EPISODE_START/END lines to `game_stats.log`

Note:
- Scenario application should be done outside the logger (or disabled) to keep it read-only.

### Training pipeline
- `parse_log()` in `train_surrogate.py`
  - Converts EPISODE_START/END lines into training rows
- `train_models()`
  - Trains classifier/regressor and prints metrics

---

## Team Workflow (Everyone Uses the Same Code)

1) Generate a shared `scenario_config.json` using `generate_scenarios.py`
2) All members run the same world file and the same codebase
3) Each member runs a subset of scenarios (if needed)
4) Logs are merged for training

---

## Behavior Evaluation Criteria (Pass/Fail)

All roles use the same baseline behavior check so results are consistent across episodes.

### Baseline behavior: approach ball
- Pass if the assigned role gets within 0.4 m to 0.5 m of the ball within 4 seconds of episode start.
- Fail otherwise.

Recommended log fields per episode:
- `STRIKER_APPROACH_PASS` (0/1)
- `DEFENDER_APPROACH_PASS` (0/1)
- `GOALKEEPER_APPROACH_PASS` (0/1)
- `APPROACH_TIME_STRIKER` (seconds, or -1 if fail)
- `APPROACH_TIME_DEFENDER` (seconds, or -1 if fail)
- `APPROACH_TIME_GOALKEEPER` (seconds, or -1 if fail)

Optional future behavior checks (add later if needed):
- Defender clear: ball moved away from own goal by X meters within Y seconds.
- Goalkeeper block: ball trajectory stopped before crossing goal line.
- Striker shot: ball speed toward opponent goal after approach.

---

## How Each Member Can Work Individually

1) Choose a scenario subset (1v1 / 2v2 / 4v4)
2) Run the simulation with the logger supervisor enabled
3) Save the resulting log (rename to `game_stats_memberX.log`)
4) Merge logs later into a single `game_stats.log`

---

## Adjusting and Re-running (Iteration Loop)

1) Update scenario generation parameters (grid size, formations)
2) Re-run scenario generator
3) Re-run simulations and collect logs
4) Train surrogate model
5) Review heatmaps and failure cases
6) Adjust sampling strategy and repeat

---

## Best ML-Friendly Ways to Collect More Test Cases

### 1) Scenario grid + random jitter
Use a fixed grid of ball positions and add small random offsets each run. This boosts coverage without losing structure.

### 2) Curriculum sampling
Start with easy scenarios (1v1 center), then gradually add harder ones (2v2/4v4, sidelines, dense formations).

### 3) Stratified sampling
Ensure equal counts across zones (left/right/center), team sizes, and formations so the model does not bias.

### 4) Active learning loop
Train a quick model, find where it is uncertain or wrong, then generate more scenarios in those regions.

### 5) Domain randomization
Randomize small physics variations (friction, tiny pose noise) to make the model robust to drift.

### 6) Behavior perturbations
Slightly vary robot approach speed, kick timing, or formation spacing to capture different aggression levels.

### 7) Counterfactual pairs
For the same ball position, run multiple formation/pressure settings to isolate the effect of spacing.

### 8) Failure-focused sampling
If many episodes end in OUT or ABORT, generate more of those states and tune strategy.

### 9) Balanced outcome targets
Keep some runs aimed at goals and some at defensive stops, so training doesn’t become one-sided.

---

## Recommended Picks (Based on Your Team Constraints)

Assumptions used:
- 6 members
- ~4 hours per person per day
- ~10 episodes per minute

Rough capacity estimate:
- Per person: 4 hours * 60 min/hour * 10 eps/min = ~2400 episodes
- Team total: ~14400 episodes per day

### Recommended core set (do these first)
1) Scenario grid + random jitter
  - Use as the primary generator for coverage.
  - Keep jitter small (0.1 to 0.2 m) to avoid messy overlaps.

2) Stratified sampling
  - Balance counts across zones (left/center/right), team size (1v1/2v2/4v4), and formations.
  - Prevents the dataset from skewing to easy center cases.

3) Curriculum sampling (light)
  - Start with 1v1 center and midline, then add 2v2, then 4v4 and sidelines.
  - Stop once the distribution is balanced.

4) Balanced outcome targets
  - Ensure some scenarios are defensive or low-probability scoring.
  - Avoid a dataset that is mostly goals.

### Add only if you have extra time
5) Failure-focused sampling
  - If OUT or ABORT is common, generate more of those states.
  - Good for improving model behavior on failures.

6) Counterfactual pairs
  - Fix ball position, vary formation or pressure to isolate tactical effects.

### Advanced (use later if needed)
7) Active learning loop
  - Train a quick model, target uncertain regions, repeat.
  - Best when the core dataset is already large.

8) Domain randomization and behavior perturbations
  - Add only if you see overfitting to sim specifics.
  - Track any parameter changes in logs if you use them.

### Suggested work split for 6 members
Each member targets ~2400 episodes. Split by team size and zones for coverage:
- Member 1: 1v1 center/near-goal + small jitter
- Member 2: 1v1 sidelines + small jitter
- Member 3: 2v2 center + varied formations
- Member 4: 2v2 sidelines + varied formations
- Member 5: 4v4 center + varied formations
- Member 6: 4v4 sidelines + varied formations

If you want a different split (by formation, by kickoff positions, or by defensive density), adjust the member assignments accordingly.

## Notes on Using a Separate Logger Supervisor

- Keeps the main supervisor unchanged
- Avoids gameplay instability from logging changes
- Easy to remove after data collection by disabling the logger node

---
<!-- 

## Suggested Next Steps

## Logger Supervisor Implementation

The logger runs as a second Supervisor controller so the main supervisor stays unchanged.

Files added:
- `TDP_Simu/controllers/TDP_Logger/TDP_Logger.py`
- `TDP_Simu/worlds/Robotics_TDP_F1.wbt` (adds the LoggerSupervisor node)

How it works:
- Reads ball and robot positions from the world
- Computes the same features used by training
- Logs `EPISODE_START` and `EPISODE_END` to `game_stats.log`

Run steps:
1) Open the world file in Webots.
2) Start simulation (both Supervisor and LoggerSupervisor controllers run).
3) After runs, use `train_surrogate.py` and `generate_analysis.py`.

Automatic log handling:
- The logger rotates any existing `game_stats.log` at startup.
- Old logs are renamed to `game_stats_YYYYMMDD_HHMMSS.log`.-->
