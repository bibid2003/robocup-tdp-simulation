# Simulation Progress Report (Latest 10 Episodes)

## Executive Summary
- Data collection is active and logging completed episodes.
- Latest 10 episodes are all from a single scenario: ts3_f0_gx0_gz0_s102.
- Goal outcomes are 100% (no OUT outcomes in this batch).
- The dataset is still too small to claim improvement trends.

## What an Episode Means
An episode is one complete play sequence from kickoff until a terminal outcome (GOAL_LEFT, GOAL_RIGHT, or OUT). One episode equals one completed play.

## Data Source
- Log file: game_stats.log
- Episodes analyzed: latest 10 completed episodes

## Scenario Coverage
- Team size: 3 (3v3)
- Formation id: 0 (wide)
- Scenario id: ts3_f0_gx0_gz0_s102
- Note: No 1v1 or 2v2 episodes are present in this batch.

## Outcome Distribution
- GOAL_RIGHT: 7
- GOAL_LEFT: 3
- OUT: 0
- Goal rate: 1.000

## Episode Timing
- Average episode length: 179.26 s
- Minimum episode length: 90.16 s
- Maximum episode length: 434.68 s

## Episode-Level Detail (Latest 10)
| Episode ID | Scenario ID | Team Size | Formation | Outcome | Time (s) | Ball X | Ball Z |
|---:|---|---:|---:|---|---:|---:|---:|
| 1 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_LEFT | 258.96 | 0.0067 | -0.0000 |
| 2 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_LEFT | 90.16 | 0.1922 | 0.0752 |
| 3 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_RIGHT | 132.66 | -0.0618 | -0.1124 |
| 4 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_RIGHT | 117.58 | -0.0715 | 0.2172 |
| 5 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_RIGHT | 434.68 | -0.1018 | 0.0002 |
| 6 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_RIGHT | 155.38 | -0.1257 | -0.0226 |
| 7 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_RIGHT | 176.42 | -0.1555 | -0.0069 |
| 8 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_RIGHT | 157.28 | -0.0603 | 0.0395 |
| 9 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_RIGHT | 153.14 | -0.0971 | 0.0171 |
| 10 | ts3_f0_gx0_gz0_s102 | 3 | 0 | GOAL_LEFT | 116.34 | -0.0479 | 0.0734 |

## Plots (Latest 10 Episodes)
![Outcome Distribution](plots/latest10_outcomes.png)

![Episode Durations](plots/latest10_durations.png)

![Ball Start Positions](plots/latest10_ball_positions.png)

## Interpretation
- Episodes are consistently completing with goals, indicating stable play completion.
- All data is from a single 3v3 wide-formation scenario, so it does not represent other team sizes or formations.
- With only 10 episodes, we cannot conclude performance improvement. The sample size is too small for trend analysis.

## Why We Collect Data
- To train goal-probability and time-to-score models.
- To evaluate tactical behavior across scenarios.
- To generate manager-facing reports with statistical summaries and heatmaps.

## Next Steps
1. Continue collecting episodes to increase statistical confidence (recommended: 50 to 200 episodes per scenario).
2. Run additional scenario filters (1v1 and 2v2) to broaden coverage.
3. Retrain models with the expanded dataset and regenerate analysis reports.
4. If needed, start logging aggression metrics in the separate aggression_stats.log for behavior analysis.
