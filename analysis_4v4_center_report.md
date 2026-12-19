# 4v4 Center Scenarios — Statistical Analysis Report

**Member 5** | ENG5325 Robotics TDP | Team 3

Log files: synthetic_4v4_center.log

Total episodes analysed: 5000

---

## 1. Summary Statistics

| Metric | Value |
|--------|-------|
| Total episodes | 5000 |
| Goals | 2829 |
| Non-goals (OUT) | 2171 |
| Goal rate | 0.5658 (56.6%) |
| Mean episode time | 9.07 s |
| Median episode time | 9.05 s |
| Min episode time | 1.42 s |
| Max episode time | 17.09 s |
| Std dev episode time | 2.23 s |

## 2. Outcome Distribution

![Outcome Distribution](plots_4v4_center/01_outcome_distribution.png)

- **GOAL_LEFT**: 1410 (28.2%)
- **GOAL_RIGHT**: 1419 (28.4%)
- **OUT**: 2171 (43.4%)

## 3. Goal Rate by Formation

![Goal Rate by Formation](plots_4v4_center/02_goal_rate_by_formation.png)

| Formation | Episodes | Goal Rate |
|-----------|----------|-----------|
| 0 (Wide) | 2482 | 0.5584 |
| 1 (Compact) | 2518 | 0.5731 |

## 4. Ball Position Heatmap — Goal Probability

![Ball Position Heatmap](plots_4v4_center/03_ball_position_heatmap.png)

The cyan dashed rectangle marks the center zone where ball positions are concentrated.

## 5. Time-to-Score Distribution

![Time Distribution](plots_4v4_center/04_time_distribution.png)

- Goal episodes: mean=9.02s, median=9.02s
- Non-goal episodes: mean=9.13s, median=9.10s

## 6. Striker & Defender Distance Analysis

![Distance Analysis](plots_4v4_center/05_distance_analysis.png)

## 7. Statistical Hypothesis Tests

### Chi-Squared Test: Formation vs Goal Outcome

| Statistic | Value |
|-----------|-------|
| χ² | 1.0336 |
| p-value | 0.309310 |
| Degrees of freedom | 1 |
| Result | Not significant (p ≥ 0.05) |

### Welch's t-Test: Episode Time (Goal vs Non-goal)

| Statistic | Value |
|-----------|-------|
| t-statistic | -1.7592 |
| p-value | 0.078616 |
| Goal mean time | 9.02 s |
| Non-goal mean time | 9.13 s |
| Result | Not significant (p ≥ 0.05) |

### Mann-Whitney U Test: Episode Time

| Statistic | Value |
|-----------|-------|
| U-statistic | 2992607.50 |
| p-value | 0.121838 |
| Result | Not significant (p ≥ 0.05) |

## 8. Feature Correlation Matrix

![Correlation Matrix](plots_4v4_center/06_correlation_matrix.png)

**Top correlations with is_goal:**

| Feature | Correlation |
|---------|-------------|
| defender_x | -0.0714 |
| ball_x | +0.0547 |
| striker_x | +0.0298 |
| striker_z | +0.0254 |
| time_elapsed | -0.0249 |
| nearest_tm | +0.0191 |
| nearest_op | -0.0161 |
| formation_id | +0.0148 |

## 9. Per-Scenario Analysis

![Per Scenario](plots_4v4_center/07_per_scenario.png)

Total unique scenarios: 4944

| Scenario | Episodes | Goal Rate | Avg Time |
|----------|----------|-----------|----------|
| syn4v4c_1_56546 | 2 | 0.000 | 9.0s |
| syn4v4c_0_80630 | 2 | 0.500 | 9.5s |
| syn4v4c_0_56605 | 2 | 0.500 | 7.7s |
| syn4v4c_1_63937 | 2 | 0.500 | 7.8s |
| syn4v4c_0_31177 | 2 | 0.500 | 10.5s |
| syn4v4c_0_99586 | 2 | 0.500 | 10.2s |
| syn4v4c_1_30817 | 2 | 0.500 | 10.7s |
| syn4v4c_1_29088 | 2 | 0.500 | 8.7s |
| syn4v4c_0_6293 | 2 | 0.000 | 10.8s |
| syn4v4c_1_21423 | 2 | 1.000 | 9.0s |
| syn4v4c_1_15176 | 2 | 0.500 | 5.8s |
| syn4v4c_0_51587 | 2 | 0.000 | 6.1s |
| syn4v4c_0_25670 | 2 | 1.000 | 8.2s |
| syn4v4c_1_29676 | 2 | 0.500 | 9.7s |
| syn4v4c_1_90786 | 2 | 1.000 | 7.5s |
| syn4v4c_1_96712 | 2 | 0.000 | 8.7s |
| syn4v4c_1_49961 | 2 | 0.500 | 10.3s |
| syn4v4c_0_72561 | 2 | 1.000 | 9.4s |
| syn4v4c_1_84052 | 2 | 1.000 | 9.8s |
| syn4v4c_0_10786 | 2 | 0.000 | 8.8s |

## 10. Angle to Goal Analysis

![Angle Analysis](plots_4v4_center/08_angle_analysis.png)

## Bonus: Ball Position Scatter

![Ball Scatter](plots_4v4_center/09_ball_scatter.png)

## Bonus: Time Box Plot by Formation & Outcome

![Time Boxplot](plots_4v4_center/10_time_boxplot.png)

## 11. Robot Aggression Analysis

Aggression is a composite score (0–1) derived from 5 sub-metrics.

When real Webots data is available (from TDP_Logger’s `aggression_stats.log`), 
the score uses **measured** striker speed, time near ball, and attacking half time.

| Sub-metric | Weight | Meaning |
|------------|--------|---------|
| Striker Speed | 25% | Average striker movement speed (faster = more aggressive) |
| Time Near Ball | 25% | % of episode spent within 0.6m of ball (more = more aggressive) |
| Attacking Half | 20% | % of episode with ball in attacking half |
| Approach Speed | 15% | How quickly striker first reaches ball |
| Episode Speed | 15% | Faster episode = more direct/aggressive play |

![Aggression Overview](plots_4v4_center/11_aggression_overview.png)

| Metric | Goal Episodes | Non-goal Episodes |
|--------|---------------|-------------------|
| Mean aggression | 0.6823 | 0.6707 |
| Median aggression | 0.6826 | 0.6728 |
| Std dev | 0.0656 | 0.0659 |

**Correlation** (aggression ↔ goal): r = +0.0869

## 12. Aggression Radar Chart

![Aggression Radar](plots_4v4_center/12_aggression_radar.png)

### Sub-metric Averages

| Sub-metric | Goal | Non-goal | Wide | Compact |
|------------|------|----------|------|---------|
| Striker Speed | 0.598 | 0.565 | 0.587 | 0.580 |
| Time Near Ball | 0.694 | 0.688 | 0.693 | 0.690 |
| Attacking Half | 0.502 | 0.495 | 0.494 | 0.504 |
| Approach Speed | 0.745 | 0.741 | 0.744 | 0.741 |
| Episode Speed | 0.982 | 0.982 | 0.982 | 0.982 |

## 13. Aggression Heatmap by Ball Position

![Aggression Heatmap](plots_4v4_center/13_aggression_heatmap.png)
