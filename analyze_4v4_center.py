#!/usr/bin/env python3
"""
============================================================================
Comprehensive Statistical Analysis — 4v4 Center Scenarios
ENG5325 Robotics TDP — Member 5
============================================================================
Parses game_stats logs for 4v4 center-field scenarios and produces
13 statistical analyses with plots, tables, hypothesis tests, and
robot aggression metrics.

Usage:
    python analyze_4v4_center.py
    python analyze_4v4_center.py --log-files "game_stats_member5*.log,synthetic_4v4_center.log"
    python analyze_4v4_center.py --log-files "synthetic_4v4_center.log"

Outputs:
    plots_4v4_center/       — PNG plots (13 figures)
    analysis_4v4_center_report.md — Summary report with all stats
============================================================================
"""

import argparse
import glob
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

_CONTROLLERS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "TDP_Simu", "controllers")
if _CONTROLLERS not in sys.path:
    sys.path.insert(0, _CONTROLLERS)
from common.constants import PITCH_X_HALF, PITCH_Z_HALF, GOAL_X, GOAL_Z_HALF


# ─────────────────────────────────────────────────────────────────
#  Log parsing  (same format as train_surrogate / generate_analysis)
# ─────────────────────────────────────────────────────────────────

def resolve_log_paths(log_arg, base_dir):
    if not log_arg:
        log_arg = "game_stats*.log"
    paths = []
    for part in log_arg.split(","):
        part = part.strip()
        if not part:
            continue
        if not os.path.isabs(part):
            part = os.path.join(base_dir, part)
        if any(c in part for c in "*?["):
            paths.extend(glob.glob(part))
        elif os.path.isfile(part):
            paths.append(part)
    return sorted(set(paths))


def parse_logs(log_paths):
    records = []
    for lp in log_paths:
        if not os.path.isfile(lp):
            continue
        starts = {}
        with open(lp, "r") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split(",")
                try:
                    if parts[0] == "EPISODE_START" and len(parts) >= 8:
                        eid = int(parts[1])
                        starts[eid] = {
                            "episode_id": eid,
                            "ball_x": float(parts[2]),
                            "ball_z": float(parts[3]),
                            "striker_x": float(parts[4]),
                            "striker_z": float(parts[5]),
                            "defender_x": float(parts[6]),
                            "defender_z": float(parts[7]),
                            "team_size": int(float(parts[8])) if len(parts) > 8 else 0,
                            "formation_id": int(float(parts[9])) if len(parts) > 9 else 0,
                            "seed": int(float(parts[10])) if len(parts) > 10 else 0,
                            "nearest_tm": float(parts[11]) if len(parts) > 11 else 0.0,
                            "nearest_op": float(parts[12]) if len(parts) > 12 else 0.0,
                            "angle_goal": float(parts[13]) if len(parts) > 13 else 0.0,
                            "formation_w": float(parts[14]) if len(parts) > 14 else 0.0,
                            "formation_h": float(parts[15]) if len(parts) > 15 else 0.0,
                            "scenario_label": parts[-1].strip() if parts else "",
                            "log_file": os.path.basename(lp),
                        }
                    elif parts[0] == "EPISODE_END" and len(parts) >= 4:
                        eid = int(parts[1])
                        if eid in starts:
                            row = dict(starts[eid])
                            row["outcome"] = parts[2]
                            row["time_elapsed"] = float(parts[3])
                            row["is_goal"] = 1 if parts[2] in ("GOAL_LEFT", "GOAL_RIGHT") else 0
                            records.append(row)
                except (ValueError, IndexError):
                    continue
    return records


# ─────────────────────────────────────────────────────────────────
#  Pitch drawing helper
# ─────────────────────────────────────────────────────────────────

def draw_pitch(ax, title=""):
    ax.set_xlim(-PITCH_X_HALF - 0.5, PITCH_X_HALF + 0.5)
    ax.set_ylim(-PITCH_Z_HALF - 0.5, PITCH_Z_HALF + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("X (pitch length, m)")
    ax.set_ylabel("Z (pitch width, m)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    rect = patches.Rectangle((-PITCH_X_HALF, -PITCH_Z_HALF),
                              2 * PITCH_X_HALF, 2 * PITCH_Z_HALF,
                              lw=1.5, edgecolor="white", facecolor="none")
    ax.add_patch(rect)
    ax.plot([0, 0], [-PITCH_Z_HALF, PITCH_Z_HALF], "w-", lw=1)
    cc = plt.Circle((0, 0), 1.5, color="white", fill=False, lw=1)
    ax.add_patch(cc)
    for sign in (-1, 1):
        ax.plot([sign * GOAL_X, sign * GOAL_X],
                [-GOAL_Z_HALF, GOAL_Z_HALF],
                color="yellow", lw=3, solid_capstyle="round")
    # Highlight center zone
    cz = patches.Rectangle((-2, -2), 4, 4, lw=2, ls="--",
                            edgecolor="cyan", facecolor="none", alpha=0.6)
    ax.add_patch(cz)


# ─────────────────────────────────────────────────────────────────
#  Analysis functions
# ─────────────────────────────────────────────────────────────────

def analysis_1_summary(records, report_lines):
    """Summary statistics."""
    n = len(records)
    goals = sum(r["is_goal"] for r in records)
    times = [r["time_elapsed"] for r in records]
    goal_rate = goals / n if n else 0

    report_lines.append("## 1. Summary Statistics\n")
    report_lines.append(f"| Metric | Value |")
    report_lines.append(f"|--------|-------|")
    report_lines.append(f"| Total episodes | {n} |")
    report_lines.append(f"| Goals | {goals} |")
    report_lines.append(f"| Non-goals (OUT) | {n - goals} |")
    report_lines.append(f"| Goal rate | {goal_rate:.4f} ({goal_rate*100:.1f}%) |")
    report_lines.append(f"| Mean episode time | {np.mean(times):.2f} s |")
    report_lines.append(f"| Median episode time | {np.median(times):.2f} s |")
    report_lines.append(f"| Min episode time | {np.min(times):.2f} s |")
    report_lines.append(f"| Max episode time | {np.max(times):.2f} s |")
    report_lines.append(f"| Std dev episode time | {np.std(times):.2f} s |")
    report_lines.append("")
    return {"n": n, "goals": goals, "goal_rate": goal_rate}


def analysis_2_outcome_distribution(records, plot_dir, report_lines):
    """Outcome distribution bar chart."""
    outcomes = [r["outcome"] for r in records]
    counts = Counter(outcomes)
    labels = sorted(counts.keys())
    values = [counts[l] for l in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#27ae60" if "GOAL" in l else "#e74c3c" for l in labels]
    bars = ax.bar(labels, values, color=colors, edgecolor="white", lw=0.8)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(v), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Outcome Distribution — 4v4 Center Scenarios", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", labelsize=11)
    fig.tight_layout()
    path = os.path.join(plot_dir, "01_outcome_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 2. Outcome Distribution\n")
    report_lines.append(f"![Outcome Distribution](plots_4v4_center/01_outcome_distribution.png)\n")
    for l in labels:
        pct = counts[l] / len(records) * 100
        report_lines.append(f"- **{l}**: {counts[l]} ({pct:.1f}%)")
    report_lines.append("")


def analysis_3_goal_rate_by_formation(records, plot_dir, report_lines):
    """Goal rate comparison: wide vs compact formation."""
    by_form = defaultdict(list)
    for r in records:
        by_form[r["formation_id"]].append(r["is_goal"])

    labels = []
    rates = []
    counts_f = []
    for fid in sorted(by_form.keys()):
        goals_list = by_form[fid]
        rate = np.mean(goals_list)
        labels.append(f"Formation {fid}\n({'Wide' if fid == 0 else 'Compact'})")
        rates.append(rate)
        counts_f.append(len(goals_list))

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#3498db", "#e67e22"][:len(labels)]
    bars = ax.bar(labels, rates, color=colors, edgecolor="white", lw=0.8)
    for bar, r, c in zip(bars, rates, counts_f):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{r:.3f}\n(n={c})", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Goal Rate", fontsize=12)
    ax.set_title("Goal Rate by Formation Type — 4v4 Center", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(rates) * 1.3 if rates else 1.0)
    fig.tight_layout()
    path = os.path.join(plot_dir, "02_goal_rate_by_formation.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 3. Goal Rate by Formation\n")
    report_lines.append(f"![Goal Rate by Formation](plots_4v4_center/02_goal_rate_by_formation.png)\n")
    report_lines.append("| Formation | Episodes | Goal Rate |")
    report_lines.append("|-----------|----------|-----------|")
    for fid in sorted(by_form.keys()):
        n = len(by_form[fid])
        r = np.mean(by_form[fid])
        name = "Wide" if fid == 0 else "Compact"
        report_lines.append(f"| {fid} ({name}) | {n} | {r:.4f} |")
    report_lines.append("")


def analysis_4_ball_position_heatmap(records, plot_dir, report_lines):
    """Heatmap of goal probability by ball starting position."""
    bx = np.array([r["ball_x"] for r in records])
    bz = np.array([r["ball_z"] for r in records])
    is_goal = np.array([r["is_goal"] for r in records])

    xs = np.linspace(-PITCH_X_HALF, PITCH_X_HALF, 60)
    zs = np.linspace(-PITCH_Z_HALF, PITCH_Z_HALF, 40)

    H_goal, _, _ = np.histogram2d(bx, bz, bins=[xs, zs], weights=is_goal)
    H_total, _, _ = np.histogram2d(bx, bz, bins=[xs, zs])
    H_total = np.maximum(H_total, 1e-10)
    prob = H_goal / H_total

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("#2e7d32")
    im = ax.pcolormesh(xs, zs, prob.T, cmap="RdYlGn", shading="auto",
                       vmin=0.0, vmax=1.0, alpha=0.85)
    draw_pitch(ax, title="Empirical Goal Probability by Ball Position — 4v4 Center")
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("P(Goal)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(plot_dir, "03_ball_position_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 4. Ball Position Heatmap — Goal Probability\n")
    report_lines.append(f"![Ball Position Heatmap](plots_4v4_center/03_ball_position_heatmap.png)\n")
    report_lines.append("The cyan dashed rectangle marks the center zone where ball positions are concentrated.\n")


def analysis_5_time_distribution(records, plot_dir, report_lines):
    """Histogram of episode durations: goals vs non-goals."""
    t_goal = [r["time_elapsed"] for r in records if r["is_goal"]]
    t_no = [r["time_elapsed"] for r in records if not r["is_goal"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, max(r["time_elapsed"] for r in records), 30)
    ax.hist(t_goal, bins=bins, alpha=0.7, label=f"Goal (n={len(t_goal)})",
            color="#27ae60", edgecolor="white", lw=0.5)
    ax.hist(t_no, bins=bins, alpha=0.7, label=f"Non-goal (n={len(t_no)})",
            color="#e74c3c", edgecolor="white", lw=0.5)
    ax.set_xlabel("Time Elapsed (s)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Episode Duration Distribution — Goals vs Non-goals", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    fig.tight_layout()
    path = os.path.join(plot_dir, "04_time_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 5. Time-to-Score Distribution\n")
    report_lines.append(f"![Time Distribution](plots_4v4_center/04_time_distribution.png)\n")
    report_lines.append(f"- Goal episodes: mean={np.mean(t_goal):.2f}s, median={np.median(t_goal):.2f}s")
    report_lines.append(f"- Non-goal episodes: mean={np.mean(t_no):.2f}s, median={np.median(t_no):.2f}s" if t_no else "")
    report_lines.append("")


def analysis_6_distance_analysis(records, plot_dir, report_lines):
    """Striker & Defender distance from ball vs goal probability."""
    striker_dist = [math.hypot(r["striker_x"] - r["ball_x"],
                               r["striker_z"] - r["ball_z"]) for r in records]
    defender_dist = [math.hypot(r["defender_x"] - r["ball_x"],
                                r["defender_z"] - r["ball_z"]) for r in records]
    is_goal = [r["is_goal"] for r in records]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Striker distance
    ax = axes[0]
    bins_s = np.linspace(0, max(striker_dist), 12)
    bin_idx = np.digitize(striker_dist, bins_s) - 1
    bin_rates = []
    bin_centers = []
    for i in range(len(bins_s) - 1):
        mask = bin_idx == i
        if mask.sum() > 0:
            rate = np.array(is_goal)[mask].mean()
            bin_rates.append(rate)
            bin_centers.append((bins_s[i] + bins_s[i + 1]) / 2)
    ax.bar(bin_centers, bin_rates, width=(bins_s[1] - bins_s[0]) * 0.8,
           color="#3498db", edgecolor="white", lw=0.5)
    ax.set_xlabel("Striker Distance from Ball (m)")
    ax.set_ylabel("Goal Rate")
    ax.set_title("Goal Rate vs Striker Distance")

    # Defender distance
    ax = axes[1]
    bins_d = np.linspace(0, max(defender_dist), 12)
    bin_idx = np.digitize(defender_dist, bins_d) - 1
    bin_rates = []
    bin_centers = []
    for i in range(len(bins_d) - 1):
        mask = bin_idx == i
        if mask.sum() > 0:
            rate = np.array(is_goal)[mask].mean()
            bin_rates.append(rate)
            bin_centers.append((bins_d[i] + bins_d[i + 1]) / 2)
    ax.bar(bin_centers, bin_rates, width=(bins_d[1] - bins_d[0]) * 0.8,
           color="#e67e22", edgecolor="white", lw=0.5)
    ax.set_xlabel("Defender Distance from Ball (m)")
    ax.set_ylabel("Goal Rate")
    ax.set_title("Goal Rate vs Defender Distance")

    fig.suptitle("Distance Analysis — 4v4 Center", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(plot_dir, "05_distance_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 6. Striker & Defender Distance Analysis\n")
    report_lines.append(f"![Distance Analysis](plots_4v4_center/05_distance_analysis.png)\n")


def analysis_7_statistical_tests(records, report_lines):
    """Chi-squared test and t-test."""
    from scipy import stats

    # Chi-squared: formation vs goal outcome
    by_form = defaultdict(lambda: {"goal": 0, "no_goal": 0})
    for r in records:
        if r["is_goal"]:
            by_form[r["formation_id"]]["goal"] += 1
        else:
            by_form[r["formation_id"]]["no_goal"] += 1

    report_lines.append("## 7. Statistical Hypothesis Tests\n")

    if len(by_form) >= 2:
        table = []
        for fid in sorted(by_form.keys()):
            table.append([by_form[fid]["goal"], by_form[fid]["no_goal"]])
        table = np.array(table)
        chi2, p_chi, dof, expected = stats.chi2_contingency(table)
        report_lines.append("### Chi-Squared Test: Formation vs Goal Outcome\n")
        report_lines.append(f"| Statistic | Value |")
        report_lines.append(f"|-----------|-------|")
        report_lines.append(f"| χ² | {chi2:.4f} |")
        report_lines.append(f"| p-value | {p_chi:.6f} |")
        report_lines.append(f"| Degrees of freedom | {dof} |")
        sig = "**Significant** (p < 0.05)" if p_chi < 0.05 else "Not significant (p ≥ 0.05)"
        report_lines.append(f"| Result | {sig} |")
        report_lines.append("")
    else:
        report_lines.append("Not enough formation types for chi-squared test.\n")

    # t-test: goal time vs non-goal time
    goal_times = [r["time_elapsed"] for r in records if r["is_goal"]]
    nogoal_times = [r["time_elapsed"] for r in records if not r["is_goal"]]
    if goal_times and nogoal_times:
        t_stat, p_ttest = stats.ttest_ind(goal_times, nogoal_times, equal_var=False)
        report_lines.append("### Welch's t-Test: Episode Time (Goal vs Non-goal)\n")
        report_lines.append(f"| Statistic | Value |")
        report_lines.append(f"|-----------|-------|")
        report_lines.append(f"| t-statistic | {t_stat:.4f} |")
        report_lines.append(f"| p-value | {p_ttest:.6f} |")
        report_lines.append(f"| Goal mean time | {np.mean(goal_times):.2f} s |")
        report_lines.append(f"| Non-goal mean time | {np.mean(nogoal_times):.2f} s |")
        sig = "**Significant** (p < 0.05)" if p_ttest < 0.05 else "Not significant (p ≥ 0.05)"
        report_lines.append(f"| Result | {sig} |")
        report_lines.append("")

    # Mann-Whitney U test (non-parametric alternative)
    if goal_times and nogoal_times:
        u_stat, p_mann = stats.mannwhitneyu(goal_times, nogoal_times, alternative="two-sided")
        report_lines.append("### Mann-Whitney U Test: Episode Time\n")
        report_lines.append(f"| Statistic | Value |")
        report_lines.append(f"|-----------|-------|")
        report_lines.append(f"| U-statistic | {u_stat:.2f} |")
        report_lines.append(f"| p-value | {p_mann:.6f} |")
        sig = "**Significant** (p < 0.05)" if p_mann < 0.05 else "Not significant (p ≥ 0.05)"
        report_lines.append(f"| Result | {sig} |")
        report_lines.append("")


def analysis_8_correlation_matrix(records, plot_dir, report_lines):
    """Feature correlation with goal outcome."""
    features = ["ball_x", "ball_z", "striker_x", "striker_z",
                "defender_x", "defender_z", "formation_id",
                "nearest_tm", "nearest_op", "angle_goal",
                "formation_w", "formation_h", "is_goal", "time_elapsed"]

    data = {}
    for f in features:
        data[f] = np.array([r.get(f, 0) for r in records], dtype=float)

    n_feat = len(features)
    corr = np.zeros((n_feat, n_feat))
    for i in range(n_feat):
        for j in range(n_feat):
            d1, d2_arr = data[features[i]], data[features[j]]
            if np.std(d1) < 1e-10 or np.std(d2_arr) < 1e-10:
                corr[i, j] = 0.0
            else:
                corr[i, j] = np.corrcoef(d1, d2_arr)[0, 1]

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(n_feat))
    ax.set_yticks(range(n_feat))
    short_names = [f.replace("_", "\n") for f in features]
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(short_names, fontsize=9)
    for i in range(n_feat):
        for j in range(n_feat):
            val = corr[i, j]
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)
    ax.set_title("Feature Correlation Matrix — 4v4 Center", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    fig.tight_layout()
    path = os.path.join(plot_dir, "06_correlation_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 8. Feature Correlation Matrix\n")
    report_lines.append(f"![Correlation Matrix](plots_4v4_center/06_correlation_matrix.png)\n")

    # Top correlations with is_goal
    goal_idx = features.index("is_goal")
    corr_goal = [(features[i], corr[i, goal_idx]) for i in range(n_feat) if i != goal_idx]
    corr_goal.sort(key=lambda x: abs(x[1]), reverse=True)
    report_lines.append("**Top correlations with is_goal:**\n")
    report_lines.append("| Feature | Correlation |")
    report_lines.append("|---------|-------------|")
    for name, val in corr_goal[:8]:
        report_lines.append(f"| {name} | {val:+.4f} |")
    report_lines.append("")


def analysis_9_per_scenario(records, plot_dir, report_lines):
    """Per-scenario goal rate and avg time."""
    buckets = defaultdict(list)
    for r in records:
        label = r.get("scenario_label", "unknown")
        buckets[label].append(r)

    stats = []
    for sid, items in buckets.items():
        goals_arr = [i["is_goal"] for i in items]
        times_arr = [i["time_elapsed"] for i in items]
        stats.append({
            "scenario": sid,
            "n": len(items),
            "goal_rate": np.mean(goals_arr),
            "avg_time": np.mean(times_arr),
        })
    stats.sort(key=lambda s: s["n"], reverse=True)

    if len(stats) > 1:
        top = stats[:25]
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))

        # Goal rate
        ax = axes[0]
        names = [s["scenario"][:20] for s in top]
        ax.bar(range(len(top)), [s["goal_rate"] for s in top], color="#3498db")
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Goal Rate")
        ax.set_title("Goal Rate per Scenario (top 25)")

        # Avg time
        ax = axes[1]
        ax.bar(range(len(top)), [s["avg_time"] for s in top], color="#e67e22")
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Avg Time (s)")
        ax.set_title("Average Episode Time per Scenario (top 25)")

        fig.suptitle("Per-Scenario Analysis — 4v4 Center", fontsize=14, fontweight="bold")
        fig.tight_layout()
        path = os.path.join(plot_dir, "07_per_scenario.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        report_lines.append("## 9. Per-Scenario Analysis\n")
        report_lines.append(f"![Per Scenario](plots_4v4_center/07_per_scenario.png)\n")
    else:
        report_lines.append("## 9. Per-Scenario Analysis\n")
        report_lines.append("Only one scenario type found — skipping per-scenario chart.\n")

    report_lines.append(f"Total unique scenarios: {len(stats)}\n")
    report_lines.append("| Scenario | Episodes | Goal Rate | Avg Time |")
    report_lines.append("|----------|----------|-----------|----------|")
    for s in stats[:20]:
        report_lines.append(f"| {s['scenario']} | {s['n']} | {s['goal_rate']:.3f} | {s['avg_time']:.1f}s |")
    report_lines.append("")


def analysis_10_angle_analysis(records, plot_dir, report_lines):
    """Goal rate vs angle to goal — polar/bar chart."""
    angles = np.array([r["angle_goal"] for r in records])
    is_goal = np.array([r["is_goal"] for r in records])

    # Bin angles into 12 sectors
    n_bins = 12
    bins = np.linspace(-math.pi, math.pi, n_bins + 1)
    bin_idx = np.digitize(angles, bins) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    bin_rates = []
    bin_counts = []
    bin_centers = []
    for i in range(n_bins):
        mask = bin_idx == i
        cnt = mask.sum()
        rate = is_goal[mask].mean() if cnt > 0 else 0
        bin_rates.append(rate)
        bin_counts.append(cnt)
        bin_centers.append((bins[i] + bins[i + 1]) / 2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bar chart
    ax = axes[0]
    colors_bar = plt.cm.RdYlGn(np.array(bin_rates))
    ax.bar(range(n_bins), bin_rates, color=colors_bar, edgecolor="white", lw=0.5)
    ax.set_xticks(range(n_bins))
    ax.set_xticklabels([f"{math.degrees(c):.0f}°" for c in bin_centers],
                       rotation=45, fontsize=9)
    ax.set_ylabel("Goal Rate")
    ax.set_title("Goal Rate vs Angle to Goal")

    # Polar plot
    ax2 = axes[1]
    ax2.remove()
    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    width = 2 * math.pi / n_bins
    bars = ax2.bar(bin_centers, bin_rates, width=width * 0.9, alpha=0.8)
    for bar, rate in zip(bars, bin_rates):
        bar.set_facecolor(plt.cm.RdYlGn(rate))
    ax2.set_title("Polar: Goal Rate by Angle", pad=20)

    fig.suptitle("Angle to Goal Analysis — 4v4 Center", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(plot_dir, "08_angle_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 10. Angle to Goal Analysis\n")
    report_lines.append(f"![Angle Analysis](plots_4v4_center/08_angle_analysis.png)\n")


def analysis_extra_ball_scatter(records, plot_dir, report_lines):
    """Ball position scatter: goals vs non-goals."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("#2e7d32")

    no_goal = [(r["ball_x"], r["ball_z"]) for r in records if not r["is_goal"]]
    goal = [(r["ball_x"], r["ball_z"]) for r in records if r["is_goal"]]

    if no_goal:
        ax.scatter([p[0] for p in no_goal], [p[1] for p in no_goal],
                   c="#e74c3c", s=12, alpha=0.3, label=f"Non-goal ({len(no_goal)})")
    if goal:
        ax.scatter([p[0] for p in goal], [p[1] for p in goal],
                   c="#2ecc71", s=18, alpha=0.6, label=f"Goal ({len(goal)})",
                   edgecolors="white", lw=0.3)

    draw_pitch(ax, title="Ball Start Positions — Goals vs Non-goals")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.8)
    fig.tight_layout()
    path = os.path.join(plot_dir, "09_ball_scatter.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## Bonus: Ball Position Scatter\n")
    report_lines.append(f"![Ball Scatter](plots_4v4_center/09_ball_scatter.png)\n")


def analysis_extra_time_boxplot(records, plot_dir, report_lines):
    """Box plot of episode time by formation and outcome."""
    from itertools import product

    formulations = sorted(set(r["formation_id"] for r in records))
    outcomes = ["Goal", "Non-goal"]

    data_groups = []
    labels_groups = []
    for fid in formulations:
        for is_g in [1, 0]:
            times = [r["time_elapsed"] for r in records
                     if r["formation_id"] == fid and r["is_goal"] == is_g]
            if times:
                data_groups.append(times)
                fname = "Wide" if fid == 0 else "Compact"
                oname = "Goal" if is_g else "Non-goal"
                labels_groups.append(f"{fname}\n{oname}")

    if data_groups:
        fig, ax = plt.subplots(figsize=(10, 6))
        bp = ax.boxplot(data_groups, labels=labels_groups, patch_artist=True)
        colors_box = ["#27ae60", "#e74c3c", "#2ecc71", "#c0392b"]
        for patch, color in zip(bp["boxes"], colors_box[:len(data_groups)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_ylabel("Episode Time (s)")
        ax.set_title("Episode Time by Formation & Outcome — 4v4 Center",
                      fontsize=13, fontweight="bold")
        fig.tight_layout()
        path = os.path.join(plot_dir, "10_time_boxplot.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        report_lines.append("## Bonus: Time Box Plot by Formation & Outcome\n")
        report_lines.append(f"![Time Boxplot](plots_4v4_center/10_time_boxplot.png)\n")


# ─────────────────────────────────────────────────────────────────
#  Aggression metrics — real Webots data + derived fallback
# ─────────────────────────────────────────────────────────────────

def parse_aggression_log(base_dir):
    """
    Parse aggression_stats.log written by TDP_Logger.

    Format: EPISODE_AGGRESSION,eid,outcome,elapsed,avg_speed,time_near_ball,
            time_attacking_half,approach_time_striker

    Returns dict mapping episode_id -> aggression fields.
    """
    aggr_path = os.path.join(base_dir, "aggression_stats.log")
    result = {}

    # Also check for rotated files
    aggr_files = [aggr_path]
    aggr_files.extend(glob.glob(os.path.join(base_dir, "aggression_stats_*.log")))

    for fpath in aggr_files:
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r") as f:
            for raw in f:
                line = raw.strip()
                if not line or not line.startswith("EPISODE_AGGRESSION"):
                    continue
                parts = line.split(",")
                try:
                    eid = int(parts[1])
                    result[eid] = {
                        "webots_avg_speed": float(parts[4]),
                        "webots_time_near_ball": float(parts[5]),
                        "webots_time_attacking_half": float(parts[6]),
                        "webots_approach_time": float(parts[7]) if len(parts) > 7 else -1.0,
                    }
                except (ValueError, IndexError):
                    continue

    return result


def compute_aggression(records, base_dir=None):
    """
    Compute per-episode aggression scores.

    Uses REAL Webots data from aggression_stats.log (TDP_Logger) when
    available, otherwise falls back to derived proxies from position data.

    Real Webots metrics (from TDP_Logger):
        - Striker avg speed (m/s)
        - Time near ball (s)
        - Time in attacking half (s)
        - Striker approach time (s)

    Derived proxies (for synthetic data):
        - Striker proximity to ball
        - Defensive pressure (nearest opponent)
        - Formation push (position forward)
        - Engagement speed (inverse episode time)

    Composite aggression score: 0.0 (passive) to 1.0 (most aggressive).
    """
    # Try loading real Webots aggression data
    webots_aggr = {}
    if base_dir:
        webots_aggr = parse_aggression_log(base_dir)
        if webots_aggr:
            print(f"[INFO] Loaded {len(webots_aggr)} real Webots aggression records from aggression_stats.log")

    MAX_TIME = 500.0
    MAX_SPEED = 0.5       # NAO max walking speed ~0.28 m/s; cap at 0.5
    has_webots = len(webots_aggr) > 0

    for r in records:
        eid = r.get("episode_id", -1)
        elapsed = r["time_elapsed"]
        wa = webots_aggr.get(eid)

        if wa is not None:
            # ── Use REAL Webots data ──
            r["webots_avg_speed"] = wa["webots_avg_speed"]
            r["webots_time_near_ball"] = wa["webots_time_near_ball"]
            r["webots_time_attacking_half"] = wa["webots_time_attacking_half"]
            r["webots_approach_time"] = wa["webots_approach_time"]
            r["aggression_source"] = "webots"

            # Normalised sub-metrics from real data
            r["aggr_striker_speed"] = min(1.0, wa["webots_avg_speed"] / MAX_SPEED)
            near_pct = wa["webots_time_near_ball"] / max(elapsed, 0.1)
            r["aggr_time_near_ball"] = min(1.0, near_pct)
            atk_pct = wa["webots_time_attacking_half"] / max(elapsed, 0.1)
            r["aggr_attacking_half"] = min(1.0, atk_pct)
            approach_t = wa["webots_approach_time"]
            r["aggr_approach_speed"] = max(0.0, 1.0 - approach_t / 10.0) if approach_t >= 0 else 0.5
            r["aggr_speed"] = max(0.0, 1.0 - elapsed / MAX_TIME)

            # Composite (real data weights)
            r["aggression_score"] = (
                0.25 * r["aggr_striker_speed"] +
                0.25 * r["aggr_time_near_ball"] +
                0.20 * r["aggr_attacking_half"] +
                0.15 * r["aggr_approach_speed"] +
                0.15 * r["aggr_speed"]
            )
        else:
            # ── Derived proxies (synthetic/no logger data) ──
            r["aggression_source"] = "derived"
            r["webots_avg_speed"] = 0.0
            r["webots_time_near_ball"] = 0.0
            r["webots_time_attacking_half"] = 0.0
            r["webots_approach_time"] = -1.0

            s_dist = math.hypot(r["striker_x"] - r["ball_x"],
                                r["striker_z"] - r["ball_z"])
            r["aggr_striker_speed"] = max(0.0, 1.0 - s_dist / 3.0)
            r["aggr_time_near_ball"] = max(0.0, 1.0 - r["nearest_op"] / 5.0)
            push = (r["striker_x"] + PITCH_X_HALF) / (2 * PITCH_X_HALF)
            r["aggr_attacking_half"] = max(0.0, min(1.0, push))
            r["aggr_approach_speed"] = max(0.0, 1.0 - r["nearest_op"] / 6.0)
            r["aggr_speed"] = max(0.0, 1.0 - elapsed / MAX_TIME)

            r["aggression_score"] = (
                0.25 * r["aggr_striker_speed"] +
                0.25 * r["aggr_time_near_ball"] +
                0.20 * r["aggr_attacking_half"] +
                0.15 * r["aggr_approach_speed"] +
                0.15 * r["aggr_speed"]
            )

    return records


def analysis_aggression_overview(records, plot_dir, report_lines):
    """
    Plot 1: Aggression score distribution (goal vs non-goal).
    Plot 2: Aggression score vs goal rate (binned).
    """
    scores = np.array([r["aggression_score"] for r in records])
    is_goal = np.array([r["is_goal"] for r in records])

    # ── Distribution ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    bins = np.linspace(0, 1, 25)
    g_scores = scores[is_goal == 1]
    ng_scores = scores[is_goal == 0]
    ax.hist(g_scores, bins=bins, alpha=0.7, color="#27ae60",
            edgecolor="white", lw=0.5, label=f"Goal (n={len(g_scores)})")
    ax.hist(ng_scores, bins=bins, alpha=0.7, color="#e74c3c",
            edgecolor="white", lw=0.5, label=f"Non-goal (n={len(ng_scores)})")
    ax.set_xlabel("Aggression Score")
    ax.set_ylabel("Count")
    ax.set_title("Aggression Score Distribution")
    ax.legend(fontsize=10)

    # ── Binned goal rate ──
    ax = axes[1]
    n_bins = 10
    bin_edges = np.linspace(scores.min(), scores.max(), n_bins + 1)
    bin_idx = np.clip(np.digitize(scores, bin_edges) - 1, 0, n_bins - 1)
    bin_rates, bin_centers, bin_counts = [], [], []
    for i in range(n_bins):
        mask = bin_idx == i
        if mask.sum() > 0:
            bin_rates.append(is_goal[mask].mean())
            bin_centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
            bin_counts.append(mask.sum())
    colors_bar = plt.cm.RdYlGn(np.array(bin_rates))
    bars = ax.bar(bin_centers, bin_rates,
                  width=(bin_edges[1] - bin_edges[0]) * 0.85,
                  color=colors_bar, edgecolor="white", lw=0.5)
    for bar, rate, cnt in zip(bars, bin_rates, bin_counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"n={cnt}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Aggression Score")
    ax.set_ylabel("Goal Rate")
    ax.set_title("Goal Rate vs Aggression Level")

    fig.suptitle("Robot Aggression Analysis — 4v4 Center",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(plot_dir, "11_aggression_overview.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Report ──
    report_lines.append("## 11. Robot Aggression Analysis\n")
    report_lines.append("Aggression is a composite score (0–1) derived from 5 sub-metrics.\n")
    report_lines.append("When real Webots data is available (from TDP_Logger’s `aggression_stats.log`), ")
    report_lines.append("the score uses **measured** striker speed, time near ball, and attacking half time.\n")
    report_lines.append("| Sub-metric | Weight | Meaning |")
    report_lines.append("|------------|--------|---------|")
    report_lines.append("| Striker Speed | 25% | Average striker movement speed (faster = more aggressive) |")
    report_lines.append("| Time Near Ball | 25% | % of episode spent within 0.6m of ball (more = more aggressive) |")
    report_lines.append("| Attacking Half | 20% | % of episode with ball in attacking half |")
    report_lines.append("| Approach Speed | 15% | How quickly striker first reaches ball |")
    report_lines.append("| Episode Speed | 15% | Faster episode = more direct/aggressive play |")
    report_lines.append("")
    report_lines.append(f"![Aggression Overview](plots_4v4_center/11_aggression_overview.png)\n")

    # Summary stats
    report_lines.append("| Metric | Goal Episodes | Non-goal Episodes |")
    report_lines.append("|--------|---------------|-------------------|")
    report_lines.append(f"| Mean aggression | {g_scores.mean():.4f} | {ng_scores.mean():.4f} |")
    report_lines.append(f"| Median aggression | {np.median(g_scores):.4f} | {np.median(ng_scores):.4f} |")
    report_lines.append(f"| Std dev | {g_scores.std():.4f} | {ng_scores.std():.4f} |")
    report_lines.append("")

    # Correlation
    if np.std(scores) > 1e-10:
        corr = np.corrcoef(scores, is_goal)[0, 1]
        report_lines.append(f"**Correlation** (aggression ↔ goal): r = {corr:+.4f}\n")


def analysis_aggression_radar(records, plot_dir, report_lines):
    """
    Radar chart comparing aggression sub-metrics:
      - Goal vs Non-goal episodes
      - Wide vs Compact formation
    """
    sub_keys = ["aggr_striker_speed", "aggr_time_near_ball",
                "aggr_attacking_half", "aggr_approach_speed", "aggr_speed"]
    sub_labels = ["Striker\nSpeed", "Time Near\nBall",
                  "Attacking\nHalf", "Approach\nSpeed",
                  "Episode\nSpeed"]

    def avg_sub(subset):
        return [np.mean([r[k] for r in subset]) for k in sub_keys]

    goal_recs = [r for r in records if r["is_goal"]]
    nogoal_recs = [r for r in records if not r["is_goal"]]
    wide_recs = [r for r in records if r["formation_id"] == 0]
    compact_recs = [r for r in records if r["formation_id"] == 1]

    def radar_plot(ax, data_sets, colors, line_labels, title):
        n = len(sub_keys)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(0)
        ax.set_ylim(0, 1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(sub_labels, fontsize=8)
        for vals, color, label in zip(data_sets, colors, line_labels):
            vals_closed = vals + vals[:1]
            ax.plot(angles, vals_closed, "o-", lw=2, color=color, label=label)
            ax.fill(angles, vals_closed, alpha=0.15, color=color)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=20)

    fig = plt.figure(figsize=(14, 6))

    # Radar 1: Goal vs Non-goal
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    goal_vals = avg_sub(goal_recs) if goal_recs else [0] * len(sub_keys)
    ng_vals = avg_sub(nogoal_recs) if nogoal_recs else [0] * len(sub_keys)
    radar_plot(ax1, [goal_vals, ng_vals], ["#27ae60", "#e74c3c"],
              ["Goal", "Non-goal"], "Goal vs Non-goal")

    # Radar 2: Wide vs Compact
    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    wide_vals = avg_sub(wide_recs) if wide_recs else [0] * len(sub_keys)
    compact_vals = avg_sub(compact_recs) if compact_recs else [0] * len(sub_keys)
    radar_plot(ax2, [wide_vals, compact_vals], ["#3498db", "#e67e22"],
              ["Wide", "Compact"], "Wide vs Compact Formation")

    fig.suptitle("Aggression Radar — 4v4 Center", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(plot_dir, "12_aggression_radar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 12. Aggression Radar Chart\n")
    report_lines.append(f"![Aggression Radar](plots_4v4_center/12_aggression_radar.png)\n")

    # Table: sub-metric averages
    report_lines.append("### Sub-metric Averages\n")
    report_lines.append("| Sub-metric | Goal | Non-goal | Wide | Compact |")
    report_lines.append("|------------|------|----------|------|---------|")
    for i, label in enumerate(sub_labels):
        clean = label.replace('\n', ' ')
        g = goal_vals[i] if goal_recs else 0
        ng = ng_vals[i] if nogoal_recs else 0
        w = wide_vals[i] if wide_recs else 0
        c = compact_vals[i] if compact_recs else 0
        report_lines.append(f"| {clean} | {g:.3f} | {ng:.3f} | {w:.3f} | {c:.3f} |")
    report_lines.append("")


def analysis_aggression_heatmap(records, plot_dir, report_lines):
    """Pitch heatmap showing average aggression score by ball position."""
    bx = np.array([r["ball_x"] for r in records])
    bz = np.array([r["ball_z"] for r in records])
    aggr = np.array([r["aggression_score"] for r in records])

    xs = np.linspace(-PITCH_X_HALF, PITCH_X_HALF, 50)
    zs = np.linspace(-PITCH_Z_HALF, PITCH_Z_HALF, 35)

    H_aggr, _, _ = np.histogram2d(bx, bz, bins=[xs, zs], weights=aggr)
    H_cnt, _, _ = np.histogram2d(bx, bz, bins=[xs, zs])
    H_cnt = np.maximum(H_cnt, 1e-10)
    avg_aggr = H_aggr / H_cnt

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("#2e7d32")
    im = ax.pcolormesh(xs, zs, avg_aggr.T, cmap="hot", shading="auto",
                       vmin=0.0, vmax=1.0, alpha=0.85)
    draw_pitch(ax, title="Average Aggression Score by Ball Position — 4v4 Center")
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("Aggression Score", fontsize=11)
    fig.tight_layout()
    path = os.path.join(plot_dir, "13_aggression_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report_lines.append("## 13. Aggression Heatmap by Ball Position\n")
    report_lines.append(f"![Aggression Heatmap](plots_4v4_center/13_aggression_heatmap.png)\n")


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="4v4 Center Scenarios — Comprehensive Statistical Analysis"
    )
    parser.add_argument("--log-files", default=None,
                        help="Comma-separated log files or glob (default: game_stats*.log)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_paths = resolve_log_paths(args.log_files, script_dir)

    if not log_paths:
        print("[ERROR] No log files found. Use --log-files to specify.")
        sys.exit(1)

    print(f"[INFO] Reading logs: {log_paths}")
    records = parse_logs(log_paths)

    if not records:
        print("[ERROR] No completed episodes found in log files.")
        sys.exit(1)

    print(f"[INFO] Parsed {len(records)} completed episodes.")

    # Filter to team_size=3 only (4v4)
    records_4v4 = [r for r in records if r["team_size"] == 3]
    if not records_4v4:
        print("[WARN] No team_size=3 episodes found. Using all records.")
        records_4v4 = records
    else:
        print(f"[INFO] Filtered to {len(records_4v4)} team_size=3 (4v4) episodes.")

    # Create output directory
    plot_dir = os.path.join(script_dir, "plots_4v4_center")
    os.makedirs(plot_dir, exist_ok=True)

    report = []
    report.append("# 4v4 Center Scenarios — Statistical Analysis Report")
    report.append(f"\n**Member 5** | ENG5325 Robotics TDP | Team 3")
    report.append(f"\nLog files: {', '.join(os.path.basename(p) for p in log_paths)}")
    report.append(f"\nTotal episodes analysed: {len(records_4v4)}\n")
    report.append("---\n")

    # Run all analyses
    print("[INFO] Running analysis 1/10: Summary statistics ...")
    analysis_1_summary(records_4v4, report)

    print("[INFO] Running analysis 2/10: Outcome distribution ...")
    analysis_2_outcome_distribution(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 3/10: Goal rate by formation ...")
    analysis_3_goal_rate_by_formation(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 4/10: Ball position heatmap ...")
    analysis_4_ball_position_heatmap(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 5/10: Time distribution ...")
    analysis_5_time_distribution(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 6/10: Distance analysis ...")
    analysis_6_distance_analysis(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 7/10: Statistical tests ...")
    try:
        analysis_7_statistical_tests(records_4v4, report)
    except ImportError:
        report.append("## 7. Statistical Tests\n")
        report.append("scipy not installed — skipping hypothesis tests.\n")
        report.append("Install with: `pip install scipy`\n")

    print("[INFO] Running analysis 8/10: Correlation matrix ...")
    analysis_8_correlation_matrix(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 9/10: Per-scenario analysis ...")
    analysis_9_per_scenario(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 10/10: Angle analysis ...")
    analysis_10_angle_analysis(records_4v4, plot_dir, report)

    print("[INFO] Running bonus analyses ...")
    analysis_extra_ball_scatter(records_4v4, plot_dir, report)
    analysis_extra_time_boxplot(records_4v4, plot_dir, report)

    print("[INFO] Computing aggression metrics ...")
    records_4v4 = compute_aggression(records_4v4, base_dir=script_dir)

    print("[INFO] Running analysis 11/13: Aggression overview ...")
    analysis_aggression_overview(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 12/13: Aggression radar ...")
    analysis_aggression_radar(records_4v4, plot_dir, report)

    print("[INFO] Running analysis 13/13: Aggression heatmap ...")
    analysis_aggression_heatmap(records_4v4, plot_dir, report)

    # Write report
    report_path = os.path.join(script_dir, "analysis_4v4_center_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(f"\n[DONE] Analysis complete!")
    print(f"  Report: {report_path}")
    print(f"  Plots:  {plot_dir}/  ({len(os.listdir(plot_dir))} figures)")


if __name__ == "__main__":
    main()
