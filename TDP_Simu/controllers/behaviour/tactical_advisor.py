"""
Tactical Advisor -- uses trained ML models to make real-time tactical decisions.

Loads the goal-probability and time-to-score models and provides:
- evaluate_position()     : score any (ball, striker, defender, …) state
- suggest_shot_position() : search nearby positions for highest goal prob
- should_shoot_or_pass()  : SHOOT if P(goal) above threshold, else REPOSITION
"""

import math
import os
import sys

_CONTROLLERS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _CONTROLLERS_DIR not in sys.path:
    sys.path.insert(0, _CONTROLLERS_DIR)

from common.constants import GOAL_X, GOAL_Z_HALF, PITCH_X_HALF, PITCH_Z_HALF

_goal_model = None
_time_model = None
_loaded = False

FEATURE_COLS = [
    "ball_x", "ball_z", "striker_x", "striker_z",
    "defender_x", "defender_z", "team_size", "formation_id", "seed",
    "nearest_tm", "nearest_op", "angle_goal",
    "formation_w", "formation_h", "scenario_hash",
]


def _try_load():
    """Lazy-load models once. Silently no-op if models not found."""
    global _goal_model, _time_model, _loaded
    if _loaded:
        return
    _loaded = True
    try:
        import joblib
    except ImportError:
        return

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    search_dirs = [
        os.path.join(repo, "models"),
        repo,
    ]
    names_goal = ["goal_model_latest.joblib", "goal_model.joblib", "goal_classifier.joblib"]
    names_time = ["time_model_latest.joblib", "time_model.joblib", "time_regressor.joblib"]

    for d in search_dirs:
        if _goal_model is not None:
            break
        for n in names_goal:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                _goal_model = joblib.load(p)
                break
    for d in search_dirs:
        if _time_model is not None:
            break
        for n in names_time:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                _time_model = joblib.load(p)
                break


def _build_feature_row(ball, striker, defender,
                       team_size=3, formation_id=0, seed=0,
                       nearest_tm=2.0, nearest_op=2.0,
                       formation_w=4.0, formation_h=3.0):
    bx, bz = ball
    sx, sz = striker
    dx, dz = defender
    angle_goal = math.atan2(0.0 - bz, GOAL_X - bx)
    import zlib
    scenario_hash = zlib.crc32(b"live") & 0xFFFFFFFF
    return [[
        bx, bz, sx, sz, dx, dz,
        team_size, formation_id, seed,
        nearest_tm, nearest_op, angle_goal,
        formation_w, formation_h, scenario_hash,
    ]]


def evaluate_position(ball, striker, defender, **kw):
    """Return (goal_probability, expected_time).

    Returns (0.5, 120.0) as fallback when models unavailable.
    """
    _try_load()
    row = _build_feature_row(ball, striker, defender, **kw)
    prob = 0.5
    time_est = 120.0
    if _goal_model is not None:
        try:
            proba = _goal_model.predict_proba(row)
            prob = float(proba[0][1]) if proba.shape[1] > 1 else float(proba[0][0])
        except Exception:
            prob = 0.5
    if _time_model is not None:
        try:
            time_est = float(_time_model.predict(row)[0])
        except Exception:
            time_est = 120.0
    return prob, max(time_est, 1.0)


def suggest_shot_position(ball, striker, defender,
                          search_radius=1.5, steps=8, **kw):
    """Search positions around the ball for the highest goal probability.

    Returns (best_x, best_z, best_prob).
    """
    _try_load()
    bx, bz = ball
    best = (bx, bz)
    best_prob = -1.0

    for i in range(steps):
        angle = 2.0 * math.pi * i / steps
        for r in (0.3, 0.7, search_radius):
            cx = bx + r * math.cos(angle)
            cz = bz + r * math.sin(angle)
            cx = max(-PITCH_X_HALF, min(PITCH_X_HALF, cx))
            cz = max(-PITCH_Z_HALF, min(PITCH_Z_HALF, cz))
            p, _ = evaluate_position((cx, cz), striker, defender, **kw)
            if p > best_prob:
                best_prob = p
                best = (cx, cz)

    return best[0], best[1], best_prob


def should_shoot_or_pass(ball, striker, defender,
                         shoot_threshold=0.55, **kw):
    """Return 'SHOOT' if P(goal) >= threshold, else 'REPOSITION'."""
    prob, _ = evaluate_position(ball, striker, defender, **kw)
    if prob >= shoot_threshold:
        return "SHOOT"
    return "REPOSITION"
