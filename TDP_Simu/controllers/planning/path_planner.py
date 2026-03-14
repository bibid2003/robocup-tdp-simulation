from common.Pose2D import Pose2D
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional


def wrap_pi(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a

def dist(a, b) -> float:
    ax = a.x if hasattr(a, 'x') else a[0]
    ay = a.y if hasattr(a, 'y') else a[1]
    bx = b.x if hasattr(b, 'x') else b[0]
    by = b.y if hasattr(b, 'y') else b[1]
    return math.hypot(ax - bx, ay - by)

def unit(vx: float, vy: float) -> Tuple[float, float]:
    n = math.hypot(vx, vy)
    if n < 1e-9:
        return (0.0, 0.0)
    return (vx / n, vy / n)

def bearing_to(pose: Pose2D, target: Pose2D) -> float:
    dx = target.x - pose.x
    dy = target.y - pose.y
    heading = math.atan2(dy, dx)
    return wrap_pi(heading - pose.theta)

def approach_points(ball: Pose2D, goal: Pose2D, offset: float = 0.30) -> Pose2D:
    ux, uy = unit(goal.x - ball.x, goal.y - ball.y)
    return (ball.x - ux * offset, ball.y - uy * offset)

def build_waypoints(
    pose: Pose2D,
    target: Pose2D,
    obstacles: Optional[List[Pose2D]] = None,
    avoid_radius: float = 0.35,
    sidestep: float = 0.35,
) -> List[Pose2D]:

    if not obstacles:
        return [target]

    ax, ay = pose.x, pose.y
    bx, by = target
    vx, vy = (bx - ax, by - ay)
    vlen2 = vx * vx + vy * vy
    if vlen2 < 1e-6:
        return [target]

    closest_ob = None
    closest_d = float("inf")

    for ox, oy in obstacles:
        t = ((ox - ax) * vx + (oy - ay) * vy) / vlen2
        t = max(0.0, min(1.0, t))
        px, py = (ax + t * vx, ay + t * vy)
        d = math.hypot(ox - px, oy - py)
        if d < closest_d:
            closest_d = d
            closest_ob = (ox, oy)

    if closest_ob is None or closest_d > avoid_radius:
        return [target]

    ux, uy = unit(vx, vy)
    lx, ly = (-uy, ux)
    rx, ry = (uy, -ux)

    w_left = (pose.x + lx * sidestep, pose.y + ly * sidestep)
    w_right = (pose.x + rx * sidestep, pose.y + ry * sidestep)

    if dist(w_left, closest_ob) >= dist(w_right, closest_ob):
        return [w_left, target]
    else:
        return [w_right, target]

def next_primitive(
    pose: Pose2D,
    waypoints: Pose2D,
    angle_deadband_deg: float = 12.0,
    close_dist: float = 0.25,
):

    dx = waypoints.x - pose.x
    dy = waypoints.y - pose.y
    d = math.hypot(dx, dy)

    if d < close_dist:
        return ("IDLE", 0.0)

    bearing = bearing_to(pose, waypoints)
    dead = math.radians(angle_deadband_deg)

    if abs(bearing) > dead:
        return ("TURN_LEFT" if bearing > 0 else "TURN_RIGHT", 0.30)

    dur = 0.25 if d > 1.0 else 0.15
    return ("FORWARD", dur)
