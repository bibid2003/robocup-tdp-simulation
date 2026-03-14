from pose2d import Pose2D
import path_planner
import math
import numpy as np

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def predict_ball(ball_pos, ball_vel, t):
    """根据当前速度线性预测球在 t 秒后的位置"""
    return (ball_pos[0] + ball_vel[0] * t, ball_pos[1] + ball_vel[1] * t)

class PlannerFSMBridge:
    def __init__(self, role, goal_xy=(4.5, 0.0), v_robot=0.35, back_offset=0.30):
        self.role = role
        self.goal_xy = goal_xy
        self.v_robot = v_robot
        self.back_offset = back_offset
        self._waypoints = []
        self._wp_index = 0
        self._ball_prev = None    
        self._t_prev = 0.0
        self._ball_vel = (0.0, 0.0)

    def _pick_current_waypoint(self, pose: Pose2D, close_dist=0.25):
        """选择当前需要追踪的航点，如果距离当前航点太近则跳到下一个"""
        while self._wp_index < len(self._waypoints):
            wp = self._waypoints[self._wp_index]
            # wp 可能是元组 (x, y) 或 Pose2D
            wx, wy = (wp.x, wp.y) if isinstance(wp, Pose2D) else (wp[0], wp[1])
            if math.hypot(wx - pose.x, wy - pose.y) < close_dist:
                self._wp_index += 1
                continue
            return (wx, wy)
        return None

    def _update_ball_velocity(self, ball_now, dt):
        """通过位置差计算并平滑球速"""
        if ball_now is None or dt <= 0:
            return
        
        if self._ball_prev is None:
            self._ball_prev = ball_now
            return

        # 计算即时速度
        vx = (ball_now[0] - self._ball_prev[0]) / dt
        vy = (ball_now[1] - self._ball_prev[1]) / dt
        
        # 低通滤波平滑速度 (alpha 为平滑系数)
        alpha = 0.35
        self._ball_vel = (alpha * vx + (1 - alpha) * self._ball_vel[0],
                          alpha * vy + (1 - alpha) * self._ball_vel[1])
        
        self._ball_prev = ball_now

    @staticmethod
    def compute_intercept_approach_point(pose, ball_now, ball_vel, goal, v_robot=0.35, back_offset=0.35):
        """计算拦截点：考虑球的运动，计算机器人拦截球的最佳坐标"""
        p_robot = np.array([pose.x, pose.y])
        p_ball = np.array(ball_now)
        v_ball = np.array(ball_vel)
        p_goal = np.array(goal)

        # 求解二次方程: |(p_ball + v_ball*t) - p_robot|^2 = (v_robot * t)^2
        D = p_ball - p_robot
        a = np.dot(v_ball, v_ball) - v_robot**2
        b = 2 * np.dot(D, v_ball)
        c = np.dot(D, D)

        delta = b**2 - 4*a*c
        t = 0
        if delta < 0:
            # 追不上时，设定一个默认的前瞻时间
            t = 1.0 
        else:
            sqrt_delta = np.sqrt(delta)
            t1 = (-b + sqrt_delta) / (2 * a)
            t2 = (-b - sqrt_delta) / (2 * a)
            solutions = [sol for sol in [t1, t2] if sol > 0]
            t = min(solutions) if solutions else 1.0

        intercept_point = p_ball + v_ball * t

        # 计算在拦截点后方的 approach 点，以便正对球门
        ball_to_goal = p_goal - intercept_point
        dist_g = np.linalg.norm(ball_to_goal)
        if dist_g > 1e-6:
            direction_to_back = -ball_to_goal / dist_g
        else:
            direction_to_back = np.array([-1, 0])

        approach_point = intercept_point + direction_to_back * back_offset
        return (approach_point[0], approach_point[1])

    def tick(self, behaviour, world: dict, pose: Pose2D, obstacles=None, dt=0.1):
        obstacles = obstacles or []
        ball_now = world.get("ball", None)
        self._update_ball_velocity(ball_now, dt)

        fsm_out = behaviour.step(world)
        cmd = fsm_out.get("cmd", "")
        
        exp_pos = behaviour.exp_pos if hasattr(behaviour, 'exp_pos') else ball_now

        if cmd == "move_toward" and exp_pos is not None:
            approach = self.compute_intercept_approach_point(
                pose=pose,
                ball_now=exp_pos,
                ball_vel=self._ball_vel,
                goal=self.goal_xy,
                v_robot=self.v_robot,
                back_offset=self.back_offset
            )

            d = math.hypot(exp_pos[0] - pose.x, exp_pos[1] - pose.y)
            t_lead = clamp(d / max(self.v_robot, 1e-6), 0.2, 1.2)
            ball_pred = predict_ball(exp_pos, self._ball_vel, t_lead)

            wps = path_planner.build_waypoints(pose, approach, obstacles=obstacles)
            wps.append(ball_pred)

            self._waypoints = wps
            self._wp_index = 0

        return fsm_out