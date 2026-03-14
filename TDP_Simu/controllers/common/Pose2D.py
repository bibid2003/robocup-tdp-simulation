
import math

class Pose2D:
    __slots__ = ("x", "y", "theta")

    def __init__(self, x=0.0, y=0.0, theta=0.0):
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)

    def copy(self):
        return Pose2D(self.x, self.y, self.theta)

    def distance_to(self, other):
        return math.hypot(other.x - self.x, other.y - self.y)

    def heading_to(self, other):
        return math.atan2(other.y - self.y, other.x - self.x)

    def as_tuple(self):
        return (self.x, self.y, self.theta)

    def __repr__(self):
        return f"Pose2D(x={self.x:.3f}, y={self.y:.3f}, theta={self.theta:.3f})"
