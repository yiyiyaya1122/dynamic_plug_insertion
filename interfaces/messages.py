"""Controller-facing observations and commands. Arrays use SI units."""

from dataclasses import dataclass

import numpy as np


@dataclass
class CartesianVelocityCommand:
    """Twist expressed in ``frame``. It is valid on ``[stamp_s, stamp_s + valid_for_s]``."""

    stamp_s: float
    valid_for_s: float
    frame: str
    linear_m_s: np.ndarray
    angular_rad_s: np.ndarray

    def __post_init__(self):
        self.linear_m_s = np.asarray(self.linear_m_s, dtype=float)
        self.angular_rad_s = np.asarray(self.angular_rad_s, dtype=float)
        if self.linear_m_s.shape != (3,) or self.angular_rad_s.shape != (3,):
            raise ValueError("A Cartesian command needs two 3-vectors")
        if self.valid_for_s <= 0:
            raise ValueError("Command validity must be positive")

    def fresh(self, now_s: float) -> bool:
        return self.stamp_s - 1e-12 <= now_s <= self.stamp_s + self.valid_for_s + 1e-12
