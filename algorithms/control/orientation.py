"""Orientation P servo. The result is a world angular velocity."""

import numpy as np

from interfaces.frames import world_rotation_error


def orientation_velocity(current_xyzw, target_xyzw, kp, limit_rad_s) -> np.ndarray:
    limit = abs(float(limit_rad_s))
    return np.clip(float(kp) * world_rotation_error(current_xyzw, target_xyzw), -limit, limit)
