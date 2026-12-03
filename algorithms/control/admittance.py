"""Translational admittance. Force is the force applied to the tool."""

from __future__ import annotations

import numpy as np


def lateral_velocity(force, gain_m_s_per_n, limit_m_s) -> np.ndarray:
    """Yield in the direction the environment pushes the tool."""
    force = np.asarray(force, dtype=float)
    limit = abs(float(limit_m_s))
    return np.clip(float(gain_m_s_per_n) * force, -limit, limit)


def axial_insert_speed(nominal_m_s, force_along_axis_n, desired_magnitude_n, gain, retract_limit_m_s) -> float:
    """Nominal insertion speed, reduced when compression exceeds the setpoint.

    ``desired_magnitude_n`` is positive. The corresponding reaction on the tool,
    along the insertion axis, is negative. Feedback cannot raise the speed above
    ``nominal_m_s``.
    """
    nominal = float(nominal_m_s)
    desired_reaction = -abs(float(desired_magnitude_n))
    adjusted = nominal + float(gain) * (float(force_along_axis_n) - desired_reaction)
    return float(min(nominal, max(-abs(float(retract_limit_m_s)), adjusted)))
