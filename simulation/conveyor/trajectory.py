"""Joint-space conveyor references. This module does not write simulator state."""

from __future__ import annotations


class ConveyorReference:
    """Supported profiles are ``static`` and ``constant_velocity``.

    ``stop_restart`` is accepted by the configuration schema and rejected here
    so a later start/stop profile can be added without overloading the two
    profiles this version executes.
    """

    def __init__(self, mode: str, speed_m_s: float = 0.0):
        if mode not in {"static", "constant_velocity", "stop_restart"}:
            raise ValueError(f"Unknown conveyor mode: {mode}")
        if mode == "stop_restart":
            raise NotImplementedError(
                "stop_restart is reserved. This version executes static and constant_velocity only."
            )
        self.mode = mode
        self.speed_m_s = 0.0 if mode == "static" else float(speed_m_s)

    def sample(self, time_s: float) -> tuple[float, float]:
        if self.mode == "static":
            return 0.0, 0.0
        time_s = max(0.0, float(time_s))
        return self.speed_m_s * time_s, self.speed_m_s


def servo_velocity(position_m, velocity_m_s, actual_m, kp, limit_m_s) -> float:
    """Velocity command for a physical slide actuator. It does not set position."""
    limit = abs(float(limit_m_s))
    command = float(velocity_m_s) + float(kp) * (float(position_m) - float(actual_m))
    return float(min(limit, max(-limit, command)))
