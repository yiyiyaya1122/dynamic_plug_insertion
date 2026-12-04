"""Joint-space conveyor references. This module does not write simulator state."""

from __future__ import annotations


from bisect import bisect_right
from math import isfinite


class ConveyorReference:
    """Integrate piecewise-linear velocity while preserving position continuity."""

    MODES = {"static", "constant_velocity", "variable", "stop_restart", "emergency_stop"}

    def __init__(
        self, mode: str, speed_m_s: float = 0.0, *, event_s: float = .75,
        ramp_s: float = .30, dwell_s: float = .90, brake_decel_m_s2: float = .25,
    ):
        if mode not in self.MODES:
            raise ValueError(f"Unknown conveyor mode: {mode}")
        if (not all(isfinite(v) for v in (speed_m_s, event_s, ramp_s, dwell_s, brake_decel_m_s2))
                or event_s < 0 or ramp_s <= 0 or dwell_s < 0 or brake_decel_m_s2 <= 0):
            raise ValueError("Invalid conveyor timing, speed or braking acceleration")
        self.mode = mode
        self.event_s = event_s
        speed = 0.0 if mode == "static" else speed_m_s
        knots = [(0.0, speed)]
        if mode == "variable":
            knots.extend(((event_s, speed), (event_s+ramp_s, speed*1.6),
                          (event_s+2*ramp_s, speed*1.6), (event_s+3*ramp_s, speed*.7)))
        elif mode == "stop_restart":
            stopped = event_s+ramp_s
            knots.extend(((event_s, speed), (stopped, 0.0), (stopped+dwell_s, 0.0),
                          (stopped+dwell_s+ramp_s, speed)))
        elif mode == "emergency_stop" and speed:
            knots.extend(((event_s, speed), (event_s + abs(speed)/brake_decel_m_s2, 0.0)))

        self.times, self.speeds = zip(*dict(knots).items())
        self.positions = [0.0]
        for t0, t1, v0, v1 in zip(self.times, self.times[1:], self.speeds, self.speeds[1:]):
            self.positions.append(self.positions[-1] + .5*(v0+v1)*(t1-t0))

    def sample(self, time_s: float) -> tuple[float, float]:
        time_s = max(0.0, float(time_s))
        i = bisect_right(self.times, time_s)-1
        elapsed = time_s - self.times[i]
        speed = self.speeds[i]
        acceleration = 0.0
        if i+1 < len(self.times):
            acceleration = (self.speeds[i+1]-speed)/(self.times[i+1]-self.times[i])
        return (self.positions[i]+speed*elapsed+.5*acceleration*elapsed**2,
                speed+acceleration*elapsed)

    def emergency_active(self, time_s: float) -> bool:
        return self.mode == "emergency_stop" and time_s >= self.event_s


def servo_velocity(position_m, velocity_m_s, actual_m, kp, limit_m_s) -> float:
    """Velocity command for a physical slide actuator. It does not set position."""
    limit = abs(float(limit_m_s))
    command = float(velocity_m_s) + float(kp) * (float(position_m) - float(actual_m))
    return float(min(limit, max(-limit, command)))
