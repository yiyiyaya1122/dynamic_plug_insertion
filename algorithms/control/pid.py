"""Discrete PID with optional velocity feedforward. No simulator imports."""

from __future__ import annotations


class AxisPID:
    """One-axis PID. The derivative uses a first-order filter of ``derivative_tau_s``.

    Anti-windup freezes the integrator while the unsaturated command is outside
    the output limit and the error has the same sign. ``feedforward`` is added
    before the limit; a velocity-feedforward PID passes the target speed here,
    and a plain PID passes zero.
    """

    def __init__(self, kp, ki, kd, limit, dt, derivative_tau_s=0.02):
        if dt <= 0 or limit < 0:
            raise ValueError("PID requires a positive period and a non-negative limit")
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.limit = float(limit)
        self.dt = float(dt)
        self.derivative_tau_s = float(derivative_tau_s)
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.filtered_error = None
        self.previous_filtered = None

    def step(self, error, feedforward=0.0) -> float:
        error = float(error)
        if self.filtered_error is None:
            self.filtered_error = error
            derivative = 0.0
        else:
            alpha = self.dt / (self.dt + self.derivative_tau_s)
            self.filtered_error += alpha * (error - self.filtered_error)
            derivative = (self.filtered_error - self.previous_filtered) / self.dt
        self.previous_filtered = self.filtered_error
        unclamped = (
            feedforward
            + self.kp * error
            + self.ki * (self.integral + error * self.dt)
            + self.kd * derivative
        )
        if abs(unclamped) <= self.limit or unclamped * error < 0:
            self.integral += error * self.dt
        command = (
            feedforward
            + self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )
        return float(min(self.limit, max(-self.limit, command)))
