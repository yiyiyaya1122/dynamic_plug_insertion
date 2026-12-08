"""Condition a six-axis sensor signal without using external contact truth."""

from dataclasses import dataclass

import numpy as np

from interfaces.frames import transport_wrench


@dataclass(frozen=True)
class WrenchSample:
    raw_sensor: np.ndarray
    compensated_sensor: np.ndarray
    filtered_sensor: np.ndarray
    world_at_sensor: np.ndarray
    world_at_tcp: np.ndarray
    saturated: bool


class WrenchProcessor:
    def __init__(self, config, mass_kg, com_sensor_m, gravity_world_m_s2, rng):
        self.mode = config["mode"]
        self.bias = np.asarray(config["bias"], dtype=float)
        self.noise = np.asarray(config["noise_std"], dtype=float)
        self.drift = np.asarray(config["bias_drift_per_s"], dtype=float)
        self.saturation = config["saturation"]
        self.cutoff = config["low_pass_hz"]
        self.mass = float(mass_kg)
        self.com = np.asarray(com_sensor_m, dtype=float)
        self.gravity = np.asarray(gravity_world_m_s2, dtype=float)
        self.rng = rng
        self.last_time_s = None
        self.filtered = None

    def update(self, time_s, readings, sensor_rotation, sensor_to_tcp_world) -> WrenchSample:
        raw = np.asarray(readings, dtype=float) + self.bias + self.drift * time_s
        if np.any(self.noise):
            raw += self.rng.normal(0.0, self.noise)
        saturated = False
        if self.saturation is not None:
            saturated = bool(np.any(np.abs(raw) >= self.saturation))
            raw = np.clip(raw, -np.asarray(self.saturation), self.saturation)
        # MuJoCo reports parent on child in sensor axes. The controller uses
        # external force on the child, so reverse that sign before compensation.
        corrected = -(raw - self.bias) if self.mode == "compensated_ft_sensor" else -raw
        if self.mode == "compensated_ft_sensor":
            gravity_force = sensor_rotation.T @ (self.mass * self.gravity)
            corrected -= np.r_[gravity_force, np.cross(self.com, gravity_force)]
        # Filter in sensor axes, as an on-device low-pass would.
        if self.filtered is None or self.cutoff == 0:
            self.filtered = corrected.copy()
        else:
            elapsed = time_s - self.last_time_s
            alpha = -np.expm1(-2 * np.pi * self.cutoff * elapsed)
            self.filtered += alpha * (corrected - self.filtered)
        self.last_time_s = time_s
        force, torque = sensor_rotation @ self.filtered[:3], sensor_rotation @ self.filtered[3:]
        tcp_force, tcp_torque = transport_wrench(force, torque, sensor_to_tcp_world)
        return WrenchSample(
            raw, corrected, self.filtered.copy(), np.r_[force, torque],
            np.r_[tcp_force, tcp_torque], saturated,
        )
