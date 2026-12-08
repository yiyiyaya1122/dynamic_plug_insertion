"""Timestamped base-frame position and one-axis velocity. No simulator imports."""

from __future__ import annotations

import numpy as np


class AxisVelocityEstimator:
    def __init__(self, window_s: float, max_prediction_s: float, max_age_s: float, min_samples: int):
        self.window_s = float(window_s)
        self.max_prediction_s = float(max_prediction_s)
        self.max_age_s = float(max_age_s)
        self.min_samples = int(min_samples)
        self.samples: list[tuple[float, float]] = []
        self.last_fit = None

    def reset(self):
        self.samples.clear()
        self.last_fit = None

    def update(self, stamp_s, position_m, valid: bool, reason: str, now_s: float) -> dict:
        stamp_s = float(stamp_s)
        now_s = float(now_s)
        accepted = valid and np.isfinite(position_m) and (
            not self.samples or stamp_s > self.samples[-1][0] + 1e-9
        )
        if accepted:
            self.samples.append((stamp_s, float(position_m)))
            self.samples = [item for item in self.samples if stamp_s - item[0] <= self.window_s]
            if len(self.samples) >= self.min_samples:
                times = np.array([item[0] for item in self.samples])
                values = np.array([item[1] for item in self.samples])
                slope, intercept = np.polyfit(times - times[-1], values, 1)
                self.last_fit = (float(times[-1]), float(slope), float(intercept), float(times[0]))
            elif len(self.samples) == 1:
                self.last_fit = (stamp_s, 0.0, float(position_m), stamp_s)
            reason = "visible"
        elif valid and self.samples and stamp_s <= self.samples[-1][0] + 1e-9:
            reason = "repeated_or_old_stamp"
        return self.predict(now_s, reason=reason, fresh_measurement=accepted)

    def predict(self, now_s, *, reason="no_observation", fresh_measurement=False) -> dict:
        if self.last_fit is None:
            return self._invalid(now_s, reason or "no_observation")
        fitted_at, slope, intercept, oldest = self.last_fit
        age = now_s - fitted_at
        if age > self.max_age_s + 1e-12:
            return self._invalid(now_s, "observation_expired")
        predicted = age <= self.max_prediction_s + 1e-12
        position = intercept + slope * (now_s - fitted_at)
        return {
            "valid": predicted,
            "reason": "predicted" if predicted and age > 1e-6 and not fresh_measurement else ("ok" if predicted else "prediction_expired"),
            "state_time_s": float(now_s if predicted else fitted_at),
            "last_valid_measurement_time_s": float(self.samples[-1][0]),
            "position_m": float(position if predicted else intercept),
            "velocity_m_s": float(slope if predicted else 0.0),
            "age_s": float(age),
            "latency_s": float(0.5 * (fitted_at - oldest) + max(age, 0.0)),
            "capture_time_s": fitted_at,
            "raw_position_m": float(self.samples[-1][1]) if self.samples else None,
        }

    def _invalid(self, now_s, reason):
        return {
            "valid": False,
            "state_time_s": None,
            "last_valid_measurement_time_s": float(self.samples[-1][0]) if self.samples else None,
            "reason": reason,
            "position_m": None,
            "velocity_m_s": 0.0,
            "age_s": None if self.last_fit is None else now_s - self.last_fit[0],
            "latency_s": None,
            "capture_time_s": None if self.last_fit is None else self.last_fit[0],
            "raw_position_m": None if not self.samples else float(self.samples[-1][1]),
        }
