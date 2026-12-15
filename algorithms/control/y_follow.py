"""Single-axis Y-following controller with velocity feedforward, P feedback, and smooth stop."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class YFollowerConfig:
    kp_s: float = 2.5
    ff_gain: float = 1.0
    max_speed_m_s: float = 0.04
    max_accel_m_s2: float = 0.12
    stop_decel_m_s2: float = 0.15
    max_obs_age_s: float = 0.35
    max_prediction_s: float = 0.20
    max_lead_m: float = 0.030
    pos_deadband_m: float = 0.0
    velocity_deadband_m_s: float = 0.002
    velocity_lpf_alpha: float = 0.55
    y_min_m: float = -0.06
    y_max_m: float = 0.06

    def validate(self):
        if self.kp_s < 0 or self.ff_gain < 0:
            raise ValueError("Controller gains must be nonnegative")
        if min(self.max_speed_m_s, self.max_accel_m_s2, self.stop_decel_m_s2) <= 0:
            raise ValueError("Speed and acceleration limits must be positive")
        if self.max_obs_age_s <= 0 or self.max_prediction_s < 0:
            raise ValueError("Observation age and prediction limits must be valid")
        if self.max_lead_m <= 0:
            raise ValueError("max_lead_m must be positive")
        if not (0.0 < self.velocity_lpf_alpha <= 1.0):
            raise ValueError("velocity_lpf_alpha must lie in (0, 1]")
        if self.y_min_m >= self.y_max_m:
            raise ValueError("y_min_m must be strictly less than y_max_m")


@dataclass
class YFollowerOutput:
    mode: str
    reason: str
    y_cmd_m: float
    v_cmd_m_s: float
    v_ff_m_s: float
    v_fb_m_s: float
    y_target_m: float | None
    y_error_m: float | None
    obs_age_s: float | None
    clamped_limit: bool
    position_source: str | None = None


class SingleAxisYFollower:
    """Follow a socket along base Y using velocity feedforward + proportional feedback.

    Maintains an internal commanded Y position (smoothly integrated from rate- and
    acceleration-limited velocity commands) so Cartesian position servos (e.g. ServoP)
    receive continuous, bump-free setpoints. When observations become stale or the
    target is lost, the controller smoothly decelerates to zero velocity and holds.
    """

    def __init__(self, start_y_m: float, y_offset_m: float, config: YFollowerConfig):
        config.validate()
        self.config = config
        self.start_y_m = float(start_y_m)
        self.y_offset_m = float(y_offset_m)
        self.y_cmd_m = float(start_y_m)
        self.v_cmd_m_s = 0.0
        self.filtered_vel_m_s = 0.0
        self.last_obs_time_s: float | None = None
        self.last_obs_y_m: float | None = None
        self.last_obs_vy_m_s: float = 0.0
        self.target_lost = False
        self.rgb_position: tuple[float, float, float] | None = None
        self.mode = "holding"

    def update_observation(self, stamp_s: float, socket_y_m: float, socket_vy_m_s: float | None):
        stamp_s = float(stamp_s)
        socket_y_m = float(socket_y_m)
        if not np.isfinite(stamp_s) or not np.isfinite(socket_y_m):
            return
        if self.last_obs_time_s is not None and stamp_s <= self.last_obs_time_s:
            return
        self.last_obs_time_s = stamp_s
        self.last_obs_y_m = socket_y_m
        self.rgb_position = None
        self.target_lost = False
        if socket_vy_m_s is not None and np.isfinite(socket_vy_m_s):
            raw_v = float(socket_vy_m_s)
            alpha = self.config.velocity_lpf_alpha
            self.filtered_vel_m_s = alpha * raw_v + (1.0 - alpha) * self.filtered_vel_m_s
            if abs(self.filtered_vel_m_s) < self.config.velocity_deadband_m_s:
                self.last_obs_vy_m_s = 0.0
            else:
                self.last_obs_vy_m_s = self.filtered_vel_m_s
        else:
            self.last_obs_vy_m_s = 0.0

    def update_rgb_feedback(self, stamp_s, y_m, anchor_s, valid_until_s):
        if (self.target_lost or anchor_s != self.last_obs_time_s or stamp_s <= anchor_s
                or not np.isfinite(y_m)
                or (self.rgb_position is not None and stamp_s <= self.rgb_position[0])):
            return
        self.rgb_position = (stamp_s, y_m, valid_until_s)

    def has_fresh_rgb(self, now_s):
        return (not self.target_lost and self.rgb_position is not None
                and self.rgb_position[0] <= now_s <= self.rgb_position[2])

    def mark_target_lost(self):
        self.rgb_position = None
        self.target_lost = True
        self.filtered_vel_m_s = 0.0
        self.last_obs_vy_m_s = 0.0

    def _decelerate(self, dt_s: float, reason: str, obs_age_s: float | None) -> YFollowerOutput:
        cfg = self.config
        dv = cfg.stop_decel_m_s2 * dt_s
        if abs(self.v_cmd_m_s) <= dv:
            self.v_cmd_m_s = 0.0
            self.mode = "holding"
        else:
            self.v_cmd_m_s -= float(np.sign(self.v_cmd_m_s)) * dv
            self.mode = "decelerating"
        next_y = self.y_cmd_m + self.v_cmd_m_s * dt_s
        clamped_y = float(np.clip(next_y, cfg.y_min_m, cfg.y_max_m))
        clamped = clamped_y != next_y
        if clamped:
            self.v_cmd_m_s = 0.0
            self.mode = "holding"
        self.y_cmd_m = clamped_y
        return YFollowerOutput(
            mode=self.mode,
            reason=reason,
            y_cmd_m=self.y_cmd_m,
            v_cmd_m_s=self.v_cmd_m_s,
            v_ff_m_s=0.0,
            v_fb_m_s=0.0,
            y_target_m=None,
            y_error_m=None,
            obs_age_s=obs_age_s,
            clamped_limit=clamped,
        )

    def step(self, now_s: float, dt_s: float, tcp_y_m: float) -> YFollowerOutput:
        dt_s = float(dt_s)
        tcp_y_m = float(tcp_y_m)
        if dt_s <= 0 or not np.isfinite(dt_s):
            raise ValueError("dt_s must be positive and finite")
        cfg = self.config

        if self.last_obs_time_s is None or self.last_obs_y_m is None:
            return self._decelerate(dt_s, "no_observation", None)

        age = float(now_s) - self.last_obs_time_s
        if self.target_lost:
            return self._decelerate(dt_s, "target_lost", age)
        if age > cfg.max_obs_age_s:
            self.filtered_vel_m_s = 0.0
            return self._decelerate(dt_s, "observation_stale", age)

        y = self.last_obs_y_m
        position_source = "rgbd"
        if self.has_fresh_rgb(now_s):
            stamp, y, _ = self.rgb_position
            age = now_s - stamp
            position_source = "rgb_flow"
        pred_dt = float(np.clip(age, 0.0, cfg.max_prediction_s))
        y_socket_pred = y + self.last_obs_vy_m_s * pred_dt
        y_target = y_socket_pred + self.y_offset_m
        target_outside_bounds = (y_target < cfg.y_min_m) or (y_target > cfg.y_max_m)
        y_target_clamped = float(np.clip(y_target, cfg.y_min_m, cfg.y_max_m))
        y_error = y_target_clamped - tcp_y_m
        effective_error = y_error
        if cfg.pos_deadband_m > 0.0:
            if abs(y_error) <= cfg.pos_deadband_m:
                effective_error = 0.0
            else:
                effective_error = float(np.sign(y_error)) * (abs(y_error) - cfg.pos_deadband_m)

        # Do not apply velocity feedforward while the unclamped target is outside workspace bounds,
        # otherwise a reversal outside the boundary prematurely pulls the arm away from the limit.
        v_ff = 0.0 if target_outside_bounds else cfg.ff_gain * self.last_obs_vy_m_s
        v_fb = cfg.kp_s * effective_error
        v_raw = float(np.clip(v_ff + v_fb, -cfg.max_speed_m_s, cfg.max_speed_m_s))

        # Rate-limit acceleration (and deceleration) smoothly.
        max_dv = cfg.max_accel_m_s2 * dt_s
        v_cmd = float(np.clip(v_raw, self.v_cmd_m_s - max_dv, self.v_cmd_m_s + max_dv))

        # Prevent commanded position from running too far ahead of actual TCP.
        next_y = self.y_cmd_m + v_cmd * dt_s
        lead_min = tcp_y_m - cfg.max_lead_m
        lead_max = tcp_y_m + cfg.max_lead_m
        next_y_bounded = float(np.clip(next_y, max(cfg.y_min_m, lead_min), min(cfg.y_max_m, lead_max)))
        clamped = (next_y < cfg.y_min_m) or (next_y > cfg.y_max_m)
        if next_y_bounded != next_y:
            v_cmd = (next_y_bounded - self.y_cmd_m) / dt_s

        self.y_cmd_m = next_y_bounded
        self.v_cmd_m_s = v_cmd
        self.mode = "tracking"
        return YFollowerOutput(
            mode=self.mode,
            reason="ok" if not clamped else "workspace_limit",
            y_cmd_m=self.y_cmd_m,
            v_cmd_m_s=self.v_cmd_m_s,
            v_ff_m_s=v_ff,
            v_fb_m_s=v_fb,
            y_target_m=y_target_clamped,
            y_error_m=y_error,
            obs_age_s=age,
            clamped_limit=clamped,
            position_source=position_source,
        )
