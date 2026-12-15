"""Validate socket velocity estimation, stop delay, and frame drops with a fixed arm."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation


def _summary(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "rms": float(np.sqrt(np.mean(arr ** 2))),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _signed_summary(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95_abs": float(np.percentile(np.abs(arr), 95)),
    }


def relative_rpy_deg(reference_rot: Rotation, current_rot: Rotation) -> tuple[float, float, float]:
    """Return relative (roll, pitch, yaw) in degrees in the socket frame (+X in, +Y right, +Z down)."""
    rpy = (reference_rot.inv() * current_rot).as_euler("xyz", degrees=True)
    return float(rpy[0]), float(rpy[1]), float(rpy[2])


def _centered_reference_velocity(times: np.ndarray, values: np.ndarray, half_window_s: float = 0.12) -> np.ndarray:
    """Zero-phase local slope of y(t) used as offline reference velocity."""
    n = len(times)
    if n < 2:
        return np.zeros(n, dtype=float)
    vel = np.zeros(n, dtype=float)
    for i in range(n):
        mask = np.abs(times - times[i]) <= half_window_s
        idx = np.nonzero(mask)[0]
        if len(idx) < 3:
            lo = max(0, i - 1)
            hi = min(n, i + 2)
            idx = np.arange(lo, hi)
        t_win = times[idx] - times[i]
        y_win = values[idx]
        denom = float(np.sum((t_win - t_win.mean()) ** 2))
        if denom > 1e-12:
            vel[i] = float(np.sum((t_win - t_win.mean()) * (y_win - y_win.mean())) / denom)
    return vel


def analyze_moving_observations(
    rows: list[dict],
    baseline_position_m,
    baseline_orientation_xyzw,
    *,
    axis_index: int = 1,
    reference_stroke_mm: float | None = None,
    reference_leg_time_s: float | None = None,
    reference_speed_mm_s: float | None = None,
    motion_threshold_mm_s: float = 6.0,
    stop_speed_threshold_mm_s: float = 3.0,
) -> dict:
    """Analyze base-frame moving-socket observations for velocity error, stop lag, and drops."""
    if reference_speed_mm_s is None and reference_stroke_mm is not None and reference_leg_time_s is not None:
        if reference_leg_time_s > 0:
            reference_speed_mm_s = float(reference_stroke_mm) / float(reference_leg_time_s)

    base_pos = np.asarray(baseline_position_m, dtype=float)
    base_rot = Rotation.from_quat(baseline_orientation_xyzw)
    axis_name = "xyz"[axis_index]

    valid = [r for r in rows if r.get("state") == "observed" and "position_base_m" in r]
    if not valid:
        return {
            "valid_samples": 0,
            "reference": {
                "stroke_mm": reference_stroke_mm,
                "leg_time_s": reference_leg_time_s,
                "speed_mm_s": reference_speed_mm_s,
            },
            "legs": [],
            "pauses": [],
            "stop_events": [],
            "reversal_events": [],
        }

    times = np.asarray([float(r["capture_time_s"]) for r in valid], dtype=float)
    pos_mm = np.asarray([r["position_base_m"] for r in valid], dtype=float) * 1000.0
    rel_mm = pos_mm - base_pos * 1000.0
    y_mm = rel_mm[:, axis_index]

    vy_est = np.array([
        float(r["velocity_base_m_s"][axis_index]) * 1000.0 if r.get("velocity_base_m_s") is not None else np.nan
        for r in valid
    ], dtype=float)
    vy_ref = _centered_reference_velocity(times, y_mm)

    has_est = np.isfinite(vy_est)
    vel_err = vy_est[has_est] - vy_ref[has_est]

    # Segment into +axis, -axis, and pause runs using the zero-phase reference velocity.
    labels = np.zeros(len(valid), dtype=int)
    labels[vy_ref >= motion_threshold_mm_s] = 1
    labels[vy_ref <= -motion_threshold_mm_s] = -1

    # Bridge single-frame zero glitches inside a continuous same-sign leg.
    for i in range(1, len(labels) - 1):
        if labels[i] == 0 and labels[i - 1] != 0 and labels[i - 1] == labels[i + 1]:
            if times[i + 1] - times[i - 1] <= 0.35:
                labels[i] = labels[i - 1]

    runs = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((int(labels[start]), start, i - 1))
            start = i

    legs = []
    pauses = []
    stop_events = []
    reversal_events = []
    pause_settled_est_speeds = []

    # Collect moving legs and pauses.
    significant_runs = []
    for label, s_idx, e_idx in runs:
        dur = float(times[e_idx] - times[s_idx])
        stroke = float(abs(y_mm[e_idx] - y_mm[s_idx]))
        span = float(np.ptp(y_mm[s_idx:e_idx + 1]))
        if label != 0 and stroke >= 8.0 and dur >= 0.20:
            t_lo = times[s_idx] + 0.20 * dur
            t_hi = times[e_idx] - 0.20 * dur
            steady_mask = (times[s_idx:e_idx + 1] >= t_lo) & (times[s_idx:e_idx + 1] <= t_hi)
            steady_indices = np.arange(s_idx, e_idx + 1)[steady_mask]
            if len(steady_indices) == 0:
                steady_indices = np.arange(s_idx, e_idx + 1)
            est_seg = vy_est[s_idx:e_idx + 1]
            est_seg_valid = est_seg[np.isfinite(est_seg)]
            est_steady = vy_est[steady_indices]
            est_steady_valid = est_steady[np.isfinite(est_steady)]
            ref_steady = vy_ref[steady_indices]

            signed_mean_est = float(np.mean(est_steady_valid)) if len(est_steady_valid) else None
            signed_med_est = float(np.median(est_steady_valid)) if len(est_steady_valid) else None
            abs_steady_est = float(np.mean(np.abs(est_steady_valid))) if len(est_steady_valid) else None
            abs_steady_ref = float(np.mean(np.abs(ref_steady))) if len(ref_steady) else None
            mean_speed = stroke / dur if dur > 0 else 0.0
            peak_est = float(np.max(np.abs(est_seg_valid))) if len(est_seg_valid) else None

            leg_info = {
                "direction": f"+{axis_name}" if label > 0 else f"-{axis_name}",
                "sign": label,
                "start_index": int(s_idx),
                "end_index": int(e_idx),
                "start_time_s": float(times[s_idx] - times[0]),
                "end_time_s": float(times[e_idx] - times[0]),
                "duration_s": dur,
                "stroke_mm": stroke,
                "mean_speed_mm_s": mean_speed,
                "steady_ref_speed_mm_s": abs_steady_ref,
                "steady_est_speed_mean_mm_s": abs_steady_est,
                "steady_est_signed_mean_mm_s": signed_mean_est,
                "steady_est_signed_median_mm_s": signed_med_est,
                "steady_est_vs_ref_error_mm_s": (
                    float(abs_steady_est - abs_steady_ref)
                    if abs_steady_est is not None and abs_steady_ref is not None else None
                ),
                "peak_est_speed_mm_s": peak_est,
                "valid_velocity_samples": int(len(est_seg_valid)),
                "total_samples": int(e_idx - s_idx + 1),
            }
            if reference_stroke_mm is not None:
                leg_info["stroke_error_mm"] = float(stroke - reference_stroke_mm)
                if reference_stroke_mm > 0:
                    leg_info["stroke_error_pct"] = float(100.0 * (stroke - reference_stroke_mm) / reference_stroke_mm)
            if reference_speed_mm_s is not None and reference_speed_mm_s > 0:
                leg_info["mean_speed_error_vs_ref_mm_s"] = float(mean_speed - reference_speed_mm_s)
                if abs_steady_est is not None:
                    leg_info["steady_est_error_vs_ref_mm_s"] = float(abs_steady_est - reference_speed_mm_s)
                    leg_info["steady_est_error_vs_ref_pct"] = float(
                        100.0 * (abs_steady_est - reference_speed_mm_s) / reference_speed_mm_s
                    )
            legs.append(leg_info)
            significant_runs.append(("leg", leg_info))
        elif label == 0 and dur >= 0.25 and span <= 5.0:
            pause_info = {
                "start_index": int(s_idx),
                "end_index": int(e_idx),
                "start_time_s": float(times[s_idx] - times[0]),
                "end_time_s": float(times[e_idx] - times[0]),
                "duration_s": dur,
                "position_median_mm": float(np.median(y_mm[s_idx:e_idx + 1])),
                "position_span_mm": span,
            }
            pauses.append(pause_info)
            significant_runs.append(("pause", pause_info))

    # Stop estimation delay: each pause immediately after a moving leg.
    for idx_run in range(1, len(significant_runs)):
        prev_kind, prev_info = significant_runs[idx_run - 1]
        cur_kind, cur_info = significant_runs[idx_run]
        if prev_kind != "leg" or cur_kind != "pause":
            continue
        p_start = cur_info["start_index"]
        p_end = cur_info["end_index"]
        # Find actual stop instant: first index at/after leg end where y is within 1.0 mm of pause median.
        pause_med = cur_info["position_median_mm"]
        search_start = prev_info["end_index"]
        actual_stop_idx = p_start
        for k in range(search_start, p_end + 1):
            if abs(y_mm[k] - pause_med) <= 1.0 and abs(vy_ref[k]) <= stop_speed_threshold_mm_s:
                actual_stop_idx = k
                break
        t_stop = float(times[actual_stop_idx])
        peak_v = prev_info["peak_est_speed_mm_s"] or prev_info["mean_speed_mm_s"]
        thresh = max(stop_speed_threshold_mm_s, 0.10 * peak_v)
        settled_idx = None
        for k in range(actual_stop_idx, p_end + 1):
            if not np.isfinite(vy_est[k]):
                continue
            if abs(vy_est[k]) <= thresh:
                # Require next available sample (if within pause) to also stay below threshold.
                next_ok = True
                for nxt in range(k + 1, p_end + 1):
                    if np.isfinite(vy_est[nxt]):
                        next_ok = abs(vy_est[nxt]) <= thresh
                        break
                if next_ok:
                    settled_idx = k
                    break
        delay_s = float(times[settled_idx] - t_stop) if settled_idx is not None else None
        residual = float(abs(vy_est[actual_stop_idx])) if np.isfinite(vy_est[actual_stop_idx]) else None
        stop_events.append({
            "after_direction": prev_info["direction"],
            "actual_stop_time_s": float(t_stop - times[0]),
            "velocity_settled_time_s": float(times[settled_idx] - times[0]) if settled_idx is not None else None,
            "stop_velocity_delay_s": delay_s,
            "settle_threshold_mm_s": float(thresh),
            "residual_speed_at_stop_mm_s": residual,
        })
        if settled_idx is not None:
            for k in range(settled_idx, p_end + 1):
                if np.isfinite(vy_est[k]):
                    pause_settled_est_speeds.append(abs(float(vy_est[k])))

    # Reversal zero-crossing lag between consecutive opposite-sign legs.
    for i in range(1, len(legs)):
        prev_leg, cur_leg = legs[i - 1], legs[i]
        if prev_leg["sign"] == cur_leg["sign"]:
            continue
        # Only count direct reversals (gap between legs <= 1.0 s) for reversal lag.
        if cur_leg["start_time_s"] - prev_leg["end_time_s"] > 1.0:
            continue
        s0 = prev_leg["end_index"]
        s1 = cur_leg["start_index"]
        window = np.arange(min(s0, s1), max(s0, s1) + 1)
        if prev_leg["sign"] > 0:
            turn_idx = int(window[int(np.argmax(y_mm[window]))])
        else:
            turn_idx = int(window[int(np.argmin(y_mm[window]))])
        t_turn = float(times[turn_idx])
        new_sign = cur_leg["sign"]
        t_cross = None
        last_old = None
        for k in range(turn_idx, cur_leg["end_index"] + 1):
            if not np.isfinite(vy_est[k]):
                continue
            if vy_est[k] * new_sign >= 0:
                if last_old is not None and vy_est[k] != vy_est[last_old]:
                    frac = -vy_est[last_old] / (vy_est[k] - vy_est[last_old])
                    t_cross = float(times[last_old] + np.clip(frac, 0.0, 1.0) * (times[k] - times[last_old]))
                else:
                    t_cross = float(times[k])
                break
            last_old = k
        reversal_events.append({
            "transition": f"{prev_leg['direction']}->{cur_leg['direction']}",
            "turn_time_s": float(t_turn - times[0]),
            "zero_crossing_time_s": float(t_cross - times[0]) if t_cross is not None else None,
            "reversal_delay_s": float(max(0.0, t_cross - t_turn)) if t_cross is not None else None,
        })

    # Orientation pitch / yaw / roll recording relative to baseline.
    rolls, pitches, yaws, ori_angles = [], [], [], []
    for r in valid:
        if "orientation_base_xyzw" in r:
            rot = Rotation.from_quat(r["orientation_base_xyzw"])
            roll, pitch, yaw = relative_rpy_deg(base_rot, rot)
            rolls.append(roll)
            pitches.append(pitch)
            yaws.append(yaw)
            ori_angles.append(float(np.degrees((base_rot.inv() * rot).magnitude())))

    dts = np.diff(times)
    measured_stroke = float(np.max(y_mm) - np.min(y_mm))
    directions = sorted({leg["direction"] for leg in legs})
    steady_vs_ref_errs = [
        abs(leg["steady_est_error_vs_ref_mm_s"])
        for leg in legs
        if leg.get("steady_est_error_vs_ref_mm_s") is not None
    ]
    steady_vs_local_errs = [
        abs(leg["steady_est_vs_ref_error_mm_s"])
        for leg in legs
        if leg.get("steady_est_vs_ref_error_mm_s") is not None
    ]
    stop_delays = [e["stop_velocity_delay_s"] for e in stop_events if e["stop_velocity_delay_s"] is not None]
    rev_delays = [e["reversal_delay_s"] for e in reversal_events if e["reversal_delay_s"] is not None]

    off_axes = [i for i in range(3) if i != axis_index]
    result = {
        "axis": axis_name,
        "valid_samples": len(valid),
        "valid_velocity_samples": int(np.sum(has_est)),
        "valid_velocity_rate": float(np.mean(has_est)),
        "reference": {
            "stroke_mm": reference_stroke_mm,
            "leg_time_s": reference_leg_time_s,
            "speed_mm_s": reference_speed_mm_s,
        },
        "stroke": {
            "y_min_mm": float(np.min(y_mm)),
            "y_max_mm": float(np.max(y_mm)),
            "measured_stroke_mm": measured_stroke,
            "stroke_error_mm": (
                float(measured_stroke - reference_stroke_mm) if reference_stroke_mm is not None else None
            ),
            "stroke_error_pct": (
                float(100.0 * (measured_stroke - reference_stroke_mm) / reference_stroke_mm)
                if reference_stroke_mm is not None and reference_stroke_mm > 0 else None
            ),
        },
        "coverage": {
            "directions_covered": directions,
            "legs_count": len(legs),
            "pauses_count": len(pauses),
            "reversals_count": len(reversal_events),
        },
        "velocity_accuracy": {
            "online_vs_centered_ref_error_mm_s": _summary(np.abs(vel_err)),
            "online_vs_centered_ref_signed_mm_s": _signed_summary(vel_err),
            "leg_steady_vs_local_ref_error_mm_s": _summary(steady_vs_local_errs),
            "leg_steady_vs_known_ref_error_mm_s": _summary(steady_vs_ref_errs),
        },
        "stop_delay": {
            "events_count": len(stop_events),
            "stop_velocity_delay_s": _summary(stop_delays),
            "residual_speed_at_stop_mm_s": _summary([e["residual_speed_at_stop_mm_s"] for e in stop_events]),
            "pause_settled_velocity_noise_mm_s": _summary(pause_settled_est_speeds),
            "events": stop_events,
        },
        "reversal_delay": {
            "events_count": len(reversal_events),
            "reversal_zero_crossing_delay_s": _summary(rev_delays),
            "events": reversal_events,
        },
        "frame_timing": {
            "gaps_between_base_poses_s": _summary(dts),
            "dropout_gaps_gt_100ms": int(np.sum(dts > 0.10)),
            "dropout_gaps_gt_200ms": int(np.sum(dts > 0.20)),
            "max_dropout_s": float(np.max(dts)) if len(dts) else 0.0,
        },
        "off_axis_drift_mm": {
            "xyz"[i]: _summary(np.abs(rel_mm[:, i])) for i in off_axes
        },
        "socket_orientation_delta_deg": {
            "total_angle_deg": _summary(ori_angles),
            "roll_deg": _signed_summary(rolls),
            "pitch_deg": _signed_summary(pitches),
            "yaw_deg": _signed_summary(yaws),
        },
        "legs": legs,
        "pauses": pauses,
    }
    return result


class MovingSocketValidation:
    """Stage 2 validator: keep the arm fixed while moving the socket along base Y."""

    def __init__(
        self,
        path,
        duration,
        baseline_duration,
        baseline_timeout,
        metadata,
        report,
        *,
        axis_index: int = 1,
        reference_stroke_mm: float | None = None,
        reference_leg_time_s: float | None = None,
        reference_speed_mm_s: float | None = None,
    ):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.file = (self.path / "observations.jsonl").open("w", buffering=1)
        self.duration = float(duration)
        self.baseline_duration = float(baseline_duration)
        self.baseline_timeout = float(baseline_timeout)
        self.metadata = metadata
        self.report = report
        self.axis_index = int(axis_index)
        self.reference_stroke_mm = reference_stroke_mm
        self.reference_leg_time_s = reference_leg_time_s
        self.reference_speed_mm_s = reference_speed_mm_s
        self.started = time.monotonic()
        self.test_started = None
        self.baseline_window = []
        self.baseline = None
        self.rows = []
        self.all_measurement_rows = []
        self.states = Counter()
        self.base_reasons = Counter()
        self.done = False
        self.closed = False
        self.last_wait_report = self.started
        self.first_pair_count = None
        self.last_pair_count = None
        self.first_replaced = None
        self.last_replaced = None
        self.report(f"Moving-socket validation logs: {self.path}")
        self.report("Keep the arm and socket still with the selected panel visible until baseline is ready.")

    def observe(self, status, now=None):
        if self.done:
            return
        wall = time.monotonic() if now is None else now
        record = {"elapsed_s": wall - self.started, **status}
        usable = status["state"] == "observed" and "orientation_base_xyzw" in status
        motion = status.get("tcp_motion", "unknown")
        if self.baseline is None:
            self._baseline_sample(record, wall, usable and motion == "stationary")
            if self.baseline is None and wall - self.last_wait_report >= 5:
                self.report(
                    f"Waiting for baseline: vision={status['state']}, "
                    f"base={status.get('base', 'unavailable')}, arm={motion}."
                )
                self.last_wait_report = wall
            record["phase"] = "baseline"
        else:
            record["phase"] = "measurement"
            self.states[status["state"]] += 1
            if not usable:
                self.base_reasons[status.get("base", "unavailable")] += 1
            if self.first_pair_count is None:
                self.first_pair_count = status["rgbd_pairs"]
                self.first_replaced = status["replaced_pairs"]
            self.last_pair_count = status["rgbd_pairs"]
            self.last_replaced = status["replaced_pairs"]
            if usable:
                base_pos, base_rot = self.baseline
                pos = np.asarray(record["position_base_m"], dtype=float)
                rot = Rotation.from_quat(record["orientation_base_xyzw"])
                roll, pitch, yaw = relative_rpy_deg(base_rot, rot)
                record["delta_base_mm"] = ((pos - base_pos) * 1000.0).tolist()
                record["socket_roll_deg"] = roll
                record["socket_pitch_deg"] = pitch
                record["socket_yaw_deg"] = yaw
                self.rows.append(record)
            self.all_measurement_rows.append(record)
        self.file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _baseline_sample(self, record, wall, usable):
        if not usable:
            self.baseline_window.clear()
            return
        capture = record["capture_time_s"]
        if self.baseline_window and capture - self.baseline_window[-1]["capture_time_s"] > 0.6:
            self.baseline_window.clear()
        if self.baseline_window:
            prev_tcp = np.asarray(self.baseline_window[0]["robot_tcp_position_base_m"])
            first_tcp_rot = Rotation.from_quat(self.baseline_window[0]["robot_tcp_orientation_base_xyzw"])
            cur_tcp_rot = Rotation.from_quat(record["robot_tcp_orientation_base_xyzw"])
            prev_sock = np.asarray(self.baseline_window[0]["position_base_m"])
            if (
                np.linalg.norm(np.asarray(record["robot_tcp_position_base_m"]) - prev_tcp) > 0.002
                or (first_tcp_rot.inv() * cur_tcp_rot).magnitude() > np.deg2rad(0.7)
                or np.linalg.norm(np.asarray(record["position_base_m"]) - prev_sock) > 0.008
            ):
                self.baseline_window.clear()
        self.baseline_window.append(record)
        span = capture - self.baseline_window[0]["capture_time_s"]
        if span < self.baseline_duration or len(self.baseline_window) < 6:
            return
        positions = [item["position_base_m"] for item in self.baseline_window]
        orientations = Rotation.from_quat([item["orientation_base_xyzw"] for item in self.baseline_window])
        self.baseline = np.median(positions, axis=0), orientations.mean()
        self.test_started = wall
        axis = "XYZ"[self.axis_index]
        self.report(
            f"Baseline ready ({len(positions)} frames). Keep the arm fixed; manually move the socket "
            f"back and forth along base {axis} (cover steady speed, reversals, and pauses)."
        )

    def advance(self, now=None):
        wall = time.monotonic() if now is None else now
        if self.test_started is None:
            self.done = wall - self.started >= self.baseline_timeout
        else:
            self.done = wall - self.test_started >= self.duration
        return self.done

    def close(self, diagnostics=None, interrupted=False):
        if self.closed:
            return
        self.closed = True
        self.file.close()
        total_meas = len(self.all_measurement_rows)
        arm_motion = None
        arm_fixed = True
        if self.rows and all("robot_tcp_position_base_m" in r for r in self.rows):
            tcp = np.asarray([r["robot_tcp_position_base_m"] for r in self.rows], dtype=float)
            tcp_rot = Rotation.from_quat([r["robot_tcp_orientation_base_xyzw"] for r in self.rows])
            initial = Rotation.from_quat(self.baseline_window[0]["robot_tcp_orientation_base_xyzw"])
            span_xyz = (1000.0 * np.ptp(tcp, axis=0)).tolist()
            max_rot = float(np.degrees((initial.inv() * tcp_rot).magnitude().max()))
            arm_fixed = bool(max(span_xyz) <= 2.0 and max_rot <= 0.7)
            arm_motion = {
                "position_span_xyz_mm": span_xyz,
                "max_rotation_from_initial_deg": max_rot,
                "arm_remained_fixed": arm_fixed,
            }

        analysis = None
        if self.baseline is not None:
            analysis = analyze_moving_observations(
                self.all_measurement_rows,
                self.baseline[0],
                self.baseline[1].as_quat(),
                axis_index=self.axis_index,
                reference_stroke_mm=self.reference_stroke_mm,
                reference_leg_time_s=self.reference_leg_time_s,
                reference_speed_mm_s=self.reference_speed_mm_s,
            )

        if self.baseline is None:
            outcome = "no_stationary_baseline"
        elif not arm_fixed:
            outcome = "arm_moved_during_test"
        elif analysis is None or not analysis["legs"]:
            outcome = "no_socket_motion_detected"
        elif len(analysis["coverage"]["directions_covered"]) < 2 or analysis["coverage"]["pauses_count"] < 1:
            outcome = "partial_motion_coverage"
        else:
            outcome = "recorded_moving_socket"
        if diagnostics and diagnostics.get("frame_mismatches", 0):
            outcome = "dobot_reference_mismatch"

        summary = {
            "outcome": outcome,
            "interrupted": interrupted,
            "metadata": self.metadata,
            "dobot_feedback": diagnostics,
            "baseline_frames": len(self.baseline_window) if self.baseline else 0,
            "measurement_frames": total_meas,
            "measurement_status_counts": dict(self.states),
            "unusable_base_reasons": dict(self.base_reasons),
            "valid_base_pose_samples": len(self.rows),
            "valid_observation_rate": float(len(self.rows) / total_meas) if total_meas else 0.0,
        }
        if self.baseline is not None:
            positions = np.asarray([row["position_base_m"] for row in self.baseline_window])
            orientations = Rotation.from_quat([row["orientation_base_xyzw"] for row in self.baseline_window])
            summary["baseline"] = {
                "position_base_m": self.baseline[0].tolist(),
                "orientation_base_xyzw": self.baseline[1].as_quat().tolist(),
                "position_spread_mm": _summary(1000.0 * np.linalg.norm(positions - self.baseline[0], axis=1)),
                "orientation_spread_deg": _summary(np.degrees((self.baseline[1].inv() * orientations).magnitude())),
            }
        if self.first_pair_count is not None:
            summary["measurement_rgbd_pairs"] = self.last_pair_count - self.first_pair_count + 1
            summary["measurement_replaced_pairs"] = self.last_replaced - self.first_replaced
        if arm_motion is not None:
            summary["arm_fixity"] = arm_motion
        if analysis is not None:
            summary["moving_analysis"] = analysis
        (self.path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        self.report(f"Moving-socket validation {outcome}: {self.path / 'summary.json'}")
        if analysis is not None and analysis["legs"]:
            vel_err = analysis["velocity_accuracy"]["online_vs_centered_ref_error_mm_s"]
            stop_delay = analysis["stop_delay"]["stop_velocity_delay_s"]
            vel_txt = f"{vel_err['p95']:.1f} mm/s" if vel_err else "n/a"
            stop_txt = f"{stop_delay['median']*1000:.0f} ms" if stop_delay else "n/a"
            self.report(
                f"Stroke {analysis['stroke']['measured_stroke_mm']:.1f} mm "
                f"({len(analysis['legs'])} legs, {len(analysis['pauses'])} pauses), "
                f"vel err p95 {vel_txt}, stop delay median {stop_txt}, "
                f"valid obs {summary['valid_observation_rate']*100:.1f}%."
            )


def _reanalyze_cli():
    parser = argparse.ArgumentParser(description="Re-analyze a Stage 2 moving-socket validation log with known stroke/time.")
    parser.add_argument("run_dir", type=Path, help="Directory containing observations.jsonl and summary.json")
    parser.add_argument("--reference-stroke-mm", type=float)
    parser.add_argument("--reference-leg-time-s", type=float)
    parser.add_argument("--reference-speed-mm-s", type=float)
    parser.add_argument("--line-axis", choices=list("xyz"), default="y")
    parser.add_argument("--output", type=Path, help="Optional output JSON path (defaults to updating summary.json)")
    args = parser.parse_args()

    obs_path = args.run_dir / "observations.jsonl"
    sum_path = args.run_dir / "summary.json"
    summary = json.loads(sum_path.read_text())
    baseline = summary["baseline"]
    rows = [
        json.loads(line) for line in obs_path.read_text().splitlines()
        if line.strip()
    ]
    meas_rows = [r for r in rows if r.get("phase") == "measurement"]
    analysis = analyze_moving_observations(
        meas_rows,
        baseline["position_base_m"],
        baseline["orientation_base_xyzw"],
        axis_index="xyz".index(args.line_axis),
        reference_stroke_mm=args.reference_stroke_mm,
        reference_leg_time_s=args.reference_leg_time_s,
        reference_speed_mm_s=args.reference_speed_mm_s,
    )
    summary["moving_analysis"] = analysis
    target = args.output or sum_path
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    _reanalyze_cli()
