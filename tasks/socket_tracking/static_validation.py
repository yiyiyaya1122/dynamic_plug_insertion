"""Measure fixed-socket pose drift during manual wrist motion."""
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation


def _summary(values):
    if not len(values):
        return None
    values = np.asarray(values, dtype=float)
    return {
        "rms": float(np.sqrt(np.mean(values ** 2))),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def _error_fields(records):
    errors = [record["position_error_base_mm"] for record in records]
    return {
        "samples": len(records),
        "position_error_mm": _summary([np.linalg.norm(error) for error in errors]),
        "median_signed_position_error_xyz_mm": np.median(errors, axis=0).tolist() if errors else None,
        "orientation_error_deg": _summary([record["orientation_error_deg"] for record in records]),
        "raw_camera_position_change_mm": _summary([record["raw_camera_position_change_mm"] for record in records]),
        "raw_camera_orientation_change_deg": _summary([record["raw_camera_orientation_change_deg"] for record in records]),
        "apparent_socket_speed_mm_s": _summary([
            1000 * np.linalg.norm(record["velocity_base_m_s"]) for record in records
            if record["velocity_base_m_s"] is not None
        ]),
        "apparent_socket_angular_speed_deg_s": _summary([
            np.degrees(np.linalg.norm(record["angular_velocity_base_rad_s"])) for record in records
            if record["angular_velocity_base_rad_s"] is not None
        ]),
    }


class StaticSocketValidation:
    def __init__(self, path, duration, baseline_duration, baseline_timeout, metadata, report):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.file = (self.path / "observations.jsonl").open("w", buffering=1)
        self.duration = duration
        self.baseline_duration = baseline_duration
        self.baseline_timeout = baseline_timeout
        self.metadata = metadata
        self.report = report
        self.started = time.monotonic()
        self.test_started = None
        self.baseline_window = []
        self.baseline = None
        self.camera_baseline = None
        self.rows = []
        self.states = Counter()
        self.base_reasons = Counter()
        self.moving_without_observation = 0
        self.reacquisitions = 0
        self.done = False
        self.closed = False
        self.seen_moving = False
        self.last_wait_report = self.started
        self.first_pair_count = None
        self.last_pair_count = None
        self.first_replaced = None
        self.last_replaced = None
        self.report(f"Fixed-socket validation logs: {self.path}")
        self.report("Hold the wrist still with the selected socket visible until baseline is ready.")

    def observe(self, status, now=None):
        if self.done:
            return
        wall = time.monotonic() if now is None else now
        record = {"elapsed_s": wall - self.started, **status}
        usable = status["state"] == "observed" and "orientation_base_xyzw" in status
        motion = status.get("tcp_motion", "unknown")
        has_ref = self.baseline is not None
        if not has_ref:
            self._baseline_sample(record, wall, usable and motion == "stationary")
            if self.baseline is None and wall - self.last_wait_report >= 5:
                self.report(f"Waiting for baseline: vision={status['state']}, "
                            f"base={status.get('base', 'unavailable')}, wrist={motion}.")
                self.last_wait_report = wall
            record["phase"] = "baseline"
        else:
            record["phase"] = "measurement"
            self.states[status["state"]] += 1
            if motion == "moving":
                self.seen_moving = True
                self.moving_without_observation += int(not usable)
            self.reacquisitions += int(status.get("fixed_target_reacquired", False))
            if not usable:
                self.base_reasons[status.get("base", "unavailable")] += 1
            if self.first_pair_count is None:
                self.first_pair_count = status["rgbd_pairs"]
                self.first_replaced = status["replaced_pairs"]
            self.last_pair_count = status["rgbd_pairs"]
            self.last_replaced = status["replaced_pairs"]
            if usable:
                self._score(record, motion)
        self.file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _baseline_sample(self, record, wall, usable):
        if not usable:
            self.baseline_window.clear()
            return
        capture = record["capture_time_s"]
        if self.baseline_window and capture - self.baseline_window[-1]["capture_time_s"] > 0.6:
            self.baseline_window.clear()
        if self.baseline_window:
            previous = np.asarray(self.baseline_window[0]["robot_tcp_position_base_m"])
            first = Rotation.from_quat(self.baseline_window[0]["robot_tcp_orientation_base_xyzw"])
            current = Rotation.from_quat(record["robot_tcp_orientation_base_xyzw"])
            if (np.linalg.norm(np.asarray(record["robot_tcp_position_base_m"]) - previous) > 0.002
                    or (first.inv() * current).magnitude() > np.deg2rad(0.7)):
                self.baseline_window.clear()
        self.baseline_window.append(record)
        span = capture - self.baseline_window[0]["capture_time_s"]
        if span < self.baseline_duration or len(self.baseline_window) < 6:
            return
        positions = [item["position_base_m"] for item in self.baseline_window]
        orientations = Rotation.from_quat([item["orientation_base_xyzw"] for item in self.baseline_window])
        self.baseline = np.median(positions, axis=0), orientations.mean()
        camera_positions = [item["position_camera_m"] for item in self.baseline_window]
        camera_rotations = Rotation.from_quat([item["orientation_camera_xyzw"] for item in self.baseline_window])
        self.camera_baseline = np.median(camera_positions, axis=0), camera_rotations.mean()
        self.test_started = wall
        next_step = {
            "dobot_preview": "Checking the proposed path and expected image position.",
            "dobot_execute": "Checking the Y sweep before motion.",
        }.get(self.metadata.get("motion_mode"),
              "Manually move the wrist now; keep the socket fixed and visible, then hold still again.")
        self.report(f"Baseline ready ({len(positions)} frames). {next_step}")

    def _score(self, record, motion):
        record["motion_segment"] = "after_motion" if motion == "stationary" and self.seen_moving else motion
        base_position, base_rotation = self.baseline
        position = np.asarray(record["position_base_m"])
        rotation = Rotation.from_quat(record["orientation_base_xyzw"])
        record["position_error_base_mm"] = ((position - base_position) * 1000).tolist()
        record["orientation_error_deg"] = float(np.degrees((base_rotation.inv() * rotation).magnitude()))
        camera_position, camera_rotation = self.camera_baseline
        raw_position = np.asarray(record["position_camera_m"])
        raw_rotation = Rotation.from_quat(record["orientation_camera_xyzw"])
        record["raw_camera_position_change_mm"] = float(1000 * np.linalg.norm(raw_position - camera_position))
        record["raw_camera_orientation_change_deg"] = float(
            np.degrees((camera_rotation.inv() * raw_rotation).magnitude()),
        )
        self.rows.append(record)

    def advance(self, now=None):
        wall = time.monotonic() if now is None else now
        if self.test_started is None:
            self.done = wall - self.started >= self.baseline_timeout
        else:
            self.done = wall - self.test_started >= self.duration
        return self.done

    def close(self, diagnostics=None, interrupted=False, motion=None):
        if self.closed:
            return
        self.closed = True
        self.file.close()
        moving = [row for row in self.rows if row["motion_segment"] == "moving"]
        still = [row for row in self.rows if row["motion_segment"] == "stationary"]
        after = [row for row in self.rows if row["motion_segment"] == "after_motion"]
        if self.baseline is None:
            outcome = "no_stationary_baseline"
        elif not moving:
            outcome = "stationary_only"
        elif len(moving) < 5 or len(after) < 5:
            outcome = "incomplete_motion_and_return_record"
        else:
            outcome = "recorded_motion_and_return"
        if motion and motion["state"] == "aborted":
            outcome = "dobot_sweep_aborted"
        if diagnostics and diagnostics.get("frame_mismatches", 0):
            outcome = "dobot_reference_mismatch"
        summary = {
            "outcome": outcome, "interrupted": interrupted, "metadata": self.metadata,
            "dobot_feedback": diagnostics, "baseline_frames": len(self.baseline_window) if self.baseline else 0,
            "measurement_status_counts": dict(self.states), "unusable_base_reasons": dict(self.base_reasons),
            "valid_base_pose_samples": len(self.rows),
            "moving_without_valid_base_pose": self.moving_without_observation,
            "fixed_target_reacquisitions": self.reacquisitions,
        }
        if motion is not None:
            summary["dobot_sweep"] = motion
        if self.baseline is not None:
            positions = np.asarray([row["position_base_m"] for row in self.baseline_window])
            orientations = Rotation.from_quat([row["orientation_base_xyzw"] for row in self.baseline_window])
            summary["baseline"] = {
                "position_base_m": self.baseline[0].tolist(),
                "orientation_base_xyzw": self.baseline[1].as_quat().tolist(),
                "position_spread_mm": _summary(1000 * np.linalg.norm(positions - self.baseline[0], axis=1)),
                "orientation_spread_deg": _summary(np.degrees((self.baseline[1].inv() * orientations).magnitude())),
            }
        if self.first_pair_count is not None:
            summary["measurement_rgbd_pairs"] = self.last_pair_count - self.first_pair_count + 1
            summary["measurement_replaced_pairs"] = self.last_replaced - self.first_replaced
            stamps = [row["capture_time_s"] for row in self.rows]
            summary["gaps_between_base_poses_s"] = _summary(np.diff(stamps))
        if self.rows:
            tcp = np.asarray([row["robot_tcp_position_base_m"] for row in self.rows])
            tcp_rotation = Rotation.from_quat([row["robot_tcp_orientation_base_xyzw"] for row in self.rows])
            initial = Rotation.from_quat(self.baseline_window[0]["robot_tcp_orientation_base_xyzw"])
            summary["wrist_motion"] = {
                "position_span_xyz_mm": (1000 * np.ptp(tcp, axis=0)).tolist(),
                "max_rotation_from_initial_deg": float(np.degrees((initial.inv() * tcp_rotation).magnitude().max())),
            }
            summary["measurements"] = {
                "all": _error_fields(self.rows),
                "before_motion": _error_fields(still),
                "during_motion": _error_fields(moving),
                "after_motion": _error_fields(after),
            }
        (self.path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        self.report(f"Validation {outcome}: {self.path / 'summary.json'}")
        if moving:
            moving_metrics = summary["measurements"]["during_motion"]
            self.report(f"While the wrist moved: position p95 {moving_metrics['position_error_mm']['p95']:.2f} mm, "
                        f"orientation p95 {moving_metrics['orientation_error_deg']['p95']:.2f} deg "
                        f"({len(moving)} observations).")
