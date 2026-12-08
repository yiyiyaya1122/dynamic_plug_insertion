"""Schedule one configured camera and the shared velocity pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from algorithms.vision.socket_track import SocketVelocityPipeline
from interfaces.vision import load_camera
from simulation.mujoco.cameras import CameraCapture
from simulation.scheduling.sensors import DelayQueue, PeriodicTrigger, SensorMeasurement


@dataclass(frozen=True)
class CameraSample:
    rgb: np.ndarray
    depth_m: np.ndarray
    parent_position_m: np.ndarray
    parent_quaternion_xyzw: np.ndarray


class VisionLoop:
    def __init__(self, plant, config: dict):
        self.plant = plant
        self.config = config
        self.camera = load_camera(config["cameras"][0])
        self.capture = CameraCapture(plant.model, self.camera)
        vision = config["vision"]
        self.pipeline = SocketVelocityPipeline(
            self.camera, vision["feature"], vision["estimator"], config["conveyor_axis_world"],
        )
        self.delay_s = float(vision.get("delivery_delay_s", 0.0))
        self.jitter_s = float(vision.get("delivery_jitter_std_s", 0.0))
        self.drop_probability = float(vision.get("drop_probability", 0.0))
        if not (np.isfinite(self.delay_s) and self.delay_s >= 0.0
                and np.isfinite(self.jitter_s) and self.jitter_s >= 0.0
                and 0.0 <= self.drop_probability <= 1.0):
            raise ValueError("Invalid camera delay, jitter or drop probability")
        self.faults = list(vision.get("faults", []))
        self.rng = np.random.default_rng(np.random.SeedSequence([int(config["seed"]), 405]))
        self.trigger = PeriodicTrigger(self.camera.period_s)
        self.pending = DelayQueue()
        self.sequence_id = 0
        self.last_delivered_id = -1
        self.latest = {}
        self.frames = []
        self.monitor = None
        if vision.get("show_camera"):
            from tasks.dynamic_insertion.camera_monitor import CameraMonitor

            focus = [config["panel_x_m"] - 0.15, config["start_y_m"], 0.20]
            self.monitor = CameraMonitor(self.camera, plant.model, plant.data, focus)
        self.first_rgbd = None
        self.last_rgbd = None

    def close(self):
        self.capture.close()
        if hasattr(self.pipeline.tracker, 'close'):
            self.pipeline.tracker.close()

    def save_images(self, directory):
        from matplotlib.image import imsave

        directory.mkdir(parents=True, exist_ok=True)
        for name, sample in (("first", self.first_rgbd), ("last", self.last_rgbd)):
            if sample is None:
                continue
            stamp, rgb, depth = sample
            imsave(directory / f"{name}_rgb.png", rgb)
            imsave(directory / f"{name}_depth.png", depth, cmap="viridis",
                   vmin=self.camera.depth_min_m, vmax=self.camera.depth_max_m)
            np.savez_compressed(directory / f"{name}_rgbd.npz",
                                capture_time_s=stamp, rgb=rgb, depth_m=depth)

    def _capture(self, robot_feedback, time_s):
        sequence_id = self.sequence_id
        self.sequence_id += 1
        active = {
            fault["kind"] for fault in self.faults
            if float(fault["start_s"]) <= time_s < float(fault["start_s"]) + float(fault["duration_s"])
        }
        if "drop" in active or self.rng.random() < self.drop_probability:
            return
        frame = self.capture.render(self.plant.data, time_s)
        rgb, depth = _fault(frame["rgb"], frame["depth_m"], active)
        self.last_rgbd = (time_s, rgb, depth)
        if self.first_rgbd is None:
            self.first_rgbd = self.last_rgbd
        position, quaternion = _parent_pose(self.camera, robot_feedback, float(self.config.get("tool_z_m", 0.0)))
        delay = max(0.0, self.delay_s + self.rng.normal(0.0, self.jitter_s))
        measurement = SensorMeasurement(
            time_s, time_s + delay, sequence_id, self.camera.camera_id,
            not bool(active & {"occlude", "depth_invalid"}),
            CameraSample(rgb, depth, position, quaternion),
        )
        self.pending.schedule(measurement)
        if "duplicate" in active:
            self.pending.schedule(measurement)

    def poll(self, robot_feedback: dict, time_s: float) -> dict:
        if self.trigger.due(time_s):
            self._capture(robot_feedback, time_s)
        for measurement in self.pending.ready(time_s):
            if measurement.sequence_id <= self.last_delivered_id:
                continue
            self.last_delivered_id = measurement.sequence_id
            sample = measurement.data
            estimate = self.pipeline.update(
                sample.rgb, sample.depth_m, measurement.capture_time_s, time_s,
                sample.parent_position_m, sample.parent_quaternion_xyzw,
            )
            if self.monitor is not None:
                self.monitor.update(time_s, sample.rgb, sample.depth_m, estimate.get("holes_px"), estimate.get("feature_reason"))
            self.latest = {
                **estimate,
                "image_shape": list(sample.rgb.shape),
                "available_time_s": measurement.available_time_s,
                "delivery_processed_time_s": time_s,
                "measurement_sequence_id": measurement.sequence_id,
                "measurement_valid": measurement.valid and estimate.get("point_base_m") is not None,
            }
            self.frames.append({
                "capture_time_s": measurement.capture_time_s,
                "pixel": estimate.get("pixel"),
                "reason": estimate["feature_reason"],
                "velocity_m_s": estimate["velocity_m_s"],
                "valid": estimate["valid"],
                "rgb": sample.rgb,
                "point_base_m": estimate.get("point_base_m"),
            })
        prediction = self.pipeline.estimator.predict(time_s)
        return {
            **self.latest,
            **prediction,
            "last_delivered_capture_time_s": self.latest.get("capture_time_s"),
        }


def _parent_pose(camera, truth: dict, tool_z_m: float):
    if camera.mount == "fixed" or camera.parent_frame == "world":
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    rotation = truth["flange_rotation"]
    quaternion = Rotation.from_matrix(rotation).as_quat()
    position = np.asarray(truth["flange_position_m"], dtype=float)
    if camera.parent_frame == "tcp":
        position = position + rotation @ np.array([0.0, 0.0, tool_z_m])
    return position, quaternion


def _fault(rgb, depth, active):
    if "occlude" in active:
        return np.zeros_like(rgb), np.full_like(depth, np.nan)
    if "depth_invalid" in active:
        return rgb, np.full_like(depth, np.nan)
    return rgb, depth
