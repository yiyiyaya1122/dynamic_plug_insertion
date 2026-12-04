"""Schedule one configured camera and the shared velocity pipeline."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from algorithms.vision.socket_track import SocketVelocityPipeline
from interfaces.vision import load_camera
from simulation.mujoco.cameras import CameraCapture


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
        self.faults = list(vision.get("faults", []))
        self.next_capture_s = 0.0
        self.latest = None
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

    def poll(self, truth: dict, time_s: float) -> dict:
        if self.latest is not None and time_s + 1e-9 < self.next_capture_s:
            aged = dict(self.latest)
            age = time_s - float(self.latest["capture_time_s"])
            aged["age_s"] = age
            if age > float(self.config["vision"]["estimator"]["max_age_s"]):
                aged["valid"] = False
                aged["reason"] = "observation_expired"
                aged["velocity_m_s"] = 0.0
            elif age > float(self.config["vision"]["estimator"]["max_prediction_s"]):
                aged["valid"] = False
                aged["reason"] = "prediction_expired"
                aged["velocity_m_s"] = 0.0
            elif self.latest.get("valid"):
                aged["position_m"] = float(self.latest["position_m"]) + float(self.latest["velocity_m_s"]) * age
            return aged
        frame = self.capture.render(self.plant.data, time_s)
        rgb, depth = _fault(frame["rgb"], frame["depth_m"], time_s, self.faults)
        self.last_rgbd = (time_s, rgb, depth)
        if self.first_rgbd is None:
            self.first_rgbd = self.last_rgbd
        position, quaternion = _parent_pose(self.camera, truth, float(self.config.get("tool_z_m", 0.0)))
        estimate = self.pipeline.update(
            rgb, depth, time_s, time_s + self.delay_s, position, quaternion,
        )
        if self.monitor is not None:
            self.monitor.update(time_s, rgb, depth, estimate.get("holes_px"), estimate.get("feature_reason"))
        estimate["image_shape"] = list(rgb.shape)
        self.frames.append({
            "capture_time_s": time_s,
            "pixel": estimate.get("pixel"),
            "reason": estimate["feature_reason"],
            "velocity_m_s": estimate["velocity_m_s"],
            "valid": estimate["valid"],
            "rgb": rgb,
            "point_base_m": estimate.get("point_base_m"),
        })
        self.latest = estimate
        self.next_capture_s = time_s + self.camera.period_s
        return estimate


def _parent_pose(camera, truth: dict, tool_z_m: float):
    if camera.mount == "fixed" or camera.parent_frame == "world":
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    rotation = truth["flange_rotation"]
    quaternion = Rotation.from_matrix(rotation).as_quat()
    position = np.asarray(truth["flange_position_m"], dtype=float)
    if camera.parent_frame == "tcp":
        position = position + rotation @ np.array([0.0, 0.0, tool_z_m])
    return position, quaternion


def _fault(rgb, depth, time_s, faults):
    rgb = np.array(rgb, copy=True)
    depth = np.array(depth, copy=True)
    for fault in faults:
        if float(fault["start_s"]) <= time_s < float(fault["start_s"]) + float(fault["duration_s"]):
            if fault["kind"] == "occlude":
                rgb[:] = 0
                depth[:] = np.nan
            elif fault["kind"] == "depth_invalid":
                depth[:] = np.nan
    return rgb, depth
