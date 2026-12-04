"""Shared socket velocity pipeline for simulation, replay, and live shadowing.

Inputs are an image, depth, camera model, timestamps, and the parent pose at
the image acquisition time. Socket truth and encoder state are not inputs.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from algorithms.estimation.base_velocity import AxisVelocityEstimator
from algorithms.perception.panel_feature import PanelFeatureTracker
from interfaces.vision import CameraModel


class SocketVelocityPipeline:
    def __init__(self, camera: CameraModel, feature: dict, estimator: dict, axis_world):
        self.camera = camera
        feature = dict(feature)
        feature.setdefault("depth_min_m", camera.depth_min_m)
        feature.setdefault("depth_max_m", camera.depth_max_m)
        method = feature.get("method", "panel_patch")
        self.method = method
        if method == "panel_patch":
            self.tracker = PanelFeatureTracker(feature)
        elif method in {"holes_geometry", "holes_s3"}:
            from algorithms.perception.socket_holes import SocketHoleTracker
            from algorithms.perception.s3_locator import S3Locator
            self.tracker = SocketHoleTracker(feature, camera, S3Locator(feature) if method == "holes_s3" else None)
        else:
            raise ValueError(f"Unknown vision feature method: {method}")
        self.estimator = AxisVelocityEstimator(
            estimator["window_s"], estimator["max_prediction_s"], estimator["max_age_s"], estimator["min_samples"],
        )
        self.axis = np.asarray(axis_world, dtype=float)
        self.axis = self.axis / np.linalg.norm(self.axis)
        self.offset_in_socket_m = np.asarray(feature["offset_in_socket_m"], dtype=float)

    def reset(self):
        if isinstance(self.tracker, PanelFeatureTracker):
            self.tracker.last_pixel = None
        self.estimator.reset()

    def update(self, rgb, depth, capture_time_s, available_time_s, parent_position_m, parent_quaternion_xyzw) -> dict:
        feature = self.tracker.locate(rgb, depth)
        point_base = None
        along = None
        if feature["valid"]:
            optical = self.camera.unproject(feature["pixel"], feature["depth_m"])
            parent = np.eye(4)
            parent[:3, :3] = Rotation.from_quat(parent_quaternion_xyzw).as_matrix()
            parent[:3, 3] = np.asarray(parent_position_m, dtype=float)
            point_parent = parent @ self.camera.matrix() @ np.array([*optical, 1.0])
            # Fixed socket orientation in this task: hole = feature - offset.
            point_base = point_parent[:3] - self.offset_in_socket_m
            along = float(np.dot(point_base, self.axis))
        estimate = self.estimator.update(
            capture_time_s, 0.0 if along is None else along, feature["valid"], feature["reason"], available_time_s,
        )
        estimate.update({
            "camera_id": self.camera.camera_id,
            "intrinsics_source": self.camera.intrinsics_source,
            "capture_time_s": float(capture_time_s),
            "available_time_s": float(available_time_s),
            "feature_method": self.method,
            "holes_px": feature.get("holes_px"),
            "feature_reason": feature["reason"],
            "pixel": feature.get("pixel"),
            "depth_m": feature.get("depth_m"),
            "point_base_m": None if point_base is None else point_base.tolist(),
            "position_axis": "hole center = feature point minus offset_in_socket_m; orientation is fixed",
            "velocity_axis": self.axis.tolist(),
        })
        if feature["valid"]:
            estimate["raw_position_m"] = along
        return estimate
