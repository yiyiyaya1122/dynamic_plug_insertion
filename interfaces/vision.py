"""Pinhole camera model in the OpenCV optical frame. No simulator imports.

Optical axes: +X right, +Y down, +Z forward. Quaternions are xyzw.
T_parent_child maps child coordinates into the parent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CameraModel:
    camera_id: str
    model: str
    mount: str
    parent_frame: str
    parent_body: str
    rate_hz: float
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_unit_m: float
    depth_min_m: float
    depth_max_m: float
    xyz_m: np.ndarray
    quaternion_xyzw: np.ndarray
    intrinsics_source: str
    extrinsics_source: str = "unspecified"

    @property
    def period_s(self) -> float:
        return 1.0 / float(self.rate_hz)

    def matrix(self) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(self.quaternion_xyzw).as_matrix()
        transform[:3, 3] = self.xyz_m
        return transform

    def mujoco_quaternion_wxyz(self) -> np.ndarray:
        """MuJoCo camera looks along -Z with +Y up. Optical +Z is the look direction."""
        optical = Rotation.from_quat(self.quaternion_xyzw).as_matrix()
        mujoco_from_optical = np.diag([1.0, -1.0, -1.0])
        quaternion = Rotation.from_matrix(optical @ mujoco_from_optical).as_quat()
        return np.array([quaternion[3], quaternion[0], quaternion[1], quaternion[2]])

    def fovy_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan(self.height / (2.0 * self.fy))))

    def project(self, point_optical_m) -> np.ndarray:
        point = np.asarray(point_optical_m, dtype=float)
        if point[2] <= 1e-9:
            raise ValueError("Point is behind the camera")
        return np.array([
            self.fx * point[0] / point[2] + self.cx,
            self.fy * point[1] / point[2] + self.cy,
        ])

    def unproject(self, pixel, depth_m) -> np.ndarray:
        depth = float(depth_m) * float(self.depth_unit_m)
        u, v = np.asarray(pixel, dtype=float)
        return np.array([
            (u - self.cx) * depth / self.fx,
            (v - self.cy) * depth / self.fy,
            depth,
        ])


def load_camera(spec: dict) -> CameraModel:
    if spec["mount"] not in {"wrist", "fixed"}:
        raise ValueError(f"Unsupported camera mount: {spec['mount']}")
    return CameraModel(
        camera_id=str(spec["camera_id"]),
        model=str(spec["model"]),
        mount=str(spec["mount"]),
        parent_frame=str(spec["parent_frame"]),
        parent_body=str(spec["parent_body"]),
        rate_hz=float(spec["rate_hz"]),
        width=int(spec["width"]),
        height=int(spec["height"]),
        fx=float(spec["fx"]),
        fy=float(spec["fy"]),
        cx=float(spec["cx"]),
        cy=float(spec["cy"]),
        depth_unit_m=float(spec["depth_unit_m"]),
        depth_min_m=float(spec["depth_min_m"]),
        depth_max_m=float(spec["depth_max_m"]),
        xyz_m=np.asarray(spec["xyz_m"], dtype=float),
        quaternion_xyzw=np.asarray(spec["quaternion_xyzw"], dtype=float),
        intrinsics_source=str(spec["intrinsics_source"]),
        extrinsics_source=str(spec.get("extrinsics_source", "unspecified")),
    )


def point_in_parent(camera: CameraModel, point_optical_m) -> np.ndarray:
    return camera.matrix() @ np.array([*np.asarray(point_optical_m, dtype=float), 1.0])
