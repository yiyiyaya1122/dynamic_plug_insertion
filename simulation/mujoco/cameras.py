"""Render a configured camera. The task camera is rigid to its parent body."""

from __future__ import annotations

import numpy as np

from interfaces.vision import CameraModel


def add_cameras(spec, cameras: list[CameraModel], feature: dict | None, mujoco, *, include_face=True):
    spec.visual.headlight.ambient[:] = [0.85, 0.85, 0.85]
    spec.visual.headlight.diffuse[:] = [0.15, 0.15, 0.15]
    if include_face and feature and feature.get("socket_type"):
        from simulation.mujoco.socket_faces import add_socket_face
        add_socket_face(spec.body("socket"), feature, mujoco)
    if feature is not None and (feature.get("method", "panel_patch") == "panel_patch" or feature.get("comparison_patch", False)):
        socket = spec.body("socket")
        color = [channel / 255.0 for channel in feature["color_rgb"]] + [1.0]
        geom = socket.add_geom(
            name="vision_feature",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=feature["size_m"],
            pos=feature.get("patch_offset_m", feature["offset_in_socket_m"]),
            rgba=color,
        )
        geom.contype = 0
        geom.conaffinity = 0
    for camera in cameras:
        parent = spec.worldbody if camera.parent_body == "world" else spec.body(camera.parent_body)
        parent.add_camera(
            name=camera.camera_id,
            pos=camera.xyz_m.tolist(),
            quat=camera.mujoco_quaternion_wxyz().tolist(),
            fovy=camera.fovy_deg(),
        )


class CameraCapture:
    def __init__(self, model, camera: CameraModel):
        import mujoco

        self.mujoco = mujoco
        self.camera = camera
        self.renderer = mujoco.Renderer(model, camera.height, camera.width)
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera.camera_id)

    def close(self):
        self.renderer.close()

    def render(self, data, capture_time_s: float) -> dict:
        self.renderer.update_scene(data, camera=self.camera.camera_id)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return {
            "camera_id": self.camera.camera_id,
            "capture_time_s": float(capture_time_s),
            "available_time_s": float(capture_time_s),
            "frame_id": f"{self.camera.parent_frame}_optical",
            "rgb": rgb,
            "depth_m": depth,
            "intrinsics": {
                "fx": self.camera.fx, "fy": self.camera.fy, "cx": self.camera.cx, "cy": self.camera.cy,
                "width": self.camera.width, "height": self.camera.height,
                "source": self.camera.intrinsics_source,
            },
        }
