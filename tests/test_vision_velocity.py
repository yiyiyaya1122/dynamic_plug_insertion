import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from interfaces.vision import load_camera
from tasks.dynamic_insertion.vision_obs import merge_vision_observation


class VisionVelocity(unittest.TestCase):
    def test_cam0_uses_the_view_pose_that_sees_the_patch(self):
        from tasks.dynamic_insertion.config import apply_observation_source, load_scenario

        camera = load_camera(apply_observation_source(load_scenario("scenarios/dynamic_insertion/follow.yaml"), "vision")["cameras"][0])
        self.assertEqual(camera.parent_frame, "flange")
        self.assertEqual(camera.parent_body, "link7")
        self.assertEqual(camera.extrinsics_source, "simulation_assumption")
        self.assertTrue(np.allclose(camera.xyz_m, [0.08, 0.0, 0.02]))
        self.assertTrue(np.allclose(camera.quaternion_xyzw, [0.0, 0.0, 0.0, 1.0]))

    def test_projection_roundtrip_and_optical_axes(self):
        camera = load_camera({
            "camera_id": "cam0", "model": "realsense_d405", "mount": "wrist",
            "parent_frame": "flange", "parent_body": "link7", "rate_hz": 30,
            "width": 160, "height": 120, "fx": 95, "fy": 95, "cx": 80, "cy": 60,
            "depth_unit_m": 1, "depth_min_m": 0.07, "depth_max_m": 0.6,
            "xyz_m": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1],
            "intrinsics_source": "simulation_assumption",
        })
        point = np.array([0.02, -0.01, 0.2])
        pixel = camera.project(point)
        recovered = camera.unproject(pixel, point[2])
        self.assertTrue(np.allclose(recovered, point, atol=1e-9))
        self.assertTrue(np.allclose(camera.mujoco_quaternion_wxyz()[[0, 1, 2, 3]], camera.mujoco_quaternion_wxyz()))
        look = camera.matrix()[:3, 2]
        self.assertTrue(np.allclose(look, [0, 0, 1]))

    def test_encoder_value_does_not_change_the_vision_command(self):
        config = {
            "observation_source": "vision",
            "panel_x_m": 0.65,
            "panel_z_m": 0.48,
            "vision": {
                "position_axes": {"y": "camera"},
                "velocity_axes": {"y": "camera"},
            },
        }
        estimate = {"valid": True, "position_m": -0.05, "velocity_m_s": 0.012, "reason": "ok"}
        base = {
            "tcp_position_m": np.array([0.6, -0.04, 0.48]),
            "socket_velocity_m_s": np.zeros(3),
            "wrench_world_n": np.zeros(3),
        }
        first = merge_vision_observation({**base, "socket_position_m": np.array([0.65, -0.2, 0.48])}, estimate, config)
        second = merge_vision_observation({**base, "socket_position_m": np.array([0.65, 0.4, 0.48])}, estimate, config)
        self.assertTrue(np.allclose(first["socket_position_m"], second["socket_position_m"]))
        self.assertAlmostEqual(first["socket_velocity_m_s"][1], 0.012)

    def test_rendered_cases(self):
        directory = Path(tempfile.mkdtemp(prefix="vision-checks-"))
        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env.pop("DISPLAY", None)
        env["VISION_CHECK_DIR"] = str(directory)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env["PYTHONNOUSERSITE"] = "1"
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("vision_checks.py"))],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertTrue((directory / "cam0_feature.png").exists())
        self.assertTrue((directory / "vision_sync.png").exists())
