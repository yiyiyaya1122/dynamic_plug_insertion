import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rwa.compare import compare
from rwa.model import Joint, RobotModel
from rwa.registry import load_robot
from rwa.speed import screen_speed
from rwa.station import station_overlay
from rwa.validation import import_urdf, validate_robot
from rwa.workspace import load_result


URDF = """<robot name="slide">
  <link name="base"/>
  <link name="tip">{visual}</link>
  <joint name="slide" type="prismatic">
    <parent link="base"/><child link="tip"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" velocity="0.5" effort="0"/>
  </joint>
</robot>"""


class PhaseTwoTests(unittest.TestCase):
    def test_speed_screens_jointly_constrained_twist(self):
        model = RobotModel(
            [
                Joint(
                    "diagonal",
                    "prismatic",
                    np.eye(4),
                    np.array([1, 1, 0]) / np.sqrt(2),
                    (-1, 1),
                    1,
                ),
                Joint(
                    "cross",
                    "prismatic",
                    np.eye(4),
                    np.array([1, -1, 0]) / np.sqrt(2),
                    (-1, 1),
                    1,
                ),
            ],
            np.eye(4),
        )
        q = [0, 0]
        for direction in ([1, 0, 0], [0, 1, 0]):
            result = screen_speed(model, q, direction=direction)
            self.assertEqual(result["status"], "optimal")
            self.assertAlmostEqual(result["max_speed_m_s"], np.sqrt(2))
        result = screen_speed(model, q, twist=[1, 1, 0, 0, 0, 0])
        self.assertEqual(result["status"], "infeasible_under_model_rate_limits")
        self.assertAlmostEqual(result["peak_utilization"], np.sqrt(2))
        self.assertEqual(result["bottleneck_joints"], ["diagonal"])
        self.assertLess(result["residual_inf"], 1e-9)
        self.assertEqual(
            screen_speed(model, q, twist=[0, 0, 1, 0, 0, 0])["status"],
            "twist_outside_jacobian_range",
        )
        self.assertEqual(
            screen_speed(model, q, direction=[0, 0, 1])["max_speed_m_s"], 0
        )
        model.velocity_limits[0] = None
        self.assertEqual(
            screen_speed(model, q, direction=[1, 0, 0])["status"], "unavailable"
        )

    def test_validation_and_provenance_for_bundled_models(self):
        for name in ("aubo_is7(FT)", "dobot_pulsa7", "flexiv_rizon4"):
            report = validate_robot(name)
            with self.subTest(robot=name):
                self.assertEqual(report["status"], "model_checks_passed")
                self.assertEqual(report["readiness"]["collision"], "unavailable")
                self.assertFalse(report["hardware_validated"])
                self.assertTrue(report["meshes"])
                self.assertTrue(
                    all(len(mesh["sha256"]) == 64 for mesh in report["meshes"])
                )

    def import_slide(self, name, path, mesh_dir=None):
        return import_urdf(
            name,
            path,
            "base",
            "tip",
            [0, 0, 0],
            [0, 0, 0, 1],
            mesh_dir,
            "demo",
            name,
            "test",
            "unknown",
        )

    def test_import_does_not_register_bad_mesh_or_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "slide.urdf"
            visual = '<visual><geometry><mesh filename="package://demo/meshes/slide.stl"/></geometry></visual>'
            model.write_text(URDF.format(visual=visual))
            with patch.dict(os.environ, {"RWA_REGISTRY": str(root / "registry")}):
                with self.assertRaisesRegex(ValueError, "missing_meshes"):
                    self.import_slide("slide", model, root)
                self.assertFalse((root / "registry").exists())
                (root / "slide.stl").write_text("mesh path fixture")
                report = self.import_slide("slide", model, root)
                self.assertEqual(report["status"], "model_checks_passed")
                self.assertEqual(load_robot("slide")[0].joint_names, ["slide"])
                with self.assertRaisesRegex(ValueError, "already registered"):
                    self.import_slide("slide", model, root)
                model.unlink()
                self.assertEqual(validate_robot("slide")["status"], "missing_assets")

    def test_comparison_applies_shared_tool_adapter_and_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "slide.urdf"
            model.write_text(URDF.format(visual=""))
            with patch.dict(os.environ, {"RWA_REGISTRY": str(root / "registry")}):
                for name in ("first", "second"):
                    self.import_slide(name, model)
                config = dict(
                    tool=dict(
                        id="tool",
                        flange_to_tcp=dict(
                            xyz_m=[0, 0, 0.2], quaternion_xyzw=[0, 0, 0, 1]
                        ),
                    ),
                    robots=dict(
                        second=dict(
                            flange_adapter=dict(
                                xyz_m=[0, 0, 0.1], quaternion_xyzw=[0, 0, 0, 1]
                            ),
                            world_from_base=dict(
                                xyz_m=[0, 1, 0], quaternion_xyzw=[0, 0, 1, 0]
                            ),
                        )
                    ),
                )
                path = root / "comparison"
                report = compare(
                    ["first", "second"],
                    config,
                    dict(points_m=[[0, 0, 0.2]], quaternion_xyzw=[0, 0, 0, 1]),
                    path,
                    samples=32,
                    method="halton",
                    seed=7,
                    resolution=0.05,
                    workers=1,
                    slice_coordinates=[0, 0, 0.2],
                )
                data, metadata = load_result(path / "second")
                np.testing.assert_allclose(data["points_m"][:, 0], -data["q"][:, 0])
                np.testing.assert_allclose(data["points_m"][:, 1], 1)
                np.testing.assert_allclose(data["points_m"][:, 2], 0.3)
                self.assertEqual(report["common_voxels"], 0)
                self.assertEqual(
                    [row["pose_coverage"] for row in report["robots"]], [1, 0]
                )
                self.assertTrue((path / "slice_xy.png").is_file())
                with self.assertRaisesRegex(ValueError, "robot-base workspace"):
                    station_overlay(data, metadata, {})
