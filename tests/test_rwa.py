import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rwa.model import Joint, RobotModel, pose
from rwa.registry import load_robot
from rwa.task import analyze_poses
from rwa.workspace import load_result, sample_workspace, save_result, voxel_indices


class WorkspaceAnalyzerTests(unittest.TestCase):
    def test_planar_chain_and_tool_pose(self):
        z = np.array([0, 0, 1])
        model = RobotModel(
            [
                Joint("a", "revolute", np.eye(4), z, (-2, 2)),
                Joint("b", "revolute", pose([1, 0, 0], [0, 0, 0, 1]), z, (-2, 2)),
            ],
            pose([1, 0, 0], [0, 0, 0, 1]),
        )
        np.testing.assert_allclose(
            model.forward_kinematics([np.pi / 2, 0])[:3, 3], [0, 2, 0], atol=1e-12
        )
        self.assertEqual(np.linalg.matrix_rank(model.jacobian([0, 0])[:3]), 1)
        self.assertEqual(np.linalg.matrix_rank(model.jacobian([0, 1])[:3]), 2)

    def test_all_models_fk_ik_and_jacobian(self):
        for name in ("aubo_is7(FT)", "dobot_pulsa7", "flexiv_rizon4"):
            with self.subTest(robot=name):
                model, metadata = load_robot(name)
                q = model.limits.mean(axis=1) + np.linspace(
                    -0.3, 0.3, len(model.limits)
                )
                self.assertTrue(model.within_limits(q))
                self.assertFalse(model.within_limits(model.limits[:, 1] + 1))
                initial = model.forward_kinematics(q)
                numeric = []
                for delta in np.eye(len(q)) * 1e-6:
                    before, after = [
                        model.forward_kinematics(state)
                        for state in (q - delta, q + delta)
                    ]
                    angular = Rotation.from_matrix(
                        after[:3, :3] @ before[:3, :3].T
                    ).as_rotvec()
                    numeric.append(np.r_[after[:3, 3] - before[:3, 3], angular] / 2e-6)
                np.testing.assert_allclose(
                    model.jacobian(q), np.array(numeric).T, atol=1e-8
                )
                ik = model.inverse_kinematics(initial, q + 0.05)
                self.assertEqual(ik["status"], "pose_found")
                self.assertTrue(model.within_limits(ik["q"]))
                self.assertEqual(len(metadata["model_sha256"]), 64)

    def test_fk_matches_rizon_replay(self):
        from simulation.kinematic.rizon_replay import forward, home

        model, _ = load_robot("flexiv_rizon4")
        frames, _, tcp = forward(home)
        actual = model.forward_kinematics(home)
        np.testing.assert_allclose(actual[:3, 3], tcp, atol=1e-12)
        np.testing.assert_allclose(actual[:3, :3], frames[-1, :3, :3], atol=1e-12)

    def test_sampling_voxels_and_roundtrip(self):
        model, _ = load_robot("aubo_is7(FT)")
        np.testing.assert_array_equal(
            voxel_indices(np.array([[-0.01, 0.09, 0.1]]), 0.1), [[-1, 0, 1]]
        )
        for method in ("random", "halton"):
            first = sample_workspace(model, 64, method, 2, 0.05)
            second = sample_workspace(model, 64, method, 2, 0.05)
            self.assertEqual(first["counts"].sum(), 64)
            self.assertTrue(all(model.within_limits(q) for q in first["q"]))
            np.testing.assert_array_equal(first["q"], second["q"])
            np.testing.assert_array_equal(
                first["voxels"][first["sample_voxel"]],
                voxel_indices(first["points_m"], 0.05),
            )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "result"
            save_result(path, first, {})
            actual, metadata = load_result(path)
            np.testing.assert_array_equal(actual["points_m"], first["points_m"])
            self.assertEqual(metadata["empty_voxels"], "unobserved")
            with self.assertRaises(FileExistsError):
                save_result(path, first, {})

    def test_task_distinguishes_pose_success_from_feasibility(self):
        model, _ = load_robot("dobot_pulsa7")
        q = model.limits.mean(axis=1)
        target = model.forward_kinematics(q)
        quaternion = Rotation.from_matrix(target[:3, :3]).as_quat().tolist()
        result = analyze_poses(
            model,
            {
                "points_m": [target[:3, 3].tolist(), [10, 0, 0]],
                "quaternion_xyzw": quaternion,
            },
        )
        self.assertEqual(result["poses_found"], 1)
        self.assertEqual(result["ik_not_found"], 1)
        self.assertEqual(result["task_feasibility"], "unavailable")
        with self.assertRaises(ValueError):
            analyze_poses(
                model, {"points_m": [[0, 0, 0]], "quaternion_xyzw": [0, 0, 0, 0]}
            )
