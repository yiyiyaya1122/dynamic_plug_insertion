import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from rwa.registry import load_robot, names
from rwa.station import station_overlay


class StationOverlayTests(unittest.TestCase):
    def test_link_slots_and_pose_failures(self):
        for name in names():
            with self.subTest(robot=name):
                model, metadata = load_robot(name)
                q = model.limits.mean(axis=1)
                tcp = model.forward_kinematics(q)
                task = dict(
                    points_m=[tcp[:3, 3].tolist(), [10, 0, 0]],
                    quaternion_xyzw=Rotation.from_matrix(tcp[:3, :3])
                    .as_quat()
                    .tolist(),
                )
                data = dict(voxels=np.array([[-1, 0, 1]]))
                metadata["resolution_m"] = 0.02
                overlay = station_overlay(data, metadata, task)
                np.testing.assert_allclose(overlay["points_m"], [[-0.01, 0.01, 0.03]])
                found, failed = overlay["poses"]
                self.assertEqual(len(found["links"]), 8)
                np.testing.assert_allclose(
                    np.asarray(found["links"][7]) @ model.tool, tcp, atol=1e-7
                )
                self.assertIsNone(failed["links"])
                with self.assertRaisesRegex(ValueError, "model_sha256"):
                    station_overlay(data, dict(metadata, model_sha256="stale"), task)
