import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from robot_models.station_kinematics import TOOL_Z, StationArm
from rwa.registry import load_robot
from simulation.kinematic import rizon_replay
from workcells import STATION

ROOT = Path(__file__).resolve().parents[1]
REPLAY_ORIENTATION = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


class SharedKinematics(unittest.TestCase):
    def test_station_tool_and_insertion_orientation_have_one_source(self):
        washer = yaml.safe_load((ROOT / "rwa/examples/washer_line.yaml").read_text())
        self.assertEqual(STATION["tool_z_m"], TOOL_Z)
        for robot_id in ("flexiv_rizon4", "dobot_pulsa7", "aubo_is7(FT)"):
            spec = yaml.safe_load((ROOT / "rwa/robots" / f"{robot_id}.yaml").read_text())
            self.assertEqual(spec["tool_xyz_m"], [0, 0, STATION["tool_z_m"]])
            self.assertEqual(spec.get("tool_quaternion_xyzw", [0, 0, 0, 1]), [0, 0, 0, 1])
        self.assertTrue(np.allclose(Rotation.from_quat(washer["quaternion_xyzw"]).as_matrix(), REPLAY_ORIENTATION))

    def test_rizon_tcp_matches_replay(self):
        q = np.array([0.1, -0.4, 0.2, 1.2, -0.3, 0.8, 0.4])
        frames, _, tcp = rizon_replay.forward(q)
        fk = load_robot("flexiv_rizon4")[0].forward_kinematics(q)
        self.assertLess(np.linalg.norm(tcp - fk[:3, 3]), 1e-9)
        delta = Rotation.from_matrix(frames[-1][:3, :3].T @ fk[:3, :3]).magnitude()
        self.assertLess(delta, 1e-9)

    def test_six_axis_tcp_matches_station_replay(self):
        cases = (
            ("dobot_pulsa7", ROOT / "robot_models/dobot_pulsa7/pulsa7.urdf", "flange", [-35, -15, 135, -50, -45, 130], None),
            ("aubo_is7(FT)", ROOT / "robot_models/aubo_is7(FT)/urdf/aubo_iS7.urdf", "wrist3_Link", [10, -40, -105, 30, -80, 70], 162),
        )
        for robot_id, urdf, flange, degrees, elbow in cases:
            arm = StationArm(urdf, flange, degrees, elbow_degrees=elbow)
            model, _ = load_robot(robot_id)
            q = np.clip(np.radians(degrees), model.limits[:, 0] + 1e-4, model.limits[:, 1] - 1e-4)
            _, tcp = arm.forward(q)
            fk = model.forward_kinematics(q)
            self.assertEqual(len(model.joint_names), 6)
            self.assertLess(np.linalg.norm(tcp - fk[:3, 3]), 1e-8)
