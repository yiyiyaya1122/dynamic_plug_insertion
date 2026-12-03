import json
import unittest

import numpy as np

from simulation.mujoco.line_player import display_available, shots
from simulation.mujoco.line_scene import (
    ROBOTS,
    build_show_model,
    hinge_pose,
    machine_distance,
    track_configuration,
)
from simulation.mujoco.scene import build_scene
from tasks.dynamic_insertion.config import load_scenario


class LineShow(unittest.TestCase):
    def test_playback_lists_every_arm_and_socket(self):
        names = [shot["name"] for shot in shots()]
        self.assertEqual(names[:4], ["line_flow", "track_rizon_flat2", "track_rizon_cn3", "track_rizon_eu2"])
        self.assertIn("track_dobot_pulsa7", names)
        self.assertIn("track_aubo_is7(FT)", names)
        self.assertIsInstance(display_available(), bool)

    def test_station_hinge_matches_the_workcell_panel(self):
        position, _ = hinge_pose(machine_distance(-0.10, 0), 0.0)
        self.assertLess(abs(position[0] - 0.65), 1e-6)
        self.assertLess(abs(position[1] + 0.10), 1e-6)

    def test_each_arm_compiles_with_twelve_machines(self):
        import mujoco

        for robot_id in ROBOTS:
            model, _, addresses = build_show_model(robot_id)
            self.assertEqual(len(addresses), len(ROBOTS[robot_id]["joints"]))
            self.assertGreater(model.nmesh, 0)
            for index in range(12):
                self.assertGreaterEqual(
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"washer_{index}"), 0
                )
                self.assertGreaterEqual(
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"panel_{index}_eu2"), 0
                )

    def test_recorded_tcp_is_reached(self):
        frame = json.loads(ROBOTS["flexiv_rizon4"]["replay"].read_text())["frames"]["p_ff"][40]
        q = track_configuration(
            "flexiv_rizon4",
            ROBOTS["flexiv_rizon4"]["seed"].copy(),
            frame["tcp"],
            np.asarray(frame["links"][-1])[:3, :3],
        )
        from simulation.kinematic import rizon_replay

        _, _, tcp = rizon_replay.forward(q)
        self.assertLess(np.linalg.norm(tcp - frame["tcp"]), 1e-4)

    def test_insertion_scene_can_carry_the_line(self):
        import mujoco

        config = load_scenario("scenarios/dynamic_insertion/moving_insert.yaml")
        index, _ = build_scene(
            config["robot_xml"], config, config["mount_xyz_m"], config["start_y_m"],
            config["socket_mount_error_m"], with_line=True,
        )
        self.assertGreaterEqual(mujoco.mj_name2id(index.model, mujoco.mjtObj.mjOBJ_BODY, "washer_0"), 0)
        self.assertGreaterEqual(index.tcp, 0)
