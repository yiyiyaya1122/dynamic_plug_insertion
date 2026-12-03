import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis.dynamic_insertion.web_export import export_run
from simulation.mujoco.line_scene import PANEL_LENGTH, bind_line_view, update_task_line
from simulation.mujoco.scene import build_scene
from tasks.dynamic_insertion.config import apply_scene, load_scenario
from tasks.dynamic_insertion.runner import run_trial


class MujocoBackend(unittest.TestCase):
    def test_formal_path_does_not_read_kinematic_logs(self):
        root = Path(__file__).resolve().parents[1]
        for relative in (
            "tasks/dynamic_insertion/runner.py",
            "tasks/dynamic_insertion/config.py",
            "simulation/mujoco/plant.py",
            "benchmarks/mujoco_tracking/__main__.py",
        ):
            text = (root / relative).read_text()
            self.assertNotIn("simulation.csv", text)
            self.assertNotIn("replay.json", text)

    def test_active_panel_follows_the_physical_mouth(self):
        import mujoco

        config = apply_scene(load_scenario("scenarios/dynamic_insertion/follow.yaml"), "station")
        index, _ = build_scene(
            config["robot_xml"], config, config["mount_xyz_m"], config["start_y_m"],
            config["socket_mount_error_m"], with_line=True,
        )
        data = mujoco.MjData(index.model)
        view = bind_line_view(index.model, mujoco)
        mouth = np.array([0.652, -0.04, 0.482])
        update_task_line(view, data, mouth, 1.0, -0.10, 0.02)
        self.assertTrue(np.allclose(
            data.mocap_pos[view["panel"][0]], mouth + np.array([-0.012, 0.0, PANEL_LENGTH]), atol=1e-9,
        ))
        self.assertAlmostEqual(float(data.mocap_pos[view["washer"][0]][1]), -0.08, places=6)

    def test_bench_and_station_follow_share_the_physical_result(self):
        directory = Path(tempfile.mkdtemp(prefix="mujoco-backend-"))
        self.addCleanup(shutil.rmtree, directory, True)
        metrics = {}
        for scene in ("insertion_bench", "station"):
            config = apply_scene(load_scenario("scenarios/dynamic_insertion/follow.yaml"), scene)
            config["duration_s"] = 0.2
            result = run_trial(config, directory / scene)
            self.assertEqual(result["metadata"]["backend"], "mujoco")
            self.assertEqual(result["metadata"]["execution"], "mujoco_task")
            self.assertEqual(result["metadata"]["scene"], scene)
            self.assertEqual(result["metadata"]["panel_swing"], "visual_only")
            metrics[scene] = result["metrics"]
            streams = np.load(directory / scene / "streams.npz")
            self.assertEqual(streams["arm_q_rad"].shape[1], 7)
            streams.close()
        self.assertEqual(metrics["insertion_bench"]["outcome"], metrics["station"]["outcome"])
        self.assertLess(
            abs(metrics["insertion_bench"]["conveyor_position_rmse_m"] - metrics["station"]["conveyor_position_rmse_m"]),
            5e-5,
        )
        exported = export_run(directory / "insertion_bench", directory / "web")
        payload = json.loads(Path(exported["file"]).read_text())
        streams = np.load(directory / "insertion_bench" / "streams.npz")
        frame = payload["frames"][2]
        index = int(np.argmin(np.abs(streams["time_s"] - frame["t"])))
        self.assertEqual(frame["task_state"], str(streams["state"][index]))
        self.assertTrue(np.allclose(frame["hole"], streams["socket_position_m"][index], atol=1e-6))
        self.assertAlmostEqual(frame["effective_depth_m"], float(streams["effective_insertion_depth_m"][index]), places=6)
        self.assertEqual(payload["execution"], "playback")
        self.assertEqual(payload["source_execution"], "mujoco_task")
        streams.close()
