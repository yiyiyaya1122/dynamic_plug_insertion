import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis.dynamic_insertion.web_export import export_run
from benchmarks.dynamic_insertion.accept import EXPECTED

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "results/dynamic_insertion/20261203-160717-751301-accept"
PYTHON = sys.executable


def _write_case(root, scene, task, outcome, reason, values, socket):
    directory = root / scene / task
    directory.mkdir(parents=True)
    metrics = {
        "outcome": outcome,
        "reason": reason,
        "conveyor_position_rmse_m": values[0],
        "final_effective_insertion_depth_m": values[1],
        "peak_compressive_axial_force_n": values[2],
        "peak_lateral_force_n": values[3],
    }
    (directory / "metrics.json").write_text(json.dumps(metrics))
    time = np.linspace(0.0, 0.2, 5)
    position = np.asarray(socket, dtype=float)
    np.savez(directory / "streams.npz", time_s=time, socket_position_m=position)


def _passing_tree(root):
    for scene in ("insertion_bench", "station"):
        for task, (outcome, reason) in EXPECTED.items():
            socket = np.zeros((5, 3))
            socket[:, 0] = 0.65
            _write_case(root, scene, task, outcome, reason, (0.0001, 0.01, 1.0, 1.0), socket)


class PlaybackAndAccept(unittest.TestCase):
    def test_six_exports_stay_distinct_when_repeated(self):
        if not (BATCH / "insertion_bench/follow/streams.npz").exists():
            self.skipTest("acceptance batch is not on this machine")
        dest = Path(tempfile.mkdtemp(prefix="web-runs-"))
        self.addCleanup(shutil.rmtree, dest, True)
        for _ in range(2):
            for scene in ("insertion_bench", "station"):
                for task in ("follow", "moving", "rim-failure"):
                    export_run(BATCH / scene / task, dest)
        catalog = json.loads((dest / "catalog.json").read_text())
        identities = [item["export_id"] for item in catalog["runs"]]
        self.assertEqual(len(identities), 6)
        self.assertEqual(len(set(identities)), 6)
        self.assertTrue(any(item["scene"] == "station" and item["task"] == "moving_insert" for item in catalog["runs"]))
        self.assertTrue(any(item["outcome"] == "failed" and item["scene"] == "insertion_bench" for item in catalog["runs"]))
        for item in catalog["runs"]:
            payload = json.loads((dest / item["file"]).read_text())
            self.assertEqual(payload["scene"], item["scene"])
            self.assertEqual(payload["outcome"], item["outcome"])

    def test_clock_and_drawn_hole_use_the_recorded_frame(self):
        command = ["node", str(ROOT / "tests/test_mujoco_playback.js")]
        if (BATCH / "insertion_bench/rim-failure/streams.npz").exists():
            dest = Path(tempfile.mkdtemp(prefix="rim-playback-"))
            self.addCleanup(shutil.rmtree, dest, True)
            exported = export_run(BATCH / "insertion_bench/rim-failure", dest)
            command.append(exported["file"])
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_accept_command_fails_on_counterexamples(self):
        cases = {
            "both-moving-failed": lambda root: _mutate_outcome(root),
            "force-delta": lambda root: _mutate_force(root),
            "nan-metric": lambda root: _mutate_nan(root),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                root = Path(tempfile.mkdtemp(prefix=f"accept-{name}-"))
                self.addCleanup(shutil.rmtree, root, True)
                _passing_tree(root)
                mutate(root)
                completed = subprocess.run(
                    [PYTHON, "-m", "benchmarks.dynamic_insertion.accept", "--from-results", str(root)],
                    cwd=ROOT, check=False, capture_output=True, text=True,
                )
                self.assertNotEqual(completed.returncode, 0, completed.stdout)
                report = json.loads((root / "judge_report.json").read_text())
                self.assertFalse(report["accepted"])
                self.assertTrue(report["findings"])
                self.assertIn("trajectory_basis", report)
        self.assertTrue((BATCH / "report.json").exists())


def _mutate_outcome(root):
    for scene in ("insertion_bench", "station"):
        path = root / scene / "moving" / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics["outcome"] = "failed"
        metrics["reason"] = "insertion_depth_not_reached"
        path.write_text(json.dumps(metrics))


def _mutate_force(root):
    path = root / "station" / "moving" / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["peak_lateral_force_n"] = 2.0
    path.write_text(json.dumps(metrics))


def _mutate_nan(root):
    path = root / "insertion_bench" / "follow" / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["conveyor_position_rmse_m"] = float("nan")
    path.write_text(json.dumps(metrics))
