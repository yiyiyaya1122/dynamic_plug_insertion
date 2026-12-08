"""Regression cases for causal measurements and independent task scoring."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from algorithms.estimation.base_velocity import AxisVelocityEstimator
from simulation.scheduling.sensors import DelayQueue, PeriodicTrigger, SensorMeasurement
from simulation.sensors.wrench import WrenchProcessor
from tasks.dynamic_insertion.config import _attach_vision, _force_sensor, load_scenario
from tasks.dynamic_insertion.evaluator import GroundTruthEvaluator
from tasks.dynamic_insertion.policy import InsertionPolicy
from tasks.dynamic_insertion.runner import run_trial
from tasks.dynamic_insertion.state_machine import InsertionObservation, InsertionStateMachine
from tasks.dynamic_insertion.vision_loop import VisionLoop

MOVING = "scenarios/dynamic_insertion/moving_insert.yaml"


class InsertionCredibilityTests(unittest.TestCase):
    def test_scoring_can_disagree_without_changing_online_phase(self):
        config = load_scenario(MOVING)
        state = InsertionStateMachine(config)
        obs = InsertionObservation(0, 0, -.01, -.01, 0, 0, True, False, False, False, 0)
        state.update(obs)
        self.assertEqual(state.update(replace(obs, time_s=.11)), "approach")
        seated = replace(obs, time_s=.2, tip_depth_m=.0121, deepest_blade_m=.0122)
        self.assertEqual(state.update(seated), "hold")
        self.assertEqual(state.update(replace(seated, time_s=.51)), "release")
        self.assertTrue(state.seat_verified)
        positive = GroundTruthEvaluator(config)
        negative = GroundTruthEvaluator(config)
        truth = {"tip_depth_m": .0121, "radial_error_m": 0.0, "tilt_rad": 0.0, "plug_released": False}
        for time_s in (.2, .51):
            positive.update({**truth, "time_s": time_s, "blades_fit": True})
            negative.update({**truth, "time_s": time_s, "blades_fit": False})
        self.assertEqual(positive.finish(state.seat_verified)["classification"], "true_positive")
        self.assertEqual(negative.finish(state.seat_verified)["classification"], "false_positive")
        self.assertEqual(positive.finish(False)["classification"], "false_negative")
        self.assertEqual(negative.finish(False)["classification"], "true_negative")
        self.assertEqual(state.state, "release")

    def test_observation_loss_after_contact_requests_coordinated_stop(self):
        config = load_scenario(MOVING)
        state = InsertionStateMachine(config)
        obs = InsertionObservation(0, 0, -.01, -.01, 0, 0, True, False, False, False, 0)
        state.update(obs)
        self.assertEqual(state.update(replace(obs, time_s=.11)), "approach")
        missing = replace(obs, time_s=.12, target_valid=False)
        self.assertEqual(state.update(missing), "sync")
        self.assertFalse(state.coordinated_stop_requested)
        state.update(replace(obs, time_s=.13))
        state.update(replace(obs, time_s=.24))
        self.assertEqual(state.update(replace(obs, time_s=.25, compressive_n=1)), "insert")
        self.assertEqual(state.update(replace(missing, time_s=.26)), "retreat")
        self.assertTrue(state.coordinated_stop_requested)
        self.assertEqual(state.update(replace(missing, time_s=.27)), "retreat")
        self.assertEqual(state.update(replace(missing, time_s=.31, conveyor_stopped=True)), "failed")
        policy = InsertionPolicy(config)
        command = policy.command({"stamp_s": .26, "target_valid": False, "conveyor_stopped": False}, "retreat")
        self.assertTrue(np.all(command.linear_m_s == 0))
        command = policy.command({"stamp_s": .31, "target_valid": False, "conveyor_stopped": True}, "retreat")
        self.assertLess(command.linear_m_s[0], 0)

    def test_delay_queue_and_rates(self):
        queue = DelayQueue()
        sample = SensorMeasurement(1.0, 1.1, 0, "camera", True, None)
        queue.schedule(sample)
        self.assertEqual(list(queue.ready(1.099)), [])
        self.assertEqual(list(queue.ready(1.1)), [sample])
        camera, control = PeriodicTrigger(1 / 30), PeriodicTrigger(.005)
        ticks = [step / 1000 for step in range(1000)]
        self.assertEqual(sum(camera.due(tick) for tick in ticks), 30)
        self.assertEqual(sum(control.due(tick) for tick in ticks), 200)

    def test_prediction_origin_and_last_valid_time(self):
        fit = AxisVelocityEstimator(.2, .15, .2, 2)
        fit.update(.9, .09, True, "visible", 1.0)
        fit.update(1.0, .1, True, "visible", 1.1)
        self.assertAlmostEqual(fit.predict(1.1)["position_m"], .11)
        self.assertAlmostEqual(fit.predict(1.11)["position_m"], .111)
        invalid = fit.update(1.05, 0, False, "invalid_depth", 1.15)
        self.assertAlmostEqual(invalid["last_valid_measurement_time_s"], 1.0)
        self.assertAlmostEqual(invalid["state_time_s"], 1.15)
        self.assertFalse(fit.predict(1.151)["valid"])

    def test_multirate_control_and_force_delay_in_simulation(self):
        config = load_scenario("scenarios/dynamic_insertion/follow.yaml")
        config.update(control_period_s=.005, duration_s=.1)
        config["timing"].update(
            robot_state_period_s=.002, encoder_period_s=.01,
            force_sensor_period_s=.004, state_machine_period_s=.02, command_delay_s=.002,
        )
        config["force_sensor"] = _force_sensor(
            {"mode": "compensated_ft_sensor", "delay_s": .003}, .004,
        )
        with TemporaryDirectory() as output:
            result = run_trial(config, Path(output) / "run")
        arrays = result["arrays"]
        time = arrays["time_s"]
        self.assertEqual(np.count_nonzero(arrays["control_updated"]), 19)
        self.assertEqual(np.count_nonzero(arrays["state_machine_updated"]), 8)
        self.assertEqual(np.count_nonzero(np.diff(arrays["robot_state_capture_s"])), 50)
        self.assertEqual(np.count_nonzero(np.diff(arrays["encoder_capture_s"])), 10)
        issued = arrays["command_source"] == "controller"
        self.assertGreater(np.count_nonzero(issued), 70)
        self.assertTrue(np.all(time[issued] >= arrays["command_issued_s"][issued] + .002 - 1e-12))
        self.assertTrue(np.all(arrays["wrench_valid"][time < .003] == 0))
        self.assertTrue(np.all(arrays["force_available_s"] <= time + 1e-12))
        first = np.flatnonzero(arrays["wrench_valid"])[0]
        self.assertLess(np.linalg.norm(arrays["wrench_observed_world_n"][first, :3]), .05)
        self.assertGreater(np.linalg.norm(arrays["wrench_raw_sensor"][first, :3]), 1.0)

    def test_force_compensation_and_reference_point(self):
        rng = np.random.default_rng(7)
        config = _force_sensor({"mode": "compensated_ft_sensor", "bias": [.1] * 6}, .001)
        gravity_world = np.array([0, 0, -9.81])
        com = np.array([.02, .03, .04])
        processor = WrenchProcessor(config, 2.0, com, gravity_world, rng)
        external = np.array([2., 1., 0.])
        for rotation in (np.eye(3), np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])):
            gravity = 2 * rotation.T @ gravity_world
            unloaded = -np.r_[gravity, np.cross(com, gravity)]
            frame = processor.update(0, unloaded, rotation, [0., 0., .1])
            np.testing.assert_allclose(frame.filtered_sensor, 0., atol=1e-12)
            load = unloaded - np.r_[rotation.T @ external, [0, 0, 0]]
            frame = processor.update(.001, load, rotation, [0., 0., .1])
            np.testing.assert_allclose(frame.world_at_tcp[:3], external, atol=1e-12)
            np.testing.assert_allclose(frame.world_at_tcp[3:], [.1, -.2, 0.], atol=1e-12)

    def test_camera_does_not_deliver_or_learn_from_future_or_occluded_frames(self):
        config = load_scenario(MOVING)
        _attach_vision(config, {
            "camera_id": "cam_fixed", "rate_hz": 10, "delivery_delay_s": .1,
            "estimator": {"max_prediction_s": .2},
            "faults": [
                {"kind": "depth_invalid", "start_s": 1.1, "duration_s": .1},
                {"kind": "duplicate", "start_s": 1.0, "duration_s": .1},
            ],
        })
        camera_data = {"rgb": np.zeros((2, 2, 3), dtype=np.uint8), "depth_m": np.ones((2, 2))}
        plant = SimpleNamespace(model=None, data=None)
        with patch("tasks.dynamic_insertion.vision_loop.CameraCapture") as capture:
            capture.return_value.render.return_value = camera_data
            loop = VisionLoop(plant, config)
        def feature(rgb, depth):
            valid = np.isfinite(depth).all()
            return {"valid": valid, "reason": "visible" if valid else "invalid_depth", "pixel": (0, 0), "depth_m": .3}

        loop.pipeline.tracker.locate = feature
        self.assertFalse(loop.poll({}, 1.0)["valid"])
        self.assertFalse(loop.poll({}, 1.099)["valid"])
        delivered = loop.poll({}, 1.1)
        self.assertTrue(delivered["valid"])
        self.assertAlmostEqual(delivered["available_time_s"], 1.1)
        self.assertAlmostEqual(delivered["last_valid_measurement_time_s"], 1.0)
        # 1.1 + 0.1 in binary floating point is slightly greater than 1.2.
        invalid = loop.poll({}, 1.201)
        self.assertAlmostEqual(invalid["last_delivered_capture_time_s"], 1.1)
        self.assertAlmostEqual(invalid["last_valid_measurement_time_s"], 1.0)
        self.assertFalse(invalid["valid"])
        self.assertEqual(len(loop.frames), 2)
