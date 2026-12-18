"""Check the robot-actuated dual-arm line and electrical-test interlock."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tasks.dual_arm_safety.audit import TrajectoryAudit
from tasks.dual_arm_safety.runner import SafetyLineTask
from tasks.dual_arm_safety.scene import load_config


class DualArmSafety(unittest.TestCase):
    def test_upright_shuttles_alternate_and_both_lines_share_motion(self):
        task = SafetyLineTask(load_config(), 2)
        result = task.run()
        self.assertEqual(result["status"], "success", result)
        self.assertEqual(result["test_shuttles"], [1, 2])
        self.assertEqual(result["robot_models"], {"r1": "flexiv_rizon4", "r2": "dobot_pulsa7"})
        self.assertEqual(len(task.plant.arms["r2"].qpos), 6)
        self.assertEqual(result["completed_cycles"], 2)
        self.assertEqual(len(set(result["overhead_sockets"])), 2)
        self.assertLess(result["peak_transfer_error_m"], .012)
        for i in range(2):
            housing = task.plant.model.geom(f"shuttle_{i}_housing").id
            rotation = task.plant.data.geom_xmat[housing].reshape(3, 3)
            np.testing.assert_allclose(rotation[:, 0], [1, 0, 0], atol=1e-8)

        for cycle in (1, 2):
            events = {item["stage"]: item for item in task.events if item["cycle"] == cycle}
            self.assertGreaterEqual(events["electrical_test_passed"]["probe_contact_s"], .65 - 1e-8)
            self.assertLess(events["electrical_test_passed"]["time_s"], events["r2_unplug_test_socket"]["time_s"])
            self.assertGreaterEqual(events["test_socket_seated"]["depth_m"], .007)
            self.assertGreaterEqual(events["overhead_socket_seated"]["depth_m"], .007)
            rows = [row for row in task.rows if row["cycle"] == cycle]
            stages = ["r1_observe", "r1_pregrasp", "r1_pick", "r1_grip", "r1_lift",
                      "r1_clear_rim", "r1_reorient", "r1_align", "r1_insert_test_socket",
                      "test_socket_seated", "r1_release_clear"]
            times = [events[key]["time_s"] for key in stages]
            self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
            self.assertLess(events["r1_lift"]["pick_error_m"], .002)
            self.assertLess(events["r1_align"]["angle_error_rad"], .025)
            self.assertLess(result["peak_cord_length_error_m"], .001)
            last = {row["stage"]: row for row in rows}
            def blade_axis(stage):
                q = last[stage]["plug_quat_wxyz"]
                return Rotation.from_quat(np.roll(q, -1)).apply([0, 0, 1])
            for stage in ("r1_pick", "r1_lift", "r1_clear_rim"):
                np.testing.assert_allclose(blade_axis(stage), [0, 0, 1], atol=.01)
            np.testing.assert_allclose(blade_axis("r1_align"), [1, 0, 0], atol=.01)
            tip = lambda stage: np.asarray(last[stage]["plug_tip_m"])
            self.assertAlmostEqual((tip("r1_lift") - tip("r1_pick"))[2],
                                   task.config["pickup"]["lift_m"], delta=.002)
            self.assertAlmostEqual((tip("r1_lift") - tip("r1_clear_rim"))[0],
                                   task.config["pickup"]["pullback_m"], delta=.002)
            self.assertTrue(all(row["plug_ownership"][cycle-1][0] == "r1" for row in rows
                                if row["stage"] in stages[4:9]))
            testing = [row for row in rows if row["stage"] == "r2_stopped_probe_test"]
            self.assertTrue(testing)
            self.assertTrue(all(row["line_speed_m_s"] == 0 for row in testing))
            self.assertAlmostEqual(testing[0]["upper_socket_0_y_m"], testing[-1]["upper_socket_0_y_m"])
            unload_y = [row["washer_y_m"][cycle - 1] for row in testing]
            self.assertLess(max(unload_y) - min(unload_y), .005)
            moving = [row for row in rows if row["stage"] == "synchronized_transfer"]
            self.assertGreater(moving[-1]["line_travel_m"] - moving[0]["line_travel_m"], 1.1)
            loop = task.plant.upper_perimeter
            start = moving[0]
            for sample in moving:
                phase = sample["line_travel_m"] - start["line_travel_m"]
                self.assertAlmostEqual(
                    (sample["upper_socket_0_s_m"] - start["upper_socket_0_s_m"] - phase + loop/2) % loop,
                    loop/2, places=6,
                )
                self.assertAlmostEqual(sample["washer_y_m"][cycle - 1] - start["washer_y_m"][cycle - 1],
                                       phase, delta=.003)

    def test_insufficient_cord_stops_before_grasp(self):
        config = load_config()
        config["pickup"]["cord_length_m"] = .35
        task = SafetyLineTask(config, 1)
        result = task.run()
        self.assertEqual(result["status"], "stopped")
        self.assertIn("length budget", result["reason"])
        self.assertEqual(task.plant.owners, [("parked", 0)])

    def test_failed_electrical_check_keeps_plug_on_shuttle(self):
        task = SafetyLineTask(load_config(), 1, test_result="fail")
        result = task.run()
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["reason"], "Simulated electrical test did not pass")
        self.assertEqual(task.plant.owners, [("shuttle", 0)])
        self.assertNotIn("r2_unplug_test_socket", {row["stage"] for row in task.events})
        self.assertNotIn("overhead_socket_seated", {row["stage"] for row in task.events})

    def test_audit_checks_workcell_geometry_even_with_contacts_disabled(self):
        task = SafetyLineTask(load_config(), 1)
        plant = task.plant
        tester = plant.model.geom("tester").id
        plant.model.geom_pos[tester] = plant.arms["r2"].position
        self.assertEqual(plant.model.geom_contype[tester], 0)
        audit = TrajectoryAudit(plant)
        audit.observe("intentional_obstacle", 0)
        result = audit.report()
        self.assertTrue(result["joint_limits_ok"])
        self.assertFalse(result["collision_free_at_samples"])
        self.assertTrue(any("tester" in item["pair"] for item in result["collisions"]))
