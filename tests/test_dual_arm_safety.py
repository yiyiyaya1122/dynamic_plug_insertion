"""Check the robot-actuated dual-arm line and electrical-test interlock."""

import importlib.util
import unittest

_HAS_SIM_DEPS = (
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("coal") is not None
)

if _HAS_SIM_DEPS:
    from tasks.dual_arm_safety.audit import TrajectoryAudit
    from tasks.dual_arm_safety.runner import SafetyLineTask
    from tasks.dual_arm_safety.scene import load_config


@unittest.skipUnless(_HAS_SIM_DEPS, "Requires mujoco and coal (run with dual-arm sim .venv python)")
class DualArmSafety(unittest.TestCase):
    def test_two_shuttles_alternate_and_overhead_outlets_keep_moving(self):
        task = SafetyLineTask(load_config(), 2)
        result = task.run()
        self.assertEqual(result["status"], "success", result)
        self.assertEqual(result["test_shuttles"], [1, 2])
        self.assertEqual(result["robot_models"], {"r1": "flexiv_rizon4", "r2": "dobot_pulsa7"})
        self.assertEqual(len(task.plant.arms["r2"].qpos), 6)
        self.assertEqual(result["completed_cycles"], 2)
        self.assertEqual(len(set(result["overhead_sockets"])), 2)
        self.assertLess(result["peak_transfer_error_m"], .012)
        for cycle in (1, 2):
            events = {item["stage"]: item for item in task.events if item["cycle"] == cycle}
            self.assertGreaterEqual(events["electrical_test_passed"]["probe_contact_s"], .65 - 1e-8)
            self.assertLess(events["electrical_test_passed"]["time_s"], events["r2_unplug_test_socket"]["time_s"])
            self.assertGreaterEqual(events["overhead_socket_seated"]["depth_m"], .007)
            testing = [row for row in task.rows if row["cycle"] == cycle and row["stage"] == "r2_stopped_probe_test"]
            self.assertGreater(max(row["upper_socket_0_y_m"] for row in testing)
                               - min(row["upper_socket_0_y_m"] for row in testing), .1)
            unload_y = [row["washer_y_m"][cycle - 1] for row in testing]
            self.assertLess(max(unload_y) - min(unload_y), .005)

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
