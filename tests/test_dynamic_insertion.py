import ast
import json
import shutil
import unittest
from pathlib import Path

import numpy as np

from algorithms.control.admittance import axial_insert_speed, lateral_velocity
from algorithms.control.pid import AxisPID
from interfaces.frames import rotate_wrench, transform, transport_wrench, xyzw_to_wxyz
from interfaces.messages import CartesianVelocityCommand
from simulation.conveyor.trajectory import ConveyorReference, servo_velocity
from tasks.dynamic_insertion.criteria import TrialJudge, geometric_success


ROOT = Path(__file__).resolve().parents[1]


class FramesAndControllers(unittest.TestCase):
    def test_flange_to_tcp_is_one_product(self):
        flange = transform([0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        tool = transform([0.0, 0.0, 0.12], [0.0, 0.0, 0.0, 1.0])
        tcp = flange @ tool
        self.assertTrue(np.allclose(tcp[:3, 3], [0.5, 0.0, 0.12]))
        self.assertFalse(np.allclose((tcp @ tool)[:3, 3], tcp[:3, 3]))

    def test_quaternion_xyzw_roundtrip_and_wrench_shift(self):
        xyzw = np.array([0.5, 0.5, 0.5, 0.5])
        self.assertTrue(np.allclose(xyzw_to_wxyz(xyzw), [0.5, 0.5, 0.5, 0.5]))
        force, torque = transport_wrench([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], [0.12, 0.0, 0.0])
        self.assertTrue(np.allclose(force, [0.0, 0.0, 10.0]))
        self.assertTrue(np.allclose(torque, [0.0, 1.2, 0.0]))
        rotated_force, _ = rotate_wrench([0.0, 1.0, 0.0], [0.0, 0.0, 0.0], np.eye(3))
        self.assertTrue(np.allclose(rotated_force, [0.0, 1.0, 0.0]))

    def test_pid_feedforward_limit_and_integral(self):
        limited = AxisPID(kp=100, ki=0, kd=0, limit=0.04, dt=0.01)
        self.assertEqual(limited.step(1.0), 0.04)
        forward = AxisPID(kp=0, ki=0, kd=0, limit=1, dt=0.01)
        self.assertAlmostEqual(forward.step(0.0, feedforward=0.02), 0.02)
        integral = AxisPID(kp=0, ki=1, kd=0, limit=10, dt=0.1)
        command = 0.0
        for _ in range(10):
            command = integral.step(1.0)
        self.assertGreater(command, 0.5)

    def test_admittance_cannot_increase_insertion_speed(self):
        slowed = axial_insert_speed(0.006, -10.0, 4.0, 0.001, 0.01)
        self.assertAlmostEqual(slowed, 0.0)
        unchanged = axial_insert_speed(0.006, 0.0, 4.0, 0.001, 0.01)
        self.assertAlmostEqual(unchanged, 0.006)
        self.assertTrue(np.allclose(lateral_velocity([0.0, 2.0, 0.0], 0.01, 0.05), [0.0, 0.02, 0.0]))

    def test_command_expires(self):
        command = CartesianVelocityCommand(0.0, 0.001, "world", [0, 0, 0], [0, 0, 0])
        self.assertTrue(command.fresh(0.001))
        self.assertFalse(command.fresh(0.001 + 1e-6))

    def test_conveyor_profiles_integrate_through_speed_changes(self):
        position, velocity = ConveyorReference("constant_velocity", 0.02).sample(0.5)
        self.assertEqual((position, velocity), (0.01, 0.02))
        self.assertAlmostEqual(servo_velocity(0.01, 0.02, 0.009, 10, 0.1), 0.03)
        for mode in ("variable", "stop_restart", "emergency_stop"):
            reference = ConveyorReference(mode, 0.02, event_s=1, ramp_s=.4, dwell_s=.5)
            with self.subTest(mode=mode):
                grid = np.linspace(0, 3, 3001)
                positions, speeds = np.asarray([reference.sample(t) for t in grid]).T
                np.testing.assert_allclose(np.diff(positions), .0005*(speeds[1:]+speeds[:-1]), atol=1e-10)
        stopped = ConveyorReference("stop_restart", .02, event_s=1, ramp_s=.4, dwell_s=.5)
        self.assertEqual(stopped.sample(1.7)[1], 0)
        self.assertAlmostEqual(stopped.sample(2.4)[1], .02)
        brake = ConveyorReference("emergency_stop", .02, event_s=1, brake_decel_m_s2=.2)
        self.assertAlmostEqual(brake.sample(1.1)[0], .021)
        self.assertEqual(brake.sample(1.2)[1], 0)

    def test_force_alone_is_not_success(self):
        config = json.loads((ROOT / "workcells/washer_line/pin_socket.json").read_text())
        scenario = {
            "mode": "insert",
            "control_period_s": 0.1,
            "nose_radius_m": config["nose_radius_m"],
            "success": {
                "min_full_diameter_depth_m": 0.008,
                "max_radial_error_m": 0.0025,
                "max_tilt_rad": 0.15,
                "hold_s": 0.3,
                "align_tolerance_m": 0.001,
                "align_hold_s": 0.1,
                "bore_escape_m": 0.005,
                "face_force_n": 2.0,
                "blocked_hold_s": 0.4,
            },
            "admittance": {"contact_on_n": 0.8},
            "insertion": {"retreat_time_s": 0.4},
        }
        pressing = [
            dict(observed_lateral_m=0.0, observed_tip_depth_m=-0.004, observed_compressive_n=40.0,
                 tip_depth_m=-0.004, radial_error_m=0.010, tilt_rad=0.01, compressive_axial_force_n=40.0)
            for _ in range(6)
        ]
        outcome, reason = TrialJudge(scenario).replay(pressing)
        self.assertEqual((outcome, reason), ("failed", "blocked_on_socket_face"))
        self.assertFalse(geometric_success(-0.004, 0.010, 0.01, scenario))
        inserted = [
            dict(observed_lateral_m=0.0, observed_tip_depth_m=0.016, observed_compressive_n=30.0,
                 tip_depth_m=0.016, radial_error_m=0.001, tilt_rad=0.01, compressive_axial_force_n=30.0)
            for _ in range(4)
        ]
        outcome, reason = TrialJudge(scenario).replay(inserted)
        self.assertEqual((outcome, reason), ("success", "depth_radial_and_hold"))

    def test_control_sources_do_not_import_mujoco(self):
        roots = [ROOT / "algorithms/control", ROOT / "interfaces", ROOT / "simulation/conveyor"]
        for root in roots:
            for path in root.glob("*.py"):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    modules = []
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        modules = [node.module]
                    self.assertFalse(any(name.split(".")[0] == "mujoco" for name in modules), path)


class InsertionPlantTests(unittest.TestCase):
    def test_contact_force_opposes_the_push(self):
        import mujoco
        xml = """
        <mujoco>
          <option timestep="0.001" gravity="0 0 0"/>
          <worldbody>
            <body name="wall" pos="0.05 0 0"><geom name="wall" type="box" size="0.01 0.02 0.02"/></body>
            <body name="pin" pos="0.02 0 0">
              <joint name="slide" type="slide" axis="1 0 0"/>
              <geom name="pin" type="box" size="0.01 0.01 0.01" mass="0.2"/>
            </body>
          </worldbody>
          <actuator><position name="push" joint="slide" kp="200" kv="20"/></actuator>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.ctrl[0] = 0.05
        for _ in range(300):
            mujoco.mj_step(model, data)
        from simulation.mujoco.wrench import contact_wrench
        force, _ = contact_wrench(model, data, model.body("pin").id, data.xpos[model.body("pin").id])
        self.assertLess(force[0], -1.0)

    def test_tcp_offset_once_and_slide_is_actuated(self):
        from tasks.dynamic_insertion.config import load_scenario
        from tasks.dynamic_insertion.runner import run_trial
        from simulation.mujoco.plant import InsertionPlant
        from rwa.model import pose
        from rwa.registry import load_robot

        config = load_scenario("scenarios/dynamic_insertion/follow.yaml")
        config["duration_s"] = 0.2
        robot, _ = load_robot("flexiv_rizon4")
        target = np.array([config["panel_x_m"] - config["tcp_standoff_m"], config["start_y_m"], config["panel_z_m"]])
        solution = robot.inverse_kinematics(pose(target, config["tcp_quaternion_xyzw"]), max_nfev=400)
        plant = InsertionPlant(config)
        plant.reset(solution["q"])
        truth = plant.truth()
        expected = truth["flange_position_m"] + truth["flange_rotation"] @ [0.0, 0.0, config["tool_z_m"]]
        self.assertTrue(np.allclose(expected, truth["tcp_position_m"], atol=1e-8))
        self.assertTrue(np.allclose(truth["tcp_position_m"], robot.forward_kinematics(solution["q"])[:3, 3], atol=1e-6))
        plant.data.qfrc_applied[plant.index.slide_dof] = 40.0
        plant.data.ctrl[plant.index.conveyor_actuator] = 0.0
        for _ in range(50):
            plant.step()
        self.assertGreater(abs(plant.data.qpos[plant.index.slide_qpos]), 1e-4)
        self.assertEqual(plant.slide_position_writes, 1)
        # The short follow trial also checks the recorded command against the actuator.
        output = ROOT / "results/dynamic_insertion/test-slide"
        shutil.rmtree(output, ignore_errors=True)
        self.addCleanup(shutil.rmtree, output, True)
        result = run_trial(config, output)
        self.assertEqual(result["metrics"]["outcome"], "tracking_completed")
        self.assertGreater(result["metadata"]["code"]["git_commit"].__len__(), 7)


class ClosedLoopTests(unittest.TestCase):
    def test_static_insert_and_rim_failure(self):
        from tasks.dynamic_insertion.runner import run_scenario

        static_dir = ROOT / "results/dynamic_insertion/test-static"
        failure_dir = ROOT / "results/dynamic_insertion/test-failure"
        shutil.rmtree(static_dir, ignore_errors=True)
        shutil.rmtree(failure_dir, ignore_errors=True)
        self.addCleanup(shutil.rmtree, static_dir, True)
        self.addCleanup(shutil.rmtree, failure_dir, True)
        static = run_scenario("scenarios/dynamic_insertion/static_insert.yaml", static_dir)
        failure = run_scenario("scenarios/dynamic_insertion/rim_failure.yaml", failure_dir)
        self.assertEqual(static["metrics"]["outcome"], "success")
        self.assertGreater(static["metrics"]["peak_effective_insertion_depth_m"], 0.012)
        self.assertGreater(static["metrics"]["peak_compressive_axial_force_n"], 0.5)
        self.assertTrue(static["metrics"]["withdrawal_completed"])
        self.assertTrue(static["metrics"]["plug_released"])
        self.assertTrue(static["metrics"]["arm_returned_to_start"])
        self.assertLessEqual(static["metrics"]["final_arm_reset_error_rad"], .005)
        self.assertLess(static["metrics"]["plug_socket_drift_m"], 1e-8)
        self.assertGreaterEqual(min(static["metrics"]["final_plug_blade_depths_m"]), .012)
        self.assertFalse(failure["metrics"]["plug_released"])
        with np.load(static_dir / "streams.npz") as log:
            released = log["plug_released"].astype(bool)
            self.assertTrue(np.all(log["gripper_opening"][released] == 1))
            self.assertLess(log["time_s"][released][0], log["time_s"][log["state"] == "reset"][0])
        self.assertEqual(len(static["metrics"]["blade_depths_at_seating_m"]), 3)
        self.assertEqual(list(static["metrics"]["phase_first_time_s"]), [
            "synchronize", "align_approach", "compliant_insert", "withdraw",
        ])
        self.assertEqual(failure["metrics"]["reason"], "blocked_on_socket_face")
        self.assertNotEqual(failure["metrics"]["outcome"], "success")
        self.assertEqual(failure["metrics"]["final_effective_insertion_depth_m"], 0.0)
        self.assertGreater(failure["metrics"]["peak_compressive_axial_force_n"], 2.0)
        self.assertEqual(len(failure["metrics"]["first_contact_blades"]), 1)
        self.assertTrue(failure["metrics"]["withdrawal_completed"])
