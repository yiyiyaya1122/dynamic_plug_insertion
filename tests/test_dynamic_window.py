import json
import unittest
from pathlib import Path

from interfaces.line_events import dedupe_events
from rwa.dynamic.analyze import analyze_request, load_scene
from rwa.dynamic.cycle import PITCH_M, analyze_cycle
from rwa.dynamic.photoeye import Photoeye, photoeye_for_trigger
from rwa.dynamic.task import phases_from_excerpt
from rwa.dynamic.window import evaluate_start, reference_from
from rwa.registry import load_robot


ROOT = Path(__file__).resolve().parents[1]
SCHEMATIC = load_scene("rwa/examples/schematic_window.yaml")


def event(**overrides):
    raw = {
        "source": "simulated",
        "event": {"event_id": "washer-1", "trigger_time_s": 0.0, "carrier_id": "washer-1"},
        "lower": {
            "encoder_m": 0.0,
            "photo_to_reference_m": 0.0,
            "motion": {"mode": "constant_velocity", "speed_m_s": 0.25},
        },
        "upper": {
            "carrier_id": "socket-1",
            "socket_type": "cn3",
            "motion": {"mode": "constant_velocity", "speed_m_s": 0.25},
        },
        "pairing": {"mode": "phase_offset", "phase_offset_m": 0.0},
        "now_s": 0.0,
        "horizon_s": 12,
    }
    raw.update(overrides)
    return raw


class DynamicWindowTests(unittest.TestCase):
    def test_constant_speed_matches_the_950mm_diagram(self):
        report = analyze_request(event(), SCHEMATIC)
        self.assertEqual(report["verdict"], "can_start")
        self.assertAlmostEqual(report["lower"]["zone_transit_s"], 3.8, places=4)
        self.assertAlmostEqual(report["lower"]["remaining_transit_s"], 3.8, places=4)
        self.assertAlmostEqual(report["start_margin_s"], 0.8, places=2)
        self.assertAlmostEqual(report["latest_start_s"], 0.8, places=2)
        self.assertAlmostEqual(report["work_duration_s"], 3.0, places=4)
        self.assertEqual(report["layout"]["mount_xyz_m"], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(report["layout"]["grasp_length_m"], 0.95, places=4)
        self.assertAlmostEqual(report["layout"]["grasp_time_s"], 3.8, places=4)
        self.assertAlmostEqual(report["layout"]["time_margin_s"], 0.8, places=4)
        self.assertAlmostEqual(report["predicted_retreat_s"], 3.0, places=2)
        self.assertGreater(report["arm_free_after_reset_s"], report["predicted_retreat_s"])
        self.assertEqual(report["checks"]["continuous_ik"], "not_applied")
        self.assertIn("0.05", report["resolution_note"])

        entered = event(
            event={"event_id": "washer-entered", "trigger_time_s": 0.0, "carrier_id": "washer-entered"},
            lower={
                "encoder_m": 0.30,
                "photo_to_reference_m": 0.0,
                "motion": {"mode": "constant_velocity", "speed_m_s": 0.25},
            },
        )
        late = analyze_request(entered, SCHEMATIC)
        self.assertAlmostEqual(late["lower"]["zone_transit_s"], 3.8, places=4)
        self.assertAlmostEqual(late["lower"]["remaining_transit_s"], 2.6, places=4)
        self.assertAlmostEqual(late["lower"]["entered_m"], 0.30, places=4)
        self.assertEqual(late["verdict"], "window_missed")
        self.assertLess(late["start_margin_s"], 0)

    def test_transfer_is_named_when_each_window_fits_alone(self):
        raw = event(horizon_s=8)
        raw["duration_only"] = True
        raw["intervals_m"] = {"grasp": [[0.0, 0.40]], "insert": [[0.0, 0.40]]}
        raw["lower"]["motion"]["speed_m_s"] = 0.20
        raw["upper"]["motion"]["speed_m_s"] = 0.20
        raw["phases"] = {
            "grasp": {"duration_s": 0.3, "source": "config_estimate"},
            "transfer": {"duration_s": 1.6, "source": "config_estimate"},
            "sync_align": {"duration_s": 0.1, "source": "config_estimate"},
            "insert": {"duration_s": 0.2, "source": "config_estimate"},
            "release": {"duration_s": 0.1, "source": "config_estimate"},
            "retreat": {"duration_s": 0.1, "source": "config_estimate"},
            "reset": {"duration_s": 0.5, "source": "config_estimate"},
        }
        report = analyze_request(raw, SCHEMATIC)
        self.assertEqual(report["verdict"], "window_missed")
        self.assertEqual(report["limiting_phase"], "transfer")
        self.assertEqual(report["limiting_reason"], "transfer_misses_insert_window")
        self.assertGreater(report["lower"]["zone_transit_s"], raw["phases"]["grasp"]["duration_s"])
        self.assertGreater(report["upper"]["zone_transit_s"], 0.5)

    def test_middle_last_and_past_the_boundary(self):
        raw = event(horizon_s=8)
        raw["duration_only"] = True
        raw["intervals_m"] = {"grasp": [[0.0, 1.0]], "insert": [[0.0, 1.0]]}
        raw["phases"] = {
            "grasp": {"duration_s": 0.5, "source": "config_estimate"},
            "transfer": {"duration_s": 0.5, "source": "config_estimate"},
            "sync_align": {"duration_s": 0.2, "source": "mujoco_run"},
            "insert": {"duration_s": 1.0, "source": "mujoco_run"},
            "release": {"duration_s": 0.25, "source": "mujoco_policy"},
            "retreat": {"duration_s": 0.4, "source": "mujoco_policy"},
            "reset": {"duration_s": 1.0, "source": "config_estimate"},
        }
        report = analyze_request(raw, SCHEMATIC)
        self.assertAlmostEqual(report["latest_start_s"], 1.15, places=2)
        phases = report["phases"]
        lower = report["lower"]["windows"]
        upper = report["upper"]["windows"]
        from rwa.dynamic.window import reference_from as make_reference

        lower_ref = make_reference(raw["lower"]["motion"])
        upper_ref = make_reference(raw["upper"]["motion"])
        kwargs = dict(
            phases=phases, lower_windows=lower, upper_windows=upper, free_at=0.0,
            lower_ref=lower_ref, upper_ref=upper_ref, y_lower=0.0, y_upper=0.0,
            cable=None, poses=None,
        )
        self.assertTrue(evaluate_start(0.5, **kwargs)["ok"])
        self.assertTrue(evaluate_start(report["latest_start_s"], **kwargs)["ok"])
        past = evaluate_start(round(report["latest_start_s"] + report["time_resolution_s"], 4), **kwargs)
        self.assertFalse(past["ok"])
        self.assertEqual(past["phase"], "retreat")
        self.assertEqual(past["reason"], "upper_window")
        sources = {phase["name"]: phase["source"] for phase in phases}
        self.assertEqual(sources["grasp"], "config_estimate")
        self.assertEqual(sources["transfer"], "config_estimate")
        self.assertEqual(sources["insert"], "mujoco_run")
        self.assertEqual(sources["release"], "mujoco_policy")

    def test_upper_phase_and_speed_move_the_insert_window(self):
        base = analyze_request(event(), SCHEMATIC)
        shifted = event()
        shifted["pairing"] = {"mode": "phase_offset", "phase_offset_m": 0.10}
        moved = analyze_request(shifted, SCHEMATIC)
        self.assertAlmostEqual(moved["upper"]["windows"][0]["geometric_enter_s"], -0.4, places=3)
        self.assertNotAlmostEqual(moved["latest_start_s"], base["latest_start_s"], places=2)
        varied = event()
        varied["upper"]["motion"] = {"mode": "variable", "speed_m_s": 0.25, "event_s": 0.4, "ramp_s": 0.3}
        changed = analyze_request(varied, SCHEMATIC)
        self.assertNotAlmostEqual(
            changed["upper"]["windows"][0]["leave_s"], base["upper"]["windows"][0]["leave_s"], places=2
        )
        self.assertNotAlmostEqual(changed["latest_start_s"], base["latest_start_s"], places=2)

    def test_stop_restart_recomputes_and_emergency_stop_aborts(self):
        stopped = event()
        stopped["lower"]["motion"] = {
            "mode": "stop_restart", "speed_m_s": 0.25, "event_s": 0.4, "ramp_s": 0.3, "dwell_s": 0.9,
        }
        stopped["upper"]["motion"] = dict(stopped["lower"]["motion"])
        report = analyze_request(stopped, SCHEMATIC)
        self.assertGreater(report["lower"]["windows"][0]["leave_s"], 3.8)
        reference = reference_from(stopped["lower"]["motion"])
        # The published leave agrees with the shared conveyor sampler.
        y_leave = 0.0 + reference.sample(report["lower"]["windows"][0]["leave_s"])[0]
        self.assertAlmostEqual(y_leave, 0.95, delta=0.03)

        abort = event()
        abort["lower"]["motion"] = {
            "mode": "emergency_stop", "speed_m_s": 0.25, "event_s": 0.2, "brake_decel_m_s2": 0.5,
        }
        abort["upper"]["motion"] = dict(abort["lower"]["motion"])
        aborted = analyze_request(abort, SCHEMATIC)
        self.assertEqual(aborted["verdict"], "window_missed")
        self.assertEqual(aborted["limiting_reason"], "emergency_stop_abort")
        self.assertEqual(aborted["productive_time_s"], 0.0)
        self.assertEqual(aborted["emergency_policy"], "abort_push_and_retreat")

    def test_missing_pairing_and_duplicate_events(self):
        raw = event()
        raw["pairing"] = {"mode": "explicit"}
        report = analyze_request(raw, SCHEMATIC)
        self.assertEqual(report["verdict"], "insufficient_data")
        self.assertEqual(report["limiting_reason"], "missing_explicit_pair")
        rows = dedupe_events([event(), event()])
        self.assertEqual(rows[1]["verdict"], "duplicate")
        self.assertNotIn("verdict", rows[0])

    def test_mujoco_excerpt_matches_a_local_export_when_present(self):
        excerpt = json.loads((ROOT / "benchmarks/dynamic_reachability/station_moving_phases.json").read_text())
        phases = {phase["name"]: phase for phase in phases_from_excerpt(excerpt)}
        self.assertAlmostEqual(phases["sync_align"]["duration_s"], 0.685, places=3)
        self.assertAlmostEqual(phases["insert"]["duration_s"], 2.749, places=3)
        self.assertEqual(phases["release"]["source"], "mujoco_policy")
        self.assertEqual(phases["retreat"]["source"], "mujoco_policy")
        self.assertEqual(phases["grasp"]["source"], "config_estimate")
        export = ROOT / excerpt["web_export"]
        if not export.is_file():
            return
        frames = json.loads(export.read_text())["frames"]
        seen = []
        previous = None
        for frame in frames:
            if frame["task_state"] != previous:
                seen.append((round(frame["t"], 3), frame["task_state"]))
                previous = frame["task_state"]
        self.assertEqual([(row["time_s"], row["to"]) for row in excerpt["transitions"]], seen)

    def test_station_envelope_uses_ik_and_leaves_rizon_speed_unverified(self):
        scene = load_scene("workcells/washer_line/dynamic_window.yaml")
        model, _ = load_robot("flexiv_rizon4")
        report = analyze_request(json.loads((ROOT / "rwa/examples/photo_event.json").read_text()), scene, model)
        self.assertTrue(report["zones"]["grasp_m"])
        self.assertTrue(report["zones"]["insert_m"])
        self.assertEqual(report["checks"]["velocity_limits"], "unavailable")
        self.assertEqual(report["checks"]["collision"], "unverified")
        self.assertIn(report["verdict"], {"can_start", "wait_to_enter"})
        grasp = report["zones"]["grasp_m"][0]
        self.assertLess(grasp[0], -0.1)
        self.assertGreater(grasp[1], -0.1)
        self.assertEqual(report["evidence"]["mujoco_run"], ["sync_align", "insert"])
        self.assertIn("grasp", report["evidence"]["config_estimate"])
        self.assertEqual(report["source_label"], "模拟")

    def test_photoeye_triggers_once_per_datum_crossing(self):
        eye = photoeye_for_trigger(-0.20, -0.20)
        self.assertAlmostEqual(eye.beam_y_m, 0.0)
        self.assertTrue(eye.crosses(-0.25, -0.15))
        self.assertFalse(eye.crosses(-0.15, -0.05))
        self.assertTrue(eye.blocked(-0.20))
        self.assertFalse(Photoeye(0.0, -0.20).blocked(2.0))

    def test_twelve_washers_each_run_grasp_to_insert(self):
        raw = event()
        raw["lower"]["motion"]["speed_m_s"] = 0.25
        raw["upper"]["motion"]["speed_m_s"] = 0.25
        cycle = analyze_cycle(raw, SCHEMATIC)
        self.assertEqual(cycle["count"], 12)
        self.assertEqual(len(cycle["carriers"]), 12)
        self.assertEqual(len(cycle["photoeye"]["triggers_s"]), 12)
        self.assertAlmostEqual(cycle["second_photo_s"], PITCH_M / 0.25, places=3)
        self.assertEqual(cycle["arm_free_before_second_s"], 0.0)
        self.assertLess(cycle["carriers"][0]["arm_free_after_reset_s"], cycle["second_photo_s"])
        for carrier in cycle["carriers"]:
            phases = [beat["phase"] for beat in cycle["beats"] if beat["carrier_id"] == carrier["carrier_id"]]
            self.assertEqual(carrier["verdict"], "can_start")
            for name in ("photo", "grasp", "insert", "retreat", "reset"):
                self.assertIn(name, phases)
        self.assertLess(
            max(beat["t_s"] for beat in cycle["beats"] if beat["carrier_id"] == cycle["carriers"][0]["carrier_id"] and beat["phase"] == "reset"),
            cycle["second_photo_s"],
        )
        self.assertAlmostEqual(cycle["photoeye"]["triggers_s"][-1], 11 * PITCH_M / 0.25, places=2)

        crowded = event()
        crowded["phases"] = {
            "grasp": {"duration_s": 0.6, "source": "config_estimate"},
            "transfer": {"duration_s": 0.4, "source": "config_estimate"},
            "sync_align": {"duration_s": 0.3, "source": "config_estimate"},
            "insert": {"duration_s": 1.0, "source": "config_estimate"},
            "release": {"duration_s": 0.3, "source": "config_estimate"},
            "retreat": {"duration_s": 0.4, "source": "config_estimate"},
            "reset": {"duration_s": 20.0, "source": "config_estimate"},
        }
        busy = analyze_cycle(crowded, SCHEMATIC)
        self.assertGreater(busy["arm_free_before_second_s"], 0.0)
        self.assertEqual(busy["carriers"][1]["verdict"], "window_missed")
        self.assertEqual(busy["carriers"][1]["limiting_reason"], "arm_occupied")
