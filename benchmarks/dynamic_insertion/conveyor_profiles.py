"""Verify the three-blade task as the production line changes speed or stops."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from tasks.dynamic_insertion.config import ROOT
from tasks.dynamic_insertion.runner import run_scenario


CASES = (
    ("variable", "variable", 1.4, "success", None),
    ("stop_restart", "stop_restart", 1.4, "success", None),
    ("emergency_sync", "emergency_stop", .05, "failed", "synchronize"),
    ("emergency_approach", "emergency_stop", .5, "failed", "align_approach"),
    ("emergency_contact", "emergency_stop", 3.08, "failed", "compliant_insert"),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["station", "insertion_bench"], default="insertion_bench")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or ROOT / "results/dynamic_insertion" / f"{stamp}-conveyor"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    for case, profile, event, expected, expected_phase in CASES:
        run = run_scenario("scenarios/dynamic_insertion/moving_insert.yaml", output / case,
                           scene=args.scene, conveyor_profile=profile, event_at=event)
        metrics = run["metrics"]
        with np.load(output / case / "streams.npz") as signals:
            t = signals["time_s"]
            before = max(0, int(np.searchsorted(t, event)) - 1)
            phase = str(signals["phase"][before])
            actual_speed = signals["conveyor_joint_velocity_actual_m_s"]
            force_y = np.abs(signals["wrench_world_at_force_sensor_n"][:, 1])
            command_x = signals["command_linear_m_s"][:, 0]
            speed_reference = signals["conveyor_velocity_command_m_s"]
            result = metrics["outcome"] == expected and metrics["withdrawal_completed"]
            if expected_phase:
                result &= phase == expected_phase and metrics["reason"] == "conveyor_emergency_stop"
                result &= bool(np.all(command_x[t >= event] <= 0) and abs(actual_speed[-1]) <= .0005)
                if case == "emergency_contact":
                    just_before = (t >= event-.1) & (t < event)
                    result &= bool(np.any(signals["compressive_axial_force_n"][just_before] > .3))
            report[case] = {
                "passed": bool(result),
                "event_s": event,
                "phase_before_event": phase,
                "line_speed_range_m_s": [float(actual_speed.min()), float(actual_speed.max())],
                "reference_speed_range_m_s": [float(speed_reference.min()), float(speed_reference.max())],
                "final_line_speed_m_s": float(actual_speed[-1]),
                "peak_y_force_after_event_n": float(force_y[t >= event].max()),
                **metrics,
            }
            print(case, phase, metrics["outcome"], metrics["reason"], "PASS" if result else "FAIL", flush=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(output / "report.json")
    return 0 if all(case["passed"] for case in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
