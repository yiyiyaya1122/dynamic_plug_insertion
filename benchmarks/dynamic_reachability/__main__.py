"""Print the acceptance figures for the dynamic work window.

The 950 mm case is arithmetic on the shared conveyor model. Insertion durations cite the
recorded station MuJoCo run; release and retreat cite the task policy because that success
trace ends before the gripper opens.
"""

import json
from pathlib import Path

from rwa.dynamic.analyze import analyze_request, load_scene
from rwa.dynamic.task import phases_from_excerpt


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    scene = load_scene("rwa/examples/schematic_window.yaml")
    entered = {
        "source": "simulated",
        "event": {"event_id": "schematic-entry", "trigger_time_s": 0.0, "carrier_id": "washer-1"},
        "lower": {"encoder_m": 0.0, "photo_to_reference_m": 0.0, "motion": {"mode": "constant_velocity", "speed_m_s": 0.25}},
        "upper": {"carrier_id": "socket-1", "socket_type": "cn3", "motion": {"mode": "constant_velocity", "speed_m_s": 0.25}},
        "pairing": {"mode": "phase_offset", "phase_offset_m": 0.0},
        "horizon_s": 12,
    }
    fresh = analyze_request(entered, scene)
    entered["event"] = {"event_id": "schematic-300", "trigger_time_s": 0.0, "carrier_id": "washer-300"}
    entered["lower"]["encoder_m"] = 0.30
    late = analyze_request(entered, scene)
    excerpt = json.loads((ROOT / "benchmarks/dynamic_reachability/station_moving_phases.json").read_text())
    phases = {row["name"]: row["duration_s"] for row in phases_from_excerpt(excerpt)}
    print("950 mm at 250 mm/s, task 3.0 s")
    print(f"  transit {fresh['lower']['zone_transit_s']} s  margin {fresh['start_margin_s']} s  retreat {fresh['predicted_retreat_s']} s")
    print(f"  entered 300 mm: remaining {late['lower']['remaining_transit_s']} s  verdict {late['verdict_label']}")
    print("MuJoCo station moving trace")
    print(f"  sync+approach {phases['sync_align']} s  insert+hold {phases['insert']} s")
    print(f"  release {phases['release']} s ({excerpt['phases']['release']['source']})")
    print(f"  retreat {phases['retreat']} s ({excerpt['phases']['retreat']['source']})")


if __name__ == "__main__":
    main()
