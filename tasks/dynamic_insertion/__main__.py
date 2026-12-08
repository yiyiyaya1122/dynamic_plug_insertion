"""Run one MuJoCo dynamic-insertion scenario. backend=mujoco."""

import argparse
from pathlib import Path

from tasks.dynamic_insertion.config import FORCE_SENSOR_MODES
from tasks.dynamic_insertion.runner import run_comparison, run_repeats, run_scenario

DEMOS = {
    "follow": "scenarios/dynamic_insertion/follow.yaml",
    "static": "scenarios/dynamic_insertion/static_insert.yaml",
    "moving": "scenarios/dynamic_insertion/moving_insert.yaml",
    "fast-moving": "scenarios/dynamic_insertion/fast_moving.yaml",
    "compare": "scenarios/dynamic_insertion/compare.yaml",
    "rim-failure": "scenarios/dynamic_insertion/rim_failure.yaml",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=sorted(DEMOS))
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--controller", choices=["pid", "pid_velocity_feedforward"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--scene", choices=["insertion_bench", "station"], help="MuJoCo scene. Default is the scenario value, normally insertion_bench.")
    parser.add_argument("--observation-source", choices=["encoder", "vision_shadow", "vision"])
    parser.add_argument("--camera-id", default=None)
    parser.add_argument("--force-sensor-mode", choices=sorted(FORCE_SENSOR_MODES))
    parser.add_argument("--feature-method", choices=["holes_s3", "holes_geometry", "panel_patch"])
    parser.add_argument("--strict-model", action="store_true", help="Require a detected S3 socket ROI")
    parser.add_argument("--show-camera", action="store_true", help="Display live RGB and metric depth for a vision run")
    parser.add_argument("--conveyor-profile", choices=[
        "static", "constant_velocity", "variable", "stop_restart", "emergency_stop",
    ])
    parser.add_argument("--event-at", type=float, help="Conveyor profile trigger time in simulation seconds")
    parser.add_argument("--rwa-overlay", action="store_true", help="Overlay RWA fixed-pose reachability in the native viewer")
    args = parser.parse_args(argv)
    if args.rwa_overlay and not args.show_camera:
        parser.error("--rwa-overlay requires --show-camera")
    if (args.demo == "compare" or args.repeats > 1) and (args.conveyor_profile or args.event_at is not None):
        parser.error("Set the conveyor profile in the scenario for comparison or repeats")
    if (args.demo == "compare" or args.repeats > 1) and (args.feature_method or args.strict_model or args.show_camera):
        parser.error("Use a configured scenario for repeats or comparison")
    if (args.demo == "compare" or args.repeats > 1) and args.force_sensor_mode:
        parser.error("Set the force sensor mode in the scenario for comparison or repeats")
    if args.demo is None and args.scenario is None:
        parser.error("Choose --demo or --scenario")
    path = DEMOS[args.demo] if args.demo else args.scenario
    if args.demo == "compare" and args.repeats == 1 and args.controller is None:
        summary = run_comparison(path, args.output, scene=args.scene)
        for name, payload in summary["controllers"].items():
            metrics = payload["metrics"]
            print(
                f"{name}: {metrics['outcome']} ({metrics['reason']}), "
                f"conveyor RMSE {metrics['conveyor_position_rmse_m'] * 1000:.2f} mm, "
                f"velocity RMSE {metrics['relative_velocity_rmse_m_s'] * 1000:.2f} mm/s, "
                f"peak depth {metrics['peak_effective_insertion_depth_m'] * 1000:.2f} mm, "
                f"peak axial {metrics['peak_compressive_axial_force_n']:.2f} N, "
                f"peak lateral {metrics['peak_lateral_force_n']:.2f} N"
            )
        print(summary["controllers"][next(iter(summary["controllers"]))]["output"].rsplit("/", 1)[0])
        return
    if args.repeats > 1:
        summary = run_repeats(path, args.repeats, args.output, args.controller, scene=args.scene)
        print(
            f"successes {summary['successes']}/{summary['repeats']} "
            f"({summary['success_rate']:.2f}) — separate from single-run metrics"
        )
        return
    result = run_scenario(
        path, args.output, args.seed, args.controller, scene=args.scene,
        observation_source=args.observation_source, camera_id=args.camera_id,
        feature_method=args.feature_method, strict_model=args.strict_model, show_camera=args.show_camera,
        conveyor_profile=args.conveyor_profile, event_at=args.event_at, rwa_overlay=args.rwa_overlay,
        force_sensor_mode=args.force_sensor_mode,
    )
    metrics = result["metrics"]
    print(
        f"backend: {metrics['backend']}  execution: {metrics['execution']}  scene: {metrics['scene']}\n"
        f"{metrics['outcome']} ({metrics['reason']})\n"
        f"conveyor-axis position RMSE {metrics['conveyor_position_rmse_m'] * 1000:.2f} mm "
        f"over {metrics['tracking_window_s'][0]:.2f}–{metrics['tracking_window_s'][1]:.2f} s, world Y\n"
        f"relative velocity RMSE {metrics['relative_velocity_rmse_m_s'] * 1000:.2f} mm/s, world Y\n"
        f"final tip depth {metrics['final_tip_depth_m'] * 1000:.2f} mm, "
        f"full-diameter depth {metrics['final_full_diameter_depth_m'] * 1000:.2f} mm, "
        f"peak effective depth {metrics['peak_effective_insertion_depth_m'] * 1000:.2f} mm\n"
        f"withdrawal completed: {metrics['withdrawal_completed']}\n"
        f"final radial error {metrics['final_radial_error_m'] * 1000:.2f} mm\n"
        f"peak compressive axial force {metrics['peak_compressive_axial_force_n']:.2f} N, "
        f"peak lateral force {metrics['peak_lateral_force_n']:.2f} N "
        f"over {metrics['force_window_s'][0]:.2f}–{metrics['force_window_s'][1]:.2f} s, world frame\n"
        f"{result['output']}"
    )


if __name__ == "__main__":
    main()
