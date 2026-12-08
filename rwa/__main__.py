"""Command line interface for the offline Robot Workspace Analyzer."""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .registry import load_robot, names
from .task import analyze_poses
from .workspace import load_result, sample_workspace, save_result


def main() -> None:
    parser = argparse.ArgumentParser(prog="rwa", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def group(name, actions):
        sub = commands.add_parser(name).add_subparsers(dest="action", required=True)
        return [sub.add_parser(action) for action in actions]

    _, inspect, validate, import_ = group(
        "robot", ["list", "inspect", "validate", "import"]
    )
    validation_target = validate.add_mutually_exclusive_group(required=True)
    validation_target.add_argument("--robot", choices=names())
    validation_target.add_argument("--all", action="store_true")
    import_.add_argument("--id", required=True)
    import_.add_argument("--urdf", type=Path, required=True)
    import_.add_argument("--base", required=True)
    import_.add_argument("--flange", required=True)
    import_.add_argument("--tcp-xyz-m", nargs=3, type=float, required=True)
    import_.add_argument("--tcp-quaternion-xyzw", nargs=4, type=float, required=True)
    import_.add_argument("--mesh-dir", type=Path)
    import_.add_argument("--manufacturer", default="unknown")
    import_.add_argument("--model-name")
    import_.add_argument("--source", default="user_supplied")
    import_.add_argument("--license", default="unknown")
    (generate,) = group("workspace", ["generate"])
    (task,) = group("task", ["analyze"])
    for command in (inspect, generate, task):
        command.add_argument("--robot", required=True, choices=names())
    generate.add_argument("--samples", type=int, default=100000)
    generate.add_argument("--method", choices=["random", "halton"], default="halton")
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument(
        "--resolution", type=float, default=0.025, help="Voxel width in meters"
    )
    generate.add_argument("--workers", type=int, default=1)
    generate.add_argument("--output", type=Path, help="New result directory")
    task.add_argument("--task", type=Path, required=True)
    task.add_argument("--output", type=Path, help="New JSON report file")
    comparison = commands.add_parser("compare", help="Compare sampled TCP workspaces")
    comparison.add_argument("--robots", nargs="+", choices=names(), required=True)
    comparison.add_argument(
        "--config", type=Path, required=True, help="Shared tool and optional placements"
    )
    comparison.add_argument(
        "--task", type=Path, help="Fixed-pose task in the comparison world frame"
    )
    comparison.add_argument("--output", type=Path, required=True)
    comparison.add_argument("--samples", type=int, default=100000)
    comparison.add_argument("--method", choices=["random", "halton"], default="halton")
    comparison.add_argument("--seed", type=int, default=7)
    comparison.add_argument("--resolution", type=float, default=0.025)
    comparison.add_argument("--workers", type=int, default=1)
    comparison.add_argument(
        "--slice-xyz-m", nargs=3, type=float, default=[0.595, 0, 0.48]
    )
    station = commands.add_parser("station", help="Export a WebGL station overlay")
    station.add_argument("--task", type=Path, required=True)
    station.add_argument("--output", type=Path, required=True)
    slice_ = commands.add_parser("slice")
    slice_.add_argument("--axis", choices="xyz", default="z")
    slice_.add_argument("--at", type=float, required=True)
    slice_.add_argument("--output", type=Path, required=True)
    for command in (slice_, station, commands.add_parser("report")):
        command.add_argument("--result", type=Path, required=True)

    dynamic = commands.add_parser("dynamic", help="Dynamic reachability windows for one washer")
    dynamic_action = dynamic.add_subparsers(dest="action", required=True)
    dynamic_analyze = dynamic_action.add_parser("analyze")
    dynamic_analyze.add_argument("--scene", type=Path, required=True)
    dynamic_analyze.add_argument("--event", type=Path, required=True)
    dynamic_analyze.add_argument("--output", type=Path)
    dynamic_cycle = dynamic_action.add_parser("cycle", help="Two washers from photo through reset")
    dynamic_cycle.add_argument("--scene", type=Path, required=True)
    dynamic_cycle.add_argument("--event", type=Path, required=True)
    dynamic_cycle.add_argument("--output", type=Path)
    dynamic_serve = dynamic_action.add_parser("serve")
    dynamic_serve.add_argument("--scene", type=Path, default=Path("workcells/washer_line/dynamic_window.yaml"))
    dynamic_serve.add_argument("--bind", default="127.0.0.1")
    dynamic_serve.add_argument("--port", type=int, default=8781)
    speed = commands.add_parser(
        "speed", help="Screen instantaneous TCP speed in base axes"
    )
    speed.add_argument("--robot", required=True, choices=names())
    speed.add_argument("--q", nargs="+", type=float, required=True)
    speed_mode = speed.add_mutually_exclusive_group(required=True)
    speed_mode.add_argument("--direction", nargs=3, type=float)
    speed_mode.add_argument("--twist", nargs=6, type=float, help="vx vy vz wx wy wz")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.command == "dynamic" and args.action == "serve":
            from .dynamic.serve import serve

            serve(args.bind, args.port, args.scene)
            return
        if args.command == "dynamic" and args.action == "cycle":
            from .dynamic.analyze import load_scene
            from .dynamic.cycle import analyze_cycle

            report = analyze_cycle(json.loads(args.event.read_text()), load_scene(args.scene))
            text = json.dumps(report, indent=2, ensure_ascii=False)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text + "\n")
            else:
                print(text)
            return
        if args.command == "dynamic":
            from .dynamic.analyze import run_cli

            run_cli(args.scene, args.event, args.output)
            return
        if args.command == "robot" and args.action == "list":
            print("\n".join(names()))
            return
        if args.command == "robot" and args.action == "validate":
            from .validation import validate_robot

            reports = [
                validate_robot(name) for name in (names() if args.all else [args.robot])
            ]
            print(
                json.dumps(
                    reports if args.all else reports[0], indent=2, allow_nan=False
                )
            )
            if any(report["status"] != "model_checks_passed" for report in reports):
                parser.exit(1)
            return
        if args.command == "robot" and args.action == "import":
            from .validation import import_urdf

            report = import_urdf(
                args.id,
                args.urdf,
                args.base,
                args.flange,
                args.tcp_xyz_m,
                args.tcp_quaternion_xyzw,
                args.mesh_dir,
                args.manufacturer,
                args.model_name,
                args.source,
                args.license,
            )
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        if args.command == "compare":
            from .compare import compare

            compare(
                args.robots,
                yaml.safe_load(args.config.read_text()),
                yaml.safe_load(args.task.read_text()) if args.task else None,
                args.output,
                samples=args.samples,
                method=args.method,
                seed=args.seed,
                resolution=args.resolution,
                workers=args.workers,
                slice_coordinates=args.slice_xyz_m,
            )
            logging.info("Saved comparison: %s", args.output)
            return
        if hasattr(args, "robot"):
            model, metadata = load_robot(args.robot)
            if args.command == "speed":
                from .speed import screen_speed

                result = screen_speed(
                    model, args.q, direction=args.direction, twist=args.twist
                )
                print(
                    json.dumps(
                        dict(model=metadata, **result), indent=2, allow_nan=False
                    )
                )
                return
            if args.command == "workspace":
                sampling_start = time.perf_counter()
                data = sample_workspace(
                    model,
                    args.samples,
                    args.method,
                    args.seed,
                    args.resolution,
                    args.workers,
                )
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                directory = (
                    args.output or Path("results/rwa") / f"{args.robot}-{timestamp}"
                )
                save_result(
                    directory,
                    data,
                    dict(
                        metadata,
                        samples=args.samples,
                        method=args.method,
                        seed=args.seed,
                        resolution_m=args.resolution,
                        workers=args.workers,
                        sampling_time_s=time.perf_counter() - sampling_start,
                    ),
                )
                logging.info(
                    "Saved %s samples in %s voxels: %s",
                    args.samples,
                    len(data["voxels"]),
                    directory,
                )
                return
            if args.command == "task":
                config = yaml.safe_load(args.task.read_text())
                report = dict(
                    robot=metadata, config=config, **analyze_poses(model, config)
                )
                if args.output:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    with args.output.open("x") as stream:
                        json.dump(report, stream, indent=2, allow_nan=False)
                        stream.write("\n")
                    logging.info("Saved pose screening report: %s", args.output)
                    return
                metadata = report
            print(json.dumps(metadata, indent=2, allow_nan=False))
            return
        data, metadata = load_result(args.result)
        if args.command == "station":
            from .station import station_overlay

            overlay = station_overlay(
                data, metadata, yaml.safe_load(args.task.read_text())
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                json.dump(overlay, stream, separators=(",", ":"), allow_nan=False)
            logging.info("Saved station overlay: %s", args.output)
        elif args.command == "slice":
            if not np.isfinite(args.at):
                raise ValueError("Slice coordinate must be finite")
            from .view import slice_png

            slice_png(data, metadata, args.axis, args.at, args.output)
        else:
            print(json.dumps(metadata, indent=2))
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        ET.ParseError,
        yaml.YAMLError,
        ImportError,
    ) as exc:
        parser.exit(2, f"rwa: {exc}\n")


if __name__ == "__main__":
    main()
