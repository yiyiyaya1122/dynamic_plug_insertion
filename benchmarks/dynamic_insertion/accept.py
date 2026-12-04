"""Compare insertion_bench and station on the same MuJoCo task.

Each run must match its own expected outcome. The two scenes must also agree.
Tolerance is declared before the runs. Extra station geometry is display-only,
so the physical socket trajectory and contact metrics are expected to agree
within a 0.05 mm / 0.05 N band. That band is larger than one 1 ms integration
step at the 12 mm/s conveyor speed (0.012 mm) and smaller than the 1 mm
alignment gate.
"""

from pathlib import Path

import numpy as np

from analysis.dynamic_insertion.web_export import export_run
from tasks.dynamic_insertion.config import ROOT
from tasks.dynamic_insertion.runner import run_scenario

DEMOS = {
    "follow": "scenarios/dynamic_insertion/follow.yaml",
    "moving": "scenarios/dynamic_insertion/moving_insert.yaml",
    "rim-failure": "scenarios/dynamic_insertion/rim_failure.yaml",
}
SCENES = ("insertion_bench", "station")
EXPECTED = {
    "follow": ("tracking_completed", "follow_only"),
    "moving": ("success", "depth_radial_and_hold"),
    "rim-failure": ("failed", "blocked_on_socket_face"),
}
TOLERANCE = {
    "conveyor_position_rmse_m": 5e-5,
    "final_effective_insertion_depth_m": 5e-5,
    "peak_compressive_axial_force_n": 0.05,
    "peak_lateral_force_n": 0.05,
}
TRAJECTORY_TOLERANCE_M = 5e-5
TIME_TOLERANCE_S = 1e-6
BASIS = (
    "Both scenes use the same controller, seed, timestep, hole geometry, and TCP. "
    "The station adds mocap washers and panels with collision disabled. "
    "A difference above 0.05 mm or 0.05 N means the display bodies changed the physical step."
)
TRAJECTORY_BASIS = (
    "time_s and socket_position_m are compared sample by sample after requiring equal length. "
    "The maximum absolute socket-position deviation must stay within 0.05 mm, "
    "and the time axes within 1e-6 s. Matching summary metrics do not replace this check."
)


def _metrics_row(metrics):
    return {
        "outcome": metrics["outcome"],
        "reason": metrics["reason"],
        "conveyor_position_rmse_m": metrics["conveyor_position_rmse_m"],
        "final_effective_insertion_depth_m": metrics["final_effective_insertion_depth_m"],
        "peak_effective_insertion_depth_m": metrics.get("peak_effective_insertion_depth_m"),
        "withdrawal_completed": metrics.get("withdrawal_completed"),
        "peak_compressive_axial_force_n": metrics["peak_compressive_axial_force_n"],
        "peak_lateral_force_n": metrics["peak_lateral_force_n"],
    }


def _finite(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _plain(value):
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return "NaN" if np.isnan(value) else "Infinity"
    if isinstance(value, np.generic):
        return value.item()
    return value


def _finding(scene, task, field, expected, actual, deviation):
    return {
        "scene": scene,
        "task": task,
        "field": field,
        "expected": _plain(expected),
        "actual": _plain(actual),
        "deviation": _plain(deviation),
    }


def judge(runs, trajectories) -> list:
    """Return findings. An empty list is acceptance."""
    findings = []
    for scene in SCENES:
        for task, (outcome, reason) in EXPECTED.items():
            row = runs[scene][task]
            if row.get("outcome") != outcome or row.get("reason") != reason:
                findings.append(_finding(
                    scene, task, "outcome/reason", f"{outcome}/{reason}",
                    f"{row.get('outcome')}/{row.get('reason')}", "expected result mismatch",
                ))
            if task == "moving" and row.get("peak_effective_insertion_depth_m") is not None:
                if row["peak_effective_insertion_depth_m"] < .012 or not row.get("withdrawal_completed"):
                    findings.append(_finding(scene, task, "seating/withdrawal",
                                             "12 mm and withdrawn", str(row), "incomplete task"))
            for field in TOLERANCE:
                value = row.get(field)
                if not _finite(value):
                    findings.append(_finding(scene, task, field, "finite", value, "missing or non-finite"))
    for task, limit_fields in ((name, TOLERANCE) for name in EXPECTED):
        bench = runs["insertion_bench"][task]
        station = runs["station"][task]
        for field, limit in limit_fields.items():
            if not (_finite(bench.get(field)) and _finite(station.get(field))):
                continue
            delta = abs(float(bench[field]) - float(station[field]))
            if delta > limit:
                findings.append(_finding(
                    "insertion_bench-vs-station", task, field, limit, delta, delta - limit,
                ))
        time_a, socket_a = trajectories[("insertion_bench", task)]
        time_b, socket_b = trajectories[("station", task)]
        if time_a.shape != time_b.shape or socket_a.shape != socket_b.shape:
            findings.append(_finding(
                "insertion_bench-vs-station", task, "trajectory_length",
                list(time_a.shape), list(time_b.shape), "length mismatch",
            ))
            continue
        if not (np.isfinite(time_a).all() and np.isfinite(time_b).all() and np.isfinite(socket_a).all() and np.isfinite(socket_b).all()):
            findings.append(_finding(
                "insertion_bench-vs-station", task, "socket_position_m", "finite", "non-finite", "non-finite",
            ))
            continue
        time_delta = float(np.max(np.abs(time_a - time_b)))
        position_delta = float(np.max(np.abs(socket_a - socket_b)))
        if time_delta > TIME_TOLERANCE_S:
            findings.append(_finding(
                "insertion_bench-vs-station", task, "time_s", TIME_TOLERANCE_S, time_delta, time_delta - TIME_TOLERANCE_S,
            ))
        if position_delta > TRAJECTORY_TOLERANCE_M:
            findings.append(_finding(
                "insertion_bench-vs-station", task, "socket_position_m", TRAJECTORY_TOLERANCE_M,
                position_delta, position_delta - TRAJECTORY_TOLERANCE_M,
            ))
    return findings


def load_tree(root: Path):
    runs = {}
    trajectories = {}
    for scene in SCENES:
        runs[scene] = {}
        for task in EXPECTED:
            directory = root / scene / task
            metrics = __import__("json").loads((directory / "metrics.json").read_text())
            runs[scene][task] = _metrics_row(metrics)
            streams = np.load(directory / "streams.npz")
            trajectories[(scene, task)] = (
                np.asarray(streams["time_s"], dtype=float),
                np.asarray(streams["socket_position_m"], dtype=float),
            )
            streams.close()
    return runs, trajectories


def _trajectory(directory):
    streams = np.load(Path(directory) / "streams.npz")
    values = (
        np.asarray(streams["time_s"], dtype=float),
        np.asarray(streams["socket_position_m"], dtype=float),
    )
    streams.close()
    return values


def _report(runs, pairs, findings, exported):
    return {
        "backend": "mujoco",
        "execution": "mujoco_task",
        "expected": {task: {"outcome": outcome, "reason": reason} for task, (outcome, reason) in EXPECTED.items()},
        "tolerance": TOLERANCE,
        "trajectory_tolerance_m": TRAJECTORY_TOLERANCE_M,
        "time_tolerance_s": TIME_TOLERANCE_S,
        "basis": BASIS,
        "trajectory_basis": TRAJECTORY_BASIS,
        "runs": runs,
        "pairs": pairs,
        "findings": findings,
        "accepted": not findings,
        "web_export": exported,
        "contact": "three blades and three aperture walls/cavity stops",
        "display_only": "station washers, background panels, pads, rails, and floor",
        "panel_swing": "visual_only; the active panel is locked to the physical mouth",
    }


def _finish(report_path, findings):
    if findings:
        print(f"acceptance failed: {len(findings)} finding(s); report kept at {report_path}")
        for item in findings:
            print(
                f"  {item['scene']} {item['task']} {item['field']}: "
                f"expected {item['expected']} actual {item['actual']} deviation {item['deviation']}"
            )
        return 1
    print("acceptance passed")
    return 0


def judge_existing(root: Path):
    import json

    runs, trajectories = load_tree(root)
    findings = judge(runs, trajectories)
    pairs = {}
    for name in EXPECTED:
        task_findings = [item for item in findings if item["task"] == name]
        pairs[name] = {"within_tolerance": not task_findings, "findings": task_findings}
    report = _report(runs, pairs, findings, None)
    report_path = root / "judge_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return _finish(report_path, findings)


def main(argv=None):
    import argparse
    from datetime import datetime
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--from-results", type=Path, help="Judge an existing scene tree without simulating")
    args = parser.parse_args(argv)
    if args.from_results is not None:
        return judge_existing(args.from_results)
    print("backend: mujoco")
    print("declared tolerance:", TOLERANCE)
    print(BASIS, flush=True)
    print(TRAJECTORY_BASIS, flush=True)
    root = args.output or ROOT / "results/dynamic_insertion" / datetime.now().strftime("%Y%m%d-%H%M%S-%f-accept")
    root.mkdir(parents=True, exist_ok=False)
    runs = {}
    for scene in SCENES:
        runs[scene] = {}
        for name, path in DEMOS.items():
            result = run_scenario(path, root / scene / name, seed=7, scene=scene)
            runs[scene][name] = {
                "run_id": Path(result["output"]).name,
                "output": result["output"],
                **_metrics_row(result["metrics"]),
            }
            print(
                f"{scene} {name}: {runs[scene][name]['outcome']} ({runs[scene][name]['reason']}) "
                f"rmse {runs[scene][name]['conveyor_position_rmse_m'] * 1000:.3f} mm "
                f"depth {runs[scene][name]['final_effective_insertion_depth_m'] * 1000:.3f} mm",
                flush=True,
            )
    return _complete(root, runs)


def _complete(root, runs):
    import json

    pairs = {}
    trajectories = {}
    for name in DEMOS:
        trajectories[("insertion_bench", name)] = _trajectory(runs["insertion_bench"][name]["output"])
        trajectories[("station", name)] = _trajectory(runs["station"][name]["output"])
    findings = judge(runs, trajectories)
    for name in DEMOS:
        task_findings = [item for item in findings if item["task"] == name]
        pairs[name] = {"within_tolerance": not task_findings, "findings": task_findings}
    failure = runs["insertion_bench"]["rim-failure"]
    exported = export_run(failure["output"], ROOT / "robot_web/runs")
    report = _report(runs, pairs, findings, exported)
    report_path = root / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(report_path)
    return _finish(report_path, findings)


if __name__ == "__main__":
    raise SystemExit(main())
