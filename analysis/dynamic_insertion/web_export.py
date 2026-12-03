"""Export one MuJoCo run as a lightweight frame file for the existing station page.

Link matrices are rebuilt from the recorded joint vector. Socket position, depth,
force, and task state are copied from the run record.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from simulation.kinematic import rizon_replay
from tasks.dynamic_insertion.config import ROOT


def _lateral(force, axis) -> float:
    force = np.asarray(force, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axial = float(np.dot(force, axis))
    return float(np.linalg.norm(force - axial * axis))


def _nearest(times, stamp):
    return int(np.argmin(np.abs(np.asarray(times, dtype=float) - stamp)))


def source_identity(run_dir: Path) -> dict:
    """Stable id from the run path so same-named task folders do not collide."""
    resolved = run_dir.resolve()
    base = (ROOT / "results/dynamic_insertion").resolve()
    try:
        relative = resolved.relative_to(base)
        source_run = str(resolved.relative_to(ROOT.resolve()))
        export_id = "__".join(relative.parts)
        batch = relative.parts[0] if len(relative.parts) > 1 else ""
    except ValueError:
        source_run = str(resolved)
        export_id = source_run.replace(os.sep, "__")
        batch = ""
    return {"export_id": export_id, "source_run": source_run, "batch": batch}


def export_run(run_dir, dest_root=None, catalog_name="catalog.json") -> dict:
    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    identity = source_identity(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    config = json.loads((run_dir / "config.json").read_text())
    insertion_axis = [float(value) for value in config["insertion_axis_world"]]
    streams = np.load(run_dir / "streams.npz")
    times = np.asarray(streams["time_s"], dtype=float)
    transitions = json.loads((run_dir / "transitions.json").read_text())
    stamps = {float(times[0]), float(times[-1])}
    stamps.update(float(stamp) for stamp in np.arange(times[0], times[-1] + 1e-9, 0.04))
    stamps.update(float(item["time_s"]) for item in transitions)
    indices = [_nearest(times, stamp) for stamp in sorted(stamps)]
    frames = []
    for index in indices:
        q = np.asarray(streams["arm_q_rad"][index], dtype=float)
        links, _, _ = rizon_replay.forward(q)
        socket = np.asarray(streams["socket_position_m"][index], dtype=float)
        tcp = np.asarray(streams["tcp_position_m"][index], dtype=float)
        frames.append({
            "t": float(times[index]),
            "links": np.asarray(links).round(7).tolist(),
            "tcp": tcp.round(7).tolist(),
            "hole": socket.round(7).tolist(),
            "carrier_y": float(socket[1]),
            "socket_rail_y": float(socket[1]),
            "washer_top_z": float(config["panel_z_m"] - 0.24),
            "angle": 0.0,
            "roll_error_deg": 0.0,
            "active": True,
            "visible": True,
            "backend": "mujoco",
            "execution": "playback",
            "insertion_axis": insertion_axis,
            "task_state": str(streams["state"][index]),
            "effective_depth_m": float(streams["effective_insertion_depth_m"][index]),
            "tip_depth_m": float(streams["tip_depth_m"][index]),
            "force_n": float(streams["compressive_axial_force_n"][index]),
            "lateral_force_n": _lateral(streams["wrench_world_at_force_sensor_n"][index][:3], config["insertion_axis_world"]),
            "arm_q_rad": q.round(7).tolist(),
        })
    payload = {
        "backend": "mujoco",
        "execution": "playback",
        "source_execution": metadata.get("execution", "mujoco_task"),
        "scene": metadata.get("scene", config.get("scene")),
        "export_id": identity["export_id"],
        "source_run": identity["source_run"],
        "run_id": metadata["run_id"],
        "task": config["name"],
        "insertion_axis": insertion_axis,
        "outcome": metadata["outcome"],
        "reason": metadata["reason"],
        "config_source": config["sources"]["scenario"],
        "panel_swing": "visual_only",
        "physical_contact": metadata.get("physical_contact", []),
        "display_only": metadata.get("display_only", []),
        "note": "Playback seeks this file. It does not step the controller.",
        "frames": frames,
    }
    dest_root = Path(dest_root) if dest_root else ROOT / "robot_web/runs"
    dest_root.mkdir(parents=True, exist_ok=True)
    filename = f"{identity['export_id']}.json"
    (dest_root / filename).write_text(json.dumps(payload, separators=(",", ":")))
    catalog_path = dest_root / catalog_name
    catalog = {"runs": []}
    if catalog_path.exists():
        catalog = json.loads(catalog_path.read_text())
    entry = {
        "export_id": identity["export_id"],
        "source_run": identity["source_run"],
        "batch": identity["batch"],
        "run_id": metadata["run_id"],
        "scene": payload["scene"],
        "task": config["name"],
        "outcome": metadata["outcome"],
        "reason": metadata["reason"],
        "file": filename,
        "backend": "mujoco",
        "label": " · ".join(
            part for part in (identity["batch"], payload["scene"], config["name"], metadata["outcome"]) if part
        ),
    }
    catalog["runs"] = [
        item for item in catalog.get("runs", [])
        if item.get("source_run") and item.get("source_run") != entry["source_run"]
    ]
    catalog["runs"].append(entry)
    catalog["runs"].sort(key=lambda item: item.get("export_id", ""))
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n")
    streams.close()
    return {
        "export_id": identity["export_id"],
        "source_run": identity["source_run"],
        "file": str(dest_root / filename),
        "catalog": str(catalog_path),
        "frames": len(frames),
    }


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args(argv)
    exported = export_run(args.run, args.dest)
    print(f"backend: playback  frames: {exported['frames']}\n{exported['file']}")


if __name__ == "__main__":
    main()
