"""Run the shared velocity pipeline on a recorded RGB-D sequence.

The recording supplies images, depth, intrinsics, the hand-eye transform, and the
flange pose at each image acquisition time. No motion command is sent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from algorithms.vision.socket_track import SocketVelocityPipeline
from interfaces.vision import CameraModel


def run_recording(recording: Path, camera: CameraModel, feature: dict, estimator: dict, axis) -> list[dict]:
    store = np.load(recording)
    pipeline = SocketVelocityPipeline(camera, feature, estimator, axis)
    rows = []
    for index, stamp in enumerate(np.asarray(store["capture_time_s"], dtype=float)):
        estimate = pipeline.update(
            store["rgb"][index],
            store["depth_m"][index],
            float(stamp),
            float(store["available_time_s"][index]),
            store["parent_position_m"][index],
            store["parent_quaternion_xyzw"][index],
        )
        rows.append({key: estimate[key] for key in (
            "valid", "reason", "velocity_m_s", "position_m", "age_s", "latency_s", "capture_time_s", "feature_reason",
        )})
    return rows


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--camera-json", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    spec = json.loads(args.camera_json.read_text())
    camera = CameraModel(**{**spec["camera"], "xyz_m": np.array(spec["camera"]["xyz_m"]), "quaternion_xyzw": np.array(spec["camera"]["quaternion_xyzw"])})
    rows = run_recording(args.recording, camera, spec["feature"], spec["estimator"], spec["axis"])
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))
    valid = [row for row in rows if row["valid"]]
    print(f"backend: replay  frames: {len(rows)}  valid: {len(valid)}")
    if valid:
        print(f"last velocity {valid[-1]['velocity_m_s']:.4f} m/s")
    return rows


if __name__ == "__main__":
    main()
