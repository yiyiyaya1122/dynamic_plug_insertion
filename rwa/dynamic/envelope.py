"""Reachable intervals along the station line for one tool orientation.

Samples are fixed-orientation IK solutions. A contiguous run is an interval. This is not a
collision check. Neighbouring solutions are treated as one chain only when the joint step
stays inside the configured limit. Missing velocity limits stay unverified.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from rwa.model import pose
from rwa.speed import screen_speed


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "results" / "rwa" / "dynamic-cache"


def _intervals(samples, step):
    runs = []
    start = None
    previous = None
    for sample in samples:
        if sample["ok"]:
            if start is None:
                start = sample["y_m"]
            previous = sample["y_m"]
        elif start is not None:
            runs.append([round(start - step / 2, 6), round(previous + step / 2, 6)])
            start = None
    if start is not None:
        runs.append([round(start - step / 2, 6), round(previous + step / 2, 6)])
    return runs


def _intersect(groups):
    if not groups:
        return []
    current = groups[0]
    for other in groups[1:]:
        merged = []
        for left in current:
            for right in other:
                start, end = max(left[0], right[0]), min(left[1], right[1])
                if end - start > 1e-9:
                    merged.append([round(start, 6), round(end, 6)])
        current = merged
    return current


def sample_pose_line(model, xyz, quaternion, y_values, seed, line_speed_m_s):
    """Slide one base-frame pose along Y. xyz[1] is the offset from the carrier reference."""
    samples = []
    current = None if seed is None else np.asarray(seed, dtype=float)
    limits = np.asarray(model.velocity_limits, dtype=float)
    speed_known = bool(np.all(np.isfinite(limits) & (limits > 0)))
    for y in y_values:
        target = pose([xyz[0], float(y) + xyz[1], xyz[2]], quaternion)
        seed_q = current if current is not None else (model.limits[:, 0] + model.limits[:, 1]) / 2
        row = model.inverse_kinematics(target, seed_q, max_nfev=80)
        ok = row["status"] == "pose_found"
        speed = None
        if ok:
            current = np.asarray(row["q"], dtype=float)
            if speed_known and line_speed_m_s:
                screened = screen_speed(model, current, direction=[0, 1, 0])
                speed = screened.get("max_speed_m_s")
                if screened["status"] != "optimal" or speed + 1e-6 < abs(float(line_speed_m_s)):
                    ok = False
                    row = dict(row, status="below_line_speed", max_speed_m_s=speed)
        samples.append({
            "y_m": round(float(y), 6),
            "ok": bool(ok),
            "status": row["status"],
            "q": [round(float(value), 6) for value in row["q"]] if ok else None,
            "max_speed_m_s": None if speed is None else round(float(speed), 6),
        })
    return samples, "available_in_model" if speed_known else "unavailable"


def build_envelope(model, metadata, scene, line_speed_m_s=0.0) -> dict:
    quaternion = scene["quaternion_xyzw"]
    start, stop = scene["sample_y_m"]
    step = float(scene.get("sample_step_m", 0.05))
    if step <= 0 or stop <= start:
        raise ValueError("sample_y_m must be an increasing range and sample_step_m must be positive")
    y_values = np.arange(start, stop + step * 0.5, step)
    mount = np.asarray(scene.get("mount_xyz_m", [0, 0, 0]), dtype=float)
    seed = scene.get("nominal_q")
    grasp_xyz = np.asarray(scene["grasp_xyz_m"], dtype=float) - mount
    insert_poses = scene.get("insert_poses_m") or {"insert": scene["insert_xyz_m"]}
    insert_xyz = [np.asarray(value, dtype=float) - mount for value in insert_poses.values()]
    pose_samples = {"grasp": [], "insert": []}
    speed_status = "unavailable"
    samples, speed_status = sample_pose_line(model, grasp_xyz, quaternion, y_values, seed, line_speed_m_s)
    pose_samples["grasp"] = samples
    found = next((item["q"] for item in samples if item["q"]), seed)
    for xyz in insert_xyz:
        samples, speed_status = sample_pose_line(model, xyz, quaternion, y_values, found, line_speed_m_s)
        pose_samples["insert"].append(samples)
        nxt = next((item["q"] for item in samples if item["q"]), None)
        if nxt is not None:
            found = nxt
    insert_intervals = _intersect([_intervals(item, step) for item in pose_samples["insert"]])
    return {
        "schema": 1,
        "robot": metadata["robot"],
        "model_sha256": metadata["model_sha256"],
        "mount_xyz_m": [float(value) for value in mount],
        "tool_xyz_m": metadata["tool_xyz_m"],
        "sample_step_m": step,
        "continuity_rad": float(scene.get("continuity_rad", 0.75)),
        "line_speed_m_s": line_speed_m_s,
        "grasp_intervals_m": _intervals(pose_samples["grasp"], step),
        "insert_intervals_m": insert_intervals,
        "samples": pose_samples,
        "checks": {
            "collision": "unverified",
            "cable_length": "unverified" if scene.get("cable_length_m") in (None, "") else "configured",
            "velocity_limits": speed_status,
            "continuous_ik": "sampled_fixed_orientation",
        },
    }


def cache_identity(metadata, scene, line_speed_m_s) -> str:
    payload = {
        "robot": metadata["robot"],
        "model_sha256": metadata["model_sha256"],
        "mount_xyz_m": scene.get("mount_xyz_m", [0, 0, 0]),
        "tool_xyz_m": metadata["tool_xyz_m"],
        "tool_quaternion_xyzw": metadata.get("tool_quaternion_xyzw", [0, 0, 0, 1]),
        "quaternion_xyzw": scene["quaternion_xyzw"],
        "grasp_xyz_m": scene["grasp_xyz_m"],
        "insert_poses_m": scene.get("insert_poses_m"),
        "sample_y_m": scene["sample_y_m"],
        "sample_step_m": scene.get("sample_step_m", 0.05),
        "line_speed_m_s": line_speed_m_s,
        "nominal_q": scene.get("nominal_q"),
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def load_cached_envelope(model, metadata, scene, line_speed_m_s=0.0) -> dict:
    key = cache_identity(metadata, scene, line_speed_m_s)
    path = CACHE / f"{key}.json"
    if path.is_file():
        cached = json.loads(path.read_text())
        if cached.get("model_sha256") == metadata["model_sha256"]:
            cached["cache"] = "hit"
            return cached
    envelope = build_envelope(model, metadata, scene, line_speed_m_s)
    envelope["cache"] = "miss"
    envelope["cache_key"] = key
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(envelope))
    except OSError:
        envelope["cache"] = "uncached"
    return envelope


def range_is_continuous(samples, y0, y1, limit_rad) -> bool:
    lo, hi = min(y0, y1), max(y0, y1)
    chosen = [item for item in samples if lo - 1e-9 <= item["y_m"] <= hi + 1e-9]
    if not chosen or any(not item["ok"] for item in chosen):
        return False
    peak = 0.0
    for before, after in zip(chosen, chosen[1:]):
        if before["q"] is None or after["q"] is None:
            return False
        peak = max(peak, float(np.max(np.abs(np.asarray(after["q"]) - np.asarray(before["q"])))))
    return peak <= limit_rad
