"""Build an overlay for the existing washer-line WebGL page."""

import numpy as np

from .registry import load_robot
from .task import analyze_poses


def station_overlay(data: dict, metadata: dict, task: dict) -> dict:
    if metadata.get("coordinate_frame", "robot_base") != "robot_base":
        raise ValueError("The station overlay requires a robot-base workspace")
    name = metadata["robot"]
    model, current = load_robot(name)
    for field in (
        "model_sha256",
        "base",
        "flange",
        "tool_xyz_m",
        "joint_names",
        "position_limits",
    ):
        if metadata.get(field) != current.get(field):
            raise ValueError(
                f"Workspace does not match the current station robot: {field}"
            )
    if (
        metadata.get("tool_quaternion_xyzw", [0, 0, 0, 1]) != [0, 0, 0, 1]
        or current.get("tool_quaternion_xyzw", [0, 0, 0, 1]) != [0, 0, 0, 1]
        or current["tool_xyz_m"] != [0, 0, 0.12]
    ):
        raise ValueError("The station mesh expects a 120 mm tool along flange +Z")
    report = analyze_poses(model, task)
    for row in report["poses"]:
        if row["status"] != "pose_found":
            row["links"] = None
            continue
        frames = model.link_frames(row["q"])
        # Existing station assets use slot 7 for every flange, including Aubo's link 6.
        if len(frames) == 7 and name == "aubo_is7(FT)":
            frames.append(frames[-1])
        if len(frames) != 8:
            raise ValueError(f"Unexpected station link layout for {name}")
        row["links"] = np.asarray(frames).round(8).tolist()
    # Render at most 30k voxel centres, evenly selected from the sorted sparse grid.
    voxels = data["voxels"]
    indices = np.linspace(
        0, len(voxels), min(len(voxels), 30_000), endpoint=False, dtype=int
    )
    centers = ((voxels[indices] + 0.5) * metadata["resolution_m"]).round(6)
    return dict(
        schema=1,
        robot=name,
        points_m=centers.tolist(),
        occupied_voxels=len(voxels),
        resolution_m=metadata["resolution_m"],
        **report,
    )
