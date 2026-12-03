"""Fixed-pose task screening; not continuous trajectory verification."""

import numpy as np

from .model import pose, vector

IK_BUDGET = 200


def analyze_poses(model, config: dict) -> dict:
    required = {"points_m", "quaternion_xyzw"}
    if (
        not isinstance(config, dict)
        or not required <= config.keys()
        or config.keys() - (required | {"seed_q", "name"})
    ):
        raise ValueError(
            "Task requires points_m and quaternion_xyzw; optional: seed_q, name"
        )
    points = np.asarray(config["points_m"], dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected a nonempty Nx3 points_m matrix in base coordinates")
    seed = config.get("seed_q")
    if seed is not None:
        seed = vector(seed, len(model.limits))
    rows = []
    for point in points:
        target = pose(point, config["quaternion_xyzw"])
        row = model.inverse_kinematics(target, seed, max_nfev=IK_BUDGET)
        if row["status"] == "pose_found":
            seed = row["q"]
            lower, upper = model.limits.T
            fraction = np.minimum(seed - lower, upper - seed) / (upper - lower)
            row["min_joint_margin_fraction"] = float(fraction.min())
        rows.append(dict(point_m=point.tolist(), **row))
    found = sum(row["status"] == "pose_found" for row in rows)
    return dict(
        scope="sampled_fixed_orientation_pose_screening",
        task_feasibility="unavailable",
        checks={
            key: "unavailable"
            for key in (
                "continuous_ik",
                "collision",
                "joint_speed",
                "acceleration",
                "torque",
                "insertion_window",
            )
        },
        ik=dict(
            max_nfev=IK_BUDGET,
            position_tolerance_m=0.001,
            orientation_tolerance_rad=float(np.deg2rad(1)),
        ),
        pose_count=len(rows),
        poses_found=found,
        ik_not_found=len(rows) - found,
        poses=rows,
    )
