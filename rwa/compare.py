"""Compare sampled TCP workspaces and fixed-pose IK in one world frame."""

import csv
from dataclasses import dataclass, replace
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .model import pose
from .registry import load_robot
from .task import analyze_poses
from .workspace import sample_workspace, save_result, voxel_indices

IDENTITY = dict(xyz_m=[0, 0, 0], quaternion_xyzw=[0, 0, 0, 1])


def transform(config):
    if not isinstance(config, dict) or config.keys() != IDENTITY.keys():
        raise ValueError("Transform requires xyz_m and quaternion_xyzw")
    return pose(config["xyz_m"], config["quaternion_xyzw"])


@dataclass(frozen=True)
class ToolSpec:
    id: str
    flange_to_tcp: dict
    mass_kg: float | None = None
    center_of_mass_m: list | None = None
    inertia_kg_m2: list | None = None
    collision_model: str | None = None


def compare(
    robots,
    config,
    task,
    output,
    *,
    samples,
    method,
    seed,
    resolution,
    workers,
    slice_coordinates,
):
    if len(robots) < 2 or len(set(robots)) != len(robots):
        raise ValueError("Comparison requires at least two distinct robots")
    if not isinstance(config, dict) or set(config) - {"tool", "robots"}:
        raise ValueError("Comparison config requires tool and optional robots mapping")
    tool = ToolSpec(**config["tool"])
    if not isinstance(tool.id, str) or not tool.id.strip():
        raise ValueError("Tool ID must be nonempty")
    flange_to_tcp = transform(tool.flange_to_tcp)
    placements = config.get("robots", {})
    if not isinstance(placements, dict) or set(placements) - set(robots):
        raise ValueError("Placement IDs must be selected robots")
    if task is not None and (not isinstance(task, dict) or "seed_q" in task):
        raise ValueError("Comparison uses joint midpoints as the initial IK seed")
    slice_indices = voxel_indices(np.asarray(slice_coordinates), resolution)
    sampling = dict(
        samples=samples,
        method=method,
        seed=seed,
        resolution_m=resolution,
        workers=workers,
    )
    rows, workspaces = [], []
    for name in robots:
        placement = placements.get(name, {})
        if not isinstance(placement, dict) or set(placement) - {
            "world_from_base",
            "flange_adapter",
        }:
            raise ValueError(f"Invalid placement for {name}")
        world_from_base = transform(placement.get("world_from_base", IDENTITY))
        robot_tool = (
            transform(placement.get("flange_adapter", IDENTITY)) @ flange_to_tcp
        )
        model, metadata = load_robot(name)
        model = replace(model, tool=robot_tool)
        data = sample_workspace(
            model,
            samples,
            method,
            seed,
            resolution,
            workers,
            world_from_base=world_from_base,
        )
        screen = None
        if task is not None:
            points = np.asarray(task.get("points_m"), dtype=float)
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError("Task requires Nx3 points_m in the shared world frame")
            basis = world_from_base[:3, :3]
            orientation = basis.T @ pose([0, 0, 0], task.get("quaternion_xyzw"))[:3, :3]
            screen = analyze_poses(
                model,
                dict(
                    task,
                    points_m=(points - world_from_base[:3, 3]) @ basis,
                    quaternion_xyzw=Rotation.from_matrix(orientation).as_quat(),
                ),
            )
            for point, result in zip(points, screen["poses"]):
                result["point_base_m"] = result.pop("point_m")
                result["point_world_m"] = point.tolist()
        metadata.update(
            sampling,
            coordinate_frame="comparison_world",
            reference_point="tcp",
            world_from_base=world_from_base.tolist(),
            tool_xyz_m=robot_tool[:3, 3].tolist(),
            tool_quaternion_xyzw=Rotation.from_matrix(robot_tool[:3, :3])
            .as_quat()
            .tolist(),
            shared_tool_id=tool.id,
        )
        rows.append(
            dict(
                robot=name,
                model_status=metadata["model_status"],
                occupied_voxels=len(data["voxels"]),
                sampled_voxel_volume_m3=len(data["voxels"]) * resolution**3,
                pose_screen=screen,
                pose_coverage=None
                if screen is None
                else screen["poses_found"] / screen["pose_count"],
            )
        )
        workspaces.append((data, metadata))

    all_voxels = [data["voxels"] for data, _ in workspaces]
    voxels, inverse = np.unique(np.concatenate(all_voxels), axis=0, return_inverse=True)
    membership = np.zeros((len(voxels), len(robots)), dtype=bool)
    offset = 0
    for index, cells in enumerate(all_voxels):
        membership[inverse[offset : offset + len(cells)], index] = True
        offset += len(cells)
    for index, row in enumerate(rows):
        row["exclusive_voxels"] = int(
            np.count_nonzero(membership[:, index] & (membership.sum(axis=1) == 1))
        )
    report = dict(
        schema_version=1,
        coordinate_frame="comparison_world",
        reference_point="tcp",
        configuration=config,
        slice_xyz_m=list(slice_coordinates),
        task=task,
        sampling=sampling,
        collision="not_tested",
        empty_voxels="unobserved_not_proven_unreachable",
        ik_not_found="finite_search_not_proven_infeasible",
        union_voxels=len(voxels),
        common_voxels=int(membership.all(axis=1).sum()),
        pairwise=[
            dict(
                first=robots[i],
                second=robots[j],
                intersection=int((membership[:, i] & membership[:, j]).sum()),
                first_only=int((membership[:, i] & ~membership[:, j]).sum()),
                second_only=int((membership[:, j] & ~membership[:, i]).sum()),
            )
            for i in range(len(robots))
            for j in range(i + 1, len(robots))
        ],
        robots=rows,
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, (data, metadata) in zip(robots, workspaces):
        save_result(output / name, data, metadata)
    np.savez_compressed(
        output / "membership.npz",
        voxels=voxels,
        membership=membership,
        robots=np.asarray(robots),
    )
    (output / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (output / "comparison.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=[key for key in rows[0] if key != "pose_screen"]
        )
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    for normal, plane in enumerate(("yz", "xz", "xy")):
        axes = [index for index in range(3) if index != normal]
        selected = voxels[:, normal] == slice_indices[normal]
        centers = (voxels[selected][:, axes] + 0.5) * resolution
        figure = Figure(figsize=(8, 6), layout="constrained")
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        for index, name in enumerate(robots):
            points = centers[membership[selected, index]]
            ax.scatter(*points.T, marker="s", alpha=0.5, label=name)
        if not selected.any():
            ax.text(0.5, 0.5, "No sampled voxels", transform=ax.transAxes, ha="center")
        ax.set(
            xlabel=f"{plane[0]} [m]",
            ylabel=f"{plane[1]} [m]",
            aspect="equal",
            title=f"TCP occupancies: {'xyz'[normal]} = {slice_coordinates[normal]:g} m",
        )
        ax.legend()
        figure.savefig(output / f"slice_{plane}.png")
    return report
