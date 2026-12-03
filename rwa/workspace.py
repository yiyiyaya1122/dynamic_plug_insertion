"""Reproducible sparse workspace sampling and on-disk results."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from . import __version__
from .model import RobotModel


def voxel_indices(points: np.ndarray, resolution: float) -> np.ndarray:
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Voxel resolution must be finite and positive")
    indices = np.floor(points / resolution)
    if not np.all(np.isfinite(indices) & (np.abs(indices) < 2**63)):
        raise ValueError("Voxel indices exceed int64 range")
    return indices.astype(np.int64)


def sample_workspace(
    model: RobotModel,
    samples: int,
    method: str,
    seed: int,
    resolution: float,
    workers: int = 1,
    *,
    world_from_base: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if min(samples, workers) < 1 or seed < 0:
        raise ValueError(
            "Samples and workers must be positive; seed must be nonnegative"
        )
    dimensions = len(model.limits)
    if method == "halton":
        unit = qmc.Halton(dimensions, seed=seed).random(samples)
    elif method == "random":
        unit = np.random.default_rng(seed).random((samples, dimensions))
    else:
        raise ValueError(f"Unknown sampling method: {method}")
    lower, upper = model.limits.T
    q = lower + unit * (upper - lower)
    chunks = np.array_split(q, (samples + 8191) // 8192)
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
            transforms = np.concatenate(list(pool.map(model.forward_batch, chunks)))
    else:
        transforms = np.concatenate([model.forward_batch(chunk) for chunk in chunks])
    if world_from_base is not None:
        transforms = world_from_base @ transforms
    points = transforms[:, :3, 3].copy()
    voxels, sample_voxel, counts = np.unique(
        voxel_indices(points, resolution),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    return dict(
        points_m=points,
        quat_xyzw=Rotation.from_matrix(transforms[:, :3, :3]).as_quat(),
        q=q,
        voxels=voxels,
        counts=counts,
        sample_voxel=sample_voxel,
    )


def save_result(directory: Path, data: dict, metadata: dict) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "workspace.npz", **data)
    metadata = dict(
        metadata,
        schema_version=1,
        rwa_version=__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        occupied_voxels=len(data["voxels"]),
        empty_voxels="unobserved",
        scope="geometric_fk_only",
    )
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )


def load_result(directory: Path) -> tuple[dict, dict]:
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported result schema")
    with np.load(directory / "workspace.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}, metadata
