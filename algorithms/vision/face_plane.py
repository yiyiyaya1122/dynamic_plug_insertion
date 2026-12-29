"""Deterministic three-point RANSAC and orthogonal least-squares refinement."""
import numpy as np

LIMIT_M = .006


def robust_plane(points, trace=None):
    points = np.asarray(points, dtype=float)
    if len(points) < 60 or not np.isfinite(points).all():
        raise ValueError("Socket face depth is too sparse")
    # Repeatable across replays. Discard coincident and nearly collinear draws.
    rng = np.random.default_rng(42)
    a, b, c = points[rng.integers(len(points), size=(3, 128))]
    normals = np.cross(b-a, c-a)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-5
    if not valid.any():
        raise ValueError("Socket face samples are degenerate")
    normals = normals[valid]/norms[valid,None]
    offsets = np.einsum("ij,ij->i", a[valid], normals)
    errors = np.abs(np.einsum("ij,kj->ik", normals, points) - offsets[:,None])
    counts = (errors <= LIMIT_M).sum(axis=1)
    best = np.lexsort((np.minimum(errors, LIMIT_M).sum(axis=1), -counts))[0]
    keep = errors[best] <= LIMIT_M
    if trace is not None:
        trace["stats"].update(method="RANSAC+SVD", hypotheses=len(normals),
                              initial_inliers=int(keep.sum()))

    def check(mask):
        count = int(mask.sum())
        if trace is not None:
            trace["keep"] = mask
            trace["stats"].update(inliers=count, fraction=count/len(points))
        if count < max(40, .45*len(points)):
            raise ValueError(f"Socket face depth is inconsistent ({count}/{len(points)})")

    check(keep)
    for _ in range(5):
        subset = points[keep]
        _, singular, vt = np.linalg.svd(subset-subset.mean(0), full_matrices=False)
        if singular[1] < .001*np.sqrt(len(subset)):
            raise ValueError("Socket face support is too narrow")
        normal = vt[-1] if vt[-1,2] >= 0 else -vt[-1]
        offset = float(np.median(subset @ normal))
        residual = np.abs(points @ normal-offset)
        updated = residual <= LIMIT_M
        check(updated)
        if np.array_equal(updated, keep):
            break
        keep = updated
    rms = float(np.sqrt(np.mean(residual[keep]**2)))
    if trace is not None:
        trace["stats"].update(rms_mm=rms*1000, normal_camera=normal.tolist(), offset_m=offset)
    if rms > .004:
        raise ValueError(f"Socket face depth residual {rms * 1000:.1f} mm exceeds 4 mm")
    return normal, offset, rms, int(keep.sum())
