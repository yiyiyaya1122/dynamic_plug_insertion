"""Live ground-hole detection and metric pose. No taught panel reference.

The five-slot face is found from the two upper vertical apertures. The ground
hole is the aperture below that pair. Depth inside the hole is ignored; the
3D point is the camera ray intersected with the surrounding face plane.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from algorithms.vision.ground_pin import (
    GroundObservation, depth_to_meters, normalized, project, rigid, tip_in_tool)


# Pixel gates are for the current cam0 view of this five-slot socket.
_SLOT_AREA = (18, 220)
_HOLE_AREA = (12, 180)
_PAIR_SPACING_PX = (22., 70.)


@dataclass
class HoleDetection:
    hole_px: np.ndarray
    pair_px: np.ndarray
    panel_corners_px: np.ndarray


@dataclass
class HolePose:
    detection: HoleDetection
    hole_camera: np.ndarray
    hole_base: np.ndarray
    normal_camera: np.ndarray
    normal_base: np.ndarray
    plane_offset_m: float
    plane_rms_m: float
    T_base_socket: np.ndarray
    face_samples: int


def _gray(bgr):
    if bgr is None or bgr.ndim != 3:
        raise ValueError("Ground-hole detection needs a BGR image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def panel_mask(bgr):
    """Largest bright socket face. The surrounding wall stays dark."""
    gray = _gray(bgr)
    mask = (gray > 120).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Socket face is not visible")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 2500:
        raise ValueError("Socket face is too small")
    face = np.zeros_like(mask)
    cv2.drawContours(face, [contour], -1, 255, -1)
    rect = cv2.minAreaRect(contour)
    corners = cv2.boxPoints(rect).astype(np.float32)
    return face, corners, contour


def dark_apertures(bgr, face):
    gray = _gray(bgr)
    inner = cv2.erode(face, np.ones((7, 7), np.uint8))
    dark = ((gray < 85) & (inner > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(dark, 8)
    holes = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if not (_HOLE_AREA[0] <= area <= _SLOT_AREA[1] and 3 <= w <= 28 and 4 <= h <= 32):
            continue
        holes.append(dict(pixel=centroids[index].astype(float), area=int(area),
                          size=(int(w), int(h)), box=(int(x), int(y), int(w), int(h))))
    if len(holes) < 3:
        raise ValueError("Too few socket apertures on the visible face")
    return holes


def _upper_pair(holes):
    slots = [hole for hole in holes
             if _SLOT_AREA[0] <= hole["area"] <= _SLOT_AREA[1]
             and hole["size"][1] >= 1.15 * hole["size"][0]]
    pairs = []
    for i, left in enumerate(slots):
        for right in slots[i + 1:]:
            a, b = left["pixel"], right["pixel"]
            if a[0] > b[0]:
                a, b = b, a
                left, right = right, left
            spacing = float(b[0] - a[0])
            if not (_PAIR_SPACING_PX[0] <= spacing <= _PAIR_SPACING_PX[1]):
                continue
            if abs(a[1] - b[1]) > 0.18 * spacing:
                continue
            if not (0.7 < left["size"][1] / max(right["size"][1], 1) < 1.4):
                continue
            pairs.append((spacing, np.vstack([a, b])))
    if not pairs:
        raise ValueError("Upper slot pair is missing")
    pairs.sort(key=lambda item: item[0])
    # Prefer the pair whose midpoint sits above the remaining apertures.
    scored = []
    for spacing, pair in pairs:
        mid = pair.mean(0)
        below = sum(hole["pixel"][1] > mid[1] + 0.6 * spacing for hole in holes)
        scored.append((-below, abs(spacing - 38.), pair))
    scored.sort()
    return scored[0][2]


def detect_ground_hole(bgr):
    face, corners, _ = panel_mask(bgr)
    holes = dark_apertures(bgr, face)
    pair = _upper_pair(holes)
    mid = pair.mean(0)
    spacing = float(pair[1, 0] - pair[0, 0])
    candidates = []
    for hole in holes:
        pixel = hole["pixel"]
        if pixel[1] <= mid[1] + 0.7 * spacing:
            continue
        if abs(pixel[0] - mid[0]) > 0.45 * spacing:
            continue
        if not (1.05 * spacing < pixel[1] - mid[1] < 2.1 * spacing):
            continue
        candidates.append(hole)
    if len(candidates) != 1:
        raise ValueError(f"Need one ground hole below the upper pair, found {len(candidates)}")
    hole_px = _refine_center(bgr, candidates[0])
    return HoleDetection(hole_px, pair, corners)


def _refine_center(bgr, hole):
    gray = _gray(bgr)
    x, y, w, h = hole["box"]
    pad = 3
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
    patch = gray[y0:y1, x0:x1]
    mask = (patch < 90).astype(np.uint8)
    moments = cv2.moments(mask, binaryImage=True)
    if moments["m00"] < 8:
        return hole["pixel"]
    return np.array([x0 + moments["m10"] / moments["m00"],
                     y0 + moments["m01"] / moments["m00"]], float)


def fit_face_plane(bgr, depth, detection, K, D):
    depth_m = depth_to_meters(depth)
    if depth_m.shape != bgr.shape[:2]:
        raise ValueError("Aligned depth size mismatch")
    face, _, _ = panel_mask(bgr)
    mask = cv2.erode(face, np.ones((9, 9), np.uint8))
    for pixel, radius in ((detection.hole_px, 12), *((p, 10) for p in detection.pair_px)):
        cv2.circle(mask, tuple(np.rint(pixel).astype(int)), radius, 0, -1)
    ys, xs = np.where(mask > 0)
    if len(xs) < 80:
        raise ValueError("Socket face has too few depth samples")
    step = max(1, len(xs) // 1400)
    points = []
    pixels = []
    for x, y in zip(xs[::step], ys[::step]):
        z = depth_m[y, x]
        if np.isfinite(z) and .08 <= z <= .45:
            ray = np.r_[normalized([(x, y)], K, D)[0], 1.]
            points.append(ray * (z / ray[2]))
            pixels.append((x, y))
    if len(points) < 60:
        raise ValueError("Socket face depth is too sparse")
    points = np.asarray(points, float)
    center = points.mean(0)
    normal = np.linalg.svd(points - center, full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    offset = float(np.median(points @ normal))
    residual = np.abs(points @ normal - offset)
    keep = residual <= .006
    if keep.sum() < max(40, .45 * len(points)):
        raise ValueError("Socket face depth is inconsistent")
    normal = np.linalg.svd(points[keep] - points[keep].mean(0), full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    offset = float(np.median(points[keep] @ normal))
    rms = float(np.sqrt(np.mean((points[keep] @ normal - offset) ** 2)))
    if rms > .004:
        raise ValueError(f"Socket face depth residual {rms * 1000:.1f} mm exceeds 4 mm")
    return normal, offset, rms, int(keep.sum())


def ray_plane_point(pixel, normal, offset, K, D):
    ray = np.r_[normalized([pixel], K, D)[0], 1.]
    denominator = float(normal @ ray)
    if abs(denominator) < .1:
        raise ValueError("Socket face is too edge-on")
    point = ray * (offset / denominator)
    if point[2] <= .04:
        raise ValueError("Ground hole is behind or too close to the camera")
    return point


def socket_transform(hole_base, normal_base, pair_base):
    """Socket frame: +X into the socket, +Y left, +Z up."""
    x_axis = np.asarray(normal_base, float)
    x_axis = x_axis / np.linalg.norm(x_axis)
    # Fitted normal points into the scene, along the insertion direction.
    if x_axis[0] < 0:
        x_axis = -x_axis
    y_hint = np.asarray(pair_base[0] - pair_base[1], float)
    y_axis = y_hint - x_axis * float(y_hint @ x_axis)
    if np.linalg.norm(y_axis) < 1e-6:
        raise ValueError("Upper slot pair does not define a socket Y axis")
    y_axis = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    transform[:3, 3] = hole_base
    return rigid(transform)


def measure_hole_pose(bgr, depth, K, D, base_camera):
    detection = detect_ground_hole(bgr)
    normal, offset, rms, samples = fit_face_plane(bgr, depth, detection, K, D)
    hole_camera = ray_plane_point(detection.hole_px, normal, offset, K, D)
    pair_camera = np.vstack([ray_plane_point(pixel, normal, offset, K, D)
                             for pixel in detection.pair_px])
    base_camera = rigid(base_camera)
    hole_base = (base_camera @ np.r_[hole_camera, 1])[:3]
    pair_base = (base_camera @ np.c_[pair_camera, np.ones(2)].T).T[:, :3]
    normal_base = base_camera[:3, :3] @ normal
    pose = socket_transform(hole_base, normal_base, pair_base)
    return HolePose(detection, hole_camera, hole_base, normal, normal_base,
                    offset, rms, pose, samples)


class GroundHoleObserver:
    """Detect the ground hole every frame; tip comes from TCP and flange pose."""

    def __init__(self, tip_tool, tool_camera):
        self.tip_tool = np.asarray(tip_tool, float)
        if self.tip_tool.shape != (3,) or not np.isfinite(self.tip_tool).all():
            raise ValueError("Rigid ground-pin tip_in_tool_m is required")
        if not .02 <= np.linalg.norm(self.tip_tool) <= .40:
            raise ValueError("Ground-pin tip_in_tool_m is outside the expected tool range")
        self.tool_camera = rigid(tool_camera)
        self.last_pose = None

    @classmethod
    def from_reference(cls, reference):
        return cls(tip_in_tool(reference), reference["T_tool_camera"])

    def observe(self, bgr, depth, stamp, K, D, base_camera, base_tool=None, initial_y_radius=.12):
        measured = measure_hole_pose(bgr, depth, K, D, base_camera)
        if base_tool is None:
            base_tool = rigid(base_camera) @ np.linalg.inv(self.tool_camera)
        else:
            base_tool = rigid(base_tool)
        tip_base = (base_tool @ np.r_[self.tip_tool, 1])[:3]
        tip_camera = (np.linalg.inv(rigid(base_camera)) @ np.r_[tip_base, 1])[:3]
        if tip_camera[2] <= .04:
            raise ValueError("Ground-pin tip is behind or too close to the camera")
        tip_px = project([tip_camera], K, D)[0]
        tip_front = float(measured.plane_offset_m - measured.normal_camera @ tip_camera)
        self.last_pose = measured
        return GroundObservation(
            stamp, measured.hole_base, measured.hole_camera, measured.detection.hole_px,
            0., measured.face_samples,
            tip_base, tip_camera, tip_px, tip_front, measured.plane_rms_m,
            entry_source="ground_hole")


def draw_overlay(bgr, pose, tip_px=None):
    overlay = bgr.copy()
    hole = tuple(np.rint(pose.detection.hole_px).astype(int))
    cv2.circle(overlay, hole, 7, (0, 220, 0), 2)
    cv2.putText(overlay, "ground hole", (hole[0] + 8, hole[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 220, 0), 1, cv2.LINE_AA)
    for pixel in pose.detection.pair_px:
        cv2.circle(overlay, tuple(np.rint(pixel).astype(int)), 5, (255, 180, 0), 2)
    if tip_px is not None:
        tip = tuple(np.rint(tip_px).astype(int))
        cv2.circle(overlay, tip, 6, (0, 80, 255), 2)
        cv2.putText(overlay, "tcp tip", (tip[0] + 8, tip[1] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 80, 255), 1, cv2.LINE_AA)
    return overlay
