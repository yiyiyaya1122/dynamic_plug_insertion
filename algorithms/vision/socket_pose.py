"""RGB-D pose of a five-slot wall outlet using its lower CN3 receptacle."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from interfaces.frames import normalize


SOCKET_FRAME_CONVENTION = "x_in_y_left_z_up"

# Coordinates on the front plate, ordered as viewed by the camera.
COMBINATION_FIVE = np.array([
    [0.425, 0.25], [0.575, 0.25], [0.50, 0.58], [0.42, 0.74], [0.58, 0.74],
])
_PLATE_UV = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
_PATCH_SIZE = 160


@dataclass
class Panel:
    corners: np.ndarray
    slots: np.ndarray

    @property
    def center(self):
        return self.corners.mean(axis=0)


@dataclass
class Observation:
    """Socket pose in the RGB optical frame, with +X inward, +Y left and +Z up."""

    pose: np.ndarray
    plane_rms_m: float
    depth_points: int
    inliers: int


def _find_slots(gray, corners, layout):
    to_patch = cv2.getPerspectiveTransform(corners, _PLATE_UV * _PATCH_SIZE)
    patch = cv2.warpPerspective(gray, to_patch, (_PATCH_SIZE, _PATCH_SIZE))
    centers = []
    for u, v in layout:
        x, y = np.rint(np.array([u, v]) * _PATCH_SIZE).astype(int)
        x0, y0 = x - 10, y - 11
        region = patch[y0:y + 12, x0:x + 11]
        background = np.median(region)
        if background < 100:
            return None
        mask = np.uint8(region < min(133, background - 65))
        total, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        candidates = [
            i for i in range(1, total)
            if 12 <= stats[i, cv2.CC_STAT_AREA] <= 180
            and 4 <= stats[i, cv2.CC_STAT_HEIGHT] <= 19
            and np.linalg.norm(centroids[i] - [10, 11]) <= 9
        ]
        if not candidates:
            return None
        match = min(candidates, key=lambda i: np.linalg.norm(centroids[i] - [10, 11]))
        centers.append(centroids[match] + [x0, y0])
    return cv2.perspectiveTransform(np.float32([centers]), np.linalg.inv(to_patch))[0]


def _refine_corners(contour, corners):
    points = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        delta = end - start
        length = np.linalg.norm(delta)
        direction = delta / length
        relative = points - start
        along = relative @ direction
        across = relative @ np.array([-direction[1], direction[0]])
        edge = points[(along > 0.12 * length) & (along < 0.88 * length) & (np.abs(across) < 5)]
        if len(edge) < 10:
            return corners
        dx, dy, x, y = cv2.fitLine(edge, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append(np.array([-dy, dx, dy * x - dx * y]))
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.any(np.abs(intersections[:, 2]) < 0.1):
        return corners
    return np.float32(intersections[:, :2] / intersections[:, 2, None])


def detect_panels(rgb, layout=COMBINATION_FIVE):
    """Match the five-slot layout inside bright quadrilateral panels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.morphologyEx(np.uint8(gray > 158), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height, width = gray.shape
    panels = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (0.003 * height * width < area < 0.35 * height * width):
            continue
        approx = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        # The fixture remains upright during lateral motion, pitch and yaw.
        quad = approx.reshape(4, 2)
        top_left, top_right = sorted(sorted(quad, key=lambda p: p[1])[:2], key=lambda p: p[0])
        bottom_left, bottom_right = sorted(sorted(quad, key=lambda p: p[1])[2:], key=lambda p: p[0])
        corners = np.float32([top_left, top_right, bottom_right, bottom_left])
        sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        if min(sides) < 24 or not (0.48 < (sides[0] + sides[2]) / (sides[1] + sides[3]) < 1.65):
            continue
        if np.any(corners < 2) or np.any(corners >= [width - 2, height - 2]):
            continue
        corners = _refine_corners(contour, corners)
        slots = _find_slots(gray, corners, layout)
        if slots is not None:
            panels.append(Panel(corners, slots))
    return sorted(panels, key=lambda panel: panel.center[0])


class PanelLock:
    """Track one panel by image displacement, latching loss until reset."""

    def __init__(self, side="right", loss_s=1.5):
        self.side = side
        self.loss_s = loss_s
        self.reset()

    def reset(self):
        self.last = None
        self.stamp = None
        self.velocity = np.zeros(2)
        self.lost = False

    def expire(self, stamp):
        if self.stamp is not None and stamp - self.stamp > self.loss_s:
            self.lost = True

    def select(self, panels, stamp, width):
        self.expire(stamp)
        if self.lost:
            return None
        if self.last is None:
            candidates = [p for p in panels if (p.center[0] >= width * 0.5) == (self.side == "right")]
            if not candidates:
                return None
            panel = candidates[-1] if self.side == "right" else candidates[0]
        else:
            if not panels or stamp <= self.stamp:
                return None
            elapsed = stamp - self.stamp
            prediction = self.last.center
            if elapsed <= 0.25:
                prediction = prediction + self.velocity * elapsed
            panel = min(panels, key=lambda p: np.linalg.norm(p.center - prediction))
            size = np.sqrt(cv2.contourArea(self.last.corners))
            if np.linalg.norm(panel.center - prediction) > min(0.10 * width, max(24, 0.45 * size)):
                return None
            if elapsed <= 0.25:
                self.velocity = 0.55 * self.velocity + 0.45 * (panel.center - self.last.center) / elapsed
            else:
                self.velocity[:] = 0
        self.last = panel
        self.stamp = stamp
        return panel


    def recover_fixed_panel(self, panels, stamp, target_px, width):
        """Reacquire a fixed installation using its projected lower socket centre."""
        if not panels or (self.stamp is not None and stamp <= self.stamp):
            return None
        ranked = sorted(
            ((float(np.linalg.norm(panel.slots[-3:].mean(axis=0) - target_px)), panel) for panel in panels),
            key=lambda match: match[0],
        )
        distance, panel = ranked[0]
        size = np.sqrt(cv2.contourArea(panel.corners))
        if distance > min(0.08 * width, max(16.0, 0.40 * size)):
            return None
        if len(ranked) > 1 and ranked[1][0] - distance < max(12.0, 0.20 * size):
            return None
        self.remember_verified(panel, stamp)
        return panel

    def remember_verified(self, panel, stamp):
        self.last = panel
        self.stamp = stamp
        self.lost = False
        self.velocity[:] = 0


class RegisteredDepth:
    """Project native depth into the color optical frame using factory extrinsics."""

    def __init__(self, depth_K, depth_D, depth_shape, color_K, color_D, color_from_depth):
        self.color_K = color_K
        self.color_D = color_D
        self.color_from_depth = color_from_depth
        v, u = np.mgrid[:depth_shape[0]:2, :depth_shape[1]:2]
        pixels = np.stack((u.ravel(), v.ravel()), axis=1).astype(float)
        self.rays = self._rays(pixels, depth_K, depth_D)

    @staticmethod
    def _rays(pixels, K, D):
        xy = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        return np.column_stack((xy, np.ones(len(xy))))

    def _project(self, depth_m):
        z = depth_m[::2, ::2].ravel()
        valid = np.isfinite(z) & (0.08 <= z) & (z <= 0.8)
        points = self.rays[valid] * z[valid, None]
        points = points @ self.color_from_depth[:3, :3].T + self.color_from_depth[:3, 3]
        points = points[points[:, 2] > 0]
        if len(points) < 60:
            return np.empty((0, 3)), np.empty((0, 2))
        pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), self.color_K, self.color_D)
        return points, pixels.reshape(-1, 2)

    @staticmethod
    def _panel_points(panel, points, pixels):
        if len(points) < 60:
            return points, pixels
        # Fit on the broad border around the insert, away from chamfers and holes.
        from_uv = cv2.getPerspectiveTransform(_PLATE_UV, panel.corners)
        inset = np.float32([[[0.04, 0.05], [0.96, 0.05], [0.96, 0.95], [0.04, 0.95]]])
        bounds = cv2.perspectiveTransform(inset, from_uv)[0]
        selected = np.ones(len(pixels), dtype=bool)
        for start, end in zip(bounds, np.roll(bounds, -1, axis=0)):
            dx, dy = end - start
            selected &= dx * (pixels[:, 1] - start[1]) - dy * (pixels[:, 0] - start[0]) >= 0
        to_uv = cv2.getPerspectiveTransform(panel.corners, _PLATE_UV)
        uv = cv2.perspectiveTransform(pixels[selected][None, ...], to_uv)[0]
        ring = (uv[:, 0] < 0.20) | (uv[:, 0] > 0.80) | (uv[:, 1] < 0.10) | (uv[:, 1] > 0.92)
        selected[selected] = ring
        return points[selected], pixels[selected]

    def estimate(self, panel, depth_m):
        return self._estimate(panel, *self._project(depth_m))

    def estimate_many(self, panels, depth_m):
        if not panels:
            return []
        projected = self._project(depth_m)
        return [self._estimate(panel, *projected) for panel in panels]

    def _estimate(self, panel, points, pixels):
        points, pixels = self._panel_points(panel, points, pixels)
        if len(points) < 60:
            return None
        # Recover the two directions of the rectangular face from RGB.
        # Its aspect ratio and size are not needed to recover its orientation.
        rays = self._rays(np.vstack((panel.corners, panel.slots[-3:])), self.color_K, self.color_D)
        homography = cv2.getPerspectiveTransform(_PLATE_UV, np.float32(rays[:4, :2]))
        right = normalize(homography[:, 0])
        down = normalize(homography[:, 1])
        if abs(right @ down) > 0.18:
            return None
        normal = normalize(np.cross(right, down))
        alignment = rays[4:] @ normal
        if np.any(alignment < 0.3):
            return None

        # Estimate only the depth of this plane. A spatially uneven stereo
        # measurement on the glossy bezel would otherwise also change the tilt.
        projected = points @ normal
        offset = np.median(projected)
        keep = np.abs(projected - offset) <= 0.005
        if keep.sum() < max(45, 0.50 * len(points)):
            return None
        if np.any(np.ptp(pixels[keep], axis=0) < 0.70 * np.ptp(pixels, axis=0)):
            return None
        offset = np.median(projected[keep])
        rms = np.sqrt(np.mean((projected[keep] - offset) ** 2))
        on_plane = rays[4:] * (offset / alignment)[:, None]
        pose = np.eye(4)
        # Keep the insertion normal and reverse both in-plane axes.
        left = -right
        pose[:3, :3] = np.column_stack((normal, left, np.cross(normal, left)))
        pose[:3, 3] = on_plane.mean(axis=0)
        return Observation(pose, float(rms), len(points), int(keep.sum()))


class PoseHistory:
    """Estimate linear and angular velocity from a short capture-time window."""

    def __init__(self, window_s=0.40, min_samples=3):
        self.window_s = window_s
        self.min_samples = max(2, int(min_samples))
        self.samples = []

    def reset(self):
        self.samples.clear()

    def add(self, stamp, pose):
        if self.samples and stamp <= self.samples[-1][0]:
            return
        self.samples.append((stamp, pose))
        self.samples = [s for s in self.samples if stamp - s[0] <= self.window_s]

    def velocity(self):
        if len(self.samples) < self.min_samples:
            return None
        stamps, poses = zip(*self.samples)
        if stamps[-1] - stamps[0] < 0.10:
            return None
        centered = np.asarray(stamps) - stamps[-1]
        centered -= np.mean(centered)
        weight = centered / (centered @ centered)
        poses = np.asarray(poses)
        orientations = Rotation.from_matrix(poses[:, :3, :3])
        rotvecs = (orientations * orientations[-1].inv()).as_rotvec()
        return weight @ poses[:, :3, 3], weight @ rotvecs
