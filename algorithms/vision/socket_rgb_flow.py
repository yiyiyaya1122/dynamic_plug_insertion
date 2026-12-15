"""Short-lived RGB feedback for a socket already confirmed by RGB-D."""

from dataclasses import dataclass

import cv2
import numpy as np

from .socket_identity import MAX_SPEED_M_S


ANCHOR_MAX_AGE_S = 0.24
RGB_MAX_AGE_S = 0.12
_MIN_POINTS = 6


@dataclass(frozen=True)
class RGBFeedback:
    stamp_s: float
    anchor_s: float
    y_m: float
    pixel: np.ndarray
    inliers: int
    residual_px: float


def _camera_points(points_base, base_from_camera):
    return (points_base - base_from_camera[:3, 3]) @ base_from_camera[:3, :3]


def _project(camera_xyz, K, D):
    pixels, _ = cv2.projectPoints(camera_xyz, np.zeros(3), np.zeros(3), K, D)
    return pixels.reshape(-1, 2)


class SocketRGBFlow:
    """Track only features inside the confirmed socket face until the next RGB-D fix."""

    def __init__(self, K, D):
        self.K = K
        self.D = D
        self.anchor_s = None
        self.last_stamp_s = None
        self.latest = None

    def seed(self, rgb, stamp_s, panel, base_from_camera, position_base):
        self.anchor_s = None
        self.latest = None
        self.last_stamp_s = stamp_s
        corners = np.float32(panel.corners)
        center = corners.mean(axis=0)
        inner = np.rint(center + 0.84 * (corners - center)).astype(np.int32)
        h, w = rgb.shape[:2]
        x, y, width, height = cv2.boundingRect(corners)
        x0, y0 = max(0, x - 76), max(0, y - 76)
        x1, y1 = min(w, x + width + 76), min(h, y + height + 76)
        self.roi = (slice(y0, y1), slice(x0, x1))
        self.shape = rgb.shape
        self.origin = np.array([x0, y0])
        gray = cv2.cvtColor(rgb[self.roi], cv2.COLOR_RGB2GRAY)
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, (inner - self.origin).astype(np.int32), 255)
        points = cv2.goodFeaturesToTrack(gray, 36, 0.025, 4, mask=mask)
        if points is None or len(points) < _MIN_POINTS:
            return
        self.gray = gray
        self.points = points
        self.position_base = np.asarray(position_base, dtype=float).copy()
        self.pixel = _project(_camera_points(self.position_base[None, :], base_from_camera),
                              self.K, self.D)[0] - self.origin
        self.anchor_s = stamp_s

    def update(self, rgb, stamp_s, base_from_camera):
        if self.anchor_s is None or stamp_s <= self.last_stamp_s:
            return None
        if (stamp_s - self.anchor_s > ANCHOR_MAX_AGE_S
                or stamp_s - self.last_stamp_s > RGB_MAX_AGE_S or rgb.shape != self.shape):
            self.anchor_s = None
            self.latest = None
            return None

        def reject():
            self.anchor_s = None
            self.latest = None
            return None

        gray = cv2.cvtColor(rgb[self.roi], cv2.COLOR_RGB2GRAY)
        options = dict(winSize=(17, 17), maxLevel=2)
        forward, forward_ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **options)
        if forward is None:
            return reject()
        backward, backward_ok, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, forward, None, **options)
        if backward is None:
            return reject()
        good = (forward_ok.ravel().astype(bool) & backward_ok.ravel().astype(bool)
                & (np.linalg.norm(self.points[:, 0] - backward[:, 0], axis=1) < 0.9))
        if good.sum() < max(_MIN_POINTS, 0.60 * len(self.points)):
            return reject()
        old, new = self.points[good, 0], forward[good, 0]
        affine, mask = cv2.estimateAffinePartial2D(
            old, new, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=100,
        )
        if affine is None:
            return reject()
        inliers = mask.ravel().astype(bool)
        scale = np.linalg.norm(affine[:, 0])
        pixel = affine[:, :2] @ self.pixel + affine[:, 2]
        if (inliers.sum() < max(_MIN_POINTS, 0.75 * len(old)) or not 0.94 <= scale <= 1.06
                or np.min(np.ptp(old[inliers], axis=0)) < 8
                or np.linalg.norm(pixel - self.pixel) > 24
                or np.any(pixel < 4) or np.any(pixel >= np.array(gray.shape[::-1]) - 4)):
            return reject()

        # Compare with the fixed RGB-D anchor reprojected at this frame's TCP pose.
        # The local image direction for pure base-Y motion comes from calibration.
        probes = self.position_base + np.array([[0, -0.005, 0], [0, 0, 0], [0, 0.005, 0]])
        points_cam = _camera_points(probes, base_from_camera)
        if np.any(points_cam[:, 2] <= 0):
            return reject()
        minus, center, plus = _project(points_cam, self.K, self.D)
        direction = (plus - minus) / 0.010
        norm_sq = direction @ direction
        if not np.isfinite(norm_sq) or norm_sq < 150**2:
            return reject()
        residual = pixel + self.origin - center
        dy = float(residual @ direction / norm_sq)
        off_axis = float(np.linalg.norm(residual - dy * direction))
        if (not np.isfinite(off_axis) or off_axis > 6
                or abs(dy) > 0.008 + MAX_SPEED_M_S * (stamp_s - self.anchor_s)):
            return reject()
        self.gray = gray
        self.points = np.ascontiguousarray(new[inliers, None, :])
        self.pixel = pixel
        self.last_stamp_s = stamp_s
        self.latest = RGBFeedback(
            stamp_s, self.anchor_s, float(self.position_base[1] + dy),
            pixel + self.origin, int(inliers.sum()), off_axis,
        )
        return self.latest
