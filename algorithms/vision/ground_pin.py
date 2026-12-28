"""Ground-pin RGB-D geometry and reference-panel tracking.

The socket's natural features, registered to the taught panel, provide the
moving hole pixel. The metric hole is the RGB ray intersected with the
depth-fitted panel plane. The metal tip is rigid on Tool 0, so its pose
comes from the measured tip-in-tool offset and current flange kinematics.
Coordinates are metres, xyzw, +X inward/+Y left/+Z up.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def rigid(value):
    matrix = np.asarray(value, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)):
        raise ValueError("Expected a finite right-handed rigid transform")
    return matrix


def panel_points(width, height):
    return np.float64([[0, width/2, height/2], [0, -width/2, height/2],
                       [0, -width/2, -height/2], [0, width/2, -height/2]])


def normalized(pixels, K, D):
    return cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)


def project(points, K, D):
    return cv2.projectPoints(np.asarray(points, float), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def plane_point(pixel, camera_panel, K, D, offset=0.0):
    ray = np.r_[normalized([pixel], K, D)[0], 1.]
    n = camera_panel[:3, 0]
    denominator = float(n @ ray)
    if abs(denominator) < .1:
        raise ValueError("Panel is too edge-on")
    point = ray * ((n @ camera_panel[:3, 3] - offset) / denominator)
    if point[2] <= .04:
        raise ValueError("Point is behind or too close to the camera")
    return point


def solve_panel(corners, width, height, K, D, base_camera=None, expected_rotation=None, max_rms_px=2.):
    """Metric coarse location from measured panel dimensions and four ordered corners."""
    object_points = panel_points(width, height)
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(object_points, np.asarray(corners, float),
                                            K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError("Panel PnP failed")
    candidates = []
    for rvec, tvec in zip(rvecs, tvecs):
        result = np.eye(4)
        result[:3, :3] = cv2.Rodrigues(rvec)[0]
        result[:3, 3] = tvec.ravel()
        camera_points = object_points @ result[:3, :3].T + result[:3, 3]
        if np.any(camera_points[:, 2] <= .04) or result[2, 0] <= .1:
            continue
        uv = project(camera_points, K, D)
        rms = float(np.sqrt(np.mean(np.sum((uv-corners)**2, axis=1))))
        rotation_error = 0.
        if expected_rotation is not None:
            current = base_camera[:3, :3] @ result[:3, :3]
            rotation_error = Rotation.from_matrix(expected_rotation.T @ current).magnitude()
        candidates.append((rms + 30*rotation_error, rms, result))
    if not candidates:
        raise ValueError("No front-facing panel pose")
    _, rms, pose = min(candidates, key=lambda item: item[0])
    if rms > max_rms_px:
        raise ValueError(f"Panel reprojection residual {rms:.2f} px exceeds {max_rms_px:.0f} px")
    return pose, rms


def depth_to_meters(depth):
    image = np.asarray(depth)
    if image.ndim != 2:
        raise ValueError("Aligned depth must be a single-channel image")
    if image.dtype == np.uint16:
        meters = image.astype(np.float32)/1000.
        meters[image == 0] = np.nan
        return meters
    meters = image.astype(np.float32)
    meters[~np.isfinite(meters) | (meters <= 0)] = np.nan
    return meters


def deproject_pixel(pixel, depth_m, K, D):
    ray = np.r_[normalized([pixel], K, D)[0], 1.]
    if ray[2] <= 0 or not np.isfinite(depth_m) or depth_m <= .04:
        raise ValueError("Ground-pin depth sample is invalid")
    return ray*(float(depth_m)/ray[2])


def sample_depth(depth_m, pixel, radius=2):
    h, w = depth_m.shape
    x, y = np.rint(pixel).astype(int)
    if not (radius <= x < w-radius and radius <= y < h-radius):
        raise ValueError("Depth sample is outside the image")
    patch = depth_m[y-radius:y+radius+1, x-radius:x+radius+1]
    valid = patch[np.isfinite(patch)]
    if len(valid) < max(3, (2*radius+1)**2//3):
        raise ValueError("Not enough valid depth samples")
    return float(np.median(valid))


def fit_panel_plane(depth_m, corners, K, D, hole_px=None, tip_px=None, normal_hint=None):
    """Fit the socket face from aligned depth, using RGB for the panel outline."""
    h, w = depth_m.shape
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.asarray(corners, np.int32), 255)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    for pixel in (hole_px, tip_px):
        if pixel is None:
            continue
        cv2.circle(mask, tuple(np.rint(pixel).astype(int)), 10, 0, -1)
    ys, xs = np.where(mask > 0)
    if len(xs) < 80:
        raise ValueError("Socket plane has too few depth samples")
    step = max(1, len(xs)//1200)
    points = []
    for x, y in zip(xs[::step], ys[::step]):
        z = depth_m[y, x]
        if np.isfinite(z) and .08 <= z <= .80:
            points.append(deproject_pixel((x, y), z, K, D))
    if len(points) < 60:
        raise ValueError("Socket plane depth is too sparse")
    points = np.asarray(points, float)
    if normal_hint is None:
        center = points.mean(0)
        normal = np.linalg.svd(points-center, full_matrices=False)[2][-1]
        if normal[2] < 0:
            normal = -normal
    else:
        normal = np.asarray(normal_hint, float)
        normal = normal/np.linalg.norm(normal)
        if normal[2] < 0:
            normal = -normal
    offset = float(np.median(points @ normal))
    residual = np.abs(points @ normal - offset)
    keep = residual <= .006
    if keep.sum() < max(40, .45*len(points)):
        raise ValueError("Socket plane depth is inconsistent")
    offset = float(np.median(points[keep] @ normal))
    rms = float(np.sqrt(np.mean((points[keep] @ normal - offset)**2)))
    if rms > .004:
        raise ValueError(f"Socket plane depth residual {rms*1000:.1f} mm exceeds 4 mm")
    return normal, offset, rms


def ray_plane_point(pixel, normal, offset, K, D):
    ray = np.r_[normalized([pixel], K, D)[0], 1.]
    denominator = float(normal @ ray)
    if abs(denominator) < .1:
        raise ValueError("Panel is too edge-on")
    point = ray*(offset/denominator)
    if point[2] <= .04:
        raise ValueError("Point is behind or too close to the camera")
    return point


def measure_tip_camera(depth_m, tip_px, normal, offset, K, D, min_front_m=.0025, max_front_m=.08):
    depth = sample_depth(depth_m, tip_px)
    tip = deproject_pixel(tip_px, depth, K, D)
    front = float(offset - normal @ tip)
    if front < min_front_m:
        raise ValueError("Ground-pin tip depth is not in front of the socket plane; retract until the tip is measurable")
    if front > max_front_m:
        raise ValueError("Ground-pin tip is too far in front of the socket plane")
    return tip, front, depth


def teach_reference(bgr, clicks, width, height, K, D, base_tool, tool_camera, handeye_sha256, depth=None):
    clicks = np.asarray(clicks, float)
    if clicks.shape != (6, 2) or not np.isfinite(clicks).all():
        raise ValueError("Select TL, TR, BR, BL, ground-hole entrance, then ground-pin tip")
    if min(width, height) <= .02 or max(width, height) > .3:
        raise ValueError("Use measured panel dimensions")
    h, w = bgr.shape[:2]
    if np.any(clicks < 0) or np.any(clicks >= [w, h]):
        raise ValueError("Reference point outside the image")
    contour = clicks[:4].astype(np.float32)
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < 400:
        raise ValueError("Select four convex panel corners in TL/TR/BR/BL order")
    base_tool, tool_camera = rigid(base_tool), rigid(tool_camera)
    base_camera = base_tool @ tool_camera
    camera_panel, rms = solve_panel(clicks[:4], width, height, K, D)
    base_panel = base_camera @ camera_panel
    # This first task assumes an upright panel and insertion along base +X.
    angle = np.degrees(Rotation.from_matrix(base_panel[:3, :3]).magnitude())
    if angle > 8:
        raise ValueError(f"Taught socket axes differ from base axes by {angle:.1f} deg; check clicks/calibration")
    hole_camera = plane_point(clicks[4], camera_panel, K, D)
    local_hole = np.linalg.inv(camera_panel) @ np.r_[hole_camera, 1]
    reference = {
        "schema_version": 2, "socket_frame_convention": "x_in_y_left_z_up",
        "tip_measurement": "rigid_tool",
        "image_size": [w, h], "K": K.tolist(), "D": D.tolist(),
        "corners_px": clicks[:4].tolist(), "hole_px": clicks[4].tolist(),
        "pin_px": clicks[5].tolist(), "panel_width_m": width, "panel_height_m": height,
        "T_base_tool": base_tool.tolist(),
        "T_tool_camera": tool_camera.tolist(), "T_base_panel": base_panel.tolist(),
        "hole_in_panel_m": local_hole[:3].tolist(),
        "handeye_sha256": handeye_sha256, "reference_reprojection_rms_px": rms,
    }
    if depth is not None:
        measured = measure_reference_rgbd(bgr, depth, reference, K, D, base_camera)
        reference["teach_hole_camera_m"] = measured["hole_camera"].tolist()
        reference["teach_plane_rms_m"] = measured["plane_rms_m"]
    # Reject references that cannot support natural-feature tracking.
    ReferencePanelTracker(reference, bgr)
    return reference


@dataclass
class GroundObservation:
    stamp: float
    socket_base: np.ndarray
    hole_camera: np.ndarray
    hole_px: np.ndarray
    reprojection_rms_px: float
    inliers: int
    tip_base: np.ndarray = None
    tip_camera: np.ndarray = None
    tip_px: np.ndarray = None
    tip_front_m: float = None
    plane_rms_m: float = None
    entry_source: str = "panel"
    entry_check_m: float = None


class ReferencePanelTracker:
    """Match the taught physical panel and gate its base-frame track before acceptance."""

    def __init__(self, reference, reference_bgr):
        self.reference = reference
        self.last = None
        self.rejected = 0
        self.sift = cv2.SIFT_create(nfeatures=700, contrastThreshold=.015)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        mask = np.zeros(reference_bgr.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.asarray(reference["corners_px"], np.int32), 255)
        self.keys, self.descriptors = self.sift.detectAndCompute(cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY), mask)
        if self.descriptors is None or len(self.keys) < 12:
            raise ValueError("Panel has fewer than 12 usable reference features; adjust lighting/reference")
        self.base_rotation = rigid(reference["T_base_panel"])[:3, :3]
        self.last_corners = np.asarray(reference["corners_px"], float)

    def observe(self, bgr, stamp, K, D, base_camera, initial_y_radius=.12):
        keys, descriptors = self.sift.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None)
        if descriptors is None:
            raise ValueError("No current image features")
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        matches = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .72*b.distance]
        # Multiple reference points must not collapse onto one current point.
        matches = sorted(matches, key=lambda item: item.distance)
        unique = {}
        for match in matches:
            unique.setdefault(match.trainIdx, match)
        matches = list(unique.values())
        if len(matches) < 10:
            raise ValueError("Insufficient unambiguous features on the reference panel")
        source = np.float32([self.keys[m.queryIdx].pt for m in matches])
        target = np.float32([keys[m.trainIdx].pt for m in matches])
        H, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, 2.)
        if H is None or inlier_mask.sum() < 10:
            raise ValueError("Reference-panel homography has fewer than 10 inliers")
        ref_corners = np.asarray(self.reference["corners_px"], np.float32)
        corners = cv2.perspectiveTransform(ref_corners[None], H)[0]
        if not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 300:
            raise ValueError("Panel projection became degenerate")
        h, w = bgr.shape[:2]
        if np.any(corners < 2) or np.any(corners >= [w-2, h-2]):
            raise ValueError("Panel left the usable image window")
        spread = np.ptp(source[inlier_mask.ravel().astype(bool)], axis=0)
        if np.any(spread < .30*np.ptp(ref_corners, axis=0)):
            raise ValueError("Panel features do not span enough of the reference")
        self.last_corners = np.asarray(corners, float)
        pose, rms = solve_panel(corners, self.reference["panel_width_m"], self.reference["panel_height_m"],
                                K, D, base_camera, self.base_rotation, max_rms_px=3.)
        base_panel = base_camera @ pose
        angular = Rotation.from_matrix(self.base_rotation.T @ base_panel[:3, :3]).magnitude()
        if angular > np.deg2rad(5):
            raise ValueError("Fixed socket orientation gate failed")
        hole_camera = (pose @ np.r_[self.reference["hole_in_panel_m"], 1])[:3]
        hole_base = (base_camera @ np.r_[hole_camera, 1])[:3]
        anchor = (rigid(self.reference["T_base_panel"]) @ np.r_[self.reference["hole_in_panel_m"], 1])[:3]
        if np.linalg.norm((hole_base-anchor)[[0, 2]]) > .015:
            raise ValueError("Socket base X/Z changed beyond the fixed-line gate")
        if self.last is None:
            if abs(hole_base[1]-anchor[1]) > initial_y_radius:
                raise ValueError("Socket is outside the taught Y window")
        else:
            previous_stamp, previous = self.last
            dt = stamp-previous_stamp
            if dt <= 0 or dt > .5:
                raise ValueError("Target continuity lost; reset required")
            if abs(hole_base[1]-previous[1]) > .003 + .12*dt:
                raise ValueError("Socket base Y speed/identity gate failed")
        self.last = stamp, hole_base.copy()
        return GroundObservation(stamp, hole_base, hole_camera, project([hole_camera], K, D)[0],
                                 rms, int(inlier_mask.sum()))


class GroundTipTracker:
    """Track the taught ground-pin tip by local template matching."""

    def __init__(self, reference_bgr, tip_px, half=14, search=32, min_score=.52):
        gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
        self.half, self.search, self.min_score = int(half), int(search), float(min_score)
        self.last = np.asarray(tip_px, float)
        self.template = self._crop(gray, self.last)
        if self.template is None or min(self.template.shape) < 8:
            raise ValueError("Ground-pin tip template is too close to the image border")

    def _crop(self, gray, pixel):
        x, y = np.rint(pixel).astype(int)
        h, w = gray.shape
        if not (self.half <= x < w-self.half and self.half <= y < h-self.half):
            return None
        return gray[y-self.half:y+self.half+1, x-self.half:x+self.half+1].copy()

    def locate(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        x, y = np.rint(self.last).astype(int)
        h, w = gray.shape
        x0, y0 = max(0, x-self.search-self.half), max(0, y-self.search-self.half)
        x1, y1 = min(w, x+self.search+self.half+1), min(h, y+self.search+self.half+1)
        window = gray[y0:y1, x0:x1]
        if window.shape[0] < self.template.shape[0] or window.shape[1] < self.template.shape[1]:
            raise ValueError("Ground-pin tip left the search window")
        scores = cv2.matchTemplate(window, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(scores)
        if score < self.min_score:
            raise ValueError("Ground-pin tip track lost")
        tip = np.array([x0+location[0]+self.half, y0+location[1]+self.half], float)
        self.last = tip
        return tip, float(score)


def tip_in_tool(reference):
    offset = np.asarray(reference.get("tip_in_tool_m"), float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Rigid ground-pin tip_in_tool_m is required")
    if not .02 <= np.linalg.norm(offset) <= .40:
        raise ValueError("Ground-pin tip_in_tool_m is outside the expected tool range")
    return offset


def measure_reference_rgbd(bgr, depth, reference, K, D, base_camera, tip_px=None):
    depth_m = depth_to_meters(depth)
    corners = np.asarray(reference["corners_px"], float)
    hole_px = np.asarray(reference["hole_px"], float)
    pose, _ = solve_panel(corners, reference["panel_width_m"], reference["panel_height_m"], K, D)
    normal, offset, plane_rms = fit_panel_plane(depth_m, corners, K, D, hole_px, tip_px, pose[:3, 0])
    hole_camera = ray_plane_point(hole_px, normal, offset, K, D)
    hole_base = (base_camera @ np.r_[hole_camera, 1])[:3]
    result = dict(hole_camera=hole_camera, hole_base=hole_base, hole_px=hole_px,
                  plane_rms_m=plane_rms, panel_normal=normal, panel_offset=offset)
    if reference.get("tip_in_tool_m") is not None:
        tool_camera = rigid(reference["T_tool_camera"])
        tip_camera = (np.linalg.inv(tool_camera) @ np.r_[tip_in_tool(reference), 1])[:3]
        result.update(tip_camera=tip_camera, tip_px=project([tip_camera], K, D)[0],
                      tip_front_m=float(offset - normal @ tip_camera),
                      tip_base=(base_camera @ np.r_[tip_camera, 1])[:3])
    return result


class GroundRgbdObserver:
    """Panel tracking for the hole, rigid tool kinematics for the tip."""

    def __init__(self, reference, reference_bgr):
        self.reference = reference
        self.panel = ReferencePanelTracker(reference, reference_bgr)
        self.tip_tool = tip_in_tool(reference)
        self.tool_camera = rigid(reference["T_tool_camera"])

    def observe(self, bgr, depth, stamp, K, D, base_camera, base_tool=None, initial_y_radius=.12):
        tracked = self.panel.observe(bgr, stamp, K, D, base_camera, initial_y_radius)
        depth_m = depth_to_meters(depth)
        live_corners = self.panel.last_corners
        pose_live, _ = solve_panel(live_corners, self.reference["panel_width_m"],
                                   self.reference["panel_height_m"], K, D, base_camera,
                                   self.panel.base_rotation, max_rms_px=3.)
        normal, offset, plane_rms = fit_panel_plane(
            depth_m, live_corners, K, D, tracked.hole_px, None, pose_live[:3, 0])
        hole_camera = ray_plane_point(tracked.hole_px, normal, offset, K, D)
        hole_base = (base_camera @ np.r_[hole_camera, 1])[:3]
        if base_tool is None:
            base_tool = rigid(base_camera) @ np.linalg.inv(self.tool_camera)
        else:
            base_tool = rigid(base_tool)
        tip_base = (base_tool @ np.r_[self.tip_tool, 1])[:3]
        tip_camera = (np.linalg.inv(rigid(base_camera)) @ np.r_[tip_base, 1])[:3]
        if tip_camera[2] <= .04:
            raise ValueError("Ground-pin tip is behind or too close to the camera")
        tip_px = project([tip_camera], K, D)[0]
        tip_front = float(offset - normal @ tip_camera)
        return GroundObservation(
            stamp, hole_base, hole_camera, tracked.hole_px, tracked.reprojection_rms_px, tracked.inliers,
            tip_base, tip_camera, tip_px, tip_front, plane_rms)


class LegacyGroundPointDetector:
    """The factory front-only ONNX model, using its existing exported 9-column schema.

    Preprocessing and output semantics follow task_handle/trt_inference.py and
    plug_insertion/dual_center_offset_detector.py. OpenCV DNN is used on this host
    to avoid modifying ROS Python or requiring TensorRT.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.net = cv2.dnn.readNetFromONNX(str(self.path))

    def detect(self, bgr, confidence=.35):
        h, w = bgr.shape[:2]
        scale = 640/max(h, w)
        rw, rh = round(w*scale), round(h*scale)
        pad_x, pad_y = (640-rw)/2, (640-rh)/2
        image = cv2.resize(bgr, (rw, rh))
        image = cv2.copyMakeBorder(image, round(pad_y-.1), round(pad_y+.1),
                                   round(pad_x-.1), round(pad_x+.1), cv2.BORDER_CONSTANT, value=(114,)*3)
        self.net.setInput(cv2.dnn.blobFromImage(image, 1/255, (640, 640), swapRB=True))
        output = self.net.forward()
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 9:
            raise ValueError(f"Expected factory front-only output [1,N,9], got {output.shape}")
        result = {}
        for row in sorted(output[0], key=lambda x: -float(x[4])):
            label = {0: "pin", 1: "hole"}.get(round(float(row[5])))
            if label is None or label in result or min(row[4], row[8]) < confidence:
                continue
            point = (row[6:8]-[pad_x, pad_y])/scale
            if np.isfinite(point).all() and np.all(point >= 0) and np.all(point < [w, h]):
                result[label] = point.tolist()
        return result
