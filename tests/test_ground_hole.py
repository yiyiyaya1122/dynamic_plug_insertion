"""Ground-hole detection and metric pose without a taught panel reference."""
import cv2
import numpy as np
from algorithms.vision.ground_hole import GroundHoleObserver, detect_ground_hole, measure_hole_pose
from algorithms.vision.ground_pin import project


def socket_scene():
    K = np.float64([[600, 0, 320], [0, 600, 240], [0, 0, 1]])
    D = np.zeros(5)
    depth_m = 0.16
    hole_camera = np.array([0.00, 0.022, depth_m])
    pair_camera = np.array([[-0.008, -0.002, depth_m], [0.008, -0.002, depth_m]])
    hole_px = project([hole_camera], K, D)[0]
    pair_px = project(pair_camera, K, D)
    bgr = np.full((480, 640, 3), 25, np.uint8)
    cv2.rectangle(bgr, (230, 150), (410, 360), (210, 210, 210), -1)
    for pixel in pair_px:
        x, y = np.rint(pixel).astype(int)
        cv2.rectangle(bgr, (x - 3, y - 8), (x + 3, y + 8), (18, 18, 18), -1)
    hx, hy = np.rint(hole_px).astype(int)
    cv2.circle(bgr, (hx, hy), 6, (12, 12, 12), -1)
    depth = np.zeros((480, 640), np.uint16)
    depth[150:361, 230:411] = int(round(depth_m * 1000))
    cv2.circle(depth, (hx, hy), 6, int(round(depth_m * 1000)) + 20, -1)
    base_camera = np.eye(4)
    tip_tool = np.array([0.0, 0.0, 0.12])
    tool = np.eye(4)
    tool_camera = np.eye(4)
    return tool, tool_camera, base_camera, K, D, bgr, depth, hole_px, hole_camera, tip_tool


def test_detects_ground_hole_below_upper_pair():
    *_, bgr, _, hole_px, _, _ = socket_scene()
    detection = detect_ground_hole(bgr)
    assert np.linalg.norm(detection.hole_px - hole_px) < 2.
    assert detection.pair_px[0, 0] < detection.pair_px[1, 0]


def test_hole_pose_uses_face_plane_not_hole_bottom():
    tool, tool_camera, base_camera, K, D, bgr, depth, _, hole_camera, tip_tool = socket_scene()
    pose = measure_hole_pose(bgr, depth, K, D, base_camera)
    assert np.linalg.norm(pose.hole_camera - hole_camera) < .003
    assert pose.plane_rms_m < .002
    assert pose.T_base_socket[2, 0] > .95
    observer = GroundHoleObserver(tip_tool, tool_camera)
    obs = observer.observe(bgr, depth, 1., K, D, base_camera, tool)
    assert np.linalg.norm(obs.hole_camera - hole_camera) < .003
    assert np.linalg.norm(obs.tip_base - (tool @ np.r_[tip_tool, 1])[:3]) < .002
    assert obs.tip_front_m > .015
    assert obs.entry_source == "ground_hole"
