import cv2
import numpy as np
import pytest

from algorithms.control.y_follow import SingleAxisYFollower, YFollowerConfig
from algorithms.vision.socket_pose import COMBINATION_FIVE, detect_panels
from algorithms.vision.socket_rgb_flow import SocketRGBFlow


K = np.array([[392., 0, 320.], [0, 392., 240.], [0, 0, 1.]])
D = np.zeros(5)


def socket(x_shift=0, y_shift=0):
    image = np.full((480, 640, 3), 36, np.uint8)
    x0, y0 = 240 + x_shift, 160 + y_shift
    cv2.rectangle(image, (x0, y0), (x0 + 140, y0 + 140), (230, 230, 230), -1)
    for u, v in COMBINATION_FIVE:
        x, y = np.rint(np.array([u, v]) * 140).astype(int) + [x0, y0]
        cv2.rectangle(image, (x - 3, y - 6), (x + 3, y + 6), (30, 30, 30), -1)
    return image


def seed():
    rgb = socket()
    panel, = detect_panels(rgb)
    pixel = panel.slots[-3:].mean(axis=0)
    base = np.eye(4)
    point = 0.3 * np.linalg.solve(K, [*pixel, 1])
    flow = SocketRGBFlow(K, D)
    flow.seed(rgb, 1.0, panel, base, point)
    assert flow.anchor_s == 1.0
    return flow, base, point


def test_flow_recovers_base_y_with_exposure_time_wrist_compensation():
    flow, base, point = seed()
    # Pixel motion combines +7 px of target motion and -4 px of camera motion.
    base[1, 3] = 4 * point[2] / K[1, 1]
    result = flow.update(socket(y_shift=3), 1.033, base)
    assert result is not None
    assert result.y_m - point[1] == pytest.approx(7 * point[2] / K[1, 1], abs=0.00015)
    assert result.anchor_s == 1.0 and result.inliers >= 6


def test_static_base_y_during_camera_motion():
    flow, base, point = seed()
    base[1, 3] = -6 * point[2] / K[1, 1]
    result = flow.update(socket(y_shift=6), 1.033, base)
    assert result is not None and result.y_m == pytest.approx(point[1], abs=0.00015)


@pytest.mark.parametrize("image", [socket(x_shift=-180), socket(x_shift=15)])
def test_flow_rejects_neighbor_and_off_axis_motion(image):
    flow, base, _ = seed()
    assert flow.update(image, 1.033, base) is None
    assert flow.update(socket(), 1.066, base) is None


def test_flow_requires_periodic_depth_anchor():
    flow, base, _ = seed()
    for stamp in (1.05, 1.10, 1.15, 1.20):
        assert flow.update(socket(), stamp, base) is not None
    assert flow.update(socket(), 1.25, base) is None


def test_follower_uses_fast_position_and_trusted_velocity_and_never_resumes_on_flow():
    follower = SingleAxisYFollower(0.0, 0.0, YFollowerConfig(velocity_lpf_alpha=1.0))
    follower.update_observation(1.0, 0.0, 0.020)
    follower.update_rgb_feedback(1.03, 0.002, 1.0, 1.15)
    out = follower.step(1.04, 0.04, 0.0)
    assert out.position_source == "rgb_flow"
    assert out.v_ff_m_s == pytest.approx(0.020)
    assert out.y_target_m == pytest.approx(0.0022)
    assert follower.step(1.16, 0.04, 0.0).position_source == "rgbd"
    follower.update_observation(1.17, 0.003, 0.020)
    follower.update_rgb_feedback(1.19, 0.004, 1.0, 1.30)
    assert follower.step(1.20, 0.04, 0.0).position_source == "rgbd"
    follower.mark_target_lost()
    follower.update_rgb_feedback(1.22, 0.004, 1.17, 1.34)
    assert follower.step(1.24, 0.04, 0.0).reason == "target_lost"
