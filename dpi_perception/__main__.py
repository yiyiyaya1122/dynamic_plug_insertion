"""Pure perception ROS 2 node for AnyPlug Control Center.

Subscribes only to RGB, aligned depth, CameraInfo, and optional perception mode
(/anyplug/perception/mode). Publishes SocketTargetObservation in the camera
optical frame with the original color exposure timestamp. Never touches arm
motion, hand-eye calibration, or TCP offsets.
"""
from __future__ import annotations

import argparse
from collections import deque
import signal
import numpy as np
from scipy.spatial.transform import Rotation

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from anyplug_interfaces.msg import SocketTargetObservation
from algorithms.vision.ground_hole import (
    detect_ground_hole,
    fit_face_plane,
    measure_hole_pose,
    ray_plane_point,
)
from algorithms.vision.pin_entry import pair_and_hole


class CameraNearFieldLock:
    """Camera-frame pair-to-PE offset freezer for S2 near-field occlusion handling."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.samples: deque[tuple[float, np.ndarray, float]] = deque(maxlen=10)
        self.offset_cam: np.ndarray | None = None
        self.spacing_m: float | None = None
        self.checked_at: float | None = None

    def observe(self, bgr, depth, stamp_s: float, K: np.ndarray, D: np.ndarray) -> dict:
        pair_px, direct_px = pair_and_hole(bgr)
        # Fit surrounding face plane using a synthetic HoleDetection when needed.
        hole_seed = direct_px if direct_px is not None else (pair_px.mean(axis=0) + np.array([0.0, 26.0]))
        try:
            det = detect_ground_hole(bgr)
        except Exception:
            from algorithms.vision.ground_hole import HoleDetection
            det = HoleDetection(hole_px=hole_seed, pair_px=pair_px, panel_corners_px=np.zeros((4, 2)))
        normal, offset, rms, _ = fit_face_plane(bgr, depth, det, K, D)
        if not np.isfinite(rms) or rms > 0.0025:
            raise ValueError("S2 face depth unreliable")
        p_left = ray_plane_point(pair_px[0], normal, offset, K, D)
        p_right = ray_plane_point(pair_px[1], normal, offset, K, D)
        pair_center = 0.5 * (p_left + p_right)
        width_m = float(np.linalg.norm(p_right - p_left))
        direct_cam = ray_plane_point(direct_px, normal, offset, K, D) if direct_px is not None else None

        if self.offset_cam is None:
            if direct_cam is None:
                raise ValueError("S2 near_lock needs a directly visible PE hole to initialize")
            delta = direct_cam - pair_center
            self.samples.append((stamp_s, delta, width_m))
            if len(self.samples) < 6 or stamp_s - self.samples[0][0] < 0.16:
                return {
                    "hole_cam": direct_cam,
                    "rms_m": float(rms),
                    "source": "direct_hole",
                    "consistency_m": float("nan"),
                    "normal_cam": normal,
                }
            deltas = np.array([s[1] for s in self.samples], dtype=float)
            widths = np.array([s[2] for s in self.samples], dtype=float)
            if float(np.max(np.ptp(deltas, axis=0))) > 0.0008:
                raise ValueError("S2 pair-to-PE offset unstable")
            self.offset_cam = np.median(deltas, axis=0)
            self.spacing_m = float(np.median(widths))

        if abs(width_m - self.spacing_m) > 0.00065:
            raise ValueError("S2 upper slot scale changed")
        hole_cam = pair_center + self.offset_cam
        check_m = float("nan")
        source = "pair"
        if direct_cam is not None:
            check_m = float(np.linalg.norm(direct_cam - hole_cam))
            if not np.isfinite(check_m) or check_m > 0.0008:
                raise ValueError("S2 PE disagrees with frozen geometry")
            self.checked_at = stamp_s
            source = "pair_checked"
        elif self.checked_at is None or stamp_s - self.checked_at > 6.0:
            raise ValueError("S2 PE occlusion timeout")
        return {
            "hole_cam": hole_cam,
            "rms_m": float(rms),
            "source": source,
            "consistency_m": check_m,
            "normal_cam": normal,
        }


class DpiPerceptionNode(Node):
    def __init__(self, *, camera_namespace: str = "/cam_0",
                 target_topic: str = "/anyplug/perception/socket_target",
                 mode_topic: str = "/anyplug/perception/mode"):
        super().__init__("dpi_perception_node")
        ns = camera_namespace.rstrip("/")
        self.bridge = CvBridge()
        self.K: np.ndarray | None = None
        self.D: np.ndarray | None = None
        self.optical_frame: str = ""
        self.depths: deque[tuple[float, Image]] = deque(maxlen=15)
        self.mode = "coarse"
        self.near_lock = CameraNearFieldLock()

        self.pub = self.create_publisher(SocketTargetObservation, target_topic, 10)
        self.create_subscription(CameraInfo, f"{ns}/color/camera_info", self._on_info, qos_profile_sensor_data)
        self.create_subscription(Image, f"{ns}/aligned_depth_to_color/image_raw", self._on_depth, qos_profile_sensor_data)
        self.create_subscription(Image, f"{ns}/color/image_rect_raw", self._on_color, qos_profile_sensor_data)
        self.create_subscription(String, mode_topic, self._on_mode, 5)
        self.get_logger().info(f"dpi_perception listening on {ns} -> publishing {target_topic}")

    def _on_mode(self, msg: String):
        new_mode = msg.data.strip() or "coarse"
        if new_mode != self.mode:
            self.mode = new_mode
            self.near_lock.reset()

    def _on_info(self, msg: CameraInfo):
        self.K = np.asarray(msg.k, dtype=float).reshape(3, 3)
        self.D = np.zeros(5, dtype=float)  # image_rect_raw is already rectified
        self.optical_frame = msg.header.frame_id

    def _on_depth(self, msg: Image):
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.depths.append((stamp, msg))

    def _match_depth(self, stamp_s: float) -> Image | None:
        if not self.depths:
            return None
        best_t, best_msg = min(self.depths, key=lambda item: abs(item[0] - stamp_s))
        if abs(best_t - stamp_s) > 0.05:
            return None
        return best_msg

    def _on_color(self, msg: Image):
        out = SocketTargetObservation()
        out.header = msg.header
        if self.optical_frame:
            out.header.frame_id = self.optical_frame
        out.has_velocity = False
        out.velocity_m_s = [0.0, 0.0, 0.0]
        out.plane_rms_m = float("nan")
        out.consistency_error_m = float("nan")

        if self.K is None or self.D is None:
            out.valid = False
            out.source = "uninitialized"
            out.detail = "Waiting for CameraInfo"
            self.pub.publish(out)
            return

        stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        depth_msg = self._match_depth(stamp_s)
        if depth_msg is None:
            out.valid = False
            out.source = "no_depth"
            out.detail = "No synchronized aligned depth frame"
            self.pub.publish(out)
            return

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
            if self.mode == "near_lock":
                res = self.near_lock.observe(bgr, depth, stamp_s, self.K, self.D)
                hole_cam = res["hole_cam"]
                out.source = res["source"]
                out.plane_rms_m = res["rms_m"]
                out.consistency_error_m = res["consistency_m"]
                quat = [0.0, 0.0, 0.0, 1.0]
            else:
                hp = measure_hole_pose(bgr, depth, self.K, self.D, np.eye(4))
                hole_cam = hp.hole_camera
                out.source = "direct_hole"
                out.plane_rms_m = float(hp.plane_rms_m)
                out.consistency_error_m = float("nan")
                quat = Rotation.from_matrix(hp.T_base_socket[:3, :3]).as_quat().tolist()

            out.valid = True
            out.pose.position.x = float(hole_cam[0])
            out.pose.position.y = float(hole_cam[1])
            out.pose.position.z = float(hole_cam[2])
            out.pose.orientation.x = float(quat[0])
            out.pose.orientation.y = float(quat[1])
            out.pose.orientation.z = float(quat[2])
            out.pose.orientation.w = float(quat[3])
            out.detail = "ok"
        except Exception as exc:
            out.valid = False
            out.source = "error"
            out.detail = str(exc)
        self.pub.publish(out)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-namespace", default="/cam_0")
    parser.add_argument("--target-topic", default="/anyplug/perception/socket_target")
    parser.add_argument("--mode-topic", default="/anyplug/perception/mode")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    exiting = False

    def request_exit(*_):
        nonlocal exiting
        exiting = True

    signal.signal(signal.SIGINT, request_exit)
    signal.signal(signal.SIGTERM, request_exit)
    node = DpiPerceptionNode(
        camera_namespace=args.camera_namespace,
        target_topic=args.target_topic,
        mode_topic=args.mode_topic,
    )
    try:
        while not exiting:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
