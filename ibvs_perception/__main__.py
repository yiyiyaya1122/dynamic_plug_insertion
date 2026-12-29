"""Pure 2D IBVS perception ROS 2 node living in dynamic_plug_insertion.

Subscribes to RGB camera frames (/cam_0/color/image_rect_raw + camera_info),
optional /socket_follow/preview/observation (for external pixel seed/cross-check),
and /anyplug/perception/mode. Publishes IbvsFeatureObservation on
/anyplug/perception/ibvs_feature. Never touches robot motion.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
from time import monotonic

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from anyplug_interfaces.msg import IbvsFeatureObservation

from .tracker import (
    DEFAULT_REFERENCE_PATH,
    IbvsReference,
    LocalRoiHoleTracker,
    crop_centered_patch,
    load_reference,
    save_reference,
)


class IbvsPerceptionNode(Node):
    def __init__(
        self,
        *,
        camera_namespace: str = "/cam_0",
        reference_path: Path = DEFAULT_REFERENCE_PATH,
        feature_topic: str = "/anyplug/perception/ibvs_feature",
        mode_topic: str = "/anyplug/perception/mode",
        observation_topic: str = "/socket_follow/preview/observation",
        target_point: str = "P1",
        min_confidence: float = 0.65,
        prefer_socket_follow_px: bool = True,
    ):
        super().__init__("anyplug_ibvs_perception")
        self.bridge = CvBridge()
        self.reference_path = Path(reference_path).expanduser()
        self.reference = load_reference(self.reference_path)
        self.tracker = LocalRoiHoleTracker(self.reference, min_confidence=min_confidence)
        self.target_point = str(target_point or self.reference.target_point)
        self.prefer_socket_follow_px = bool(prefer_socket_follow_px)

        self.mode = "idle"
        self.intrinsics: tuple[float, float, float, float] | None = None
        self.frame_id = f"{camera_namespace.strip('/')}_color_optical_frame"

        self._sf_px: tuple[float, np.ndarray, float] | None = None  # (mono_t, uv, ncc)
        self._obs_ctx = None
        self._obs_node = None
        self._obs_exec = None

        self.pub = self.create_publisher(IbvsFeatureObservation, feature_topic, qos_profile_sensor_data)
        self.create_subscription(String, mode_topic, self._on_mode, 5)
        self.create_subscription(
            CameraInfo, f"{camera_namespace}/color/camera_info", self._on_camera_info, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, f"{camera_namespace}/color/image_rect_raw", self._on_image, qos_profile_sensor_data
        )

        self.observation_topic = str(observation_topic or "").strip()
        if self.observation_topic:
            self.create_subscription(
                String, self.observation_topic, self._on_socket_follow, qos_profile_sensor_data
            )
            if os.environ.get("ROS_LOCALHOST_ONLY", "0") == "1":
                self._init_lan_obs_listener()

        self.get_logger().info(
            f"IBVS perception ready: ref={self.reference_path} target_px={self.reference.target_px.round(2).tolist()} "
            f"depth={self.reference.approx_depth_m:.3f}m -> {feature_topic}"
        )

    def _init_lan_obs_listener(self):
        prev = os.environ.get("ROS_LOCALHOST_ONLY")
        os.environ["ROS_LOCALHOST_ONLY"] = "0"
        try:
            ctx = rclpy.Context()
            rclpy.init(context=ctx, signal_handler_options=SignalHandlerOptions.NO)
            obs_node = Node("anyplug_ibvs_sf_listener", context=ctx)
            obs_node.create_subscription(
                String, self.observation_topic, self._on_socket_follow, qos_profile_sensor_data
            )
            obs_exec = rclpy.executors.SingleThreadedExecutor(context=ctx)
            obs_exec.add_node(obs_node)
            self._obs_ctx = ctx
            self._obs_node = obs_node
            self._obs_exec = obs_exec
        finally:
            if prev is None:
                os.environ.pop("ROS_LOCALHOST_ONLY", None)
            else:
                os.environ["ROS_LOCALHOST_ONLY"] = prev

    def spin_extra(self):
        if self._obs_exec is not None:
            for _ in range(4):
                self._obs_exec.spin_once(timeout_sec=0.0)

    def shutdown_extra(self):
        if self._obs_exec is not None:
            self._obs_exec.shutdown()
            self._obs_exec = None
        if self._obs_node is not None:
            self._obs_node.destroy_node()
            self._obs_node = None
        if self._obs_ctx is not None:
            self._obs_ctx.try_shutdown()
            self._obs_ctx = None

    def _on_mode(self, msg: String):
        new_mode = str(msg.data or "idle").strip()
        if new_mode != self.mode:
            self.mode = new_mode
            if new_mode in ("idle", "ibvs"):
                self.tracker.reset()

    def _on_camera_info(self, msg: CameraInfo):
        k = msg.k
        if len(k) == 9 and k[0] > 0 and k[4] > 0:
            self.intrinsics = (float(k[0]), float(k[4]), float(k[2]), float(k[5]))
        if msg.header.frame_id:
            self.frame_id = msg.header.frame_id

    def _on_socket_follow(self, msg: String):
        try:
            data = json.loads(msg.data)
            if not data.get("pixel_valid"):
                return
            if self.target_point == "center":
                uv = data.get("center_px")
            else:
                uv = (data.get("holes_px") or {}).get(self.target_point)
            if uv is None or len(uv) != 2:
                return
            arr = np.asarray(uv, dtype=float)
            ncc = float(data.get("ncc", 0.0))
            if np.isfinite(arr).all() and np.isfinite(ncc) and ncc >= 0.60:
                self._sf_px = (monotonic(), arr, ncc)
        except Exception:
            return

    def _on_image(self, msg: Image):
        out = IbvsFeatureObservation()
        out.header = msg.header
        if not out.header.frame_id:
            out.header.frame_id = self.frame_id
        out.mode = self.reference.mode
        out.target_px = [float(self.reference.target_px[0]), float(self.reference.target_px[1])]
        out.approx_depth_m = float(self.reference.approx_depth_m)
        if self.intrinsics is not None:
            out.fx, out.fy, out.cx, out.cy = self.intrinsics
        else:
            out.fx = out.fy = out.cx = out.cy = 0.0

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        except Exception as exc:
            out.valid = False
            out.detail = f"cv_bridge error: {exc}"
            self.pub.publish(out)
            return

        now_m = monotonic()
        sf = self._sf_px
        if sf is not None and now_m - sf[0] <= 0.08:
            self.tracker.seed(sf[1])

        current_px, conf, detail = self.tracker.track(gray)
        if current_px is None and self.prefer_socket_follow_px and sf is not None and now_m - sf[0] <= 0.08:
            current_px = sf[1].copy()
            conf = float(sf[2])
            detail = f"socket_follow_px(ncc={conf:.3f})"

        if current_px is None:
            out.valid = False
            out.confidence = float(conf)
            out.detail = detail
            self.pub.publish(out)
            return

        err = current_px - self.reference.target_px
        out.valid = True
        out.current_px = [float(current_px[0]), float(current_px[1])]
        out.error_px = [float(err[0]), float(err[1])]
        out.angle_error_deg = 0.0
        out.confidence = float(conf)
        out.detail = f"{detail} err=({err[0]:+.2f},{err[1]:+.2f})px"
        self.pub.publish(out)


def run_teach(args) -> int:
    """Capture 15 frames at the taught 12 mm pre-insertion pose and save IBVS reference."""
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node("anyplug_ibvs_teach")
    bridge = CvBridge()
    grays: list[np.ndarray] = []
    sf_uvs: list[np.ndarray] = []

    def on_img(msg: Image):
        if len(grays) < 15:
            bgr = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    node.create_subscription(Image, f"{args.camera_namespace}/color/image_rect_raw", on_img, qos_profile_sensor_data)

    obs_ctx = obs_node = obs_exec = None
    if args.px is None and args.observation_topic:
        def on_sf(msg: String):
            try:
                d = json.loads(msg.data)
                if not d.get("pixel_valid"):
                    return
                uv = d.get("center_px") if args.target_point == "center" else (d.get("holes_px") or {}).get(args.target_point)
                if uv is not None and len(uv) == 2 and np.isfinite(uv).all():
                    sf_uvs.append(np.asarray(uv, dtype=float))
            except Exception:
                pass

        prev = os.environ.get("ROS_LOCALHOST_ONLY")
        os.environ["ROS_LOCALHOST_ONLY"] = "0"
        try:
            obs_ctx = rclpy.Context()
            rclpy.init(context=obs_ctx, signal_handler_options=SignalHandlerOptions.NO)
            obs_node = Node("anyplug_ibvs_teach_sf", context=obs_ctx)
            obs_node.create_subscription(String, args.observation_topic, on_sf, qos_profile_sensor_data)
            obs_exec = rclpy.executors.SingleThreadedExecutor(context=obs_ctx)
            obs_exec.add_node(obs_node)
        finally:
            if prev is None:
                os.environ.pop("ROS_LOCALHOST_ONLY", None)
            else:
                os.environ["ROS_LOCALHOST_ONLY"] = prev

    exec_main = rclpy.executors.SingleThreadedExecutor()
    exec_main.add_node(node)
    deadline = monotonic() + 5.0
    try:
        while monotonic() < deadline and (len(grays) < 15 or (args.px is None and len(sf_uvs) < 10)):
            exec_main.spin_once(timeout_sec=0.05)
            if obs_exec is not None:
                obs_exec.spin_once(timeout_sec=0.02)
    finally:
        if obs_exec is not None:
            obs_exec.shutdown()
            obs_node.destroy_node()
            obs_ctx.try_shutdown()
        exec_main.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()

    if not grays:
        raise RuntimeError(f"No images received on {args.camera_namespace}/color/image_rect_raw")
    if args.px is not None:
        target_px = np.asarray(args.px, dtype=float)
    elif sf_uvs:
        target_px = np.median(np.vstack(sf_uvs), axis=0)
    else:
        raise RuntimeError("No valid target pixel received from /socket_follow/preview/observation (or pass --px u v)")

    patch = crop_centered_patch(grays[-1], target_px, radius=args.patch_radius)
    ref = IbvsReference(
        target_px=target_px,
        approx_depth_m=float(args.depth_m),
        template_gray=patch,
        target_point=args.target_point,
        detail=f"taught from {len(grays)} frames, {len(sf_uvs)} sf_px samples",
    )
    out_path = save_reference(args.reference, ref)
    print(f"Saved IBVS reference to {out_path}")
    print(f"  target_px = [{target_px[0]:.2f}, {target_px[1]:.2f}], approx_depth_m = {args.depth_m:.3f}, patch = {patch.shape}")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-namespace", default="/cam_0")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--feature-topic", default="/anyplug/perception/ibvs_feature")
    parser.add_argument("--mode-topic", default="/anyplug/perception/mode")
    parser.add_argument("--observation-topic", default="/socket_follow/preview/observation")
    parser.add_argument("--target-point", default="P1", choices=["P1", "P2", "P3", "center"])
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--teach", action="store_true", help="Teach and save IBVS reference at current 12 mm pose")
    parser.add_argument("--px", nargs=2, type=float, help="Manual target pixel [u, v] for --teach")
    parser.add_argument("--depth-m", type=float, default=0.19, help="Approximate camera-to-socket depth (m) for --teach")
    parser.add_argument("--patch-radius", type=int, default=24, help="Half-size of local ROI template patch in pixels")
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.teach:
        raise SystemExit(run_teach(args))

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    exiting = False

    def request_exit(*_):
        nonlocal exiting
        exiting = True

    signal.signal(signal.SIGINT, request_exit)
    signal.signal(signal.SIGTERM, request_exit)

    node = IbvsPerceptionNode(
        camera_namespace=args.camera_namespace,
        reference_path=args.reference,
        feature_topic=args.feature_topic,
        mode_topic=args.mode_topic,
        observation_topic=args.observation_topic,
        target_point=args.target_point,
        min_confidence=args.min_confidence,
    )
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while not exiting:
            node.spin_extra()
            executor.spin_once(timeout_sec=0.02)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.shutdown_extra()
        node.destroy_node()
        executor.shutdown()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
