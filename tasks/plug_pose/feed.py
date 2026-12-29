"""Read-only D405 source. All stored depth samples are millimetres."""
from collections import deque
import threading
import time
import numpy as np
from tasks.tcp_projection.__main__ import camera_model


class Feed:
    def __init__(self, geo):
        import rclpy
        from sensor_msgs.msg import CameraInfo, Image
        from rclpy.qos import qos_profile_sensor_data as qos
        from cv_bridge import CvBridge
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("plug_pose_viewer")
        self.frames = deque(maxlen=15)
        self.lock = threading.Lock()
        self.pending = [deque(maxlen=10), deque(maxlen=10)]
        self.info = None
        self.error = "等待 RGB、对齐深度和 CameraInfo"
        self.geo = geo
        self.bridge = CvBridge()
        ns = "/"+geo["frame"].removesuffix("_color_optical_frame")
        self.node.create_subscription(CameraInfo, geo["info_topic"] or ns+"/color/camera_info",
                                      lambda m: setattr(self, "info", m), qos)
        for i, topic in enumerate((geo["color_topic"] or ns+"/color/image_rect_raw",
                                   ns+"/aligned_depth_to_color/image_raw")):
            self.node.create_subscription(Image, topic, lambda m, i=i: self.receive(m, i), qos)
        self.arm = None
        if geo["parent"] == "dobot_tool0":
            try:
                from tasks.socket_tracking.dobot_feedback import DobotFeedback, FEED_TOPIC, GET_POSE
                from tasks.socket_tracking.__main__ import FeedbackBuffer
                self.arm = DobotFeedback(self.node, FeedbackBuffer(), FEED_TOPIC, GET_POSE, 0.)
            except ImportError as exc:
                print("无可用法兰反馈，仅显示相机和法兰系", exc)
        def spin():
            try:
                rclpy.spin(self.node)
            except rclpy.executors.ExternalShutdownException:
                pass
        self.thread = threading.Thread(target=spin, daemon=True)
        self.thread.start()

    def receive(self, msg, index):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        self.pending[index].append((stamp, msg))
        if self.info is None or not all(self.pending):
            return
        a, b = self.pending
        while a and b:
            t, rgb = a[0]
            u, depth = b[0]
            if abs(t-u) > .015:
                self.pending[int(u<t)].popleft()
                self.error = "RGB / Depth 时间差超过 15 ms"
                continue
            a.popleft()
            b.popleft()
            try:
                K, D = camera_model(self.info, self.geo)
                if (rgb.header.frame_id != self.geo["frame"] or
                        depth.header.frame_id != self.geo["frame"] or
                        (rgb.width, rgb.height) != (self.info.width, self.info.height) or
                        (rgb.width, rgb.height) != (depth.width, depth.height) or
                        [rgb.width, rgb.height] != self.geo["size"] or
                        not np.allclose(K, self.geo["K"], atol=.5)):
                    raise ValueError("RGB-D 坐标系、尺寸或内参与手眼标定不匹配")
                if depth.encoding not in ("16UC1", "32FC1"):
                    raise ValueError("深度编码无效")
                color = self.bridge.imgmsg_to_cv2(rgb, "bgr8")
                z = self.bridge.imgmsg_to_cv2(depth).astype(np.float32)
                if depth.encoding == "32FC1":
                    z *= 1000
                with self.lock:
                    if self.frames and (t <= self.frames[-1][1] or t-self.frames[-1][1] > .25):
                        self.frames.clear()
                    self.frames.append((time.monotonic(), t, color, z, K, D))
                self.error = ""
            except Exception as exc:
                self.error = str(exc)

    def read(self, n=1):
        with self.lock:
            frames = list(self.frames)[-n:]
        if len(frames) < n or time.monotonic()-frames[-1][0] > .6:
            raise ValueError(self.error or "等待新鲜且连续的 RGB-D 帧")
        _, _, color, _, K, D = frames[-1]
        return dict(rgb=color, depth=np.stack([f[3] for f in frames]), K=K, D=D,
                    stamps=np.array([f[1] for f in frames]), first=frames[0][2],
                    calibration=self.geo["calibration_sha256"])

    def flange(self):
        arm = self.arm
        if arm is not None and arm.state == "dobot_feedback_ready" and arm.recent:
            stamp, pose, _ = arm.recent[-1]
            if 0 <= arm.now()-stamp < .15 and (arm.frame_source == "feed_ids" or
                    (arm.verified_at is not None and 0 <= arm.now()-arm.verified_at < 5)):
                return pose.copy()

    def close(self):
        import rclpy
        rclpy.try_shutdown()
        self.thread.join(2)
        self.node.destroy_node()
