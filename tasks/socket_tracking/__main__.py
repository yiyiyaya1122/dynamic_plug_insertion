"""Run the live tracker on ROS 2. See docs/LIVE_SOCKET_TRACKING.md."""
import argparse
from bisect import bisect_left
from collections import deque
from datetime import datetime
import json
import signal
from pathlib import Path
import queue
import threading
import time

import cv2
import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from algorithms.vision.socket_pose import SOCKET_FRAME_CONVENTION, PanelLock, PoseHistory, RegisteredDepth, detect_panels
from algorithms.vision.socket_rgb_flow import RGB_MAX_AGE_S, SocketRGBFlow
from interfaces.frames import quaternion_xyzw_of, transform

from .dashboard import DashboardHub, DashboardServer
from .dobot_feedback import BASE_FRAME as DOBOT_BASE
from .dobot_feedback import FEED_TOPIC as DOBOT_FEED
from .dobot_feedback import GET_POSE, TOOL_FRAME, DobotFeedback, pose_difference
from .dobot_sweep import DobotSweep
from .dobot_y_servo import DobotYServo
from .moving_validation import MovingSocketValidation
from .static_validation import StaticSocketValidation


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def xyz(msg):
    return msg.x, msg.y, msg.z


def pose_matrix(position, orientation):
    return transform(xyz(position), (*xyz(orientation), orientation.w))


def read_handeye(path, method, camera_frame_override, dobot=False):
    data = json.loads(path.read_text())
    if data["calibration_mode"] != "eye-in-hand" or data["result_transform"] != "T_tcp_camera":
        raise ValueError("Hand-eye must provide T_tcp_camera for an eye-in-hand installation")
    if dobot and (data.get("arm_model"), data.get("robot_base_frame"), data.get("robot_tool_reference")) != (
        "dobot_pulsa7", DOBOT_BASE, TOOL_FRAME,
    ):
        raise ValueError("Dobot tracking requires a PULSA 7 calibration recorded with User 0 / Tool 0")
    method = method or data["recommended_method"]
    selected = data["methods"][method]
    matrix = np.asarray(selected["T_tcp_camera"], float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Hand-eye matrix must be finite and 4x4")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1]) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)):
        raise ValueError("Hand-eye matrix is not a rigid transform")
    return matrix, camera_frame_override or data["camera_optical_frame"], method


class FeedbackBuffer:
    def __init__(self):
        self.samples = deque(maxlen=400)

    def add(self, stamp, pose):
        if not self.samples or stamp > self.samples[-1][0]:
            self.samples.append((stamp, pose))

    def needs_newer(self, stamp):
        return bool(self.samples) and self.samples[-1][0] < stamp

    def at(self, stamp, max_gap_s=0.08):
        i = bisect_left([s[0] for s in self.samples], stamp)
        if i < len(self.samples) and self.samples[i][0] == stamp:
            return self.samples[i][1]
        if i == 0 or i == len(self.samples):
            return None
        before, first = self.samples[i - 1]
        after, second = self.samples[i]
        if after - before > max_gap_s:
            return None
        fraction = (stamp - before) / (after - before)
        rotations = Rotation.from_matrix([first[:3, :3], second[:3, :3]])
        interpolated = np.eye(4)
        interpolated[:3, :3] = Slerp([0, 1], rotations)(fraction).as_matrix()
        interpolated[:3, 3] = (1 - fraction) * first[:3, 3] + fraction * second[:3, 3]
        return interpolated


class SocketTracker(Node):
    def __init__(self, args):
        super().__init__("socket_tracker")
        self.args = args
        self.bridge = CvBridge()
        self.lock = PanelLock(args.side, args.loss_timeout)
        self.histories = {"camera": PoseHistory(args.velocity_window), "base": PoseHistory(args.velocity_window)}
        self.infos = {}
        self.factory_extrinsics = None
        self.registration = None
        self.registration_key = None
        self.pending = None
        self.pending_rgb = None
        self.last_capture = 0.0
        self.pair_count = 0
        self.replaced_pairs = 0
        self.next_heartbeat = 0.0
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.feedback = FeedbackBuffer()
        self.handeye = None
        self.dobot = None
        self.validation = None
        self.moving_validation = None
        self.y_servo = None
        self.y_servo_timer = None
        self.y_servo_ui_managed = False
        self.last_real_error = None
        self.last_real_run_dir = None
        self._ui_commands = queue.Queue()
        self.sweep = None
        self.ui_hub = None
        self.ui_server = None

        if args.handeye:
            self.handeye = read_handeye(
                args.handeye, args.handeye_method, args.handeye_camera_frame, dobot=args.tcp_type == "dobot-feed",
            )
            if args.tcp_type == "dobot-feed":
                self.dobot = DobotFeedback(
                    self, self.feedback, args.tcp_topic, args.dobot_pose_service, args.dobot_feedback_delay_ms / 1000,
                )
            else:
                message = PoseStamped
                if args.tcp_type == "flexiv":
                    from flexiv_ros2_interfaces.msg import FlexivTcpState
                    message = FlexivTcpState
                self.create_subscription(message, args.tcp_topic, self._feedback, qos_profile_sensor_data)

        for key, topic in (
            ("color", args.color_info or args.camera_namespace + "/color/camera_info"),
            ("depth", args.depth_info or args.camera_namespace + "/depth/camera_info"),
        ):
            self.create_subscription(
                CameraInfo, topic, lambda msg, key=key: self._info(key, msg), qos_profile_sensor_data,
            )
        if not args.depth_topic and not args.color_topic:
            try:
                from realsense2_camera_msgs.msg import Extrinsics
            except ImportError:
                self.get_logger().info("RealSense message package unavailable. Looking up depth-to-color TF.")
            else:
                self.create_subscription(
                    Extrinsics, args.camera_namespace + "/extrinsics/depth_to_color", self._extrinsics,
                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                )
        color = args.color_topic or args.camera_namespace + "/color/image_rect_raw"
        depth = args.depth_topic or args.camera_namespace + "/depth/image_rect_raw"
        self.color = message_filters.Subscriber(self, Image, color, qos_profile=qos_profile_sensor_data)
        self.depth = message_filters.Subscriber(self, Image, depth, qos_profile=qos_profile_sensor_data)
        self.matcher = message_filters.ApproximateTimeSynchronizer([self.color, self.depth], 12, args.sync_slop)
        self.matcher.registerCallback(self._on_pair)
        if args.rgb_fast_feedback:
            self.color.registerCallback(self._on_rgb)
            self.create_timer(0.01, self._tick_rgb)
        self.poses = {
            frame: self.create_publisher(PoseStamped, f"~/pose_{frame}", 5) for frame in self.histories
        }
        self.twists = {
            frame: self.create_publisher(TwistStamped, f"~/twist_{frame}", 5) for frame in self.histories
        }
        self.status = self.create_publisher(String, "~/status", 10)
        self.servo_status = self.create_publisher(String, "~/servo_status", 10)
        self.debug = self.create_publisher(Image, "~/debug_image", qos_profile_sensor_data)
        self.create_service(Trigger, "~/reset", self._reset)
        if args.ui_port is not None:
            self.ui_hub = DashboardHub()
            if self.dobot is not None:
                self.ui_hub.set_real_controller(self)
            self.ui_server = DashboardServer(self.ui_hub, host=args.ui_host, port=args.ui_port)
            url = self.ui_server.start()
            self.get_logger().info(f"Live tracking UI available at {url}")
        self.started = time.monotonic()
        self.last_pair = None
        if args.validate_static_socket:
            metadata = {
                "socket_frame_convention": SOCKET_FRAME_CONVENTION,
                "handeye": str(args.handeye.resolve()), "method": self.handeye[2],
                "handeye_transform": self.handeye[0].tolist(), "camera_optical_frame": self.handeye[1],
                "base_frame": args.base_frame, "feedback_type": args.tcp_type, "feedback_topic": args.tcp_topic,
                "target_side": args.side, "color_topic": color, "depth_topic": depth,
                "velocity_window_s": args.velocity_window, "baseline_duration_s": args.baseline_seconds,
                "measurement_duration_s": args.validate_static_socket,
                "motion_mode": ("manual" if args.dobot_sweep_y_mm is None
                                else "dobot_execute" if args.execute_dobot_sweep else "dobot_preview"),
            }
            self.validation = StaticSocketValidation(
                args.validation_output, args.validate_static_socket, args.baseline_seconds,
                args.baseline_timeout, metadata, self.get_logger().info,
            )
            if args.dobot_sweep_y_mm is not None:
                self.sweep = DobotSweep(
                    self, self.dobot, args.dobot_sweep_y_mm, args.dobot_sweep_speed_mm_s, args.execute_dobot_sweep,
                )
        elif args.validate_moving_socket:
            metadata = {
                "socket_frame_convention": SOCKET_FRAME_CONVENTION,
                "handeye": str(args.handeye.resolve()) if args.handeye else None,
                "method": self.handeye[2] if self.handeye else None,
                "handeye_transform": self.handeye[0].tolist() if self.handeye else None,
                "camera_optical_frame": self.handeye[1] if self.handeye else None,
                "base_frame": args.base_frame, "feedback_type": args.tcp_type, "feedback_topic": args.tcp_topic,
                "target_side": args.side, "color_topic": color, "depth_topic": depth,
                "line_axis": args.line_axis,
                "velocity_window_s": args.velocity_window, "baseline_duration_s": args.baseline_seconds,
                "measurement_duration_s": args.validate_moving_socket,
                "reference_stroke_mm": args.reference_stroke_mm,
                "reference_leg_time_s": args.reference_leg_time_s,
                "reference_speed_mm_s": args.reference_speed_mm_s,
            }
            self.moving_validation = MovingSocketValidation(
                args.validation_output, args.validate_moving_socket, args.baseline_seconds,
                args.baseline_timeout, metadata, self.get_logger().info,
                axis_index="xyz".index(args.line_axis),
                reference_stroke_mm=args.reference_stroke_mm,
                reference_leg_time_s=args.reference_leg_time_s,
                reference_speed_mm_s=args.reference_speed_mm_s,
            )
        elif args.follow_y_seconds:
            metadata = {
                "socket_frame_convention": SOCKET_FRAME_CONVENTION,
                "handeye": str(args.handeye.resolve()), "method": self.handeye[2],
                "handeye_transform": self.handeye[0].tolist(), "camera_optical_frame": self.handeye[1],
                "base_frame": args.base_frame, "feedback_type": args.tcp_type, "feedback_topic": args.tcp_topic,
                "target_side": args.side, "color_topic": color, "depth_topic": depth,
                "velocity_window_s": args.velocity_window, "baseline_duration_s": args.baseline_seconds,
                "follow_duration_s": args.follow_y_seconds,
                "execute_y_servo": args.execute_y_servo,
                "rgb_fast_feedback": args.rgb_fast_feedback,
                "y_limit_mm": args.y_limit_mm,
                "y_kp_s": args.y_kp,
                "y_ff_gain": args.y_ff_gain,
                "y_max_speed_mm_s": args.y_max_speed_mm_s,
                "y_max_accel_mm_s2": args.y_max_accel_mm_s2,
                "y_stop_decel_mm_s2": args.y_stop_decel_mm_s2,
                "y_max_obs_age_s": args.y_max_obs_age_s,
                "y_max_pred_s": args.y_max_pred_s,
                "servo_period_s": args.servo_period_s,
                "servo_aheadtime": args.servo_aheadtime,
                "servo_gain": args.servo_gain,
                "servo_send_user_tool": args.servo_send_user_tool,
            }
            self.y_servo = DobotYServo(
                self, self.dobot, args.validation_output, args.follow_y_seconds, args.baseline_seconds,
                args.baseline_timeout, metadata, self.get_logger().info,
                execute=args.execute_y_servo,
                y_limit_m=args.y_limit_mm / 1000.0,
                kp_s=args.y_kp,
                ff_gain=args.y_ff_gain,
                max_speed_m_s=args.y_max_speed_mm_s / 1000.0,
                max_accel_m_s2=args.y_max_accel_mm_s2 / 1000.0,
                stop_decel_m_s2=args.y_stop_decel_mm_s2 / 1000.0,
                max_obs_age_s=args.y_max_obs_age_s,
                max_prediction_s=args.y_max_pred_s,
                servo_period_s=args.servo_period_s,
                servo_aheadtime=args.servo_aheadtime,
                servo_gain=args.servo_gain,
                send_user_tool=args.servo_send_user_tool,
                pos_deadband_m=args.y_pos_deadband_mm / 1000.0,
                velocity_deadband_m_s=args.y_vel_deadband_mm_s / 1000.0,
                on_tick=self._publish_servo_tick,
            )
            self.y_servo_timer = self.create_timer(args.servo_period_s, self.y_servo.step)
        self.create_timer(0.02, self._tick)
        self.get_logger().info(f"Tracking {args.side} panel using {color} and {depth}")

    @property
    def _recording_active(self):
        return (
            self.validation is not None
            or self.moving_validation is not None
            or self.y_servo is not None
            or self.ui_hub is not None
        )

    @property
    def _servo_identity(self):
        if self.y_servo is not None and not self.y_servo.finished:
            return self.y_servo.identity
        return None

    def real_status(self):
        mode = None
        if self.dobot is not None and self.dobot.recent:
            mode = int(self.dobot.recent[-1][2])
        servo = self.y_servo
        return {
            "available": self.dobot is not None and self.validation is None and self.moving_validation is None,
            "active": servo is not None and not servo.finished,
            "state": servo.state if servo is not None else "idle",
            "execute": bool(servo.execute) if servo is not None else False,
            "dobot_state": self.dobot.state if self.dobot is not None else None,
            "robot_mode": mode,
            "last_error": self.last_real_error,
            "last_run_dir": self.last_real_run_dir,
            "defaults": {
                "y_limit_mm": self.args.y_limit_mm,
                "y_max_speed_mm_s": self.args.y_max_speed_mm_s,
                "y_kp": self.args.y_kp,
                "y_ff_gain": self.args.y_ff_gain,
                "y_pos_deadband_mm": self.args.y_pos_deadband_mm,
                "y_vel_deadband_mm_s": self.args.y_vel_deadband_mm_s,
                "servo_period_s": self.args.servo_period_s,
            },
        }

    def _run_on_ros_thread(self, fn):
        done = threading.Event()
        box = {}
        self._ui_commands.put((fn, done, box))
        if not done.wait(timeout=1.5):
            return {"ok": False, "error": "ROS tracker thread busy; try again"}
        return box.get("result", {"ok": False, "error": "No result"})

    def ui_start_real(self, params: dict):
        return self._run_on_ros_thread(lambda: self._start_real_on_thread(params))

    def ui_stop_real(self, hard: bool = False):
        return self._run_on_ros_thread(lambda: self._stop_real_on_thread(hard=hard))

    def ui_config_real(self, params: dict):
        return self._run_on_ros_thread(lambda: self._config_real_on_thread(params))

    def ui_reset_lock(self):
        return self._run_on_ros_thread(self._reset_lock_on_thread)

    def _reset_lock_on_thread(self):
        if self._servo_identity is not None:
            return {"ok": False, "error": "请先停止本次跟随，再重置目标锁并重新选择插座。",
                    "real": self.real_status()}
        self.lock.reset()
        for history in self.histories.values():
            history.reset()
        self.get_logger().info("UI requested PanelLock reset; reacquiring target.")
        return {"ok": True, "real": self.real_status()}

    def _start_real_on_thread(self, params: dict):
        if self.dobot is None:
            return {"ok": False, "error": "Dobot feedback is not configured"}
        if self.y_servo is not None and not self.y_servo.finished:
            return {"ok": False, "error": "Real Y-axis tracking is already active"}
        if self.dobot.state != "dobot_feedback_ready":
            return {"ok": False, "error": f"Dobot feedback not ready ({self.dobot.state})"}
        execute = bool(params.get("execute", True))
        if execute and self.dobot.recent:
            cur_mode = int(self.dobot.recent[-1][2])
            if cur_mode != 5:
                return {"ok": False, "error": f"Dobot 当前为 mode={cur_mode}，需要使能空闲 (mode=5)"}
        if self.lock.lost:
            self.lock.reset()
            for history in self.histories.values():
                history.reset()
        if self.ui_hub is not None:
            self.ui_hub.sim.stop()
            self.ui_hub.clear_history()
        duration_s = float(params.get("duration_s", 60.0))
        if duration_s < 0:
            duration_s = 0.0
        y_limit_mm = float(np.clip(params.get("y_limit_mm", self.args.y_limit_mm), 5.0, 500.0))
        y_kp = float(np.clip(params.get("y_kp", self.args.y_kp), 0.0, 6.0))
        y_ff = float(np.clip(params.get("y_ff_gain", self.args.y_ff_gain), 0.0, 1.4))
        y_max_spd = float(np.clip(params.get("y_max_speed_mm_s", self.args.y_max_speed_mm_s), 5.0, 100.0))
        pos_db_mm = float(np.clip(params.get("y_pos_deadband_mm", self.args.y_pos_deadband_mm), 0.0, 5.0))
        vel_db_mm_s = float(np.clip(params.get("y_vel_deadband_mm_s", self.args.y_vel_deadband_mm_s), 0.0, 15.0))
        servo_period = float(np.clip(params.get("servo_period_s", self.args.servo_period_s), 0.02, 0.20))
        baseline_s = float(np.clip(params.get("baseline_seconds", 0.1), 0.0, 5.0))
        out_dir = Path(f"results/y_servo/{datetime.now():%Y%m%d-%H%M%S-%f}-{self.args.side}")
        color = self.args.color_topic or self.args.camera_namespace + "/color/image_rect_raw"
        depth = self.args.depth_topic or self.args.camera_namespace + "/depth/image_rect_raw"
        metadata = {
            "socket_frame_convention": SOCKET_FRAME_CONVENTION,
            "handeye": str(self.args.handeye.resolve()),
            "method": self.handeye[2],
            "handeye_transform": self.handeye[0].tolist(),
            "camera_optical_frame": self.handeye[1],
            "base_frame": self.args.base_frame,
            "feedback_type": self.args.tcp_type,
            "feedback_topic": self.args.tcp_topic,
            "target_side": self.args.side,
            "color_topic": color,
            "depth_topic": depth,
            "velocity_window_s": self.args.velocity_window,
            "baseline_duration_s": baseline_s,
            "follow_duration_s": duration_s,
            "execute_y_servo": execute,
            "rgb_fast_feedback": self.args.rgb_fast_feedback,
            "launched_from_ui": True,
            "y_limit_mm": y_limit_mm,
            "y_kp_s": y_kp,
            "y_ff_gain": y_ff,
            "y_max_speed_mm_s": y_max_spd,
            "y_pos_deadband_mm": pos_db_mm,
            "y_vel_deadband_mm_s": vel_db_mm_s,
            "servo_period_s": servo_period,
            "servo_aheadtime": self.args.servo_aheadtime,
            "servo_gain": self.args.servo_gain,
            "servo_send_user_tool": self.args.servo_send_user_tool,
        }
        self.last_real_error = None
        self.last_real_run_dir = str(out_dir)
        self.y_servo = DobotYServo(
            self, self.dobot, out_dir, duration_s, baseline_s,
            self.args.baseline_timeout, metadata, self.get_logger().info,
            execute=execute,
            y_limit_m=y_limit_mm / 1000.0,
            kp_s=y_kp,
            ff_gain=y_ff,
            max_speed_m_s=y_max_spd / 1000.0,
            max_accel_m_s2=self.args.y_max_accel_mm_s2 / 1000.0,
            stop_decel_m_s2=self.args.y_stop_decel_mm_s2 / 1000.0,
            max_obs_age_s=self.args.y_max_obs_age_s,
            max_prediction_s=self.args.y_max_pred_s,
            pos_deadband_m=pos_db_mm / 1000.0,
            velocity_deadband_m_s=vel_db_mm_s / 1000.0,
            servo_period_s=servo_period,
            servo_aheadtime=self.args.servo_aheadtime,
            servo_gain=self.args.servo_gain,
            send_user_tool=self.args.servo_send_user_tool,
            on_tick=self._publish_servo_tick,
        )
        self.y_servo_ui_managed = True
        self.y_servo_timer = self.create_timer(servo_period, self.y_servo.step)
        return {"ok": True, "run_dir": str(out_dir), "real": self.real_status()}

    def _stop_real_on_thread(self, hard: bool = False):
        if self.y_servo is None:
            return {"ok": True, "real": self.real_status()}
        if hard:
            self.y_servo.abort("User clicked Emergency Stop in UI")
        else:
            self.y_servo.request_stop("User clicked Stop in UI")
        return {"ok": True, "real": self.real_status()}

    def _config_real_on_thread(self, params: dict):
        if self.y_servo is not None and not self.y_servo.finished:
            self.y_servo.update_tuning(
                kp_s=params.get("y_kp"),
                ff_gain=params.get("y_ff_gain"),
                max_speed_m_s=(
                    None if params.get("y_max_speed_mm_s") is None else float(params["y_max_speed_mm_s"]) / 1000.0
                ),
                y_limit_m=(
                    None if params.get("y_limit_mm") is None else float(params["y_limit_mm"]) / 1000.0
                ),
                pos_deadband_m=(
                    None if params.get("y_pos_deadband_mm") is None else float(params["y_pos_deadband_mm"]) / 1000.0
                ),
                velocity_deadband_m_s=(
                    None if params.get("y_vel_deadband_mm_s") is None else float(params["y_vel_deadband_mm_s"]) / 1000.0
                ),
            )
        return {"ok": True, "real": self.real_status()}

    def _drain_ui_commands(self):
        while True:
            try:
                fn, done, box = self._ui_commands.get_nowait()
            except queue.Empty:
                break
            try:
                box["result"] = fn()
            except Exception as exc:
                self.last_real_error = str(exc)
                box["result"] = {"ok": False, "error": str(exc)}
            finally:
                done.set()
        if self.y_servo_ui_managed and self.y_servo is not None and self.y_servo.finished:
            if self.y_servo_timer is not None:
                self.y_servo_timer.cancel()
                self.destroy_timer(self.y_servo_timer)
                self.y_servo_timer = None
            if self.y_servo.error:
                self.last_real_error = self.y_servo.error
            diagnostics = self.dobot.diagnostics() if self.dobot is not None else None
            self.y_servo.close(diagnostics, interrupted=False)
            self.y_servo = None
            self.y_servo_ui_managed = False

    def _info(self, key, msg):
        self.infos[key] = msg

    def _extrinsics(self, msg):
        matrix = np.eye(4)
        matrix[:3, :3] = np.asarray(msg.rotation).reshape(3, 3, order="F")
        matrix[:3, 3] = msg.translation
        if not np.isfinite(matrix).all() or not np.allclose(
            matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4,
        ):
            return
        self.factory_extrinsics = matrix

    def _feedback(self, msg):
        if msg.header.frame_id and msg.header.frame_id != self.args.base_frame:
            self.get_logger().warning("TCP feedback frame differs from --base-frame", throttle_duration_sec=5.0)
            return
        stamp = seconds(msg.header.stamp)
        if stamp <= 0:
            return
        try:
            self.feedback.add(stamp, pose_matrix(msg.pose.position, msg.pose.orientation))
        except ValueError:
            self.get_logger().warning("Invalid TCP feedback pose", throttle_duration_sec=5.0)

    def _lookup(self, target, source, stamp):
        try:
            tf = self.tf.lookup_transform(target, source, Time.from_msg(stamp)).transform
        except TransformException:
            return None
        return pose_matrix(tf.translation, tf.rotation)

    def _base_from_camera(self, header):
        if not self.args.base_frame:
            return None, "disabled"
        frame = header.frame_id
        if self.handeye is None:
            base = self._lookup(self.args.base_frame, frame, header.stamp)
            return base, "tf" if base is not None else "waiting_for_exposure_tf"
        tcp_from_camera, calibrated_frame, _ = self.handeye
        if frame != calibrated_frame:
            return None, "handeye_frame_mismatch"
        base_from_tcp = self.feedback.at(seconds(header.stamp))
        if base_from_tcp is None:
            if self.dobot is not None and self.dobot.state != "dobot_feedback_ready":
                return None, self.dobot.state
            return None, "waiting_for_bracketing_tcp_feedback"
        return base_from_tcp @ tcp_from_camera, "tcp_handeye"

    def _tcp_validation_fields(self, stamp):
        tcp = self.feedback.at(stamp)
        if tcp is None:
            return {}
        fields = dict(
            robot_tcp_position_base_m=tcp[:3, 3].tolist(),
            robot_tcp_orientation_base_xyzw=quaternion_xyzw_of(tcp).tolist(),
            tcp_motion="unknown",
        )
        interval = 0.18
        previous = self.feedback.at(stamp - interval)
        if previous is not None:
            distance, angle = pose_difference(previous, tcp)
            linear_speed, angular_speed = distance / interval, np.degrees(angle) / interval
            fields.update(robot_tcp_speed_m_s=linear_speed, robot_tcp_angular_speed_deg_s=angular_speed)
            if linear_speed >= 0.008 or angular_speed >= 3.0:
                fields["tcp_motion"] = "moving"
            elif linear_speed <= 0.003 and angular_speed <= 1.0:
                fields["tcp_motion"] = "stationary"
        return fields

    def _fixed_target_pixel(self, base_from_camera):
        if self.validation is None or self.validation.baseline is None or self.registration is None:
            return None
        base_point = self.validation.baseline[0]
        xyz_camera = base_from_camera[:3, :3].T @ (base_point - base_from_camera[:3, 3])
        if xyz_camera[2] <= 0.08:
            return None
        pixels, _ = cv2.projectPoints(xyz_camera.reshape(1, 3), np.zeros(3), np.zeros(3),
                                      self.registration.color_K, self.registration.color_D)
        pixel = pixels.reshape(2)
        return pixel if np.isfinite(pixel).all() else None

    def project_from_tcp(self, pose):
        return self._fixed_target_pixel(pose @ self.handeye[0])

    def _camera_model(self, color, depth):
        if self.infos.keys() != {"color", "depth"}:
            return None, "waiting_for_camera_info"
        for key, image in (("color", color), ("depth", depth)):
            info = self.infos[key]
            if (not image.header.frame_id or info.header.frame_id != image.header.frame_id or
                    (info.width, info.height) != (image.width, image.height)):
                return None, "camera_info_frame_or_size_mismatch"
            if info.distortion_model not in ("", "plumb_bob", "rational_polynomial") or info.k[0] <= 0:
                return None, "unsupported_camera_model"
        color_frame, depth_frame = color.header.frame_id, depth.header.frame_id
        if color_frame == depth_frame:
            registration = np.eye(4)
        else:
            registration = self.factory_extrinsics
            if registration is None:
                registration = self._lookup(color_frame, depth_frame, depth.header.stamp)
            if registration is None:
                return None, "waiting_for_depth_to_color_extrinsics"

        c, d = self.infos["color"], self.infos["depth"]
        key = (color_frame, depth_frame, depth.height, depth.width, tuple(c.k), tuple(c.d),
               tuple(d.k), tuple(d.d), registration.tobytes(), self.args.color_rectified)
        if self.args.color_rectified:
            key += (tuple(c.p),)
        if key != self.registration_key:
            K = np.asarray(c.k).reshape(3, 3)
            D = np.asarray(c.d)
            if self.args.color_rectified:
                K = np.asarray(c.p).reshape(3, 4)[:, :3].copy()
                D = np.zeros(5)
                if K[0, 0] <= 0:
                    return None, "missing_rectified_color_projection"
            self.registration = RegisteredDepth(
                np.asarray(d.k).reshape(3, 3), np.asarray(d.d), (depth.height, depth.width), K, D, registration,
            )
            self.registration_key = key
            self.lock.reset()
            if self._servo_identity is not None:
                self._servo_identity.miss()
            for history in self.histories.values():
                history.reset()
        return self.registration, "ready"

    @property
    def _active_flow(self):
        servo = self.y_servo
        if servo is not None and servo.state == "active" and not servo.identity.lost:
            return servo.rgb_flow
        return None

    def _on_rgb(self, color):
        if self._active_flow is not None:
            self.pending_rgb = color

    def _update_rgb(self, rgb, stamp, base):
        flow = self._active_flow
        if flow is None or flow.anchor_s is None or stamp <= flow.last_stamp_s:
            return None
        try:
            sample = flow.update(rgb, stamp, base)
        except (ValueError, cv2.error) as error:
            self.get_logger().warning(f"RGB flow rejected: {error}", throttle_duration_sec=2.0)
            self.y_servo.rgb_flow = None
            sample = None
        self.y_servo.observe_rgb(sample)
        return sample

    def _tick_rgb(self):
        flow, color = self._active_flow, self.pending_rgb
        if flow is None or flow.anchor_s is None or color is None:
            self.pending_rgb = None
            return
        stamp = seconds(color.header.stamp)
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if stamp <= flow.last_stamp_s or not 0 <= age <= RGB_MAX_AGE_S:
            self.pending_rgb = None
            return
        base, state = self._base_from_camera(color.header)
        if base is None and state == "waiting_for_bracketing_tcp_feedback" and self.feedback.needs_newer(stamp):
            return
        self.pending_rgb = None
        if base is None:
            self.y_servo.observe_rgb(None)
            return
        try:
            rgb = self.bridge.imgmsg_to_cv2(color, "rgb8")
        except (ValueError, cv2.error, RuntimeError) as error:
            self.get_logger().warning(f"RGB conversion failed: {error}", throttle_duration_sec=2.0)
            return
        self._update_rgb(rgb, stamp, base)

    def _on_pair(self, color, depth):
        self.pair_count += 1
        self.last_pair = time.monotonic()
        if self.pending is not None:
            self.replaced_pairs += 1
        self.pending = color, depth

    def _reset(self, _request, reply):
        result = self._reset_lock_on_thread()
        reply.success = result["ok"]
        reply.message = (f"Will reacquire the {self.args.side} panel on the next RGB-D pair"
                         if reply.success else result["error"])
        return reply

    def _publish_pose(self, frame, stamp, frame_id, matrix):
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = matrix[:3, 3].tolist()
        q = quaternion_xyzw_of(matrix).tolist()
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        self.poses[frame].publish(msg)
        history = self.histories[frame]
        history.add(seconds(stamp), matrix)
        twist = history.velocity()
        if twist is not None:
            linear, angular = twist
            velocity = TwistStamped()
            velocity.header = msg.header
            velocity.twist.linear.x, velocity.twist.linear.y, velocity.twist.linear.z = linear.tolist()
            velocity.twist.angular.x, velocity.twist.angular.y, velocity.twist.angular.z = angular.tolist()
            self.twists[frame].publish(velocity)
            return linear, angular
        return None

    def _publish_status(self, state, **details):
        identity = self._servo_identity
        if (identity is not None and state not in ("observed", "rgbd_unavailable_flow")
                and ("identity" not in details or state == "processing_exceeded_age_limit")):
            identity.miss()
        record = dict(state=state, side=self.args.side, rgbd_pairs=self.pair_count,
                      socket_frame_convention=SOCKET_FRAME_CONVENTION,
                      replaced_pairs=self.replaced_pairs, **details)
        if self.validation is not None:
            self.validation.observe(record)
        if self.moving_validation is not None:
            self.moving_validation.observe(record)
        if self.y_servo is not None:
            self.y_servo.observe(record)
        if self.sweep is not None:
            self.sweep.observe(record)
        if self.ui_hub is not None and not self.ui_hub.sim.running:
            self.ui_hub.push_status(record)
        self.status.publish(String(data=json.dumps(record, allow_nan=False)))

    def _publish_servo_tick(self, tick):
        if self.ui_hub is not None:
            self.ui_hub.push_servo(tick)
        self.servo_status.publish(String(data=json.dumps(tick, allow_nan=False)))

    def _draw(self, rgb, header, panels, chosen, observation, model, state):
        need_ros = bool(self.args.debug_image and self.debug.get_subscription_count())
        need_ui = bool(self.ui_hub is not None and self.ui_hub.has_video_clients())
        if not need_ros and not need_ui:
            return
        debug = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for panel in panels:
            color = (90, 225, 40) if panel is chosen else (70, 165, 255)
            cv2.polylines(debug, [np.rint(panel.corners).astype(np.int32)], True, color, 2)
            for x, y in np.rint(panel.slots).astype(int):
                cv2.circle(debug, (x, y), 3, color, -1)
        if observation is not None:
            pose = observation.pose
            cv2.drawFrameAxes(debug, model.color_K, model.color_D, cv2.Rodrigues(pose[:3, :3])[0],
                              pose[:3, 3], 0.03, 2)
        cv2.putText(debug, f"{self.args.side}: {state}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 225, 255), 2)
        if need_ui and not self.ui_hub.sim.running:
            self.ui_hub.push_frame_bgr(debug)
        if need_ros:
            self.debug.publish(self.bridge.cv2_to_imgmsg(debug, encoding="bgr8", header=header))

    def _associate_servo_panel(self, model, base, panels, depth_m, stamp, rgb):
        identity = self._servo_identity
        candidates = [
            (panel, observation) for panel, observation in zip(panels, model.estimate_many(panels, depth_m))
            if observation is not None
        ]
        if self.get_clock().now().nanoseconds * 1e-9 - stamp > self.args.max_age:
            return None, None, None, None
        if not candidates and len(panels) == 1 and self._active_flow is not None:
            flow = self._active_flow
            sample = self._update_rgb(rgb, stamp, base) or flow.latest
            if (sample is not None and sample.stamp_s == stamp
                    and np.linalg.norm(sample.pixel - panels[0].slots[-3:].mean(axis=0)) <= 9
                    and self.y_servo.follower.has_fresh_rgb(self.y_servo.feedback.now())):
                return panels[0], None, None, sample
        decision = identity.associate(
            stamp, [base @ obs.pose for _, obs in candidates],
            arm_holding=self.y_servo.follower is None or self.y_servo.is_holding_still(),
        )
        if decision.index is None:
            return None, None, decision, None
        panel, observation = candidates[decision.index]
        self.lock.remember_verified(panel, stamp)
        return panel, observation, decision, None

    def _tick(self):
        self._drain_ui_commands()
        wall = time.monotonic()
        if self.pending is None:
            if wall >= self.next_heartbeat and wall - (self.last_pair or self.started) > self.args.max_age:
                self.lock.expire(self.get_clock().now().nanoseconds * 1e-9)
                for history in self.histories.values():
                    history.reset()
                self._publish_status("no_fresh_rgbd_pair", identity_lost=self.lock.lost)
                self.next_heartbeat = wall + 0.5
            return
        color, depth = self.pending
        stamp = seconds(color.header.stamp)
        delta = abs(stamp - seconds(depth.header.stamp))
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if stamp <= self.last_capture or not (-0.05 <= age <= self.args.max_age):
            self.pending = None
            self._publish_status("stale_or_out_of_order_pair", age_s=age, rgb_depth_delta_s=delta)
            return
        flow = self._active_flow
        # Leave time for the intervening color-only frames. Reconfirm at full
        # paired cadence whenever local flow cannot support the verified target.
        if (flow is not None and flow.anchor_s is not None and stamp - self.last_capture < 0.075
                and age < self.args.max_age - 0.075):
            return
        base, base_state = self._base_from_camera(color.header)
        if (
            base is None
            and base_state == "waiting_for_bracketing_tcp_feedback"
            and self.feedback.needs_newer(stamp)
            and age < self.args.max_age - 0.04
        ):
            return

        self.pending = None
        self.last_capture = stamp
        model, state = self._camera_model(color, depth)
        if model is None:
            self._publish_status(state, age_s=age, rgb_depth_delta_s=delta)
            return
        if depth.encoding not in ("16UC1", "32FC1"):
            self._publish_status("unsupported_depth_encoding", encoding=depth.encoding)
            return

        try:
            rgb = self.bridge.imgmsg_to_cv2(color, "rgb8")
            native = self.bridge.imgmsg_to_cv2(depth, "passthrough")
            depth_m = native.astype(np.float32)
            if depth.encoding == "16UC1":
                depth_m *= self.args.depth_scale
            panels = detect_panels(rgb)
            identity = self._servo_identity
            decision = None
            rgb_bridge = None
            reacquired = False
            if identity is not None and identity.initialized:
                if base is None:
                    chosen, observation = None, None
                else:
                    chosen, observation, decision, rgb_bridge = self._associate_servo_panel(
                        model, base, panels, depth_m, stamp, rgb,
                    )
            else:
                chosen = self.lock.select(panels, stamp, color.width)
                if chosen is None and base is not None:
                    predicted = self._fixed_target_pixel(base)
                    if predicted is not None:
                        chosen = self.lock.recover_fixed_panel(panels, stamp, predicted, color.width)
                        reacquired = chosen is not None
                observation = model.estimate(chosen, depth_m) if chosen is not None else None
        except (ValueError, cv2.error, RuntimeError) as error:
            self.get_logger().warning(f"RGB-D processing error: {error}", throttle_duration_sec=2.0)
            self._publish_status("rgbd_processing_error")
            return

        status = dict(
            camera_frame=color.header.frame_id, capture_time_s=stamp, rgb_depth_delta_s=delta,
            age_s=self.get_clock().now().nanoseconds * 1e-9 - stamp, panels=len(panels), base=base_state,
        )
        if self._recording_active:
            status.update(self._tcp_validation_fields(stamp))
            if self.validation is not None:
                status["fixed_target_reacquired"] = reacquired
        if decision is not None:
            status["identity"] = decision.diagnostics()
        if status["age_s"] > self.args.max_age:
            state = "processing_exceeded_age_limit"
        elif rgb_bridge is not None:
            state = "rgbd_unavailable_flow"
            status.update(rgb_flow_inliers=rgb_bridge.inliers, rgb_flow_residual_px=rgb_bridge.residual_px)
        elif observation is None:
            if decision is not None:
                state = decision.reason
            elif identity is not None and identity.initialized and base is None:
                state = "identity_waiting_for_base"
            elif self.lock.lost:
                state = "identity_lost_reset_required"
            elif chosen is None:
                state = "target_not_detected"
            else:
                state = "panel_plane_invalid"
        else:
            state = "observed"
        if state != "observed":
            if state != "rgbd_unavailable_flow" and (identity is not None or self.lock.lost):
                for history in self.histories.values():
                    history.reset()
        else:
            status.update(
                center_px=chosen.center.tolist(), lower_cn3_slots_px=chosen.slots[-3:].tolist(),
                plane_rms_m=observation.plane_rms_m, plane_depth_points=observation.depth_points,
                plane_inliers=observation.inliers, position_camera_m=observation.pose[:3, 3].tolist(),
            )
            camera_twist = self._publish_pose("camera", color.header.stamp, color.header.frame_id, observation.pose)
            status["apparent_velocity_camera_m_s"] = None if camera_twist is None else camera_twist[0].tolist()
            if base is not None:
                pose = base @ observation.pose
                if identity is not None and not identity.initialized:
                    identity.seed(stamp, pose)
                status["position_base_m"] = pose[:3, 3].tolist()
                base_twist = self._publish_pose("base", color.header.stamp, self.args.base_frame, pose)
                status["velocity_base_m_s"] = None if base_twist is None else base_twist[0].tolist()
                if self._recording_active:
                    status.update(orientation_base_xyzw=quaternion_xyzw_of(pose).tolist(),
                                  orientation_camera_xyzw=quaternion_xyzw_of(observation.pose).tolist(),
                                  angular_velocity_base_rad_s=None if base_twist is None else base_twist[1].tolist(),
                                  image_size=[color.height, color.width],
                                  panel_size_px=float(np.sqrt(cv2.contourArea(chosen.corners))))
                    if self.dobot is not None:
                        status["dobot_feedback"] = self.dobot.diagnostics()
                if base_twist is not None:
                    status["line_speed_m_s"] = float(base_twist[0]["xyz".index(self.args.line_axis)])
        self._publish_status(state, **status)
        if (self.args.rgb_fast_feedback and state == "observed" and base is not None
                and identity is not None and self.y_servo.state == "active"):
            flow = SocketRGBFlow(model.color_K, model.color_D)
            try:
                flow.seed(rgb, stamp, chosen, base, pose[:3, 3])
            except (ValueError, cv2.error) as error:
                self.get_logger().warning(f"Could not seed RGB flow: {error}", throttle_duration_sec=2.0)
            self.y_servo.rgb_flow = flow if flow.anchor_s is not None else None
        self._draw(rgb, color.header, panels, chosen, observation, model, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-namespace", default="/cam0")
    parser.add_argument("--color-topic")
    parser.add_argument("--depth-topic")
    parser.add_argument("--color-info")
    parser.add_argument("--depth-info")
    parser.add_argument("--color-rectified", action="store_true", help="Use the rectified projection matrix")
    parser.add_argument("--side", choices=["left", "right"], default="right")
    parser.add_argument("--base-frame", help="Base TF frame, or the reference frame of the TCP feedback")
    parser.add_argument("--handeye", type=Path, help="Explicitly enable a verified T_tcp_camera calibration")
    parser.add_argument("--handeye-method")
    parser.add_argument("--handeye-camera-frame", help="Override the saved frame name for the same optical frame")
    parser.add_argument("--tcp-topic")
    parser.add_argument("--tcp-type", choices=["flexiv", "pose-stamped", "dobot-feed"], default="flexiv")
    parser.add_argument("--dobot-pose-service", default=GET_POSE)
    parser.add_argument("--dobot-feedback-delay-ms", type=float, default=0.0,
                        help="Measured additional delay to subtract from the Dobot feedback timestamp")
    parser.add_argument("--validate-static-socket", type=float, metavar="SECONDS",
                        help="Stage 1: record fixed-socket validation while the wrist moves")
    parser.add_argument("--validate-moving-socket", type=float, metavar="SECONDS",
                        help="Stage 2: record moving-socket velocity, stop lag, and drops with arm fixed")
    parser.add_argument("--reference-stroke-mm", type=float,
                        help="Stage 2 optional known travel stroke along --line-axis (mm)")
    parser.add_argument("--reference-leg-time-s", type=float,
                        help="Stage 2 optional known single-leg travel time (s)")
    parser.add_argument("--reference-speed-mm-s", type=float,
                        help="Stage 2 optional known reference speed along --line-axis (mm/s)")
    parser.add_argument("--follow-y-seconds", type=float, metavar="SECONDS",
                        help="Stage 3: single-axis base-Y closed-loop tracking (dry-run unless --execute-y-servo)")
    parser.add_argument("--execute-y-servo", action="store_true",
                        help="Stage 3: stream continuous Dobot ServoP commands along base Y")
    parser.add_argument("--y-limit-mm", type=float, default=200.0,
                        help="Stage 3: symmetric +/- Y workspace limit around start TCP (mm, up to 500)")
    parser.add_argument("--rgb-fast-feedback", action=argparse.BooleanOptionalAction, default=True,
                        help="Use short-lived RGB optical flow for Stage 3 Y position feedback")
    parser.add_argument("--y-kp", type=float, default=2.5,
                        help="Stage 3: proportional Y position feedback gain (1/s)")
    parser.add_argument("--y-ff-gain", type=float, default=1.0,
                        help="Stage 3: socket Y velocity feedforward gain")
    parser.add_argument("--y-max-speed-mm-s", type=float, default=80.0,
                        help="Stage 3: max commanded Y speed (mm/s, up to 100)")
    parser.add_argument("--y-max-accel-mm-s2", type=float, default=300.0,
                        help="Stage 3: max commanded Y acceleration (mm/s^2)")
    parser.add_argument("--y-stop-decel-mm-s2", type=float, default=320.0,
                        help="Stage 3: deceleration when observation is stale or target lost (mm/s^2)")
    parser.add_argument("--y-max-obs-age-s", type=float, default=0.35,
                        help="Stage 3: max observation age before decelerating to stop (s)")
    parser.add_argument("--y-max-pred-s", type=float, default=0.20,
                        help="Stage 3: max forward prediction horizon for socket Y (s)")
    parser.add_argument("--y-pos-deadband-mm", type=float, default=0.8,
                        help="Stage 3: Y position error deadband to suppress static jitter (mm)")
    parser.add_argument("--y-vel-deadband-mm-s", type=float, default=3.5,
                        help="Stage 3: socket Y velocity deadband for feedforward (mm/s)")
    parser.add_argument("--servo-period-s", type=float, default=0.04,
                        help="Stage 3: ServoP streaming cycle period t (s)")
    parser.add_argument("--servo-aheadtime", type=float, default=35.0,
                        help="Stage 3: Dobot ServoP aheadtime parameter [20..100]")
    parser.add_argument("--servo-gain", type=float, default=650.0,
                        help="Stage 3: Dobot ServoP gain parameter [200..1000]")
    parser.add_argument("--servo-send-user-tool", action="store_true",
                        help="Stage 3: also append user=0,tool=0 to ServoP param_value")
    parser.add_argument("--baseline-seconds", type=float, default=2.0)
    parser.add_argument("--baseline-timeout", type=float, default=45.0)
    parser.add_argument("--validation-output", type=Path)
    parser.add_argument("--dobot-sweep-y-mm", type=float, help="Preview a User 0 Y translation and return")
    parser.add_argument("--dobot-sweep-speed-mm-s", type=int, default=15)
    parser.add_argument("--execute-dobot-sweep", action="store_true", help="Execute the specified Y sweep on the arm")

    parser.add_argument("--line-axis", choices=list("xyz"), default="y")
    parser.add_argument("--sync-slop", type=float, default=0.012)
    parser.add_argument("--max-age", type=float, default=0.25)
    parser.add_argument("--velocity-window", type=float, default=0.30)
    parser.add_argument("--loss-timeout", type=float, default=1.5)
    parser.add_argument("--depth-scale", type=float, default=0.001, help="Metres per unit for 16UC1 only")
    parser.add_argument("--debug-image", action="store_true")
    parser.add_argument("--ui-port", type=int, help="Serve the live tracking web dashboard on this HTTP port")
    parser.add_argument("--ui-host", default="0.0.0.0", help="Bind address for --ui-port")
    args = parser.parse_args()
    args.camera_namespace = "/" + args.camera_namespace.strip("/")
    if args.tcp_type == "dobot-feed":
        if args.base_frame is not None and args.base_frame != DOBOT_BASE:
            parser.error(f"Dobot feedback is expressed in {DOBOT_BASE}")
        args.base_frame = DOBOT_BASE
        args.tcp_topic = args.tcp_topic or DOBOT_FEED
        if not args.handeye:
            parser.error("--tcp-type dobot-feed requires a PULSA 7 --handeye file")
    else:
        args.tcp_topic = args.tcp_topic or "/robot/feedback_arm_tcp"
    if args.handeye and not args.base_frame:
        parser.error("--handeye also requires --base-frame")
    active_modes = sum(
        x is not None for x in (args.validate_static_socket, args.validate_moving_socket, args.follow_y_seconds)
    )
    if active_modes > 1:
        parser.error("Choose at most one of --validate-static-socket, --validate-moving-socket, or --follow-y-seconds")
    if active_modes == 1:
        if (not np.isfinite([args.baseline_seconds, args.baseline_timeout]).all()
                or args.baseline_seconds <= 0 or args.baseline_timeout <= args.baseline_seconds):
            parser.error("Use a positive baseline duration and a longer baseline timeout")
    if args.validate_static_socket is not None:
        if not args.handeye or not np.isfinite(args.validate_static_socket) or args.validate_static_socket <= 0:
            parser.error("--validate-static-socket requires a positive duration and --handeye")
        args.validation_output = args.validation_output or Path(
            f"results/static_socket/{datetime.now():%Y%m%d-%H%M%S-%f}-{args.side}"
        )
        if args.validation_output.exists():
            parser.error("--validation-output must be a new directory")
    if args.validate_moving_socket is not None:
        if not args.base_frame or not np.isfinite(args.validate_moving_socket) or args.validate_moving_socket <= 0:
            parser.error("--validate-moving-socket requires a positive duration and --base-frame (or --handeye)")
        for opt_name, val in (
            ("--reference-stroke-mm", args.reference_stroke_mm),
            ("--reference-leg-time-s", args.reference_leg_time_s),
            ("--reference-speed-mm-s", args.reference_speed_mm_s),
        ):
            if val is not None and (not np.isfinite(val) or val <= 0):
                parser.error(f"{opt_name} must be positive and finite")
        args.validation_output = args.validation_output or Path(
            f"results/moving_socket/{datetime.now():%Y%m%d-%H%M%S-%f}-{args.side}"
        )
        if args.validation_output.exists():
            parser.error("--validation-output must be a new directory")
    if args.follow_y_seconds is not None:
        if args.tcp_type != "dobot-feed" or not np.isfinite(args.follow_y_seconds) or args.follow_y_seconds <= 0:
            parser.error("--follow-y-seconds requires --tcp-type dobot-feed and a positive duration")
        if not (5.0 <= args.y_limit_mm <= 500.0 and 5.0 <= args.y_max_speed_mm_s <= 100.0):
            parser.error("Use --y-limit-mm in [5, 500] and --y-max-speed-mm-s in [5, 100]")
        if not (0.02 <= args.servo_period_s <= 0.20):
            parser.error("--servo-period-s must lie in [0.02, 0.20] s")
        if not (20.0 <= args.servo_aheadtime <= 100.0 and 200.0 <= args.servo_gain <= 1000.0):
            parser.error("Use --servo-aheadtime in [20, 100] and --servo-gain in [200, 1000]")
        args.validation_output = args.validation_output or Path(
            f"results/y_servo/{datetime.now():%Y%m%d-%H%M%S-%f}-{args.side}"
        )
        if args.validation_output.exists():
            parser.error("--validation-output must be a new directory")
    elif args.execute_y_servo:
        parser.error("--execute-y-servo requires --follow-y-seconds")
    if args.dobot_sweep_y_mm is not None:
        if args.tcp_type != "dobot-feed" or args.validate_static_socket is None:
            parser.error("Dobot sweep requires --tcp-type dobot-feed and --validate-static-socket")
        if not (8 <= abs(args.dobot_sweep_y_mm) <= 20 and 5 <= args.dobot_sweep_speed_mm_s <= 20):
            parser.error("Use a signed 8–20 mm Y excursion and a speed of 5–20 mm/s")
    elif args.execute_dobot_sweep:
        parser.error("--execute-dobot-sweep requires --dobot-sweep-y-mm")
    if not np.isfinite(args.dobot_feedback_delay_ms) or args.dobot_feedback_delay_ms < 0:
        parser.error("--dobot-feedback-delay-ms must be a nonnegative finite delay")
    if min(args.sync_slop, args.depth_scale) <= 0 or args.max_age <= args.sync_slop:
        parser.error("Depth scale and sync tolerance must be positive, and max age must exceed sync tolerance")
    if args.velocity_window <= 0.10 or args.loss_timeout <= args.max_age:
        parser.error("Velocity window must exceed 0.10 seconds and loss timeout must exceed max age")
    cv2.setNumThreads(1)
    arm_motion_enabled = bool(args.execute_dobot_sweep or args.execute_y_servo or (args.ui_port is not None and args.tcp_type == "dobot-feed"))
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO if arm_motion_enabled else None)
    if arm_motion_enabled:
        def interrupt(_signal, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
    node = None
    interrupted = False
    try:
        node = SocketTracker(args)
        if node.validation is not None:
            while rclpy.ok() and not node.validation.advance():
                rclpy.spin_once(node, timeout_sec=0.1)
                if node.sweep is not None:
                    node.sweep.advance(node.validation, node.project_from_tcp)
                    if node.sweep.finished:
                        break
        elif node.moving_validation is not None:
            while rclpy.ok() and not node.moving_validation.advance():
                rclpy.spin_once(node, timeout_sec=0.05)
        elif node.y_servo is not None:
            while rclpy.ok() and not node.y_servo.finished:
                rclpy.spin_once(node, timeout_sec=0.01)
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        interrupted = True
    finally:
        if node is not None:
            try:
                diagnostics = node.dobot.diagnostics() if node.dobot is not None else None
                sweep = node.sweep
                if sweep is not None and not sweep.finished:
                    sweep.abort("Validation interrupted" if interrupted else "Validation ended before the sweep finished")
                if sweep is not None and sweep.stop_future is not None and rclpy.ok():
                    rclpy.spin_until_future_complete(node, sweep.stop_future, timeout_sec=2.0)
                if node.validation is not None:
                    node.validation.close(
                        diagnostics, interrupted=interrupted, motion=sweep.summary() if sweep is not None else None,
                    )
                if node.moving_validation is not None:
                    node.moving_validation.close(diagnostics, interrupted=interrupted)
                if node.y_servo is not None:
                    if not node.y_servo.finished:
                        node.y_servo.abort("Y-axis servo interrupted" if interrupted else "Y-axis servo stopped early")
                    if node.y_servo.stop_future is not None and rclpy.ok():
                        rclpy.spin_until_future_complete(node, node.y_servo.stop_future, timeout_sec=2.0)
                    node.y_servo.close(diagnostics, interrupted=interrupted)
                if node.ui_server is not None:
                    node.ui_server.stop()
            finally:
                node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
