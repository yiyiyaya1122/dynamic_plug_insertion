"""Live PULSA 7 ground-pin pipeline. Start in observation mode; the ground hole is detected live.

Alignment defaults to PBVS. IBVS remains available. The default stop stage is the
15 mm preapproach hold so insertion can be enabled only after independent checks.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

from dataclasses import replace

from algorithms.control.ground_pin_insertion import GroundPinInsertion, InsertionConfig, SERVO_MODES, STOP_AT
from algorithms.vision.ground_hole import GroundHoleObserver
from algorithms.vision.ground_pin import (
    GroundRgbdObserver, LegacyGroundPointDetector, rigid, teach_reference)
from algorithms.vision.pin_entry import SlotObserver, visible_pin_shaft
from algorithms.vision.socket_pose import PoseHistory
from tasks.socket_tracking.__main__ import FeedbackBuffer, read_handeye, seconds
from tasks.socket_tracking.dobot_feedback import DobotFeedback, FEED_TOPIC, GET_POSE, pose_difference
from tasks.socket_tracking.dobot_sweep import STOP_SERVICE, TASK_TOPICS
from tasks.socket_tracking.dobot_y_servo import SERVO_P_SERVICE, servo_p_request


ROOT = Path(__file__).resolve().parents[2]


def json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class GroundPinNode(Node):
    def __init__(self, args):
        super().__init__("ground_pin_insertion")
        from anyplug_interfaces.srv import ServoP, Stop
        self.args = args
        settings = json.loads(args.config.read_text())
        control = dict(settings["control"])
        if getattr(args, "servo_mode", None):
            control["servo_mode"] = args.servo_mode
        if getattr(args, "stop_at", None):
            control["stop_at"] = args.stop_at
        self.config = InsertionConfig(**control)
        self.config.validate()
        self.bridge = CvBridge()
        self.feedback_buffer = FeedbackBuffer()
        self.feedback = DobotFeedback(self, self.feedback_buffer, FEED_TOPIC, GET_POSE, 0.)
        self.servo_type = ServoP
        self.servo = self.create_client(ServoP, SERVO_P_SERVICE)
        self.stop_client = self.create_client(Stop, STOP_SERVICE)
        self.actions = {}
        self.task_owner = None
        self.active_tasks = {}
        self.stop_future = None
        for topic in TASK_TOPICS:
            self.create_subscription(GoalStatusArray, topic,
                lambda msg, name=topic: self.update_tasks(name, msg), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.info = None
        self.image = None
        self.images = deque(maxlen=16)
        self.depths = deque(maxlen=16)
        self.displayed = None
        self.image_wall = None
        self.frame_lock = threading.Lock()
        self.jpg = None
        self.calibration = None
        self.handeye_hash = None
        self.calibration_error = f"Load a new eye-in-hand calibration for {args.camera_namespace.strip('/')}"
        self.tracker = None
        self.reference = None
        self.reference_path = None
        self.tip_in_tool_m = None if args.tip_in_tool_m is None else np.asarray(args.tip_in_tool_m, float)
        self.controller = None
        self.pending = None
        self.pending_bgr = None
        self.last_processed_stamp = -1.
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.commands = queue.Queue()
        self.command_future = None
        self.command_sent_wall = None
        self.ever_commanded = False
        self.history = PoseHistory(window_s=.30)
        self.latest_observation = None
        self.observation_status = "waiting_for_cam1"
        self.pipeline_status = {}
        self.last_error = ""
        self.last_tick = time.monotonic()
        self.run_dir = self.log = None
        self.run_execute = False
        self.publisher = self.create_publisher(String, "~/status", 10)
        self.create_subscription(CameraInfo, args.camera_namespace+"/color/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, args.camera_namespace+"/color/image_rect_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(Image, args.camera_namespace+"/aligned_depth_to_color/image_raw",
                                 self.on_depth, qos_profile_sensor_data)
        self.create_service(Trigger, "~/stop", self.stop_service)
        self.create_timer(.02, self.process_vision)
        self.create_timer(.04, self.control_tick)
        self.create_timer(.2, self.publish_state)
        if args.handeye:
            self.load_calibration(args.handeye)
        if args.reference:
            self.load_reference(args.reference)
        self.server = None
        if getattr(args, "headless", False):
            return
        self.server = ThreadingHTTPServer(("127.0.0.1", args.port), self.handler())
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        self.get_logger().info(f"Ground-pin UI http://127.0.0.1:{args.port} — observation mode")

    def update_tasks(self, topic, msg):
        ids = {bytes(s.goal_info.goal_id.uuid).hex() for s in msg.status_list
               if s.status in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)}
        self.active_tasks[topic] = ids
        self.actions[topic] = bool(ids)

    def conflicting_task(self):
        if self.task_owner is None:
            return any(self.actions.values())
        return (self.active_tasks.get("/task_action_server/_action/status") != {self.task_owner}
                or any(self.actions.get(t, False) for t in TASK_TOPICS if t != "/task_action_server/_action/status"))

    def on_info(self, msg):
        self.info = msg

    def on_image(self, msg):
        with self.frame_lock:
            self.image = msg
            self.images.append(msg)
            self.image_wall = time.monotonic()

    def on_depth(self, msg):
        with self.frame_lock:
            self.depths.append(msg)

    def aligned_depth(self, stamp, max_skew_s=.04):
        with self.frame_lock:
            depths = list(self.depths)
        if not depths:
            raise ValueError("Waiting for aligned depth")
        best = min(depths, key=lambda msg: abs(seconds(msg.header.stamp)-stamp))
        if abs(seconds(best.header.stamp)-stamp) > max_skew_s:
            raise ValueError("No aligned depth synchronized to the color exposure")
        depth = self.bridge.imgmsg_to_cv2(best, desired_encoding="passthrough")
        if depth.ndim != 2:
            raise ValueError("Aligned depth must be single-channel")
        return depth

    def camera(self):
        if self.info is None:
            raise ValueError("Waiting for cam1 CameraInfo")
        if self.calibration is not None and self.info.header.frame_id != self.calibration[1]:
            raise ValueError("Camera optical frame does not match the cam1 hand-eye result")
        # Follow the same raw/rectified geometry used during hand-eye calibration.
        if self.calibration is not None and self.calibration[2]:
            K = np.asarray(self.info.p, float).reshape(3, 4)[:, :3].copy()
            D = np.zeros(5)
        else:
            K = np.asarray(self.info.k, float).reshape(3, 3)
            D = np.asarray(self.info.d, float)
        if K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("Invalid CameraInfo")
        return K, D

    def vision_idle(self):
        if self.pending is not None:
            if not self.pending.done():
                raise ValueError("Vision job still running; retry after it completes")
            self.pending = None
            self.pending_bgr = None

    def load_calibration(self, path):
        self.vision_idle()
        if self.controller is not None and self.controller.stage not in ("idle", "aborted", "stopped"):
            raise ValueError("Stop the pipeline before changing calibration")
        path = Path(path).expanduser().resolve()
        data = json.loads(path.read_text())
        if "automatic_validation" in data and data["automatic_validation"].get("passed") is not True:
            raise ValueError("Automatic calibration has not passed independent validation")
        matrix, frame, _ = read_handeye(path, None, None, dobot=True)
        if frame != self.args.camera_namespace.strip("/")+"_color_optical_frame":
            raise ValueError(f"{frame} is not the selected cam1 optical frame; recalibrate this installation")
        self.calibration = (matrix, frame, bool(data.get("color_rectified", False)))
        self.handeye_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        self.args.handeye = path
        self.calibration_error = ""
        self.reference = self.tracker = self.controller = None
        self.reference_path = None
        self.history.reset()
        self.latest_observation = None
        self.activate_hole_observer()
        return str(path)

    def load_reference(self, path):
        self.vision_idle()
        if self.is_running():
            raise ValueError("Stop the pipeline before changing reference")
        if self.calibration is None:
            raise ValueError("Load cam1 hand-eye before loading a reference")
        path = Path(path).expanduser().resolve()
        data = json.loads(path.read_text())
        if (data.get("schema_version") != 2 or data.get("socket_frame_convention") != "x_in_y_left_z_up"
                or data.get("tip_measurement") != "rigid_tool" or "tip_in_tool_m" not in data):
            raise ValueError("Unsupported ground-pin reference; a measured tip_in_tool_m is required")
        if data["handeye_sha256"] != self.handeye_hash:
            raise ValueError("Reference was taught with a different hand-eye result")
        image_path = path.parent/data["image"]
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != data["image_sha256"]:
            raise ValueError("Reference image checksum mismatch")
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError("Reference image is unreadable")
        rigid(data["T_tool_camera"])
        if self.args.step2_profile:
            report = json.loads(self.args.step2_profile.read_text())
            if report["reference_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("Step 2 profile and reference do not match")
            if not np.allclose(data["T_tool_camera"], self.calibration[0], atol=1e-8, rtol=0):
                raise ValueError("Step 2 hand-eye transform changed")
            geometry = report["geometry"]
            data = dict(data, entry_geometry=geometry)
            if not self.args.execute or self.config.stop_at == "pin_align":
                data["tip_in_tool_m"] = geometry["candidate_tip_in_tool_m"]
                data["tool_tip_verified"] = False
            tracker = SlotObserver(data)
            if self.args.execute and self.config.stop_at != "pin_align" and not tracker.tip_verified:
                raise ValueError("Step 2 X entry requires independent pin geometry. For Y/Z only, run --step2 --stop-at pin_align --execute")
        else:
            if self.tip_in_tool_m is None:
                self.tip_in_tool_m = np.asarray(data["tip_in_tool_m"], float)
            tracker = GroundHoleObserver(self.tip_in_tool_m, self.calibration[0])
        self.tracker = tracker
        self.reference = data
        self.reference_path = path
        self.controller = GroundPinInsertion(self.config, data)
        self.latest_observation = None
        self.history.reset()
        return str(path)

    def activate_hole_observer(self):
        if self.args.step2_profile or self.calibration is None or self.tip_in_tool_m is None:
            return
        self.tracker = GroundHoleObserver(self.tip_in_tool_m, self.calibration[0])
        if self.reference is None:
            self.reference = dict(tip_in_tool_m=self.tip_in_tool_m.tolist(),
                                  T_tool_camera=self.calibration[0].tolist(),
                                  T_base_tool=np.eye(4).tolist(),
                                  K=None, D=None, image_size=None)
        self.controller = GroundPinInsertion(self.config, self.reference)
        self.latest_observation = None
        self.history.reset()

    def latest_arm(self):
        if self.feedback.state != "dobot_feedback_ready" or not self.feedback.recent:
            raise ValueError("Waiting for verified PULSA 7 User 0 / Tool 0 feedback")
        received, tool, mode = self.feedback.recent[-1]
        if self.feedback.now()-received > .15:
            raise ValueError("Arm feedback expired")
        return tool.copy(), mode

    def teach(self, payload):
        if self.args.step2_profile:
            raise ValueError("Step 2 loads an existing reference automatically")
        if self.is_running():
            raise ValueError("Stop the pipeline before teaching")
        self.vision_idle()
        if self.calibration is None:
            raise ValueError(self.calibration_error)
        if payload.get("measured_geometry_confirmed") is not True:
            raise ValueError("Confirm the measured panel dimensions")
        if not self.feedback.stationary(self.feedback.now()):
            raise ValueError("Hold the arm still while teaching the pre-aligned reference")
        # Teach against the exact displayed frame, not whichever exposure arrived last.
        stamp = float(payload["image_stamp"])
        if self.displayed is None or abs(self.displayed[0]-stamp) > 1e-6:
            raise ValueError("Freeze the latest frame before teaching")
        captured, bgr, frame_id, tool, depth = self.displayed
        if self.feedback.now()-captured > 120:
            raise ValueError("Frozen reference frame is older than two minutes")
        current, _ = self.latest_arm()
        shift, angle = pose_difference(tool, current)
        if shift > .0007 or angle > np.deg2rad(.35):
            raise ValueError("Arm moved after freezing; freeze and select a fresh reference")
        K, D = self.camera()
        data = teach_reference(bgr, payload["points"], float(payload["width_mm"])/1000,
                               float(payload["height_mm"])/1000,
                               K, D, tool, self.calibration[0], self.handeye_hash, depth)
        data["camera_frame"] = frame_id
        directory = ROOT/"results"/"ground_pin_reference"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        directory.mkdir(parents=True)
        image_path = directory/"reference.png"
        if not cv2.imwrite(str(image_path), bgr):
            raise OSError("Could not save reference image")
        data.update(image=image_path.name, image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                    exposure_time_s=captured, measured_geometry_confirmed=True)
        path = directory/"reference.json"
        path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
        return self.load_reference(path)

    def is_running(self):
        return self.controller is not None and self.controller.stage not in ("idle", "aborted", "stopped")

    def start(self, execute, servo_mode=None, stop_at=None):
        if self.is_running():
            raise ValueError("Pipeline is already running")
        if self.controller is None:
            raise ValueError("Load camera calibration and the TCP tip offset first")
        if not self.args.step2_profile and self.reference_path is None:
            K, D = self.camera()
            tool, _ = self.latest_arm()
            self.reference.update(K=K.tolist(), D=D.tolist(),
                                  image_size=[self.info.width, self.info.height],
                                  T_base_tool=tool.tolist(),
                                  tip_in_tool_m=self.tip_in_tool_m.tolist(),
                                  T_tool_camera=self.calibration[0].tolist())
            self.controller = GroundPinInsertion(self.config, self.reference)
        elif self.reference.get("K") is None:
            raise ValueError("Camera intrinsics are not ready")
        if execute and not self.args.execute:
            raise ValueError("Restart with --execute to allow an operator-triggered hardware run")
        servo_mode = self.config.servo_mode if servo_mode in (None, "") else servo_mode
        stop_at = self.config.stop_at if stop_at in (None, "") else stop_at
        if servo_mode not in SERVO_MODES or stop_at not in STOP_AT:
            raise ValueError("Select servo_mode ibvs/pbvs and a supported stop_at stage")
        if execute and self.args.step2_profile and stop_at == "pin_entry" and not self.tracker.tip_verified:
            raise ValueError("Step 2 tool geometry failed the independent tip check; observation only")
        if self.args.step2_profile and (servo_mode != "pbvs" or stop_at != self.args.stop_at):
            raise ValueError("Use the PBVS endpoint selected at startup")
        if stop_at in ("pin_entry","pin_align") and not self.args.step2_profile:
            raise ValueError("Start with --step2-profile for automatic near-field tracking")
        if self.args.step2_profile and self.observation_status != "observed":
            raise ValueError("Wait for a live checked slot pair: "+self.observation_status)
        if self.latest_observation is None:
            raise ValueError("Fresh socket observation is required")
        tool, mode = self.latest_arm()
        if self.history.velocity() is None:
            raise ValueError("Wait for a stable velocity-estimation window before starting")
        if execute:
            if (self.feedback.frame_source == "get_pose_verified"
                    and (self.feedback.verified_at is None or
                         self.feedback.now()-self.feedback.verified_at > 5.)):
                raise ValueError("Waiting for a recent User 0 / Tool 0 check")
            if not self.feedback.stationary(self.feedback.now()):
                raise ValueError("Wait for stationary robot feedback")
            if mode != 5 or self.conflicting_task():
                raise ValueError("Arm must be enabled/idle, with no active waypoint or task")
            if not self.servo.service_is_ready() or not self.stop_client.service_is_ready():
                raise ValueError("ServoP and Stop services are required")
        if stop_at == "pin_align":
            obs = self.latest_observation
            if (not 0 <= self.feedback.now()-obs.stamp <= self.config.max_prediction_s
                    or obs.entry_check_m is None or not 0 <= obs.entry_check_m <= .0008):
                raise ValueError("Wait for a fresh directly checked hole")
            if abs(float(self.history.velocity()[0][1])) > .0015:
                raise ValueError("Keep the socket stationary for lateral-only alignment")
        self.config = replace(self.config, servo_mode=servo_mode, stop_at=stop_at)
        self.config.validate()
        self.controller = GroundPinInsertion(self.config, self.reference)
        observation = self.latest_observation
        velocity = self.history.velocity()
        vy = 0. if velocity is None else float(velocity[0][1])
        self.controller.observe(observation, vy)
        self.controller.start(self.feedback.now(), tool)
        self.preview_started = time.monotonic()
        self.run_execute = bool(execute)
        self.ever_commanded = False
        self.run_dir = ROOT/"results"/"ground_pin_insertion"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.run_dir.mkdir(parents=True)
        metadata = dict(execute=execute, reference=str(self.reference_path), handeye=str(self.args.handeye),
                        config=self.config.__dict__, camera_namespace=self.args.camera_namespace,
                        servo_mode=self.config.servo_mode, stop_at=self.config.stop_at,
                        initial_tool_pose=tool.tolist(), physical_success_verified=False)
        (self.run_dir/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
        if self.log is not None:
            self.log.close()
        self.log = (self.run_dir/"events.jsonl").open("a")
        self.last_tick = time.monotonic()
        return str(self.run_dir)

    def stop(self, reason="operator_stop"):
        if self.controller is not None:
            if self.controller.stage not in ("aborted", "stopped"):
                self.controller.stop()
                self.controller.reason = reason
        self.hardware_stop()
        self.write_summary()
        return reason

    def hardware_stop(self):
        if self.ever_commanded:
            if self.stop_client.service_is_ready():
                from anyplug_interfaces.srv import Stop
                self.stop_future = self.stop_client.call_async(Stop.Request())
            else:
                self.get_logger().error("Stop service unavailable; use controller stop")
            self.ever_commanded = False

    def stop_service(self, request, response):
        self.stop()
        response.success, response.message = True, "Stopped"
        return response

    def process_vision(self):
        while not self.commands.empty():
            item = self.commands.get_nowait()
            try:
                operation, payload = item["op"], item["payload"]
                if time.monotonic() > item["expires"]:
                    raise ValueError("UI command expired before execution")
                if operation == "freeze":
                    with self.frame_lock:
                        frames = list(self.images)
                    synchronized = [(msg, self.feedback_buffer.at(seconds(msg.header.stamp))) for msg in reversed(frames)]
                    synchronized = [(msg, tool) for msg, tool in synchronized if tool is not None]
                    if not synchronized:
                        raise ValueError("Waiting for synchronized arm feedback; retry freezing")
                    msg, tool = synchronized[0]
                    if self.feedback.now()-seconds(msg.header.stamp) > .3:
                        raise ValueError("No fresh camera image to freeze")
                    depth = self.aligned_depth(seconds(msg.header.stamp))
                    self.displayed = (seconds(msg.header.stamp), self.bridge.imgmsg_to_cv2(msg, "bgr8"),
                                      msg.header.frame_id, tool.copy(), depth.copy())
                    item["value"] = dict(image_stamp=self.displayed[0], width=msg.width, height=msg.height)
                elif operation == "calibration":
                    item["value"] = self.load_calibration(payload["path"])
                elif operation == "reference":
                    item["value"] = self.load_reference(payload["path"])
                elif operation == "teach":
                    item["value"] = self.teach(payload)
                elif operation == "start":
                    execute = payload.get("execute", False)
                    if not isinstance(execute, bool):
                        raise ValueError("execute must be a boolean")
                    item["value"] = self.start(execute, payload.get("servo_mode"), payload.get("stop_at"))
                elif operation == "stop":
                    item["value"] = self.stop()
                else:
                    raise ValueError("Unknown operation")
            except (ValueError, TypeError, KeyError, OSError, RuntimeError, cv2.error) as error:
                item["error"] = str(error)
            item["done"].set()
        if self.pending is not None:
            if not self.pending.done():
                return
            try:
                observation = self.pending.result()
                if self.feedback.now()-observation.stamp <= self.config.max_observation_age_s:
                    pose = np.eye(4)
                    pose[:3, 3] = observation.socket_base
                    self.history.add(observation.stamp, pose)
                    velocity = self.history.velocity()
                    vy = 0. if velocity is None else float(velocity[0][1])
                    if abs(vy) > .12:
                        raise ValueError("Measured socket speed exceeds the task's 0.12 m/s limit")
                    self.latest_observation = observation
                    if self.config.stop_at == "pin_align" and (self.pending_bgr is None or
                            not visible_pin_shaft(self.pending_bgr, observation.tip_px)):
                        raise ValueError("Check grip: expected cam0 pin shaft is missing or displaced")
                    if self.pending_bgr is not None:
                        overlay = self.pending_bgr.copy()
                        hole = tuple(np.rint(observation.hole_px).astype(int))
                        pin = tuple(np.rint(observation.tip_px).astype(int))
                        if self.args.step2_profile:
                            delta = (observation.socket_base-observation.tip_base)*1000
                            cv2.putText(overlay, f"Step2 {observation.entry_source}   X gap {delta[0]:+.2f} mm",
                                        (12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,240,255),2)
                            cv2.putText(overlay, f"Y {delta[1]:+.2f}   Z {delta[2]:+.2f} mm",
                                        (12,48),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,240,255),2)
                        cv2.circle(overlay, hole, 6, (0, 220, 0), 2)
                        cv2.circle(overlay, pin, 6, (0, 80, 255), 2)
                        cv2.putText(overlay, "hole", hole, cv2.FONT_HERSHEY_SIMPLEX, .5, (0,220,0), 1)
                        cv2.putText(overlay, "rigid pin", pin, cv2.FONT_HERSHEY_SIMPLEX, .5, (0,80,255), 1)
                        ok, jpg = cv2.imencode(".jpg", overlay)
                        if ok:
                            self.jpg = jpg.tobytes()
                    self.record_event(dict(kind="vision", stamp_s=observation.stamp,
                        processing_age_s=self.feedback.now()-observation.stamp,
                        hole_px=observation.hole_px, socket_base_m=observation.socket_base,
                        tip_px=observation.tip_px, tip_base_m=observation.tip_base,
                        tip_front_m=observation.tip_front_m, plane_rms_m=observation.plane_rms_m,
                        hole_source=observation.entry_source, hole_check_m=observation.entry_check_m,
                        velocity_y_m_s=vy, inliers=observation.inliers,
                        reprojection_rms_px=observation.reprojection_rms_px))
                    if self.controller is not None:
                        self.controller.observe(observation, vy)
                    self.observation_status = "observed"
                else:
                    self.observation_status = "vision_result_expired"
            except (ValueError, RuntimeError, cv2.error) as error:
                self.observation_status = str(error)
                if self.args.step2_profile:
                    self.latest_observation = None
                    if self.controller is not None:
                        self.controller.observation = None
                    if not self.is_running() and self.tracker is not None:
                        self.history.reset()
                        self.tracker = SlotObserver(self.reference)
                if self.is_running() and self.config.stop_at in ("pin_entry","pin_align"):
                    self.controller.abort("Step 2 vision rejected: "+str(error))
                    self.hardware_stop()
                    self.write_summary()
                self.record_event(dict(kind="vision_rejected", time_s=self.feedback.now(), reason=str(error)))
            self.pending = None
            self.pending_bgr = None
        with self.frame_lock:
            msg = self.image
            if self.args.step2_profile and self.tracker is not None:
                # A color callback often precedes the matching depth by one spin.
                # Select the newest complete exposure, never a depth from another frame.
                stamps = {(d.header.stamp.sec,d.header.stamp.nanosec) for d in self.depths}
                msg = next((im for im in reversed(self.images)
                            if (im.header.stamp.sec,im.header.stamp.nanosec) in stamps), None)
        if msg is None:
            return
        stamp = seconds(msg.header.stamp)
        if stamp <= self.last_processed_stamp or self.feedback.now()-stamp > .25:
            return
        self.last_processed_stamp = stamp
        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        if self.tracker is None or self.observation_status != "observed":
            ok, jpg = cv2.imencode(".jpg", bgr)
            if ok:
                self.jpg = jpg.tobytes()
        if self.calibration is None or self.tracker is None:
            self.observation_status = ("need_handeye" if self.calibration is None
                                       else "need_tcp_tip")
            return
        try:
            K, D = self.camera()
            if self.reference is not None and self.reference.get("image_size") is not None:
                if [msg.width, msg.height] != self.reference["image_size"]:
                    raise ValueError("Image resolution changed; reload calibration")
                if not np.allclose(K, self.reference["K"], rtol=0, atol=.02) or not np.allclose(D, self.reference["D"]):
                    raise ValueError("Camera intrinsics changed; reload calibration")
            elif self.reference is not None:
                self.reference.update(K=K.tolist(), D=D.tolist(), image_size=[msg.width, msg.height])
            tool = self.feedback_buffer.at(stamp)
            if tool is None:
                self.observation_status = "waiting_for_exposure_time_feedback"
                return
            depth = self.aligned_depth(stamp, max_skew_s=.005 if self.args.step2_profile or getattr(self,"near",None) else .04)
            self.pending_bgr = bgr.copy()
            self.pending = self.worker.submit(self.tracker.observe, bgr, depth, stamp, K.copy(), D.copy(),
                                              tool @ self.calibration[0], tool.copy())
        except (ValueError, RuntimeError) as error:
            self.observation_status = str(error)

    def record_event(self, event):
        if self.log is not None:
            self.log.write(json.dumps(event, default=json_safe, allow_nan=False)+"\n")
            self.log.flush()

    def write_summary(self):
        if self.run_dir is not None and self.controller is not None:
            summary = dict(stage=self.controller.stage, reason=self.controller.reason,
                geometric_depth_reached=self.controller.depth_reached,
                physical_success_verified=False, execute=self.run_execute,
                reference=str(self.reference_path), pipeline=self.pipeline_status)
            (self.run_dir/"summary.json").write_text(json.dumps(summary, default=json_safe, indent=2)+"\n")

    def next_command(self, now, dt, tool):
        return self.controller.step(now, dt, tool)

    def control_tick(self):
        wall = time.monotonic()
        dt = wall-self.last_tick
        # A start request can arrive immediately before a periodic callback.
        # Accumulate the first interval rather than synthesizing a servo dt.
        if self.is_running() and dt < .02:
            return
        self.last_tick = wall
        if not self.is_running():
            return
        try:
            if self.command_future is not None:
                if not self.command_future.done():
                    if self.config.stop_at == "pin_entry" and (self.latest_observation is None or
                            self.feedback.now()-self.latest_observation.stamp > self.config.max_prediction_s):
                        raise ValueError("Step 2 feedback stale while waiting for ServoP")
                    if wall-self.command_sent_wall > (.12 if self.args.step2_profile or getattr(self,"near",None) else .5):
                        raise ValueError("ServoP acknowledgement timed out")
                    return
                result = self.command_future.result()
                self.command_future = None
                if result.res != 0:
                    raise ValueError(f"ServoP returned {result.res}; User/Tool verified by feedback; params t=0.040,aheadtime=25,gain=300")
            tool, mode = self.latest_arm()
            if self.run_execute and (mode not in (5, 7) or self.conflicting_task()):
                raise ValueError("Robot mode changed or another task became active")
            if self.config.stop_at == "pin_align" and not self.run_execute:
                # A stationary dry-run wrist cannot follow the previous setpoint.
                # Preview one bounded increment from the measured pose each tick.
                self.controller.command[:3,3] = tool[:3,3]
            status = self.next_command(self.feedback.now(), dt, tool)
            self.pipeline_status = {k: v for k, v in status.items() if k != "command"}
            command = status.get("command")
            if command is not None:
                request = servo_p_request(self.servo_type, command, .04, 25, 300, send_user_tool=False)
                if self.config.stop_at == "pin_align":
                    self.pipeline_status["servo_params"] = list(request.param_value)
                    self.pipeline_status["next_delta_mm"] = ((command[:3,3]-tool[:3,3])*1000).tolist()
            if command is not None and self.run_execute:
                if self.args.step2_profile and self.args.stop_at != self.controller.cfg.stop_at:
                    raise ValueError("Step 2 endpoint changed during execution")
                self.command_future = self.servo.call_async(request)
                self.command_sent_wall = wall
                self.ever_commanded = True
            if self.log is not None:
                self.log.write(json.dumps(dict(time_s=self.feedback.now(), execute=self.run_execute,
                    **status), default=json_safe, allow_nan=False)+"\n")
                self.log.flush()
            if (self.config.stop_at == "pin_align" and not self.run_execute
                    and self.controller.stage != "aborted" and wall-self.preview_started >= 3.):
                self.stop("preview_complete_without_motion")
            elif self.config.stop_at == "pin_align" and self.controller.stage == "aligned_hold":
                self.stop("lateral_alignment_complete_x_locked")
            elif self.controller.stage == "aborted":
                self.hardware_stop()
                self.write_summary()
        except (ValueError, AttributeError, RuntimeError) as error:
            self.controller.abort(str(error))
            self.last_error = str(error)
            self.hardware_stop()
            self.record_event(dict(kind="control_error", time_s=self.feedback.now(), reason=str(error)))
            self.write_summary()

    def state(self):
        observation = self.latest_observation
        return dict(step2=bool(self.args.step2_profile),
                    tip_source=("withdrawal_estimate" if self.args.step2_profile and not getattr(self.tracker,"tip_verified",False) else "rigid_tool"),
                    axial_locked=self.config.stop_at=="pin_align",
                    tip_verified=getattr(self.tracker,"tip_verified",False),
                    step2_optical_check="projection vs archived tip; no contact sensing" if self.args.step2_profile else None,
                    step2_gap_mm=None if observation is None or not self.args.step2_profile else
                        float(1000*(observation.socket_base[0]-observation.tip_base[0])),
                    step2_yz_mm=None if observation is None or not self.args.step2_profile else
                        ((observation.socket_base-observation.tip_base)[1:]*1000).tolist(),
                    hole_source=None if observation is None else observation.entry_source,
                    hole_check_m=None if observation is None else observation.entry_check_m,
                    hole_camera_m=None if observation is None else observation.hole_camera.tolist(),
                    hole_pose_base=None if getattr(self.tracker, "last_pose", None) is None
                        else dict(T_base_socket=self.tracker.last_pose.T_base_socket.tolist(),
                                  normal_base=self.tracker.last_pose.normal_base.tolist(),
                                  plane_rms_m=self.tracker.last_pose.plane_rms_m),
                    camera_namespace=self.args.camera_namespace, calibration=str(self.args.handeye or ""),
                    calibration_error=self.calibration_error, reference=str(self.reference_path or ""),
                    observation=self.observation_status, feedback=self.feedback.diagnostics(),
                    stage="idle" if self.controller is None else self.controller.stage,
                    reason="" if self.controller is None else self.controller.reason,
                    execute_allowed=self.args.execute and (not self.args.step2_profile or
                                    self.config.stop_at == "pin_align" or getattr(self.tracker,"tip_verified",False)), run_execute=self.run_execute,
                    servo_mode=self.config.servo_mode, stop_at=self.config.stop_at,
                    hold_gap_m=self.config.hold_gap_m, entry_gap_m=self.config.entry_gap_m,
                    run_dir=str(self.run_dir or ""), pipeline=self.pipeline_status, last_error=self.last_error,
                    age_s=None if observation is None else self.feedback.now()-observation.stamp,
                    socket_base_m=None if observation is None else observation.socket_base.tolist(),
                    tip_base_m=None if observation is None or observation.tip_base is None else observation.tip_base.tolist(),
                    tip_front_m=None if observation is None else observation.tip_front_m,
                    frame_age_s=None if self.image_wall is None else time.monotonic()-self.image_wall)

    def publish_state(self):
        self.publisher.publish(String(data=json.dumps(self.state(), default=json_safe, allow_nan=False)))

    def handler(self):
        node = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *values):
                pass

            def send(self, code, payload, kind="application/json"):
                data = json.dumps(payload, default=json_safe, allow_nan=False).encode() if kind == "application/json" else payload
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/":
                    self.send(200, Path(__file__).with_name("ui.html").read_bytes(), "text/html; charset=utf-8")
                elif self.path.startswith("/frame.jpg"):
                    if self.path.startswith("/frame.jpg?frozen") and node.displayed is not None:
                        ok, jpg = cv2.imencode(".jpg", node.displayed[1])
                        self.send(200, jpg.tobytes(), "image/jpeg")
                    elif node.jpg is not None:
                        self.send(200, node.jpg, "image/jpeg")
                    else:
                        self.send(503, {"error": "Waiting for camera"})
                elif self.path == "/api/state":
                    self.send(200, node.state())
                else:
                    self.send(404, {"error": "Not found"})

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 <= length <= 16384:
                        raise ValueError("Request too large")
                    payload = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(payload, dict):
                        raise ValueError("JSON object required")
                    item = dict(op=self.path.removeprefix("/api/"), payload=payload, done=threading.Event(), expires=time.monotonic()+7.5)
                    node.commands.put(item)
                    if not item["done"].wait(8):
                        self.send(504, {"error": "ROS thread did not complete the request"})
                    elif "error" in item:
                        self.send(400, {"error": item["error"]})
                    else:
                        self.send(200, {"result": item.get("value")})
                except (ValueError, TypeError) as error:
                    self.send(400, {"error": str(error)})
        return Handler

    def close(self):
        self.stop("process_exit")
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        self.worker.shutdown(wait=True, cancel_futures=True)
        if self.log:
            self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"scenarios/ground_pin_insertion/cam1.json")
    parser.add_argument("--camera-namespace", default="/cam_0")
    parser.add_argument("--servo-mode", choices=SERVO_MODES, help="Override the JSON alignment mode")
    parser.add_argument("--stop-at", choices=STOP_AT, help="Override the JSON stop stage")
    parser.add_argument("--handeye", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tip-in-tool-m", nargs=3, type=float,
                        help="Ground-pin TCP in Tool 0, metres")
    parser.add_argument("--step2", action="store_true", help="Use the local cam0 withdrawal profile, PBVS and shallow pin entry")
    parser.add_argument("--step2-profile", type=Path, help="Local slot geometry report from entry_replay")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--execute", action="store_true", help="Permit operator-triggered ServoP motion")
    parser.add_argument("--inspect-image", type=Path, help="Run the legacy point detector offline on one image")
    parser.add_argument("--legacy-model", type=Path, help="Factory front-only insertion.onnx for offline comparison")
    args = parser.parse_args()
    if args.step2:
        args.step2_profile = args.step2_profile or ROOT/"results/step2_replay/report.json"
        if not args.step2_profile.is_file():
            parser.error("Step 2 needs the local entry_replay report")
        # No manual reference selection. Resolve the matching image and wrist transform by digest.
        profile = json.loads(args.step2_profile.read_text())
        def matching(paths,digest):
            matches = [p for p in paths if hashlib.sha256(p.read_bytes()).hexdigest()==digest]
            if not matches:
                parser.error("No local reference/calibration matches the Step 2 recording")
            return matches[0]
        if not args.reference:
            args.reference = matching((ROOT/"results/ground_pin_reference").glob("*/reference.json"),
                                      profile["reference_sha256"])
        if not args.handeye:
            handeye_digest = json.loads(args.reference.read_text())["handeye_sha256"]
            args.handeye = matching((Path.home()/".ros/anyplug/calibration").glob("*/handeye_result.json"),
                                    handeye_digest)
    if args.step2_profile:
        if not args.reference or not args.handeye:
            parser.error("--step2-profile requires a matching reference and handeye")
        if args.stop_at not in (None,"pin_entry","pin_align"):
            parser.error("Step 2 supports only pin_align or pin_entry")
        args.servo_mode, args.stop_at = "pbvs", args.stop_at or "pin_entry"
    if args.inspect_image:
        if args.legacy_model is None:
            parser.error("--inspect-image requires --legacy-model")
        image = cv2.imread(str(args.inspect_image))
        if image is None:
            parser.error("Image cannot be read")
        detector = LegacyGroundPointDetector(args.legacy_model)
        print(json.dumps(dict(model_sha256=detector.sha256, points=detector.detect(image)), indent=2))
        return
    cv2.setNumThreads(2)
    rclpy.init()
    node = None
    try:
        node = GroundPinNode(args)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            # Allow the asynchronous Stop request to leave before tearing down ROS.
            end = time.monotonic()+.2
            while rclpy.ok() and time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.02)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
