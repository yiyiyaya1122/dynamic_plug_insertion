"""Read-only conversion of PULSA 7 feedback to User 0 / Tool 0 poses."""
from collections import deque
import json
from statistics import median

import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from std_msgs.msg import String


FEED_TOPIC = "/dobot_bringup_ros2/msg/FeedInfo"
GET_POSE = "/dobot_bringup_ros2/srv/GetPose"
BASE_FRAME = "dobot_user0"
TOOL_FRAME = "dobot_tool0"


def pose_from_vector(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (6,) or not np.isfinite(vector).all():
        raise ValueError("Invalid Dobot pose vector")
    pose = np.eye(4)
    pose[:3, 3] = vector[:3] / 1000
    pose[:3, :3] = Rotation.from_euler("xyz", vector[3:], degrees=True).as_matrix()
    return pose


def pose_difference(first, second):
    distance = np.linalg.norm(first[:3, 3] - second[:3, 3])
    angle = Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()
    return float(distance), float(angle)


class ControllerClock:
    """Map controller ticks in milliseconds to local ROS time using receipt times."""

    def __init__(self, feedback_delay_s=0.0):
        self.offsets = deque(maxlen=150)
        self.delay = feedback_delay_s
        self.last_tick = None
        self.last_stamp = None

    def add(self, tick_ms, received_s):
        if self.last_tick is not None and tick_ms <= self.last_tick:
            return None
        self.last_tick = tick_ms
        controller_s = tick_ms * 0.001
        self.offsets.append(received_s - controller_s)
        if len(self.offsets) < 12:
            return None
        # The fitted offset includes the typical controller-to-host delay.
        stamp = min(received_s, controller_s + median(self.offsets)) - self.delay
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return None
        self.last_stamp = stamp
        return stamp


class DobotFeedback:
    def __init__(self, node, buffer, topic, pose_service, feedback_delay_s):
        from anyplug_interfaces.srv import GetPose

        self.node = node
        self.buffer = buffer
        self.pose_service = pose_service
        self.request_type = GetPose.Request
        self.clock = ControllerClock(feedback_delay_s)
        self.delay = feedback_delay_s
        self.client = node.create_client(GetPose, pose_service)
        self.recent = deque(maxlen=80)
        self.last_received = None
        self.frame_source = None
        self.verified_at = None
        self.last_check = 0.0
        self.pending = None
        self.state = "waiting_for_dobot_feed"
        self.last_check_error = None
        self.verification_count = 0
        self.mismatches = 0
        node.create_subscription(String, topic, self.on_feed, QoSProfile(
            depth=4, reliability=ReliabilityPolicy.BEST_EFFORT,
        ))
        node.create_timer(0.1, self.check_tool_reference)

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def invalidate(self, state):
        self.verified_at = None
        self.buffer.samples.clear()
        self.pending = None
        self.state = state

    def on_feed(self, msg):
        try:
            packet = json.loads(msg.data)
            tick = int(packet["controller_timer"])
            pose = pose_from_vector(packet["tool_vector_actual"])
            mode = int(packet["robot_mode"])
        except (ValueError, KeyError, TypeError, OverflowError):
            return
        now = self.now()
        if tick == self.clock.last_tick:
            return
        if (self.clock.last_tick is not None and tick < self.clock.last_tick) or (
            self.last_received is not None and not 0 <= now - self.last_received < 0.5
        ):
            self.invalidate("waiting_for_dobot_feed_after_gap")
            self.clock = ControllerClock(self.delay)
            self.recent.clear()
        self.last_received = now
        stamp = self.clock.add(tick, now)
        self.recent.append((now, pose, mode))

        user, tool = packet.get("userCoordinate"), packet.get("toolCoordinate")
        # A supplied nonzero ID is authoritative even when the other ID is absent.
        if user not in (0, None) or tool not in (0, None):
            self.invalidate("dobot_user_or_tool_is_not_zero")
            self.frame_source = None
            self.recent.clear()
            return
        source = "feed_ids" if user == tool == 0 else "get_pose_verified"
        if self.frame_source != source:
            self.invalidate("waiting_for_dobot_get_pose_check")
            self.frame_source = source

        if source == "get_pose_verified" and self.verified_at is None:
            return
        if stamp is None:
            self.state = "warming_up_dobot_clock"
            return
        self.state = "dobot_feedback_ready"
        self.buffer.add(stamp, pose)

    def stationary(self, now):
        recent = [item for item in self.recent if now - item[0] <= 0.35]
        if len(recent) < 6 or recent[-1][0] - recent[0][0] < 0.23 or now - recent[-1][0] > 0.12:
            return False
        reference = recent[0][1]
        for _, pose, mode in recent:
            distance, angle = pose_difference(reference, pose)
            if mode not in (4, 5, 6) or distance > 0.0007 or angle > np.deg2rad(0.3):
                return False
        return True

    def check_tool_reference(self, *, refresh=False):
        now = self.now()
        if self.last_received is not None and now - self.last_received > 0.5:
            self.invalidate("dobot_feedback_stale")
            return
        if self.pending is not None:
            future, requested = self.pending
            if now - requested > 1.0:
                self.client.remove_pending_request(future)
                self.pending = None
                if self.verified_at is None:
                    self.state = "dobot_get_pose_timed_out"
            return
        if self.frame_source != "get_pose_verified":
            return
        check_interval = 4.0 if self.verified_at is not None and not refresh else 0.5
        if now - self.last_check < check_interval or not self.stationary(now):
            return
        if not self.client.service_is_ready():
            if self.verified_at is None:
                self.state = "waiting_for_dobot_get_pose_service"
            return
        future = self.client.call_async(self.request_type(user=0, tool=0))
        self.pending = future, now
        self.last_check = now
        future.add_done_callback(self.finish_check)

    def finish_check(self, future):
        if self.pending is None or future is not self.pending[0]:
            return
        self.pending = None
        now = self.now()
        if self.frame_source != "get_pose_verified" or not self.stationary(now):
            return
        try:
            reply = future.result()
            if reply.res != 0:
                raise ValueError(f"GetPose status {reply.res}")
            values = reply.robot_return.strip()
            if not (values.startswith("{") and values.endswith("}")):
                raise ValueError("Unexpected GetPose response")
            expected = pose_from_vector(values[1:-1].split(","))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            if self.verified_at is None:
                self.state = "dobot_get_pose_failed"
            return
        distance, angle = pose_difference(self.recent[-1][1], expected)
        self.last_check_error = {"position_mm": distance * 1000, "angle_deg": float(np.degrees(angle))}
        if distance > 0.0015 or angle > np.deg2rad(0.5):
            self.mismatches += 1
            self.invalidate("dobot_feed_differs_from_user0_tool0")
            return
        self.verified_at = now
        self.verification_count += 1

    def diagnostics(self):
        return {
            "frame_source": self.frame_source, "state": self.state,
            "controller_to_ros_offset_s": median(self.clock.offsets) if self.clock.offsets else None,
            "applied_feedback_delay_s": self.delay, "get_pose_compare": self.last_check_error,
            "successful_get_pose_checks": self.verification_count, "frame_mismatches": self.mismatches,
        }
