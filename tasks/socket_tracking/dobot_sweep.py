"""Opt-in, bounded PULSA 7 Y translation for the fixed-socket validation."""
import time

from action_msgs.msg import GoalStatus, GoalStatusArray
from rclpy.qos import DurabilityPolicy, QoSProfile
import numpy as np
from scipy.spatial.transform import Rotation

from .dobot_feedback import pose_difference


MOVE_SERVICE = "/dobot_bringup_ros2/srv/MovL"
STOP_SERVICE = "/dobot_bringup_ros2/srv/Stop"
TASK_TOPICS = ("/task_action_server/_action/status", "/anyplug/waypoint_task/_action/status")
MAX_VISUAL_AGE_S = 0.6
MAX_ARM_AGE_S = 0.15
HOLD_S = 1.0
TOLERANCE_M = 0.0015


def sweep_targets(start, distance_mm):
    end = start.copy()
    end[1, 3] += distance_mm / 1000
    return end, start.copy()


def cartesian_request(move_type, target, speed_mm_s):
    xyz = target[:3, 3] * 1000
    rpy = Rotation.from_matrix(target[:3, :3]).as_euler("xyz", degrees=True)
    return move_type.Request(
        mode=False, a=float(xyz[0]), b=float(xyz[1]), c=float(xyz[2]),
        d=float(rpy[0]), e=float(rpy[1]), f=float(rpy[2]),
        param_value=["user=0", "tool=0", f"speed={speed_mm_s}", "a=5", "cp=0"],
    )


class DobotSweep:
    def __init__(self, node, feedback, distance, speed, execute):
        self.node = node
        self.feedback = feedback
        self.distance = distance
        self.speed = speed
        self.execute = execute
        self.state = "waiting_for_baseline"
        self.last_good = None
        self.start = None
        self.targets = ()
        self.index = 0
        self.future = None
        self.stop_future = None
        self.sent = None
        self.still_since = None
        self.error = None
        self.actions_active = {}
        self.events = []
        self.destinations = []
        if execute:
            from anyplug_interfaces.srv import MovL, Stop
            self.move_type = MovL
            self.stop_type = Stop
            self.move = node.create_client(MovL, MOVE_SERVICE)
            self.stop = node.create_client(Stop, STOP_SERVICE)
            for topic in TASK_TOPICS:
                node.create_subscription(
                    GoalStatusArray, topic, lambda msg, key=topic: self._task_status(key, msg),
                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                )

    @property
    def finished(self):
        return self.state in ("completed", "previewed", "aborted")

    def _task_status(self, topic, msg):
        self.actions_active[topic] = any(s.status in (
            GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING,
        ) for s in msg.status_list)

    def observe(self, record):
        if record["state"] == "observed" and "orientation_base_xyzw" in record:
            self.last_good = time.monotonic(), record

    def _latest_pose(self):
        latest = self.feedback.recent[-1] if self.feedback.recent else None
        if (latest is None or self.feedback.state != "dobot_feedback_ready"
                or self.feedback.now() - latest[0] > MAX_ARM_AGE_S):
            return None
        return latest[1], latest[2]

    def _event(self, message):
        self.events.append({"event": message, "ros_time_s": self.feedback.now()})
        self.node.get_logger().info(message)

    def _plan(self, pose, project):
        self.start = pose.copy()
        self.targets = sweep_targets(pose, self.distance)
        frame = self.last_good[1]
        height, width = frame["image_size"]
        margin = max(36, 0.6 * frame["panel_size_px"])
        for TCP in (self.start, *self.targets):
            pixel = project(TCP)
            if pixel is None or not (margin <= pixel[0] <= width - margin and margin <= pixel[1] <= height - margin):
                raise ValueError(f"Fixed target is too close to the image boundary (required margin {margin:.0f} px)")
            self.destinations.append({
                "tcp_xyz_user0_mm": (TCP[:3, 3] * 1000).tolist(), "predicted_socket_uv_px": pixel.tolist(),
            })
        initial, end, _ = self.destinations
        self._event(f"Dobot Y sweep {self.distance:+g} mm at {self.speed} mm/s, "
                    f"from Y={initial['tcp_xyz_user0_mm'][1]:.2f} to "
                    f"Y={end['tcp_xyz_user0_mm'][1]:.2f} mm, then return.")

    def _send_leg(self, now):
        target = self.targets[self.index]
        self.future = self.move.call_async(cartesian_request(self.move_type, target, self.speed))
        self.sent = now
        self.still_since = None
        self.state = "moving"
        self._event("Dobot MovL sent: " + ("outbound" if self.index == 0 else "return"))

    def _inside_path(self, pose):
        offset = pose[:3, 3] - self.start[:3, 3]
        low, high = sorted((0, self.distance / 1000))
        _, theta = pose_difference(self.start, pose)
        return (np.linalg.norm(offset[[0, 2]]) <= 0.004
                and low - 0.004 <= offset[1] <= high + 0.004
                and theta <= np.deg2rad(1.0))

    def advance(self, validation, project):
        if self.finished or validation.baseline is None:
            return
        now = time.monotonic()
        latest = self._latest_pose()
        vision_fresh = self.last_good is not None and now - self.last_good[0] <= MAX_VISUAL_AGE_S
        if self.state == "waiting_for_baseline":
            if latest is None or not vision_fresh:
                self.abort("Fresh arm feedback and a visible target are required")
                return
            pose, mode = latest
            if mode != 5:
                self.abort(f"Dobot must be enabled and idle (mode 5); got mode {mode}")
                return
            try:
                self._plan(pose, project)
            except ValueError as error:
                self.abort(str(error))
                return
            if not self.execute:
                self.state = "previewed"
                self._event("Preview complete; no motion command issued.")
                return
            if not self.move.service_is_ready() or not self.stop.service_is_ready():
                self.abort("Dobot MovL and Stop services are required")
                return
            if any(self.actions_active.values()):
                self.abort("A waypoint or task action already owns the arm")
                return
            self._send_leg(now)
            return

        if any(self.actions_active.values()):
            self.abort("A waypoint or task action became active")
        elif latest is None:
            self.abort("Dobot feedback expired or coordinate verification was lost")
        elif not vision_fresh:
            self.abort("Fixed-socket observation expired")
        else:
            pose, mode = latest
            if mode not in (5, 7) or not self._inside_path(pose):
                self.abort(f"Unexpected arm motion or controller mode {mode}")
                return
            if self.future is not None:
                if not self.future.done():
                    if now - self.sent > 2.0:
                        self.abort("MovL acknowledgement timed out")
                    return
                try:
                    code = self.future.result().res
                except (RuntimeError, AttributeError):
                    self.abort("MovL service failed")
                    return
                self.future = None
                if code != 0:
                    self.abort(f"MovL returned controller error {code}")
                    return
            if now - self.sent > 10:
                self.abort("Dobot did not reach the requested waypoint")
                return
            distance, angle = pose_difference(self.targets[self.index], pose)
            if mode != 5 or distance > TOLERANCE_M or angle > np.deg2rad(0.5):
                self.still_since = None
                return
            if self.still_since is None:
                self.still_since = now
            elif now - self.still_since >= HOLD_S:
                if self.index == 0:
                    self.index += 1
                    self._send_leg(now)
                else:
                    self.state = "completed"
                    self._event("Wrist returned to its starting pose and held still.")

    def abort(self, reason):
        if self.finished:
            return
        self.error = reason
        self.state = "aborted"
        self._event(f"Dobot sweep aborted: {reason}")
        if self.sent is not None and self.execute:
            if self.stop.service_is_ready():
                self.stop_future = self.stop.call_async(self.stop_type.Request())
                self._event("Dobot Stop requested.")
            else:
                self._event("Dobot Stop unavailable; use the controller stop.")

    def summary(self):
        stop_reply = None
        if self.stop_future is not None:
            if self.stop_future.done():
                try:
                    stop_reply = self.stop_future.result().res
                except (RuntimeError, AttributeError):
                    stop_reply = "failed"
            else:
                stop_reply = "unconfirmed"
        return dict(state=self.state, execute=self.execute, distance_y_mm=self.distance,
                    speed_mm_s=self.speed, error=self.error, stop_reply=stop_reply,
                    destinations=self.destinations, events=self.events)
