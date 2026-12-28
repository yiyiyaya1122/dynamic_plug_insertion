"""Stage 3: Single-axis Y closed-loop tracking on PULSA 7 via continuous ServoP."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

from action_msgs.msg import GoalStatus, GoalStatusArray
import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation

from algorithms.control.y_follow import SingleAxisYFollower, YFollowerConfig
from algorithms.vision.socket_identity import BaseSocketIdentity
from algorithms.vision.socket_pose import SOCKET_FRAME_CONVENTION
from algorithms.vision.socket_rgb_flow import ANCHOR_MAX_AGE_S, RGB_MAX_AGE_S
from .dobot_feedback import pose_difference
from .dobot_sweep import MAX_ARM_AGE_S, STOP_SERVICE, TASK_TOPICS
from .moving_validation import _signed_summary, _summary, relative_rpy_deg


SERVO_P_SERVICE = "/dobot_bringup_ros2/srv/ServoP"
CORRIDOR_XZ_M = 0.006
CORRIDOR_Y_MARGIN_M = 0.008
CORRIDOR_ORI_DEG = 1.5
SERVO_ACK_TIMEOUT_S = 0.5


def servo_p_request(servo_type, target_pose, servo_t_s, aheadtime, gain, send_user_tool=False):
    """Build a Dobot V4 ServoP request locking X, Z, and orientation to target_pose."""
    xyz_mm = target_pose[:3, 3] * 1000.0
    rpy_deg = Rotation.from_matrix(target_pose[:3, :3]).as_euler("xyz", degrees=True)
    params = []
    if send_user_tool:
        params.extend(["user=0", "tool=0"])
    params.extend([
        f"t={float(servo_t_s):.3f}",
        f"aheadtime={float(aheadtime):g}",
        f"gain={float(gain):g}",
    ])
    return servo_type.Request(
        a=float(xyz_mm[0]),
        b=float(xyz_mm[1]),
        c=float(xyz_mm[2]),
        d=float(rpy_deg[0]),
        e=float(rpy_deg[1]),
        f=float(rpy_deg[2]),
        param_value=params,
    )


class DobotYServo:
    """Follow a moving socket along base Y while holding TCP X, Z, and orientation fixed.

    By default (`execute=False`) this runs in dry-run mode: it acquires the baseline,
    computes feedforward + P feedback commands, logs every tick and socket pitch/yaw,
    and issues no motion command. Passing `execute=True` streams continuous ServoP
    targets to PULSA 7 with soft limits, deceleration on stale/lost target, and hard
    safety aborts calling Stop.
    """

    def __init__(
        self,
        node,
        feedback,
        path,
        duration_s,
        baseline_duration_s,
        baseline_timeout_s,
        metadata,
        report,
        *,
        execute: bool = False,
        y_limit_m: float = 0.06,
        kp_s: float = 2.5,
        ff_gain: float = 1.0,
        max_speed_m_s: float = 0.04,
        max_accel_m_s2: float = 0.12,
        stop_decel_m_s2: float = 0.15,
        max_obs_age_s: float = 0.35,
        max_prediction_s: float = 0.20,
        pos_deadband_m: float = 0.0,
        velocity_deadband_m_s: float = 0.002,
        servo_period_s: float = 0.04,
        servo_aheadtime: float = 50.0,
        servo_gain: float = 500.0,
        send_user_tool: bool = False,
        on_tick=None,
    ):
        self.node = node
        self.feedback = feedback
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.obs_file = (self.path / "observations.jsonl").open("w", buffering=1)
        self.servo_file = (self.path / "servo_log.jsonl").open("w", buffering=1)
        self.duration_s = float(duration_s)
        self.baseline_duration_s = float(baseline_duration_s)
        self.baseline_timeout_s = float(baseline_timeout_s)
        self.metadata = metadata
        self.report = report
        self.execute = bool(execute)
        self.y_limit_m = float(y_limit_m)
        self.kp_s = float(kp_s)
        self.ff_gain = float(ff_gain)
        self.max_speed_m_s = float(max_speed_m_s)
        self.max_accel_m_s2 = float(max_accel_m_s2)
        self.stop_decel_m_s2 = float(stop_decel_m_s2)
        self.max_obs_age_s = float(max_obs_age_s)
        self.max_prediction_s = float(max_prediction_s)
        self.pos_deadband_m = float(pos_deadband_m)
        self.velocity_deadband_m_s = float(velocity_deadband_m_s)
        self.servo_period_s = float(servo_period_s)
        self.servo_aheadtime = float(servo_aheadtime)
        self.servo_gain = float(servo_gain)
        self.send_user_tool = bool(send_user_tool)
        self.on_tick = on_tick

        self.started = time.monotonic()
        self.active_started = None
        self.last_wait_report = self.started
        self.last_step_wall = None
        self.state = "waiting_for_baseline"
        self.error = None
        self.closed = False

        self.identity = BaseSocketIdentity()
        self.rgb_flow = None
        self.bridging_depth = False
        self.baseline_window = []
        self.baseline = None
        self.start_tcp = None
        self.y_offset_m = None
        self.follower: SingleAxisYFollower | None = None
        self.last_sent_y_m = None
        self.latest_rpy_deg = (None, None, None)

        self.obs_states = Counter()
        self.identity_counts = Counter()
        self.mode_counts = Counter()
        self.servo_rows = []
        self.obs_rows = []
        self.events = []
        self.commands_sent = 0
        self.skipped_busy = 0
        self.servo_errors = 0
        self.stop_decel_events = 0
        self.workspace_limit_hits = 0
        self.prev_mode = None

        self.actions_active = {}
        self.future = None
        self.future_sent_wall = None
        self.stop_future = None
        self.ever_commanded = False

        if self.execute:
            from anyplug_interfaces.srv import ServoP, Stop

            self.servo_type = ServoP
            self.stop_type = Stop
            self.servo_client = node.create_client(ServoP, SERVO_P_SERVICE)
            self.stop_client = node.create_client(Stop, STOP_SERVICE)
            for topic in TASK_TOPICS:
                node.create_subscription(
                    GoalStatusArray,
                    topic,
                    lambda msg, key=topic: self._task_status(key, msg),
                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                )

        self.report(f"Y-axis servo logs ({'EXECUTE' if self.execute else 'DRY-RUN'}): {self.path}")
        self.report("Hold the arm and socket still until baseline is ready.")

    @property
    def finished(self):
        return self.state in ("completed", "aborted")

    def is_holding_still(self):
        return (
            self.follower is not None
            and self.follower.mode == "holding"
            and abs(self.follower.v_cmd_m_s) < 1e-3
        )

    def _task_status(self, topic, msg):
        self.actions_active[topic] = any(
            s.status in (
                GoalStatus.STATUS_ACCEPTED,
                GoalStatus.STATUS_EXECUTING,
                GoalStatus.STATUS_CANCELING,
            )
            for s in msg.status_list
        )

    def _event(self, message):
        ros_t = self.feedback.now() if self.feedback is not None else 0.0
        self.events.append({"event": message, "ros_time_s": ros_t})
        self.report(message)

    def _latest_arm(self):
        if self.feedback is None or not self.feedback.recent:
            return None
        latest = self.feedback.recent[-1]
        if self.feedback.state != "dobot_feedback_ready" or self.feedback.now() - latest[0] > MAX_ARM_AGE_S:
            return None
        return latest[1], latest[2]

    def _inside_corridor(self, pose):
        offset = pose[:3, 3] - self.start_tcp[:3, 3]
        _, theta = pose_difference(self.start_tcp, pose)
        return (
            np.linalg.norm(offset[[0, 2]]) <= CORRIDOR_XZ_M
            and abs(offset[1]) <= self.y_limit_m + CORRIDOR_Y_MARGIN_M
            and theta <= np.deg2rad(CORRIDOR_ORI_DEG)
        )

    def observe_rgb(self, sample):
        if self.state != "active" or self.identity.lost:
            return
        if sample is None:
            self.follower.rgb_position = None
            return
        self.follower.update_rgb_feedback(
            sample.stamp_s, sample.y_m, sample.anchor_s,
            min(sample.stamp_s + RGB_MAX_AGE_S, sample.anchor_s + ANCHOR_MAX_AGE_S),
        )

    def observe(self, status, now=None):
        if self.finished:
            return
        wall = time.monotonic() if now is None else now
        record = {"elapsed_s": wall - self.started, **status}
        usable = status["state"] == "observed" and "orientation_base_xyzw" in status
        motion = status.get("tcp_motion", "unknown")

        if self.state == "waiting_for_baseline":
            record["phase"] = "baseline"
            self._baseline_sample(record, wall, usable and motion == "stationary")
            if self.baseline is None and wall - self.last_wait_report >= 5.0:
                self.report(
                    f"Waiting for baseline: vision={status['state']}, "
                    f"base={status.get('base', 'unavailable')}, arm={motion}."
                )
                self.last_wait_report = wall
        else:
            record["phase"] = self.state
            self.obs_states[status["state"]] += 1
            identity = status.get("identity")
            if identity is not None:
                self.identity_counts[identity["reason"]] += 1
            self.bridging_depth = status["state"] == "rgbd_unavailable_flow"
            if usable:
                base_pos, base_rot = self.baseline
                pos = np.asarray(record["position_base_m"], dtype=float)
                rot = Rotation.from_quat(record["orientation_base_xyzw"])
                roll, pitch, yaw = relative_rpy_deg(base_rot, rot)
                self.latest_rpy_deg = (roll, pitch, yaw)
                record["delta_socket_base_mm"] = ((pos - base_pos) * 1000.0).tolist()
                record["socket_roll_deg"] = roll
                record["socket_pitch_deg"] = pitch
                record["socket_yaw_deg"] = yaw
                self.obs_rows.append(record)
                if self.state == "active" and self.follower is not None:
                    vel = record.get("velocity_base_m_s")
                    vy = float(vel[1]) if vel is not None else None
                    self.follower.update_observation(record["capture_time_s"], float(pos[1]), vy)
            elif self.follower is not None and not self.bridging_depth:
                self.follower.mark_target_lost()
                self.rgb_flow = None

        self.obs_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _baseline_sample(self, record, wall, usable):
        if not usable:
            self.baseline_window.clear()
            return
        capture = record["capture_time_s"]
        if self.baseline_window and capture - self.baseline_window[-1]["capture_time_s"] > 0.6:
            self.baseline_window.clear()
        if self.baseline_window:
            prev_tcp = np.asarray(self.baseline_window[0]["robot_tcp_position_base_m"])
            first_rot = Rotation.from_quat(self.baseline_window[0]["robot_tcp_orientation_base_xyzw"])
            cur_rot = Rotation.from_quat(record["robot_tcp_orientation_base_xyzw"])
            if (
                np.linalg.norm(np.asarray(record["robot_tcp_position_base_m"]) - prev_tcp) > 0.002
                or (first_rot.inv() * cur_rot).magnitude() > np.deg2rad(0.7)
            ):
                self.baseline_window.clear()
        self.baseline_window.append(record)
        span = capture - self.baseline_window[0]["capture_time_s"]
        min_frames = 2 if self.baseline_duration_s <= 0.2 else 6
        if span < self.baseline_duration_s or len(self.baseline_window) < min_frames:
            return

        arm = self._latest_arm()
        if arm is None:
            self.abort("Fresh Dobot feedback is required to start Y-axis servo")
            return
        tcp_pose, mode = arm
        if self.execute:
            if mode != 5:
                self.abort(f"Dobot must be enabled and idle (mode 5) before servo; got mode {mode}")
                return
            if not self.servo_client.service_is_ready() or not self.stop_client.service_is_ready():
                self.abort("Dobot ServoP and Stop services are required")
                return
            if any(self.actions_active.values()):
                self.abort("A waypoint or task action already owns the arm")
                return

        positions = [item["position_base_m"] for item in self.baseline_window]
        orientations = Rotation.from_quat([item["orientation_base_xyzw"] for item in self.baseline_window])
        # Use latest socket Y for bumpless engagement even if the socket is already moving.
        latest_pos = np.asarray(self.baseline_window[-1]["position_base_m"], dtype=float)
        self.baseline = latest_pos, orientations.mean()
        self.start_tcp = tcp_pose.copy()
        start_y = float(self.start_tcp[1, 3])
        self.y_offset_m = start_y - float(latest_pos[1])

        config = YFollowerConfig(
            kp_s=self.kp_s,
            ff_gain=self.ff_gain,
            max_speed_m_s=self.max_speed_m_s,
            max_accel_m_s2=self.max_accel_m_s2,
            stop_decel_m_s2=self.stop_decel_m_s2,
            max_obs_age_s=self.max_obs_age_s,
            max_prediction_s=self.max_prediction_s,
            pos_deadband_m=self.pos_deadband_m,
            velocity_deadband_m_s=self.velocity_deadband_m_s,
            y_min_m=start_y - self.y_limit_m,
            y_max_m=start_y + self.y_limit_m,
        )
        self.follower = SingleAxisYFollower(start_y, self.y_offset_m, config)
        latest_vel = self.baseline_window[-1].get("velocity_base_m_s")
        init_vy = float(latest_vel[1]) if latest_vel is not None else 0.0
        self.follower.update_observation(capture, float(latest_pos[1]), init_vy)
        self.last_sent_y_m = start_y
        self.active_started = wall
        self.last_step_wall = wall
        self.state = "active"
        self._event(
            f"Baseline ready ({len(positions)} frames). Starting Y-axis "
            f"{'ServoP closed-loop' if self.execute else 'dry-run'} around "
            f"Y={start_y*1000:.2f} mm (limit +/-{self.y_limit_m*1000:.1f} mm, "
            f"X={self.start_tcp[0,3]*1000:.2f} mm, Z={self.start_tcp[2,3]*1000:.2f} mm fixed)."
        )

    def _poll_servo_future(self, wall):
        if self.future is None:
            return True
        if not self.future.done():
            if wall - self.future_sent_wall > SERVO_ACK_TIMEOUT_S:
                self.servo_errors += 1
                self.abort("ServoP acknowledgement timed out")
                return False
            return True
        try:
            code = self.future.result().res
        except (RuntimeError, AttributeError):
            self.future = None
            self.servo_errors += 1
            self.abort("ServoP service call failed")
            return False
        self.future = None
        if code != 0:
            self.servo_errors += 1
            self.abort(f"ServoP returned controller error {code}")
            return False
        return True

    def step(self, now=None):
        """Run one periodic servo tick (called by ROS timer at servo_period_s)."""
        if self.finished:
            return
        wall = time.monotonic() if now is None else now
        if self.state == "waiting_for_baseline":
            if wall - self.started >= self.baseline_timeout_s:
                self.state = "completed"
                self._event("Baseline timed out before Y-axis servo could start.")
            return

        if not self._poll_servo_future(wall):
            return
        if self.execute and any(self.actions_active.values()):
            self.abort("A waypoint or task action became active during Y-axis servo")
            return

        arm = self._latest_arm()
        if arm is None:
            self.abort("Dobot feedback expired or coordinate verification was lost")
            return
        tcp_pose, mode = arm
        if self.execute and mode not in (5, 7):
            self.abort(f"Unexpected Dobot controller mode {mode} during Y-axis servo")
            return
        if not self._inside_corridor(tcp_pose):
            self.abort("TCP exited the fixed-X/Z/orientation Y-servo safety corridor")
            return

        dt = self.servo_period_s if self.last_step_wall is None else max(0.005, min(0.15, wall - self.last_step_wall))
        self.last_step_wall = wall

        # Transition to smooth deceleration stop when finite duration elapses.
        if self.state == "active" and self.duration_s > 0 and wall - self.active_started >= self.duration_s:
            self.state = "stopping"
            self.follower.mark_target_lost()
            self._event("Duration reached; decelerating smoothly to stop.")

        now_ros = self.feedback.now()
        if self.bridging_depth and not self.follower.has_fresh_rgb(now_ros):
            self.bridging_depth = False
            self.identity.miss()
            self.follower.mark_target_lost()
            self.rgb_flow = None
            self._event("RGB-D depth unavailable and RGB feedback expired or was rejected.")
        tcp_y = float(tcp_pose[1, 3])
        out = self.follower.step(now_ros, dt, tcp_y)

        if out.mode == "decelerating" and self.prev_mode == "tracking":
            self.stop_decel_events += 1
            self._event(f"Decelerating to hold ({out.reason}, obs_age={out.obs_age_s}).")
        elif out.mode == "tracking" and self.prev_mode in ("decelerating", "holding"):
            self._event("Target reacquired; resuming smooth Y-axis tracking.")
        self.prev_mode = out.mode
        self.mode_counts[out.mode] += 1
        if out.clamped_limit:
            self.workspace_limit_hits += 1

        servo_sent = False
        skipped_busy = False
        if self.execute:
            need_send = out.mode in ("tracking", "decelerating") or abs(out.y_cmd_m - self.last_sent_y_m) >= 0.0001
            if need_send:
                if self.future is not None:
                    skipped_busy = True
                    self.skipped_busy += 1
                else:
                    target = self.start_tcp.copy()
                    target[1, 3] = out.y_cmd_m
                    req = servo_p_request(
                        self.servo_type,
                        target,
                        self.servo_period_s,
                        self.servo_aheadtime,
                        self.servo_gain,
                        send_user_tool=self.send_user_tool,
                    )
                    self.future = self.servo_client.call_async(req)
                    self.future_sent_wall = wall
                    self.last_sent_y_m = out.y_cmd_m
                    self.commands_sent += 1
                    self.ever_commanded = True
                    servo_sent = True

        xz_drift_mm = float(1000.0 * np.linalg.norm((tcp_pose[:3, 3] - self.start_tcp[:3, 3])[[0, 2]]))
        _, ori_drift_rad = pose_difference(self.start_tcp, tcp_pose)
        roll, pitch, yaw = self.latest_rpy_deg
        tick_row = {
            "elapsed_s": wall - self.started,
            "socket_frame_convention": SOCKET_FRAME_CONVENTION,
            "ros_time_s": now_ros,
            "phase": self.state,
            "mode": out.mode,
            "reason": out.reason,
            "tcp_y_mm": tcp_y * 1000.0,
            "y_target_mm": None if out.y_target_m is None else out.y_target_m * 1000.0,
            "y_cmd_mm": out.y_cmd_m * 1000.0,
            "y_error_mm": None if out.y_error_m is None else out.y_error_m * 1000.0,
            "y_cmd_minus_tcp_mm": (out.y_cmd_m - tcp_y) * 1000.0,
            "v_cmd_mm_s": out.v_cmd_m_s * 1000.0,
            "v_ff_mm_s": out.v_ff_m_s * 1000.0,
            "v_fb_mm_s": out.v_fb_m_s * 1000.0,
            "obs_age_s": out.obs_age_s,
            "position_source": out.position_source,
            "clamped_limit": out.clamped_limit,
            "servo_sent": servo_sent,
            "servo_skipped_busy": skipped_busy,
            "tcp_x_mm": float(tcp_pose[0, 3] * 1000.0),
            "tcp_z_mm": float(tcp_pose[2, 3] * 1000.0),
            "tcp_xz_drift_mm": xz_drift_mm,
            "tcp_ori_drift_deg": float(np.degrees(ori_drift_rad)),
            "socket_roll_deg": roll,
            "socket_pitch_deg": pitch,
            "socket_yaw_deg": yaw,
        }
        self.servo_rows.append(tick_row)
        self.servo_file.write(json.dumps(tick_row, ensure_ascii=False, allow_nan=False) + "\n")
        if self.on_tick is not None:
            self.on_tick({
                **tick_row,
                "execute": self.execute,
                "y_bounds_mm": [
                    float((self.start_tcp[1, 3] - self.y_limit_m) * 1000.0),
                    float((self.start_tcp[1, 3] + self.y_limit_m) * 1000.0),
                ],
                "commands_sent": self.commands_sent,
                "skipped_busy": self.skipped_busy,
                "servo_errors": self.servo_errors,
                "stop_decel_events": self.stop_decel_events,
            })

        if self.state == "stopping" and out.mode == "holding" and abs(out.v_cmd_m_s) < 1e-6:
            self.state = "completed"
            self._event("Y-axis servo smoothly decelerated and finished.")

    def update_tuning(
        self,
        *,
        kp_s=None,
        ff_gain=None,
        max_speed_m_s=None,
        y_limit_m=None,
        pos_deadband_m=None,
        velocity_deadband_m_s=None,
    ):
        """Live-update safe controller gains/limits while running."""
        if kp_s is not None:
            self.kp_s = float(np.clip(kp_s, 0.0, 6.0))
        if ff_gain is not None:
            self.ff_gain = float(np.clip(ff_gain, 0.0, 1.4))
        if max_speed_m_s is not None:
            self.max_speed_m_s = float(np.clip(max_speed_m_s, 0.005, 0.10))
        if y_limit_m is not None:
            self.y_limit_m = float(np.clip(y_limit_m, 0.005, 0.50))
        if pos_deadband_m is not None:
            self.pos_deadband_m = float(np.clip(pos_deadband_m, 0.0, 0.005))
        if velocity_deadband_m_s is not None:
            self.velocity_deadband_m_s = float(np.clip(velocity_deadband_m_s, 0.0, 0.015))
        if self.follower is not None and self.start_tcp is not None:
            start_y = float(self.start_tcp[1, 3])
            self.follower.config = YFollowerConfig(
                kp_s=self.kp_s,
                ff_gain=self.ff_gain,
                max_speed_m_s=self.max_speed_m_s,
                max_accel_m_s2=self.max_accel_m_s2,
                stop_decel_m_s2=self.stop_decel_m_s2,
                max_obs_age_s=self.max_obs_age_s,
                max_prediction_s=self.max_prediction_s,
                pos_deadband_m=self.pos_deadband_m,
                velocity_deadband_m_s=self.velocity_deadband_m_s,
                y_min_m=start_y - self.y_limit_m,
                y_max_m=start_y + self.y_limit_m,
            )

    def request_stop(self, reason="User requested smooth stop"):
        """Smoothly decelerate to zero velocity and end cleanly."""
        if self.finished:
            return
        if self.state == "waiting_for_baseline":
            self.state = "completed"
            self._event(f"{reason} (before baseline completed).")
            return
        if self.state == "active":
            self.state = "stopping"
            if self.follower is not None:
                self.follower.mark_target_lost()
            self._event(f"{reason}; decelerating smoothly to stop.")

    def abort(self, reason):
        if self.finished:
            return
        self.error = reason
        self.state = "aborted"
        self._event(f"Y-axis servo aborted: {reason}")
        if self.ever_commanded and self.execute:
            if self.stop_client.service_is_ready():
                self.stop_future = self.stop_client.call_async(self.stop_type.Request())
                self._event("Dobot Stop requested.")
            else:
                self._event("Dobot Stop unavailable; use the controller stop.")

    def close(self, diagnostics=None, interrupted=False):
        if self.closed:
            return
        self.closed = True
        self.obs_file.close()
        self.servo_file.close()

        stop_reply = None
        if self.stop_future is not None:
            if self.stop_future.done():
                try:
                    stop_reply = self.stop_future.result().res
                except (RuntimeError, AttributeError):
                    stop_reply = "failed"
            else:
                stop_reply = "unconfirmed"

        if self.baseline is None:
            outcome = "no_stationary_baseline"
        elif self.state == "aborted":
            outcome = "y_servo_aborted"
        else:
            outcome = "completed_y_servo" if self.execute else "completed_dry_run"
        if diagnostics and diagnostics.get("frame_mismatches", 0):
            outcome = "dobot_reference_mismatch"

        tracking_rows = [r for r in self.servo_rows if r["mode"] == "tracking"]
        summary = {
            "outcome": outcome,
            "interrupted": interrupted,
            "execute": self.execute,
            "error": self.error,
            "stop_reply": stop_reply,
            "metadata": self.metadata,
            "dobot_feedback": diagnostics,
            "baseline_frames": len(self.baseline_window) if self.baseline else 0,
            "observation_status_counts": dict(self.obs_states),
            "identity_counts": dict(self.identity_counts),
            "servo_ticks": len(self.servo_rows),
            "mode_counts": dict(self.mode_counts),
            "position_source_counts": dict(Counter(r["position_source"] for r in tracking_rows)),
            "stop_decel_events": self.stop_decel_events,
            "workspace_limit_hits": self.workspace_limit_hits,
            "servo_io": {
                "commands_sent": self.commands_sent,
                "skipped_busy": self.skipped_busy,
                "servo_errors": self.servo_errors,
            },
            "events": self.events,
        }
        if self.baseline is not None and self.start_tcp is not None:
            summary["baseline"] = {
                "socket_position_base_m": self.baseline[0].tolist(),
                "socket_orientation_base_xyzw": self.baseline[1].as_quat().tolist(),
                "start_tcp_position_base_m": self.start_tcp[:3, 3].tolist(),
                "start_tcp_orientation_base_xyzw": Rotation.from_matrix(self.start_tcp[:3, :3]).as_quat().tolist(),
                "locked_y_offset_mm": float(self.y_offset_m * 1000.0),
                "y_bounds_mm": [
                    float((self.start_tcp[1, 3] - self.y_limit_m) * 1000.0),
                    float((self.start_tcp[1, 3] + self.y_limit_m) * 1000.0),
                ],
            }
        if self.servo_rows:
            summary["tracking_metrics"] = {
                "tracking_samples": len(tracking_rows),
                "y_error_mm": _summary([abs(r["y_error_mm"]) for r in tracking_rows if r["y_error_mm"] is not None]),
                "y_error_signed_mm": _signed_summary([r["y_error_mm"] for r in tracking_rows if r["y_error_mm"] is not None]),
                "y_cmd_minus_tcp_mm": _summary([abs(r["y_cmd_minus_tcp_mm"]) for r in self.servo_rows]),
                "v_cmd_mm_s": _summary([abs(r["v_cmd_mm_s"]) for r in self.servo_rows]),
                "v_ff_mm_s": _summary([abs(r["v_ff_mm_s"]) for r in tracking_rows]),
                "v_fb_mm_s": _summary([abs(r["v_fb_mm_s"]) for r in tracking_rows]),
                "obs_age_s": _summary([r["obs_age_s"] for r in self.servo_rows if r["obs_age_s"] is not None]),
            }
            summary["fixed_axes_check"] = {
                "tcp_x_span_mm": float(np.ptp([r["tcp_x_mm"] for r in self.servo_rows])),
                "tcp_y_span_mm": float(np.ptp([r["tcp_y_mm"] for r in self.servo_rows])),
                "tcp_z_span_mm": float(np.ptp([r["tcp_z_mm"] for r in self.servo_rows])),
                "tcp_xz_drift_mm": _summary([r["tcp_xz_drift_mm"] for r in self.servo_rows]),
                "tcp_ori_drift_deg": _summary([r["tcp_ori_drift_deg"] for r in self.servo_rows]),
            }
        if self.obs_rows:
            summary["recorded_socket_orientation_deg"] = {
                "samples": len(self.obs_rows),
                "roll_deg": _signed_summary([r["socket_roll_deg"] for r in self.obs_rows]),
                "pitch_deg": _signed_summary([r["socket_pitch_deg"] for r in self.obs_rows]),
                "yaw_deg": _signed_summary([r["socket_yaw_deg"] for r in self.obs_rows]),
            }
        (self.path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        self.report(f"Y-axis servo {outcome}: {self.path / 'summary.json'}")
        if tracking_rows:
            err = summary["tracking_metrics"]["y_error_mm"]
            if err is not None:
                self.report(
                    f"Y tracking error: rms {err['rms']:.2f} mm, p95 {err['p95']:.2f} mm, "
                    f"max {err['max']:.2f} mm ({len(tracking_rows)} ticks, "
                    f"{self.stop_decel_events} decel-stop events)."
                )
