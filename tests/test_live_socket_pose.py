import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from algorithms.vision.socket_pose import (
    COMBINATION_FIVE,
    SOCKET_FRAME_CONVENTION,
    Panel,
    PanelLock,
    PoseHistory,
    RegisteredDepth,
    detect_panels,
)


def test_select_five_slot_panel_and_keep_identity_during_loss():
    rgb = np.full((480, 640, 3), 48, dtype=np.uint8)
    size = 116
    for x in (114, 385):
        cv2.rectangle(rgb, (x, 142), (x + size, 142 + size), (238, 238, 238), -1)
        for u, v in COMBINATION_FIVE:
            px, py = round(x + u * size), round(142 + v * size)
            cv2.rectangle(rgb, (px - 1, py - 4), (px + 1, py + 4), (30, 30, 30), -1)

    left, right = detect_panels(rgb)
    lock = PanelLock(loss_s=0.6)
    assert lock.select([left, right], 0.0, 640) is right
    assert lock.select([left], 0.1, 640) is None
    moved = Panel(right.corners + [15, 2], right.slots + [15, 2])
    assert lock.select([left, moved], 0.2, 640) is moved
    assert lock.select([left, right], 0.9, 640) is None
    assert lock.lost
    lock.reset()
    assert lock.select([left], 1.0, 640) is None


def test_metric_pose_uses_rgb_axes_and_native_depth_extrinsic():
    K = np.array([[392., 0, 307], [0, 391, 244], [0, 0, 1]])
    D = np.array([-0.04, 0.05, 0., 0., 0.])
    depth_K = np.array([[390., 0, 315], [0, 390, 246], [0, 0, 1]])
    T_color_depth = np.eye(4)
    T_color_depth[:3, :3] = Rotation.from_euler("y", 3, degrees=True).as_matrix()
    T_color_depth[:3, 3] = [0.006, -0.003, 0.01]
    C = Rotation.from_euler("xyz", [13, -17, 7], degrees=True).as_matrix()
    corner = np.array([0.04, -0.08, 0.3])
    width, height = (0.082, 0.086)
    uv = np.vstack(([[0, 0], [1, 0], [1, 1], [0, 1]], COMBINATION_FIVE))
    color_points = corner + (uv * [width, height]) @ C[:, :2].T
    pixels, _ = cv2.projectPoints(color_points, np.zeros(3), np.zeros(3), K, D)
    pixels = pixels.reshape(-1, 2).astype(np.float32)
    panel = Panel(pixels[:4], pixels[4:])
    v, u = np.mgrid[:480, :640]
    rays = np.stack(((u - 315) / 390, (v - 246) / 390, np.ones_like(u)), axis=-1)
    normal = C[:, 2]
    depth = ((corner - T_color_depth[:3, 3]) @ normal) / (rays @ T_color_depth[:3, :3].T @ normal)
    depth[::6, :] += 0.03
    estimator = RegisteredDepth(depth_K, np.zeros(5), depth.shape, K, D, T_color_depth)
    result = estimator.estimate(panel, depth)
    np.testing.assert_allclose(result.pose[:3, 3], color_points[-3:].mean(axis=0), atol=0.0002)
    np.testing.assert_allclose(result.pose[:3, :3], C[:, [2, 0, 1]] * [1, -1, -1], atol=2e-5)
    assert result.inliers < result.depth_points
    assert estimator.estimate(panel, np.zeros_like(depth)) is None


def test_velocity_uses_capture_time_and_signed_angular_rate():
    history = PoseHistory()
    reoriented = PoseHistory()
    angular_rate = np.array([0.25, -0.13, 0.08])
    for t in (0.00, 0.03, 0.09, 0.14, 0.20, 0.26):
        pose = np.eye(4)
        pose[:3, 3] = [0.1, 0.12 * t, 0.3 - 0.02 * t]
        pose[:3, :3] = Rotation.from_rotvec(angular_rate * t).as_matrix()
        history.add(1797323763 + t, pose)
        reoriented.add(1797323763 + t, pose @ np.diag([1, -1, -1, 1]))
    linear, angular = history.velocity()
    np.testing.assert_allclose(linear, [0, 0.12, -0.02], atol=1e-6)
    np.testing.assert_allclose(angular, angular_rate, atol=1e-6)
    np.testing.assert_allclose(reoriented.velocity(), (linear, angular), atol=1e-12)
    history.reset()
    assert history.velocity() is None


def test_fixed_socket_validation_scores_motion_and_return(tmp_path):
    import json
    from tasks.socket_tracking.static_validation import StaticSocketValidation

    run = StaticSocketValidation(tmp_path / "run", 3.0, 0.6, 10.0, {}, lambda _: None)
    for index in range(25):
        phase = "moving" if 10 <= index < 17 else "stationary"
        before = index < 10
        raw_shift = 0.022 if phase == "moving" else 0
        corrected_shift = 0.001 if phase == "moving" else 0
        run.observe(dict(
            state="observed", rgbd_pairs=index + 1, replaced_pairs=0,
            capture_time_s=100 + index * 0.125, tcp_motion=phase,
            robot_tcp_position_base_m=[raw_shift, 0, 0], robot_tcp_orientation_base_xyzw=[0, 0, 0, 1],
            position_camera_m=[0.1 - raw_shift, 0, 0.3], orientation_camera_xyzw=[0, 0, 0, 1],
            position_base_m=[0.1 + corrected_shift, 0, 0.3], orientation_base_xyzw=[0, 0, 0, 1],
            velocity_base_m_s=[0.0003, 0, 0], angular_velocity_base_rad_s=[0, 0, 0],
        ), now=run.started + index * 0.125)
        if before and index == 5:
            assert run.baseline is not None
    run.close()
    summary = json.loads((run.path / "summary.json").read_text())
    assert summary["outcome"] == "recorded_motion_and_return"
    moving = summary["measurements"]["during_motion"]
    np.testing.assert_allclose(moving["position_error_mm"]["p95"], 1.0)
    np.testing.assert_allclose(moving["raw_camera_position_change_mm"]["p95"], 22.0)
    np.testing.assert_allclose(moving["apparent_socket_speed_mm_s"]["p95"], 0.3)
    assert summary["measurements"]["after_motion"]["samples"] == 8


def test_dobot_timestamp_mapping_tracks_controller_ticks():
    import pytest
    pytest.importorskip("rclpy")
    from tasks.socket_tracking.dobot_feedback import ControllerClock

    mapping = ControllerClock(feedback_delay_s=0.005)
    for tick in range(1000, 1111, 10):
        received = tick / 1000 + 51 + (0.008 if tick % 30 == 0 else 0)
        mapped = mapping.add(tick, received)
    np.testing.assert_allclose(mapped, 52.105, atol=1e-8)
    assert mapping.add(1110, 52.129) is None


def test_fixed_target_reacquires_after_displacement_without_switching_panel():
    def panel_at(x, y):
        return Panel(np.float32([[x-40, y-40], [x+40, y-40], [x+40, y+40], [x-40, y+40]]),
                     np.float32([[x-6, y-10], [x+6, y-10], [x, y+5], [x-6, y+14], [x+6, y+14]]))

    target = panel_at(430, 180)
    right = panel_at(448, 300)
    left = panel_at(200, 300)
    lock = PanelLock()
    assert lock.select([left, target], 10.0, 640) is target
    assert lock.select([left, right], 12.0, 640) is None
    assert lock.lost
    assert lock.recover_fixed_panel([left], 12.0, np.array([448, 311]), 640) is None
    assert lock.recover_fixed_panel([left, right], 12.0, np.array([448, 311]), 640) is right
    assert not lock.lost
    ambiguous = PanelLock()
    assert ambiguous.recover_fixed_panel([right, panel_at(463, 300)], 12.0, np.array([455, 311]), 640) is None


def test_sweep_keeps_x_z_and_wrist_orientation_fixed():
    import pytest
    pytest.importorskip("rclpy")
    from types import SimpleNamespace
    from tasks.socket_tracking.dobot_sweep import cartesian_request, sweep_targets

    start = np.eye(4)
    start[:3, 3] = [.54, -.1, .32]
    start[:3, :3] = Rotation.from_euler("xyz", [-88, 3, -95], degrees=True).as_matrix()
    end, back = sweep_targets(start, -15.0)
    np.testing.assert_allclose(end[:3, 3], [.54, -.115, .32])
    np.testing.assert_allclose(end[:3, :3], start[:3, :3])
    np.testing.assert_allclose(back, start)
    request = cartesian_request(SimpleNamespace(Request=SimpleNamespace), end, 15)
    np.testing.assert_allclose([request.a, request.b, request.c, request.d, request.e, request.f],
                               [540, -115, 320, -88, 3, -95])
    assert request.mode is False
    assert request.param_value == ["user=0", "tool=0", "speed=15", "a=5", "cp=0"]


def test_pose_history_estimates_velocity_at_low_frame_rate():
    history = PoseHistory(window_s=0.40)
    for t in (0.00, 0.16, 0.32):
        pose = np.eye(4)
        pose[:3, 3] = [0.7, -0.1 + 0.025 * t, 0.5]
        history.add(1000.0 + t, pose)
    linear, angular = history.velocity()
    np.testing.assert_allclose(linear, [0.0, 0.025, 0.0], atol=1e-6)
    np.testing.assert_allclose(angular, [0.0, 0.0, 0.0], atol=1e-6)


def test_moving_socket_validation_scores_velocity_stop_delay_and_drops(tmp_path):
    import json
    from tasks.socket_tracking.moving_validation import MovingSocketValidation

    run = MovingSocketValidation(
        tmp_path / "moving_run",
        duration=20.0,
        baseline_duration=0.6,
        baseline_timeout=10.0,
        metadata={"line_axis": "y"},
        report=lambda _: None,
        axis_index=1,
        reference_stroke_mm=75.0,
        reference_leg_time_s=3.0,
    )
    history = PoseHistory(window_s=0.40)
    t0 = 200.0
    dt = 0.05
    base_y = -0.10

    def true_y(t):
        # 0..1s baseline still, 1..4s +25 mm/s (+75 mm), 4..5.5s pause, 5.5..8.5s -25 mm/s, 8.5..10s pause
        if t < 1.0:
            return base_y
        if t < 4.0:
            return base_y + 0.025 * (t - 1.0)
        if t < 5.5:
            return base_y + 0.075
        if t < 8.5:
            return base_y + 0.075 - 0.025 * (t - 5.5)
        return base_y

    pair = 0
    for step in range(205):
        t = step * dt
        # Inject a 0.20 s frame dropout mid-first-leg
        if 2.15 <= t <= 2.30:
            run.observe(
                dict(state="target_not_detected", rgbd_pairs=pair, replaced_pairs=0,
                     capture_time_s=t0 + t, base="tcp_handeye", tcp_motion="stationary"),
                now=run.started + t,
            )
            continue
        pair += 1
        y = true_y(t)
        pose = np.eye(4)
        pose[:3, 3] = [0.73, y, 0.53]
        pitch_deg = 1.5 if 2.0 <= t <= 6.0 else 0.0
        yaw_deg = -2.0 if 3.0 <= t <= 7.0 else 0.0
        pose[:3, :3] = Rotation.from_euler("xyz", [0.0, pitch_deg, yaw_deg], degrees=True).as_matrix()
        history.add(t0 + t, pose)
        twist = history.velocity()
        run.observe(
            dict(
                state="observed",
                rgbd_pairs=pair,
                replaced_pairs=0,
                capture_time_s=t0 + t,
                base="tcp_handeye",
                tcp_motion="stationary",
                robot_tcp_position_base_m=[0.45, -0.03, 0.40],
                robot_tcp_orientation_base_xyzw=[0.0, 0.0, 0.0, 1.0],
                position_camera_m=[0.0, y, 0.28],
                orientation_camera_xyzw=[0.0, 0.0, 0.0, 1.0],
                position_base_m=pose[:3, 3].tolist(),
                orientation_base_xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
                velocity_base_m_s=None if twist is None else twist[0].tolist(),
                angular_velocity_base_rad_s=None if twist is None else twist[1].tolist(),
            ),
            now=run.started + t,
        )
    run.close()
    summary = json.loads((run.path / "summary.json").read_text())
    assert summary["outcome"] == "recorded_moving_socket"
    assert summary["arm_fixity"]["arm_remained_fixed"] is True
    analysis = summary["moving_analysis"]
    assert analysis["coverage"]["directions_covered"] == ["+y", "-y"]
    assert len(analysis["legs"]) == 2
    assert len(analysis["pauses"]) >= 2
    assert abs(analysis["stroke"]["measured_stroke_mm"] - 75.0) < 1.5
    assert analysis["velocity_accuracy"]["leg_steady_vs_known_ref_error_mm_s"]["max"] < 1.5
    assert analysis["stop_delay"]["events_count"] == 2
    # Linear regression over 0.40 s window settles in ~0.25-0.45 s after a step stop
    med_delay = analysis["stop_delay"]["stop_velocity_delay_s"]["median"]
    assert 0.15 <= med_delay <= 0.55
    assert analysis["frame_timing"]["dropout_gaps_gt_200ms"] >= 1
    assert summary["valid_observation_rate"] < 1.0
    assert abs(analysis["socket_orientation_delta_deg"]["pitch_deg"]["max"] - 1.5) < 0.05
    assert abs(analysis["socket_orientation_delta_deg"]["yaw_deg"]["min"] - (-2.0)) < 0.05


def test_single_axis_y_follower_tracks_feedforward_and_decelerates_on_loss():
    from algorithms.control.y_follow import SingleAxisYFollower, YFollowerConfig

    cfg = YFollowerConfig(
        kp_s=3.0,
        ff_gain=1.0,
        max_speed_m_s=0.05,
        max_accel_m_s2=0.20,
        stop_decel_m_s2=0.15,
        max_obs_age_s=0.30,
        max_prediction_s=0.15,
        y_min_m=-0.10,
        y_max_m=0.10,
    )
    start_tcp_y = -0.03
    start_sock_y = -0.11
    y_offset = start_tcp_y - start_sock_y
    follower = SingleAxisYFollower(start_tcp_y, y_offset, cfg)
    follower.update_observation(0.0, start_sock_y, 0.0)

    # First tick at t=0 should be bumpless (zero error, zero command change)
    out0 = follower.step(0.0, 0.04, start_tcp_y)
    assert out0.mode == "tracking"
    np.testing.assert_allclose(out0.y_error_m, 0.0, atol=1e-9)
    np.testing.assert_allclose(out0.y_cmd_m, start_tcp_y, atol=1e-9)

    # Track a constant +20 mm/s socket with a simple first-order plant lag (tau = 0.06 s)
    tcp_y = start_tcp_y
    dt = 0.04
    tau = 0.06
    for k in range(1, 51):
        t = k * dt
        sock_y = start_sock_y + 0.020 * t
        if k % 2 == 0:
            follower.update_observation(t - 0.03, start_sock_y + 0.020 * (t - 0.03), 0.020)
        out = follower.step(t, dt, tcp_y)
        tcp_y += (out.y_cmd_m - tcp_y) * (dt / (tau + dt))
    assert out.mode == "tracking"
    assert abs(out.y_error_m) < 0.0015  # < 1.5 mm steady-state tracking error

    # Now stop feeding observations -> after max_obs_age_s it must smoothly decelerate to zero
    seen_decel = False
    t_now = 50 * dt
    for _ in range(30):
        t_now += dt
        out = follower.step(t_now, dt, tcp_y)
        tcp_y += (out.y_cmd_m - tcp_y) * (dt / (tau + dt))
        if out.mode == "decelerating":
            seen_decel = True
    assert seen_decel
    assert out.mode == "holding"
    assert out.reason == "observation_stale"
    np.testing.assert_allclose(out.v_cmd_m_s, 0.0, atol=1e-9)


def test_dobot_y_servo_locks_fixed_axes_and_logs_pitch_yaw(tmp_path):
    import json
    import pytest
    pytest.importorskip("rclpy")
    from types import SimpleNamespace
    from tasks.socket_tracking.dobot_y_servo import DobotYServo, servo_p_request

    start = np.eye(4)
    start[:3, 3] = [0.45, -0.03, 0.40]
    start[:3, :3] = Rotation.from_euler("xyz", [-88.0, 2.0, -92.0], degrees=True).as_matrix()
    moved = start.copy()
    moved[1, 3] = -0.015
    req = servo_p_request(SimpleNamespace(Request=SimpleNamespace), moved, 0.04, 50.0, 500.0)
    np.testing.assert_allclose([req.a, req.b, req.c, req.d, req.e, req.f], [450.0, -15.0, 400.0, -88.0, 2.0, -92.0])
    assert req.param_value == ["t=0.040", "aheadtime=50", "gain=500"]

    req_ut = servo_p_request(SimpleNamespace(Request=SimpleNamespace), moved, 0.04, 50.0, 500.0, send_user_tool=True)
    assert req_ut.param_value == ["user=0", "tool=0", "t=0.040", "aheadtime=50", "gain=500"]

    # Dry-run DobotYServo lifecycle test
    clock_t = [100.0]
    feedback = SimpleNamespace(
        state="dobot_feedback_ready",
        recent=[(100.0, start.copy(), 5)],
        now=lambda: clock_t[0],
    )
    servo = DobotYServo(
        node=None,
        feedback=feedback,
        path=tmp_path / "y_servo_run",
        duration_s=0.5,
        baseline_duration_s=0.3,
        baseline_timeout_s=5.0,
        metadata={"mode": "dry_run"},
        report=lambda _: None,
        execute=False,
        y_limit_m=0.04,
        servo_period_s=0.04,
    )
    wall = servo.started
    for i in range(10):
        t = 100.0 + i * 0.05
        clock_t[0] = t
        feedback.recent = [(t, start.copy(), 5)]
        servo.observe(
            dict(
                state="observed",
                rgbd_pairs=i + 1,
                replaced_pairs=0,
                capture_time_s=t,
                base="tcp_handeye",
                tcp_motion="stationary",
                robot_tcp_position_base_m=start[:3, 3].tolist(),
                robot_tcp_orientation_base_xyzw=Rotation.from_matrix(start[:3, :3]).as_quat().tolist(),
                position_camera_m=[0.0, -0.05, 0.28],
                orientation_camera_xyzw=[0.0, 0.0, 0.0, 1.0],
                position_base_m=[0.73, -0.11, 0.53],
                orientation_base_xyzw=[0.0, 0.0, 0.0, 1.0],
                velocity_base_m_s=[0.0, 0.0, 0.0],
                angular_velocity_base_rad_s=[0.0, 0.0, 0.0],
            ),
            now=wall + i * 0.05,
        )
    assert servo.state == "active"

    # Socket shifts +10 mm in Y and pitches +2.5 deg / yaws -3.0 deg; step until duration ends
    rot_tilted = Rotation.from_euler("xyz", [0.0, 2.5, -3.0], degrees=True).as_quat().tolist()
    for step in range(25):
        wall_now = servo.active_started + (step + 1) * 0.04
        clock_t[0] = 100.5 + (step + 1) * 0.04
        feedback.recent = [(clock_t[0], start.copy(), 5)]
        if step < 10:
            servo.observe(
                dict(
                    state="observed",
                    rgbd_pairs=20 + step,
                    replaced_pairs=0,
                    capture_time_s=clock_t[0],
                    base="tcp_handeye",
                    tcp_motion="stationary",
                    robot_tcp_position_base_m=start[:3, 3].tolist(),
                    robot_tcp_orientation_base_xyzw=Rotation.from_matrix(start[:3, :3]).as_quat().tolist(),
                    position_camera_m=[0.0, -0.04, 0.28],
                    orientation_camera_xyzw=rot_tilted,
                    position_base_m=[0.73, -0.10, 0.53],
                    orientation_base_xyzw=rot_tilted,
                    velocity_base_m_s=[0.0, 0.015, 0.0],
                    angular_velocity_base_rad_s=[0.0, 0.0, 0.0],
                ),
                now=wall_now,
            )
        servo.step(now=wall_now)
        if servo.finished:
            break
    assert servo.state == "completed"
    servo.close()
    summary = json.loads((servo.path / "summary.json").read_text())
    assert summary["outcome"] == "completed_dry_run"
    assert summary["servo_io"]["commands_sent"] == 0
    assert summary["tracking_metrics"]["tracking_samples"] > 0
    assert summary["fixed_axes_check"]["tcp_x_span_mm"] == 0.0
    assert abs(summary["recorded_socket_orientation_deg"]["pitch_deg"]["max"] - 2.5) < 0.05
    assert abs(summary["recorded_socket_orientation_deg"]["yaw_deg"]["min"] - (-3.0)) < 0.05


def test_dashboard_server_serves_ui_state_and_run_replay(tmp_path):
    import json
    from urllib.request import Request, urlopen
    from tasks.socket_tracking.dashboard import DashboardHub, DashboardServer

    run_dir = tmp_path / "y_servo" / "20261215-demo-right"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(json.dumps({
        "outcome": "completed_y_servo",
        "execute": True,
        "baseline": {"y_bounds_mm": [-30.0, 50.0]},
    }))
    (run_dir / "servo_log.jsonl").write_text(
        json.dumps({"elapsed_s": 1.0, "mode": "tracking", "tcp_y_mm": 10.0, "y_cmd_mm": 10.2,
                    "y_target_mm": 10.5, "y_error_mm": 0.5, "y_cmd_minus_tcp_mm": 0.2,
                    "v_cmd_mm_s": 5.0, "v_ff_mm_s": 4.0, "v_fb_mm_s": 1.0, "obs_age_s": 0.05,
                    "clamped_limit": False, "servo_sent": True, "servo_skipped_busy": False,
                    "tcp_xz_drift_mm": 0.04, "tcp_ori_drift_deg": 0.02,
                    "socket_pitch_deg": 0.5, "socket_yaw_deg": -0.3}) + "\n"
    )
    (run_dir / "observations.jsonl").write_text(
        json.dumps({"phase": "active", "capture_time_s": 100.0, "state": "observed", "base": "tcp_handeye",
                    "position_base_m": [0.73, -0.11, 0.53], "velocity_base_m_s": [0.0, 0.01, 0.0]}) + "\n"
    )

    hub = DashboardHub(results_dir=tmp_path)
    hub.push_status({"state": "observed", "base": "tcp_handeye", "age_s": 0.04,
                     "position_base_m": [0.73, -0.11, 0.53], "velocity_base_m_s": [0.0, 0.012, 0.0]})
    hub.push_servo({"elapsed_s": 2.0, "mode": "tracking", "tcp_y_mm": 10.0, "y_cmd_mm": 10.1,
                    "y_target_mm": 10.3, "y_error_mm": 0.3, "v_cmd_mm_s": 3.0})
    server = DashboardServer(hub, host="127.0.0.1", port=0)
    url = server.start()
    try:
        html = urlopen(url + "/").read().decode("utf-8")
        assert "PULSA 7 + D405" in html
        state = json.loads(urlopen(url + "/api/state").read().decode("utf-8"))
        assert len(state["obs_history"]) == 1
        assert len(state["servo_history"]) == 1
        runs = json.loads(urlopen(url + "/api/runs").read().decode("utf-8"))["runs"]
        assert len(runs) == 1 and runs[0]["id"] == "y_servo/20261215-demo-right"
        replay = json.loads(urlopen(url + "/api/run/y_servo/20261215-demo-right").read().decode("utf-8"))
        assert replay["summary"]["outcome"] == "completed_y_servo"
        assert len(replay["servo_history"]) == 1
        legacy_slots = replay["scene_frames"][0]["socket_slots_xyz"]
        row = replay["servo_history"][0]
        assert row["socket_pitch_deg"] == 0.5
        summary = replay["summary"]
        summary["metadata"] = {"socket_frame_convention": SOCKET_FRAME_CONVENTION}
        (run_dir / "summary.json").write_text(json.dumps(summary))
        row.update(socket_pitch_deg=-0.5, socket_yaw_deg=0.3)
        (run_dir / "servo_log.jsonl").write_text(json.dumps(row) + "\n")
        current_replay = hub.load_run("y_servo/20261215-demo-right")
        np.testing.assert_allclose(current_replay["scene_frames"][0]["socket_slots_xyz"], legacy_slots)
        urlopen(Request(url + "/api/clear", method="POST"))
        cleared = json.loads(urlopen(url + "/api/state").read().decode("utf-8"))
        assert len(cleared["obs_history"]) == 0
    finally:
        server.stop()


def test_dashboard_one_click_arm_camera_simulation(tmp_path):
    import json
    import time
    from urllib.request import Request, urlopen
    from tasks.socket_tracking.dashboard import DashboardHub, DashboardServer

    hub = DashboardHub(results_dir=tmp_path)
    server = DashboardServer(hub, host="127.0.0.1", port=0)
    url = server.start()

    def post(path, payload=None):
        data = json.dumps(payload or {}).encode("utf-8")
        req = Request(url + path, data=data, method="POST", headers={"Content-Type": "application/json"})
        return json.loads(urlopen(req).read().decode("utf-8"))

    try:
        st = post("/api/sim/start", {"scenario": "patrol", "socket_speed_mm_s": 30, "ff_gain": 1.0, "kp_s": 2.5})
        assert st["running"] is True
        time.sleep(0.45)
        snap = json.loads(urlopen(url + "/api/state").read().decode("utf-8"))
        assert snap["sim"]["running"] is True
        assert snap["scene"] is not None
        assert len(snap["scene"]["joints_xyz"]) == 8  # base + 6 joints + flange
        assert len(snap["scene"]["frustum_xyz"]) == 4
        assert len(snap["servo_history"]) >= 4
        assert snap["servo"]["mode"] == "tracking"

        # Trigger latched occlusion -> after max_obs_age_s (0.35s) controller must decelerate/hold
        post("/api/sim/occlude", {"latched": True})
        time.sleep(0.55)
        snap_occ = json.loads(urlopen(url + "/api/state").read().decode("utf-8"))
        assert snap_occ["scene"]["occluded"] is True
        assert snap_occ["servo"]["mode"] in ("decelerating", "holding")

        # Manual socket drag mode updates params cleanly
        cfg = post("/api/sim/config", {"scenario": "manual", "manual_socket_y_mm": 25.0})
        assert cfg["params"]["scenario"] == "manual"
        assert cfg["params"]["manual_socket_y_mm"] == 25.0

        stopped = post("/api/sim/stop")
        assert stopped["running"] is False
    finally:
        server.stop()


def test_dashboard_serves_real_pulsa7_cad_mesh_and_real_arm_api(tmp_path):
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    from algorithms.control.y_follow import SingleAxisYFollower, YFollowerConfig
    from tasks.socket_tracking.dashboard import DashboardHub, DashboardServer

    # Verify position deadband suppresses small static jitter cleanly
    f = SingleAxisYFollower(0.0, 0.0, YFollowerConfig(kp_s=2.0, pos_deadband_m=0.001))
    f.update_observation(0.0, 0.0006, 0.0)
    out = f.step(0.0, 0.04, 0.0)
    assert out.v_fb_m_s == 0.0 and out.v_cmd_m_s == 0.0

    # Mock real controller wired to DashboardHub
    class FakeRealController:
        def __init__(self):
            self.active = False
            self.execute = False
            self.hard_stopped = False
            self.resets = 0
            self.last_cfg = None

        def real_status(self):
            return {
                "available": True,
                "active": self.active,
                "state": "active" if self.active else "idle",
                "execute": self.execute,
                "dobot_state": "dobot_feedback_ready",
                "robot_mode": 7 if self.active else 5,
                "last_error": None,
                "last_run_dir": None,
            }

        def ui_start_real(self, params):
            self.active = True
            self.execute = bool(params.get("execute", True))
            return {"ok": True, "real": self.real_status()}

        def ui_stop_real(self, hard=False):
            self.active = False
            self.hard_stopped = hard
            return {"ok": True, "real": self.real_status()}

        def ui_config_real(self, params):
            self.last_cfg = params
            return {"ok": True, "real": self.real_status()}

        def ui_reset_lock(self):
            self.resets += 1
            return {"ok": True, "real": self.real_status()}

    hub = DashboardHub(results_dir=tmp_path)
    ctrl = FakeRealController()
    hub.set_real_controller(ctrl)
    server = DashboardServer(hub, host="127.0.0.1", port=0)
    url = server.start()

    def post(path, payload=None):
        data = json.dumps(payload or {}).encode("utf-8")
        req = Request(url + path, data=data, method="POST", headers={"Content-Type": "application/json"})
        return json.loads(urlopen(req).read().decode("utf-8"))

    try:
        # Real PULSA 7 CAD mesh & parts endpoints
        parts = json.loads(urlopen(url + "/assets/pulsa7/parts.json").read().decode("utf-8"))["parts"]
        assert len(parts) == 7
        mesh_bytes = urlopen(url + "/assets/pulsa7/mesh.bin").read()
        expected_verts = sum(p[2] for p in parts)
        assert len(mesh_bytes) == expected_verts * 6 * 4

        # Scene includes 8 exact 4x4 link transforms for WebGL CAD rendering
        snap = json.loads(urlopen(url + "/api/state").read().decode("utf-8"))
        assert len(snap["scene"]["links"]) == 8
        assert snap["real"]["available"] is True

        # Start real tracking -> sim start must be rejected with 409 while real arm is active
        res = post("/api/real/start", {"execute": True, "y_limit_mm": 40, "y_kp": 2.0})
        assert res["ok"] is True and ctrl.active is True and ctrl.execute is True
        try:
            post("/api/sim/start", {"scenario": "patrol"})
            assert False, "Expected 409 conflict when real arm is active"
        except HTTPError as err:
            assert err.code == 409

        # Live config & reset & emergency stop
        post("/api/real/config", {"y_kp": 2.4, "y_ff_gain": 0.9})
        assert ctrl.last_cfg["y_kp"] == 2.4
        post("/api/real/reset")
        assert ctrl.resets == 1
        post("/api/real/stop", {"hard": True})
        assert ctrl.active is False and ctrl.hard_stopped is True
    finally:
        server.stop()


def test_dobot_y_servo_engages_immediately_on_already_moving_socket(tmp_path):
    import pytest
    pytest.importorskip("rclpy")
    from types import SimpleNamespace
    from tasks.socket_tracking.dobot_y_servo import DobotYServo

    start = np.eye(4)
    start[:3, 3] = [0.45, 0.01, 0.40]
    clock_t = [100.0]
    feedback = SimpleNamespace(
        state="dobot_feedback_ready",
        recent=[(100.0, start.copy(), 5)],
        now=lambda: clock_t[0],
    )
    servo = DobotYServo(
        node=None,
        feedback=feedback,
        path=tmp_path / "moving_engage",
        duration_s=10.0,
        baseline_duration_s=0.1,
        baseline_timeout_s=5.0,
        metadata={},
        report=lambda _: None,
        execute=False,
    )
    # Socket is ALREADY moving at +25 mm/s (> 8 mm in 0.4 s) when Start is clicked
    for i in range(4):
        t = 100.0 + i * 0.05
        clock_t[0] = t
        feedback.recent = [(t, start.copy(), 5)]
        sock_y = -0.067 + 0.025 * (i * 0.05)
        servo.observe(dict(
            state="observed", rgbd_pairs=i + 1, replaced_pairs=0, capture_time_s=t,
            base="tcp_handeye", tcp_motion="stationary",
            robot_tcp_position_base_m=start[:3, 3].tolist(),
            robot_tcp_orientation_base_xyzw=[0.0, 0.0, 0.0, 1.0],
            position_camera_m=[0.0, sock_y, 0.28], orientation_camera_xyzw=[0.0, 0.0, 0.0, 1.0],
            position_base_m=[0.73, sock_y, 0.53], orientation_base_xyzw=[0.0, 0.0, 0.0, 1.0],
            velocity_base_m_s=[0.0, 0.025, 0.0], angular_velocity_base_rad_s=[0.0, 0.0, 0.0],
        ), now=servo.started + i * 0.05)
    assert servo.state == "active"
    servo.close()


def test_out_of_bounds_reversal_does_not_yank_arm_off_limit():
    from algorithms.control.y_follow import SingleAxisYFollower, YFollowerConfig

    cfg = YFollowerConfig(
        kp_s=2.5,
        ff_gain=1.0,
        max_speed_m_s=0.10,
        max_accel_m_s2=0.30,
        y_min_m=-0.04,
        y_max_m=0.04,
    )
    follower = SingleAxisYFollower(0.0, 0.0, cfg)
    follower.y_cmd_m = -0.04
    # Socket is at -150 mm (far outside -40 mm lower limit) and reverses toward +Y at +50 mm/s
    follower.update_observation(1.0, -0.15, +0.050)
    out = follower.step(1.04, 0.04, -0.04)
    assert out.v_ff_m_s == 0.0
    assert out.y_cmd_m == -0.04
    assert out.v_cmd_m_s == 0.0
