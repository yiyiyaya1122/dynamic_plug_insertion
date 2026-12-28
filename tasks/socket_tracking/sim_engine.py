"""Real-time 6-DOF PULSA 7 + wrist D405 camera + moving socket simulator for the UI."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from algorithms.control.y_follow import SingleAxisYFollower, YFollowerConfig
from algorithms.vision.socket_pose import COMBINATION_FIVE, SOCKET_FRAME_CONVENTION, PoseHistory
from robot_models.station_kinematics import StationArm


_REPO_ROOT = Path(__file__).resolve().parents[2]
_PULSA7_DIR = _REPO_ROOT / "robot_models" / "dobot_pulsa7"
_PULSA7_URDF = _PULSA7_DIR / "pulsa7.urdf"
_PULSA7_PREBUILT_MESH = _REPO_ROOT / "robot_web" / "replays" / "dobot_pulsa7" / "mesh.bin"
_PULSA7_PREBUILT_META = _REPO_ROOT / "robot_web" / "replays" / "dobot_pulsa7" / "replay.json"


def load_pulsa7_mesh_assets() -> tuple[bytes, list]:
    """Load binary interleaved [vx,vy,vz,nx,ny,nz] float32 mesh + link part ranges for PULSA 7."""
    if _PULSA7_PREBUILT_MESH.is_file() and _PULSA7_PREBUILT_META.is_file():
        import json
        meta = json.loads(_PULSA7_PREBUILT_META.read_text())
        return _PULSA7_PREBUILT_MESH.read_bytes(), meta["parts"]
    import xml.etree.ElementTree as ET
    robot = ET.parse(_PULSA7_URDF)
    record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    chunks = []
    parts = []
    first = 0
    for i, link in enumerate(robot.findall("link")):
        mesh = link.find("visual/geometry/mesh")
        if mesh is None:
            continue
        stl_path = _PULSA7_DIR / mesh.get("filename").removeprefix("package://dobot_pulsa7_description/")
        faces = np.fromfile(stl_path, dtype=record, offset=84)
        verts = np.empty((len(faces), 3, 6), dtype="<f4")
        verts[:, :, :3] = faces["vertices"]
        verts[:, :, 3:] = faces["normal"][:, None, :]
        chunks.append(verts.tobytes())
        count = 3 * len(faces)
        parts.append([i, first, count, i not in (0, 6)])
        first += count
    return b"".join(chunks), parts

# Flange orientation pointing along +X toward the socket panel (+Y right, +Z down in camera optical).
_FLANGE_R_TARGET = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
# Wrist D405 optical frame relative to flange (mounted above/beside flange looking along +X).
_T_FLANGE_CAM = np.array([
    [0.0, -1.0, 0.0, -0.025],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, -0.055],
    [0.0, 0.0, 0.0, 1.0],
], dtype=float)
# Make camera optical +Z align with world +X, +X with world -Y (right when facing +X), +Y with world -Z (down).
_R_BASE_CAM_NOMINAL = np.array([
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
], dtype=float)

_CAM_W, _CAM_H = 640, 480
_CAM_K = np.array([[392.0, 0.0, 320.0], [0.0, 392.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
_PANEL_W_M = 0.086
_PANEL_H_M = 0.086


class Pulsa7Kinematics:
    """Fast 6-DOF damped-least-squares kinematics for the PULSA 7 URDF."""

    def __init__(self, urdf_path: Path = _PULSA7_URDF):
        self.arm = StationArm(str(urdf_path), "flange", [-35, -15, 135, -50, -45, 130])
        self.q = self.arm.initial.copy()
        self.lock = threading.Lock()
        self.solve(np.array([0.45, 0.0, 0.40]))

    def solve(self, flange_xyz: np.ndarray, max_iter: int = 8) -> dict:
        goal_p = np.asarray(flange_xyz, dtype=float)
        with self.lock:
            q = self.q.copy()
            for _ in range(max_iter):
                frames, _ = self.arm.forward(q)
                fl = frames[-1]
                ep = goal_p - fl[:3, 3]
                er = Rotation.from_matrix(_FLANGE_R_TARGET @ fl[:3, :3].T).as_rotvec()
                err = np.concatenate([ep, 0.35 * er])
                if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                    break
                J = np.zeros((6, 6), dtype=float)
                eps = 1e-5
                for j in range(6):
                    qp = q.copy()
                    qp[j] += eps
                    frp, _ = self.arm.forward(qp)
                    flp = frp[-1]
                    J[:3, j] = (flp[:3, 3] - fl[:3, 3]) / eps
                    J[3:, j] = 0.35 * Rotation.from_matrix(flp[:3, :3] @ fl[:3, :3].T).as_rotvec() / eps
                dq = J.T @ np.linalg.solve(J @ J.T + 1.5e-4 * np.eye(6), err)
                q = np.clip(q + dq, self.arm.limits[:, 0], self.arm.limits[:, 1])
            self.q = q
            frames, _ = self.arm.forward(q)
        joints_xyz = [f[:3, 3].tolist() for f in frames]
        links_mat = [[[round(float(v), 5) for v in row] for row in f] for f in frames]
        flange = frames[-1]
        # Camera mounted just above the wrist flange looking along +X.
        cam_pos = flange[:3, 3] + np.array([-0.030, 0.0, 0.055])
        cam_rot = _R_BASE_CAM_NOMINAL.copy()
        return {
            "q_deg": np.degrees(q).round(2).tolist(),
            "joints_xyz": [[round(v, 4) for v in pt] for pt in joints_xyz],
            "links": links_mat,
            "flange_xyz": [round(float(v), 4) for v in flange[:3, 3]],
            "cam_xyz": [round(float(v), 4) for v in cam_pos],
            "cam_rot": cam_rot.tolist(),
        }

    def forward_from_deg(self, q_deg) -> dict:
        """Compute exact 4x4 link transforms from live robot joint angles (degrees)."""
        q = np.radians(np.asarray(q_deg, dtype=float))
        with self.lock:
            self.q = q.copy()
            frames, _ = self.arm.forward(q)
        joints_xyz = [f[:3, 3].tolist() for f in frames]
        links_mat = [[[round(float(v), 5) for v in row] for row in f] for f in frames]
        flange = frames[-1]
        cam_pos = flange[:3, 3] + np.array([-0.030, 0.0, 0.055])
        cam_rot = _R_BASE_CAM_NOMINAL.copy()
        return {
            "q_deg": np.asarray(q_deg, dtype=float).round(2).tolist(),
            "joints_xyz": [[round(v, 4) for v in pt] for pt in joints_xyz],
            "links": links_mat,
            "flange_xyz": [round(float(v), 4) for v in flange[:3, 3]],
            "cam_xyz": [round(float(v), 4) for v in cam_pos],
            "cam_rot": cam_rot.tolist(),
        }


def build_scene_snapshot(
    kinematics: Pulsa7Kinematics,
    tcp_y_m: float,
    socket_y_m: float,
    *,
    tcp_x_m: float = 0.45,
    tcp_z_m: float = 0.40,
    socket_x_m: float = 0.73,
    socket_z_m: float = 0.43,
    y_bounds_m: tuple[float, float] = (-0.04, 0.04),
    y_cmd_m: float | None = None,
    socket_vy_m_s: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    mode: str = "tracking",
    occluded: bool = False,
    in_fov: bool = True,
) -> dict:
    """Build a compact 3D scene payload (joints, camera frustum, moving socket) in metres."""
    kin = kinematics.solve(np.array([tcp_x_m, tcp_y_m, tcp_z_m]))
    cam_pos = np.asarray(kin["cam_xyz"], dtype=float)
    cam_rot = np.asarray(kin["cam_rot"], dtype=float)

    # Frustum corners at depth = 0.30 m in world coordinates.
    z_far = max(0.22, min(0.38, socket_x_m - cam_pos[0] + 0.02))
    fx, fy, cx, cy = _CAM_K[0, 0], _CAM_K[1, 1], _CAM_K[0, 2], _CAM_K[1, 2]
    img_corners = np.array([[0, 0], [_CAM_W, 0], [_CAM_W, _CAM_H], [0, _CAM_H]], dtype=float)
    frustum_cam = np.column_stack([
        (img_corners[:, 0] - cx) / fx * z_far,
        (img_corners[:, 1] - cy) / fy * z_far,
        np.full(4, z_far),
    ])
    frustum_world = (frustum_cam @ cam_rot.T + cam_pos).round(4).tolist()

    # Socket panel 4 corners in world coordinates (upright facing -X, tilted by pitch/yaw).
    sock_center = np.array([socket_x_m, socket_y_m, socket_z_m], dtype=float)
    # Nominal socket axes coincide with world axes. Image coordinates still increase right and down.
    R_panel = Rotation.from_euler("xyz", [0.0, pitch_deg, yaw_deg], degrees=True).as_matrix()
    hw, hh = _PANEL_W_M * 0.5, _PANEL_H_M * 0.5
    local_corners = np.array([
        [0.0, +hw, +hh],
        [0.0, -hw, +hh],
        [0.0, -hw, -hh],
        [0.0, +hw, -hh],
    ], dtype=float)
    socket_corners = (local_corners @ R_panel.T + sock_center).round(4).tolist()

    local_slots = np.column_stack([
        np.zeros(len(COMBINATION_FIVE)),
        (0.5 - COMBINATION_FIVE[:, 0]) * _PANEL_W_M,
        (0.5 - COMBINATION_FIVE[:, 1]) * _PANEL_H_M,
    ])
    socket_slots = (local_slots @ R_panel.T + sock_center).round(4).tolist()

    return {
        "joints_xyz": kin["joints_xyz"],
        "links": kin["links"],
        "q_deg": kin["q_deg"],
        "flange_xyz": kin["flange_xyz"],
        "cam_xyz": kin["cam_xyz"],
        "frustum_xyz": frustum_world,
        "socket_xyz": [round(float(v), 4) for v in sock_center],
        "socket_corners_xyz": socket_corners,
        "socket_slots_xyz": socket_slots,
        "socket_vy_m_s": round(float(socket_vy_m_s), 4),
        "tcp_y_m": round(float(tcp_y_m), 4),
        "y_cmd_m": None if y_cmd_m is None else round(float(y_cmd_m), 4),
        "y_bounds_m": [round(float(y_bounds_m[0]), 4), round(float(y_bounds_m[1]), 4)],
        "tcp_x_m": round(float(tcp_x_m), 4),
        "tcp_z_m": round(float(tcp_z_m), 4),
        "mode": mode,
        "occluded": bool(occluded),
        "in_fov": bool(in_fov),
    }


def _project_world_points(points_world: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray) -> np.ndarray:
    pts_cam = (points_world - cam_pos) @ cam_rot
    z = np.maximum(pts_cam[:, 2], 1e-4)
    u = _CAM_K[0, 0] * (pts_cam[:, 0] / z) + _CAM_K[0, 2]
    v = _CAM_K[1, 1] * (pts_cam[:, 1] / z) + _CAM_K[1, 2]
    return np.column_stack([u, v])


def _render_sim_camera(
    scene: dict,
    cam_rot: np.ndarray,
    mode: str,
    y_err_mm: float | None,
    v_cmd_mm_s: float,
    occluded: bool,
    in_fov: bool,
) -> np.ndarray:
    img = np.full((_CAM_H, _CAM_W, 3), (26, 22, 18), dtype=np.uint8)
    # Subtle workbench grid background
    for x in range(0, _CAM_W, 40):
        cv2.line(img, (x, 0), (x, _CAM_H), (34, 30, 26), 1)
    for y in range(0, _CAM_H, 40):
        cv2.line(img, (0, y), (_CAM_W, y), (34, 30, 26), 1)
    # Center crosshair
    cv2.line(img, (_CAM_W // 2 - 14, _CAM_H // 2), (_CAM_W // 2 + 14, _CAM_H // 2), (70, 90, 110), 1)
    cv2.line(img, (_CAM_W // 2, _CAM_H // 2 - 14), (_CAM_W // 2, _CAM_H // 2 + 14), (70, 90, 110), 1)

    cam_pos = np.asarray(scene["cam_xyz"], dtype=float)
    corners_w = np.asarray(scene["socket_corners_xyz"], dtype=float)
    slots_w = np.asarray(scene["socket_slots_xyz"], dtype=float)
    corners_px = _project_world_points(corners_w, cam_pos, cam_rot)
    slots_px = _project_world_points(slots_w, cam_pos, cam_rot)

    # Draw wall fixture backing and white 5-slot panel
    quad = np.rint(corners_px).astype(np.int32)
    cv2.fillConvexPoly(img, quad, (228, 232, 236))
    border_color = (70, 225, 110) if (in_fov and not occluded) else (70, 140, 255)
    cv2.polylines(img, [quad], True, border_color, 2, cv2.LINE_AA)
    for idx, (sx, sy) in enumerate(np.rint(slots_px).astype(int)):
        w_half = 2 if idx < 2 else 3
        h_half = 6 if idx < 2 else 5
        cv2.rectangle(img, (sx - w_half, sy - h_half), (sx + w_half, sy + h_half), (32, 36, 40), -1)
        if in_fov and not occluded:
            cv2.circle(img, (sx, sy), 3, (70, 225, 110), -1)

    if in_fov and not occluded:
        center = slots_px[-3:].mean(axis=0)
        cx_i, cy_i = int(round(center[0])), int(round(center[1]))
        cv2.arrowedLine(img, (cx_i, cy_i), (cx_i + 36, cy_i), (70, 220, 70), 2, tipLength=0.25)
        cv2.arrowedLine(img, (cx_i, cy_i), (cx_i, cy_i + 36), (255, 160, 60), 2, tipLength=0.25)
        cv2.circle(img, (cx_i, cy_i), 4, (56, 189, 248), -1)

    if occluded:
        overlay = img.copy()
        cv2.rectangle(overlay, (90, 60), (550, 420), (35, 35, 65), -1)
        cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
        cv2.putText(img, "OCCLUDED / TARGET LOST", (135, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (90, 90, 255), 2)
        cv2.putText(img, "Controller smoothly decelerating to hold", (145, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 200, 240), 1)

    # Top HUD bar
    cv2.rectangle(img, (0, 0), (_CAM_W, 38), (16, 22, 30), -1)
    status_color = (122, 211, 34) if mode == "tracking" else ((11, 158, 245) if mode == "decelerating" else (94, 63, 244))
    err_str = "--" if y_err_mm is None else f"{y_err_mm:+.2f} mm"
    cv2.putText(
        img,
        f"SIM D405 | {mode.upper()} | err={err_str} | v={v_cmd_mm_s:+.1f} mm/s",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        2,
        cv2.LINE_AA,
    )
    return img


@dataclass
class SimParams:
    scenario: str = "patrol"  # patrol | sine | step | manual
    socket_speed_mm_s: float = 25.0
    socket_amp_mm: float = 45.0
    manual_socket_y_mm: float = 0.0
    kp_s: float = 2.5
    ff_gain: float = 1.0
    max_speed_mm_s: float = 55.0
    max_accel_mm_s2: float = 160.0
    stop_decel_mm_s2: float = 180.0
    y_limit_mm: float = 55.0
    servo_lag_s: float = 0.10
    noise_mm: float = 0.35
    obs_age_s: float = 0.055


class TrackingSimulator:
    """Interactive real-time simulator driving SingleAxisYFollower + PULSA 7 6-DOF kinematics."""

    def __init__(self, hub, kinematics: Pulsa7Kinematics | None = None):
        self.hub = hub
        self.kinematics = kinematics or Pulsa7Kinematics()
        self.lock = threading.Lock()
        self.params = SimParams()
        self.running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.occlude_until = 0.0
        self.occlude_latched = False
        self.sim_time = 0.0
        self.commands_sent = 0
        self.stop_decel_events = 0
        self._rng = np.random.default_rng(42)

    def status_dict(self) -> dict:
        with self.lock:
            now = time.monotonic()
            return {
                "running": self.running,
                "occluded": self.occlude_latched or now < self.occlude_until,
                "params": {
                    "scenario": self.params.scenario,
                    "socket_speed_mm_s": self.params.socket_speed_mm_s,
                    "socket_amp_mm": self.params.socket_amp_mm,
                    "manual_socket_y_mm": self.params.manual_socket_y_mm,
                    "kp_s": self.params.kp_s,
                    "ff_gain": self.params.ff_gain,
                    "max_speed_mm_s": self.params.max_speed_mm_s,
                    "y_limit_mm": self.params.y_limit_mm,
                    "servo_lag_s": self.params.servo_lag_s,
                    "noise_mm": self.params.noise_mm,
                },
            }

    def update_params(self, updates: dict):
        with self.lock:
            if "scenario" in updates and updates["scenario"] in ("patrol", "sine", "step", "manual"):
                self.params.scenario = str(updates["scenario"])
            for field_name, lo, hi in (
                ("socket_speed_mm_s", 5.0, 90.0),
                ("socket_amp_mm", 10.0, 80.0),
                ("manual_socket_y_mm", -85.0, 85.0),
                ("kp_s", 0.0, 6.0),
                ("ff_gain", 0.0, 1.4),
                ("max_speed_mm_s", 10.0, 120.0),
                ("y_limit_mm", 15.0, 95.0),
                ("servo_lag_s", 0.02, 0.25),
                ("noise_mm", 0.0, 2.0),
            ):
                if field_name in updates and updates[field_name] is not None:
                    val = float(updates[field_name])
                    if np.isfinite(val):
                        setattr(self.params, field_name, float(np.clip(val, lo, hi)))

    def trigger_occlusion(self, duration_s: float | None = 1.5, latched: bool | None = None):
        with self.lock:
            if latched is not None:
                self.occlude_latched = bool(latched)
                if not self.occlude_latched:
                    self.occlude_until = 0.0
            elif duration_s is not None:
                self.occlude_until = time.monotonic() + max(0.2, min(10.0, float(duration_s)))

    def start(self, updates: dict | None = None):
        if updates:
            self.update_params(updates)
        with self.lock:
            if self.running:
                return self.status_dict()
            self.running = True
            self.occlude_until = 0.0
            self.occlude_latched = False
            self._stop_event.clear()
        self.hub.clear_history()
        self._thread = threading.Thread(target=self._loop, name="socket-tracking-sim", daemon=True)
        self._thread.start()
        return self.status_dict()

    def stop(self):
        with self.lock:
            self.running = False
            self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        return self.status_dict()

    def _socket_profile(self, t: float, p: SimParams, prev_y: float, dt: float) -> tuple[float, float]:
        amp = p.socket_amp_mm / 1000.0
        spd = p.socket_speed_mm_s / 1000.0
        if p.scenario == "manual":
            target = p.manual_socket_y_mm / 1000.0
            step = float(np.clip(target - prev_y, -0.09 * dt, 0.09 * dt))
            return prev_y + step, step / dt
        if p.scenario == "sine":
            omega = spd / max(amp, 0.01)
            return float(amp * np.sin(omega * t)), float(amp * omega * np.cos(omega * t))
        if p.scenario == "step":
            cycle = 6.0
            phase = t % cycle
            target = amp * 0.75 if phase < 3.0 else -amp * 0.75
            step = float(np.clip(target - prev_y, -0.10 * dt, 0.10 * dt))
            return prev_y + step, step / dt
        # Default "patrol": constant-speed leg + pause + reversal + pause
        leg_t = max(0.8, (2.0 * amp) / max(spd, 0.005))
        pause_t = 1.2
        cycle = 2.0 * (leg_t + pause_t)
        u = t % cycle
        if u < leg_t:
            frac = u / leg_t
            return -amp + 2.0 * amp * frac, (2.0 * amp) / leg_t
        if u < leg_t + pause_t:
            return amp, 0.0
        if u < 2.0 * leg_t + pause_t:
            frac = (u - leg_t - pause_t) / leg_t
            return amp - 2.0 * amp * frac, -(2.0 * amp) / leg_t
        return -amp, 0.0

    def _make_follower(self, y_start: float, y_offset: float, p: SimParams) -> SingleAxisYFollower:
        cfg = YFollowerConfig(
            kp_s=p.kp_s,
            ff_gain=p.ff_gain,
            max_speed_m_s=p.max_speed_mm_s / 1000.0,
            max_accel_m_s2=p.max_accel_mm_s2 / 1000.0,
            stop_decel_m_s2=p.stop_decel_mm_s2 / 1000.0,
            max_obs_age_s=0.35,
            max_prediction_s=0.20,
            y_min_m=y_start - p.y_limit_mm / 1000.0,
            y_max_m=y_start + p.y_limit_mm / 1000.0,
        )
        return SingleAxisYFollower(y_start, y_offset, cfg)

    def _loop(self):
        dt = 0.04
        tcp_x, tcp_z = 0.45, 0.40
        sock_x, sock_z = 0.73, 0.43
        tcp_y = 0.0
        sock_y = 0.0
        with self.lock:
            p0 = SimParams(**self.params.__dict__)
        follower = self._make_follower(tcp_y, 0.0, p0)
        history = PoseHistory(window_s=0.40, min_samples=3)
        t_sim = 0.0
        prev_mode = "holding"
        self.commands_sent = 0
        self.stop_decel_events = 0
        # Seed initial observation
        init_pose = np.eye(4)
        init_pose[:3, 3] = [sock_x, sock_y, sock_z]
        history.add(0.0, init_pose)
        follower.update_observation(0.0, sock_y, 0.0)

        next_wall = time.monotonic()
        while not self._stop_event.is_set():
            wall = time.monotonic()
            with self.lock:
                p = SimParams(**self.params.__dict__)
                occluded = self.occlude_latched or (wall < self.occlude_until)

            # Sync tunable gains / limits live without resetting tracking state
            follower.config = YFollowerConfig(
                kp_s=p.kp_s,
                ff_gain=p.ff_gain,
                max_speed_m_s=p.max_speed_mm_s / 1000.0,
                max_accel_m_s2=p.max_accel_mm_s2 / 1000.0,
                stop_decel_m_s2=p.stop_decel_mm_s2 / 1000.0,
                max_obs_age_s=0.35,
                max_prediction_s=0.20,
                y_min_m=-p.y_limit_mm / 1000.0,
                y_max_m=+p.y_limit_mm / 1000.0,
            )

            t_sim += dt
            sock_y, sock_vy_true = self._socket_profile(t_sim, p, sock_y, dt)
            # Keep the physical test motion while expressing angles about left/up axes.
            pitch_deg = float(-1.4 * np.sin(0.8 * t_sim))
            yaw_deg = float(-1.8 * np.cos(0.55 * t_sim))

            # Check camera FOV visibility from current wrist camera pose
            cam_pos = np.array([tcp_x - 0.030, tcp_y, tcp_z + 0.055])
            sock_center_px = _project_world_points(np.array([[sock_x, sock_y, sock_z]]), cam_pos, _R_BASE_CAM_NOMINAL)[0]
            in_fov = bool(45.0 <= sock_center_px[0] <= _CAM_W - 45.0 and 45.0 <= sock_center_px[1] <= _CAM_H - 45.0)
            visible = in_fov and not occluded

            if visible:
                meas_y = sock_y + float(self._rng.normal(0.0, p.noise_mm / 1000.0))
                obs_stamp = t_sim - p.obs_age_s
                pose = np.eye(4)
                pose[:3, 3] = [sock_x, meas_y, sock_z]
                pose[:3, :3] = Rotation.from_euler("xyz", [0.0, pitch_deg, yaw_deg], degrees=True).as_matrix()
                history.add(obs_stamp, pose)
                tw = history.velocity()
                est_vy = float(tw[0][1]) if tw is not None else None
                follower.update_observation(obs_stamp, meas_y, est_vy)
                obs_state = "observed"
            else:
                est_vy = None
                obs_state = "target_not_detected"

            out = follower.step(t_sim, dt, tcp_y)
            if out.mode == "decelerating" and prev_mode == "tracking":
                self.stop_decel_events += 1
            prev_mode = out.mode

            # Realistic ServoP first-order plant lag (~100 ms)
            alpha = dt / (p.servo_lag_s + dt)
            tcp_y += (out.y_cmd_m - tcp_y) * alpha
            if out.mode in ("tracking", "decelerating"):
                self.commands_sent += 1

            y_bounds_m = (-p.y_limit_mm / 1000.0, +p.y_limit_mm / 1000.0)
            scene = build_scene_snapshot(
                self.kinematics,
                tcp_y,
                sock_y,
                tcp_x_m=tcp_x,
                tcp_z_m=tcp_z,
                socket_x_m=sock_x,
                socket_z_m=sock_z,
                y_bounds_m=y_bounds_m,
                y_cmd_m=out.y_cmd_m,
                socket_vy_m_s=sock_vy_true,
                pitch_deg=pitch_deg,
                yaw_deg=yaw_deg,
                mode=out.mode,
                occluded=occluded,
                in_fov=in_fov,
            )

            self.hub.push_status({
                "elapsed_s": t_sim,
                "state": obs_state,
                "base": "sim_kinematics",
                "socket_frame_convention": SOCKET_FRAME_CONVENTION,
                "age_s": p.obs_age_s if visible else (out.obs_age_s or 0.5),
                "position_base_m": [sock_x, sock_y, sock_z] if visible else None,
                "velocity_base_m_s": [0.0, est_vy, 0.0] if est_vy is not None else None,
                "delta_socket_base_mm": [0.0, sock_y * 1000.0, 0.0],
                "robot_tcp_position_base_m": [tcp_x, tcp_y, tcp_z],
                "socket_pitch_deg": pitch_deg,
                "socket_yaw_deg": yaw_deg,
                "socket_roll_deg": 0.0,
                "center_px": sock_center_px.round(1).tolist(),
                "plane_rms_m": 0.0018,
            })
            self.hub.push_servo({
                "elapsed_s": t_sim,
                "mode": out.mode,
                "reason": out.reason,
                "execute": True,
                "sim": True,
                "socket_frame_convention": SOCKET_FRAME_CONVENTION,
                "tcp_y_mm": round(tcp_y * 1000.0, 3),
                "y_target_mm": None if out.y_target_m is None else round(out.y_target_m * 1000.0, 3),
                "y_cmd_mm": round(out.y_cmd_m * 1000.0, 3),
                "y_error_mm": None if out.y_error_m is None else round(out.y_error_m * 1000.0, 3),
                "y_cmd_minus_tcp_mm": round((out.y_cmd_m - tcp_y) * 1000.0, 3),
                "v_cmd_mm_s": round(out.v_cmd_m_s * 1000.0, 2),
                "v_ff_mm_s": round(out.v_ff_m_s * 1000.0, 2),
                "v_fb_mm_s": round(out.v_fb_m_s * 1000.0, 2),
                "obs_age_s": None if out.obs_age_s is None else round(out.obs_age_s, 3),
                "clamped_limit": out.clamped_limit,
                "servo_sent": out.mode in ("tracking", "decelerating"),
                "servo_skipped_busy": False,
                "tcp_xz_drift_mm": 0.04,
                "tcp_ori_drift_deg": 0.01,
                "socket_pitch_deg": round(pitch_deg, 2),
                "socket_yaw_deg": round(yaw_deg, 2),
                "socket_roll_deg": 0.0,
                "y_bounds_mm": [round(y_bounds_m[0] * 1000.0, 1), round(y_bounds_m[1] * 1000.0, 1)],
                "commands_sent": self.commands_sent,
                "skipped_busy": 0,
                "servo_errors": 0,
                "stop_decel_events": self.stop_decel_events,
            }, scene=scene)

            if self.hub.has_video_clients():
                frame = _render_sim_camera(
                    scene,
                    _R_BASE_CAM_NOMINAL,
                    out.mode,
                    None if out.y_error_m is None else out.y_error_m * 1000.0,
                    out.v_cmd_m_s * 1000.0,
                    occluded,
                    in_fov,
                )
                self.hub.push_frame_bgr(frame)

            next_wall += dt
            sleep_s = next_wall - time.monotonic()
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)
            else:
                next_wall = time.monotonic()
