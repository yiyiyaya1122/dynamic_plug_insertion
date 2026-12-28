"""Real-time web dashboard (HTTP + SSE + MJPEG + 3D sim + log replay) for socket tracking."""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np

from .sim_engine import Pulsa7Kinematics, TrackingSimulator, build_scene_snapshot, load_pulsa7_mesh_assets


_UI_HTML = Path(__file__).with_name("dashboard.html")
_RESULTS_ROOT = Path(__file__).resolve().parents[2] / "results"


class DashboardHub:
    """Thread-safe telemetry state, ring buffer, 3D scene state, simulator, and JPEG frame store."""

    def __init__(self, results_dir: Path | None = None, history_size: int = 1500):
        self.results_dir = Path(results_dir) if results_dir is not None else _RESULTS_ROOT
        self.lock = threading.Lock()
        self.frame_cond = threading.Condition(self.lock)
        self.kinematics = Pulsa7Kinematics()
        self.sim = TrackingSimulator(self, kinematics=self.kinematics)
        self._real_controller = None
        self._mesh_cache: tuple[bytes, list] | None = None
        self.status_latest: dict | None = None
        self.servo_latest: dict | None = None
        self.scene_latest: dict = build_scene_snapshot(self.kinematics, 0.0, 0.0, mode="idle")
        self.obs_history: deque[dict] = deque(maxlen=history_size)
        self.servo_history: deque[dict] = deque(maxlen=history_size)
        self.obs_stamps: deque[float] = deque(maxlen=40)
        self.frame_jpeg: bytes | None = None
        self.frame_seq = 0
        self.last_encode_wall = 0.0
        self.video_clients = 0
        self.started_wall = time.monotonic()
        self.seq = 0

    def set_real_controller(self, controller):
        self._real_controller = controller

    def mesh_assets(self) -> tuple[bytes, list]:
        if self._mesh_cache is None:
            self._mesh_cache = load_pulsa7_mesh_assets()
        return self._mesh_cache

    def real_status(self) -> dict:
        if self._real_controller is None:
            return {
                "available": False,
                "active": False,
                "state": "unavailable",
                "dobot_state": None,
                "robot_mode": None,
                "execute": False,
                "last_error": None,
                "last_run_dir": None,
            }
        return self._real_controller.real_status()

    def has_video_clients(self) -> bool:
        with self.lock:
            return self.video_clients > 0

    def _register_video_client(self, delta: int):
        with self.lock:
            self.video_clients = max(0, self.video_clients + delta)

    def push_status(self, record: dict):
        now = time.monotonic()
        t_rel = now - self.started_wall
        pos_b = record.get("position_base_m")
        vel_b = record.get("velocity_base_m_s")
        tcp_b = record.get("robot_tcp_position_base_m")
        delta_b = record.get("delta_base_mm") or record.get("delta_socket_base_mm")
        point = {
            "t": float(record.get("elapsed_s", t_rel)),
            "wall": now,
            "state": record.get("state"),
            "base": record.get("base"),
            "age_ms": None if record.get("age_s") is None else round(float(record["age_s"]) * 1000.0, 1),
            "sock_y_mm": None if pos_b is None else round(float(pos_b[1]) * 1000.0, 3),
            "sock_vy_mm_s": None if vel_b is None else round(float(vel_b[1]) * 1000.0, 2),
            "delta_y_mm": None if delta_b is None else round(float(delta_b[1]), 3),
            "tcp_y_mm": None if tcp_b is None else round(float(tcp_b[1]) * 1000.0, 3),
            "pitch_deg": record.get("socket_pitch_deg"),
            "yaw_deg": record.get("socket_yaw_deg"),
            "roll_deg": record.get("socket_roll_deg"),
            "center_px": record.get("center_px"),
            "plane_rms_mm": (
                None if record.get("plane_rms_m") is None else round(float(record["plane_rms_m"]) * 1000.0, 3)
            ),
        }
        # If not in active servo/sim mode, still keep the 3D scene synced to live observations.
        scene_update = None
        if not self.sim.running and self.servo_latest is None and pos_b is not None:
            tcp_y = float(tcp_b[1]) if tcp_b is not None else 0.0
            sock_y = float(delta_b[1]) / 1000.0 if delta_b is not None else float(pos_b[1])
            scene_update = build_scene_snapshot(
                self.kinematics,
                float(np.clip(tcp_y, -0.12, 0.12)),
                float(np.clip(sock_y, -0.15, 0.15)),
                socket_vy_m_s=float(vel_b[1]) if vel_b is not None else 0.0,
                pitch_deg=float(record.get("socket_pitch_deg") or 0.0),
                yaw_deg=float(record.get("socket_yaw_deg") or 0.0),
                mode=str(record.get("state") or "observed"),
                occluded=record.get("state") != "observed",
            )
        with self.lock:
            self.status_latest = dict(record)
            if record.get("state") == "observed":
                self.obs_stamps.append(now)
            if scene_update is not None:
                self.scene_latest = scene_update
            self.obs_history.append(point)
            self.seq += 1

    def push_servo(self, tick: dict, scene: dict | None = None):
        if scene is None:
            tcp_y_m = float(tick.get("tcp_y_mm", 0.0)) / 1000.0
            tgt_mm = tick.get("y_target_mm")
            sock_y_m = (float(tgt_mm) / 1000.0) if tgt_mm is not None else tcp_y_m
            bounds_mm = tick.get("y_bounds_mm") or [-40.0, 40.0]
            # Center visualization around midpoint of y_bounds so the URDF stays comfortably mid-workspace.
            y_mid = 0.5 * (float(bounds_mm[0]) + float(bounds_mm[1])) / 1000.0
            vis_tcp_y = float(np.clip(tcp_y_m - y_mid, -0.35, 0.35))
            vis_sock_y = float(np.clip(sock_y_m - y_mid, -0.38, 0.38))
            vis_bounds = (
                float(np.clip(float(bounds_mm[0]) / 1000.0 - y_mid, -0.38, 0.38)),
                float(np.clip(float(bounds_mm[1]) / 1000.0 - y_mid, -0.38, 0.38)),
            )
            vis_cmd = (
                float(np.clip(float(tick["y_cmd_mm"]) / 1000.0 - y_mid, -0.35, 0.35))
                if tick.get("y_cmd_mm") is not None else None
            )
            scene = build_scene_snapshot(
                self.kinematics,
                vis_tcp_y,
                vis_sock_y,
                y_bounds_m=vis_bounds,
                y_cmd_m=vis_cmd,
                socket_vy_m_s=float(tick.get("v_ff_mm_s") or 0.0) / 1000.0,
                pitch_deg=float(tick.get("socket_pitch_deg") or 0.0),
                yaw_deg=float(tick.get("socket_yaw_deg") or 0.0),
                mode=str(tick.get("mode") or "tracking"),
                occluded=tick.get("reason") in ("target_lost", "observation_stale"),
            )
        with self.lock:
            self.servo_latest = dict(tick)
            self.scene_latest = scene
            self.servo_history.append(dict(tick))
            self.seq += 1

    def push_frame_bgr(self, bgr: np.ndarray, min_interval_s: float = 0.055):
        now = time.monotonic()
        with self.lock:
            if self.video_clients <= 0 or now - self.last_encode_wall < min_interval_s:
                return
            self.last_encode_wall = now
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if not ok:
            return
        data = buf.tobytes()
        with self.frame_cond:
            self.frame_jpeg = data
            self.frame_seq += 1
            self.frame_cond.notify_all()

    def clear_history(self):
        with self.lock:
            self.obs_history.clear()
            self.servo_history.clear()
            self.servo_latest = None
            self.status_latest = None
            self.seq += 1

    def snapshot(self, max_points: int = 800) -> dict:
        now = time.monotonic()
        with self.lock:
            fps = 0.0
            if len(self.obs_stamps) >= 2:
                span = self.obs_stamps[-1] - self.obs_stamps[0]
                if span > 1e-3 and now - self.obs_stamps[-1] < 1.5:
                    fps = (len(self.obs_stamps) - 1) / span
            obs_slice = list(self.obs_history)[-max_points:]
            servo_slice = list(self.servo_history)[-max_points:]
            live_age = round(now - self.obs_stamps[-1], 3) if self.obs_stamps else None
            return {
                "seq": self.seq,
                "fps": round(fps, 1),
                "live_age_s": live_age,
                "has_frame": self.frame_jpeg is not None,
                "sim": self.sim.status_dict(),
                "real": self.real_status(),
                "scene": self.scene_latest,
                "status": self.status_latest,
                "servo": self.servo_latest,
                "obs_history": obs_slice,
                "servo_history": servo_slice,
            }

    def list_runs(self) -> list[dict]:
        runs = []
        if not self.results_dir.is_dir():
            return runs
        for category in ("y_servo", "moving_socket", "static_socket"):
            cat_dir = self.results_dir / category
            if not cat_dir.is_dir():
                continue
            for entry in sorted(cat_dir.iterdir(), reverse=True):
                summary_path = entry / "summary.json"
                if not entry.is_dir() or not summary_path.is_file():
                    continue
                try:
                    summary = json.loads(summary_path.read_text())
                except (OSError, ValueError):
                    continue
                runs.append({
                    "id": f"{category}/{entry.name}",
                    "category": category,
                    "name": entry.name,
                    "outcome": summary.get("outcome"),
                    "execute": summary.get("execute"),
                })
        return runs[:60]

    def _build_replay_scenes(self, category: str, summary: dict, servo_rows: list[dict], obs_rows: list[dict]) -> list[dict]:
        """Compute exact 6-DOF URDF keyframes for smooth 3D replay scrubbing."""
        kin = Pulsa7Kinematics()
        scenes = []
        # Existing logs without a frame label used +Y right and +Z down.
        # Convert their local tilt for rendering and preserve the recorded values in the replay payload.
        frame_convention = (summary.get("metadata") or {}).get("socket_frame_convention")
        tilt_sign = -1.0 if frame_convention is None else 1.0
        if servo_rows:
            bounds_mm = summary.get("baseline", {}).get("y_bounds_mm", [-40.0, 40.0])
            y_mid = 0.5 * (float(bounds_mm[0]) + float(bounds_mm[1])) / 1000.0
            y_bounds_m = (float(bounds_mm[0]) / 1000.0 - y_mid, float(bounds_mm[1]) / 1000.0 - y_mid)
            stride = max(1, len(servo_rows) // 120)
            t0 = float(servo_rows[0]["elapsed_s"])
            for r in servo_rows[::stride]:
                tcp_y = float(r["tcp_y_mm"]) / 1000.0 - y_mid
                tgt_mm = r.get("y_target_mm")
                sock_y = (float(tgt_mm) / 1000.0 - y_mid) if tgt_mm is not None else tcp_y
                sc = build_scene_snapshot(
                    kin,
                    tcp_y,
                    sock_y,
                    y_bounds_m=y_bounds_m,
                    y_cmd_m=float(r["y_cmd_mm"]) / 1000.0 - y_mid,
                    socket_vy_m_s=float(r.get("v_ff_mm_s") or 0.0) / 1000.0,
                    pitch_deg=tilt_sign * float(r.get("socket_pitch_deg") or 0.0),
                    yaw_deg=tilt_sign * float(r.get("socket_yaw_deg") or 0.0),
                    mode=str(r.get("mode") or "tracking"),
                    occluded=r.get("reason") in ("target_lost", "observation_stale"),
                )
                sc["t"] = round(float(r["elapsed_s"]) - t0, 4)
                scenes.append(sc)
        elif obs_rows:
            stride = max(1, len(obs_rows) // 120)
            tcp_vals = [r["tcp_y_mm"] for r in obs_rows if r.get("tcp_y_mm") is not None]
            tcp_ref = float(tcp_vals[0]) if tcp_vals else 0.0
            for r in obs_rows[::stride]:
                tcp_y = ((float(r["tcp_y_mm"]) - tcp_ref) / 1000.0) if r.get("tcp_y_mm") is not None else 0.0
                sock_y = float(r.get("delta_y_mm") or 0.0) / 1000.0
                sc = build_scene_snapshot(
                    kin,
                    float(np.clip(tcp_y, -0.10, 0.10)),
                    float(np.clip(sock_y, -0.14, 0.14)),
                    y_bounds_m=(-0.09, 0.09),
                    socket_vy_m_s=float(r.get("sock_vy_mm_s") or 0.0) / 1000.0,
                    pitch_deg=tilt_sign * float(r.get("pitch_deg") or 0.0),
                    yaw_deg=tilt_sign * float(r.get("yaw_deg") or 0.0),
                    mode="tracking" if r.get("state") == "observed" else "holding",
                    occluded=r.get("state") != "observed",
                )
                sc["t"] = float(r["t"])
                scenes.append(sc)
        return scenes

    def load_run(self, run_id: str) -> dict | None:
        parts = Path(run_id).parts
        if len(parts) != 2 or parts[0] not in ("y_servo", "moving_socket", "static_socket"):
            return None
        run_dir = (self.results_dir / parts[0] / parts[1]).resolve()
        if not str(run_dir).startswith(str(self.results_dir.resolve())) or not run_dir.is_dir():
            return None
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            return None
        summary = json.loads(summary_path.read_text())
        servo_rows = []
        servo_log = run_dir / "servo_log.jsonl"
        if servo_log.is_file():
            servo_rows = [json.loads(line) for line in servo_log.read_text().splitlines() if line.strip()]
        obs_rows = []
        obs_log = run_dir / "observations.jsonl"
        if obs_log.is_file():
            raw_obs = [json.loads(line) for line in obs_log.read_text().splitlines() if line.strip()]
            filtered = [r for r in raw_obs if r.get("phase") not in ("baseline",)]
            if not filtered:
                filtered = raw_obs
            t0 = filtered[0].get("capture_time_s", filtered[0].get("elapsed_s", 0.0)) if filtered else 0.0
            for r in filtered:
                pos_b = r.get("position_base_m")
                vel_b = r.get("velocity_base_m_s")
                tcp_b = r.get("robot_tcp_position_base_m")
                delta_b = r.get("delta_base_mm") or r.get("delta_socket_base_mm") or r.get("position_error_base_mm")
                t_val = r.get("capture_time_s")
                obs_rows.append({
                    "t": round(float(t_val - t0) if t_val is not None else float(r.get("elapsed_s", 0.0)), 4),
                    "state": r.get("state"),
                    "base": r.get("base"),
                    "age_ms": None if r.get("age_s") is None else round(float(r["age_s"]) * 1000.0, 1),
                    "sock_y_mm": None if pos_b is None else round(float(pos_b[1]) * 1000.0, 3),
                    "sock_vy_mm_s": None if vel_b is None else round(float(vel_b[1]) * 1000.0, 2),
                    "delta_y_mm": None if delta_b is None else round(float(delta_b[1]), 3),
                    "tcp_y_mm": None if tcp_b is None else round(float(tcp_b[1]) * 1000.0, 3),
                    "pitch_deg": r.get("socket_pitch_deg"),
                    "yaw_deg": r.get("socket_yaw_deg"),
                    "roll_deg": r.get("socket_roll_deg"),
                    "center_px": r.get("center_px"),
                    "plane_rms_mm": (
                        None if r.get("plane_rms_m") is None else round(float(r["plane_rms_m"]) * 1000.0, 3)
                    ),
                })
        return {
            "id": run_id,
            "category": parts[0],
            "summary": summary,
            "servo_history": servo_rows,
            "obs_history": obs_rows,
            "scene_frames": self._build_replay_scenes(parts[0], summary, servo_rows, obs_rows),
        }


class DashboardServer:
    """Background HTTP server serving the tracking dashboard UI, SSE telemetry, 3D sim, and MJPEG stream."""

    def __init__(self, hub: DashboardHub, host: str = "0.0.0.0", port: int = 8765):
        self.hub = hub
        self.host = host
        self.port = int(port)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        shown_host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{shown_host}:{self.port}"

    def start(self):
        hub = self.hub

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format, *_args):
                return

            def _read_json(self) -> dict:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(min(length, 65536))
                try:
                    data = json.loads(raw.decode("utf-8"))
                    return data if isinstance(data, dict) else {}
                except ValueError:
                    return {}

            def _send_json(self, payload, status=200):
                body = json.dumps(payload, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                path = urlsplit(self.path).path
                body = self._read_json()
                if path == "/api/clear":
                    hub.clear_history()
                    self._send_json({"ok": True})
                    return
                if path == "/api/sim/start":
                    if hub.real_status().get("active"):
                        self._send_json({"error": "real_tracking_active", "running": False}, status=409)
                        return
                    self._send_json(hub.sim.start(body))
                    return
                if path == "/api/sim/stop":
                    self._send_json(hub.sim.stop())
                    return
                if path == "/api/sim/config":
                    hub.sim.update_params(body)
                    self._send_json(hub.sim.status_dict())
                    return
                if path == "/api/sim/occlude":
                    hub.sim.trigger_occlusion(body.get("duration_s"), body.get("latched"))
                    self._send_json(hub.sim.status_dict())
                    return
                if path == "/api/real/start":
                    if hub._real_controller is None:
                        self._send_json({"ok": False, "error": "Real arm controller unavailable in offline/standalone dashboard. Launch via: python3 -m tasks.socket_tracking --tcp-type dobot-feed --handeye ... --ui-port 8765"}, status=400)
                        return
                    hub.sim.stop()
                    self._send_json(hub._real_controller.ui_start_real(body))
                    return
                if path == "/api/real/stop":
                    if hub._real_controller is None:
                        self._send_json({"ok": False, "error": "Real arm controller unavailable"}, status=400)
                        return
                    self._send_json(hub._real_controller.ui_stop_real(hard=bool(body.get("hard", False))))
                    return
                if path == "/api/real/config":
                    if hub._real_controller is None:
                        self._send_json({"ok": False, "error": "Real arm controller unavailable"}, status=400)
                        return
                    self._send_json(hub._real_controller.ui_config_real(body))
                    return
                if path == "/api/real/reset":
                    if hub._real_controller is None:
                        self._send_json({"ok": False, "error": "Real arm controller unavailable"}, status=400)
                        return
                    self._send_json(hub._real_controller.ui_reset_lock())
                    return
                self.send_error(404)

            def do_GET(self):
                parsed = urlsplit(self.path)
                path = parsed.path
                if path in ("/", "/index.html"):
                    html = _UI_HTML.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return

                if path == "/api/state":
                    qs = parse_qs(parsed.query)
                    limit = int(qs.get("limit", ["800"])[0])
                    self._send_json(hub.snapshot(max_points=max(50, min(limit, 2000))))
                    return

                if path == "/api/sim/status":
                    self._send_json(hub.sim.status_dict())
                    return

                if path == "/api/real/status":
                    self._send_json(hub.real_status())
                    return

                if path == "/assets/pulsa7/mesh.bin":
                    mesh_bytes, _ = hub.mesh_assets()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(mesh_bytes)))
                    self.end_headers()
                    self.wfile.write(mesh_bytes)
                    return

                if path == "/assets/pulsa7/parts.json":
                    _, parts = hub.mesh_assets()
                    self._send_json({"parts": parts})
                    return

                if path == "/api/runs":
                    self._send_json({"runs": hub.list_runs()})
                    return

                if path.startswith("/api/run/"):
                    run_id = unquote(path[len("/api/run/"):])
                    data = hub.load_run(run_id)
                    if data is None:
                        self._send_json({"error": "run_not_found"}, status=404)
                        return
                    self._send_json(data)
                    return

                if path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    last_seq = -1
                    try:
                        while True:
                            snap = hub.snapshot(max_points=500)
                            if snap["seq"] != last_seq or last_seq == -1:
                                last_seq = snap["seq"]
                                payload = f"data: {json.dumps(snap, allow_nan=False)}\n\n".encode("utf-8")
                            else:
                                payload = b": keepalive\n\n"
                            self.wfile.write(payload)
                            self.wfile.flush()
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return

                if path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    hub._register_video_client(+1)
                    last_seq = -1
                    try:
                        while True:
                            with hub.frame_cond:
                                if hub.frame_seq == last_seq:
                                    hub.frame_cond.wait(timeout=0.5)
                                jpeg = hub.frame_jpeg
                                seq = hub.frame_seq
                            if jpeg is None or seq == last_seq:
                                continue
                            last_seq = seq
                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header + jpeg + b"\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    finally:
                        hub._register_video_client(-1)

                self.send_error(404)

        class _ReusableServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = _ReusableServer((self.host, self.port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name="socket-tracker-ui", daemon=True)
        self._thread.start()
        return self.url

    def stop(self):
        self.hub.sim.stop()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def _run_standalone():
    parser = argparse.ArgumentParser(description="Standalone live/sim/replay web UI for socket_tracking.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--results-dir", type=Path, default=_RESULTS_ROOT)
    parser.add_argument("--offline", action="store_true", help="Run without ROS 2 subscriptions (sim + replay only)")
    parser.add_argument("--auto-sim", action="store_true", help="Start the 6-DOF arm/camera tracking simulation on launch")
    parser.add_argument("--status-topic", default="/socket_tracker/status")
    parser.add_argument("--servo-topic", default="/socket_tracker/servo_status")
    parser.add_argument("--image-topic", default="/socket_tracker/debug_image")
    args = parser.parse_args()

    hub = DashboardHub(results_dir=args.results_dir)
    if args.auto_sim:
        hub.sim.start()
    server = DashboardServer(hub, host=args.host, port=args.port)
    url = server.start()
    print(f"Socket tracking dashboard running at {url} (results: {hub.results_dir})", flush=True)

    if args.offline:
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
        return

    try:
        import rclpy
        from cv_bridge import CvBridge
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_msgs.msg import String
    except ImportError as exc:
        print(f"ROS 2 unavailable ({exc}); running in offline simulation & replay mode.", flush=True)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
        return

    class _MirrorNode(Node):
        def __init__(self):
            super().__init__("socket_tracker_dashboard")
            self.bridge = CvBridge()
            self.create_subscription(String, args.status_topic, self._on_status, 10)
            self.create_subscription(String, args.servo_topic, self._on_servo, 20)
            self.create_subscription(Image, args.image_topic, self._on_image, qos_profile_sensor_data)

        def _on_status(self, msg):
            if hub.sim.running:
                return
            try:
                hub.push_status(json.loads(msg.data))
            except ValueError:
                pass

        def _on_servo(self, msg):
            if hub.sim.running:
                return
            try:
                hub.push_servo(json.loads(msg.data))
            except ValueError:
                pass

        def _on_image(self, msg):
            if hub.sim.running or not hub.has_video_clients():
                return
            try:
                bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
                hub.push_frame_bgr(bgr)
            except Exception:
                pass

    rclpy.init()
    node = _MirrorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        server.stop()


if __name__ == "__main__":
    _run_standalone()
