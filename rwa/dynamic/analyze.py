"""Build one dynamic-window report from a photo event and a workcell scene."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import yaml

from interfaces.line_events import dedupe_events, normalize_request
from rwa.registry import load_robot

from .envelope import load_cached_envelope
from .task import LABELS, REASONS, coerce_phases, evidence, load_phase_file, phases_from_excerpt
from .window import solve


ROOT = Path(__file__).resolve().parents[2]
VERDICT_LABEL = {
    "can_start": "可启动",
    "wait_to_enter": "等待进入",
    "window_missed": "窗口已错过",
    "insufficient_data": "数据不足",
}
SOURCE_LABEL = {"simulated": "模拟", "replay": "回放"}


def load_scene(path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    scene = yaml.safe_load(path.read_text())
    if not isinstance(scene, dict):
        raise ValueError("Scene must be a mapping")
    scene["_path"] = str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    return scene


def resolve_phases(request, scene):
    if request.get("phases"):
        return coerce_phases(request["phases"])
    if scene.get("phase_file"):
        return phases_from_excerpt(load_phase_file(scene["phase_file"]))
    raise ValueError("Scene has no phases")


def resolve_geometry(request, scene, model, metadata):
    if request["duration_only"]:
        intervals = request.get("intervals_m") or scene.get("intervals_m")
        if not isinstance(intervals, dict) or "grasp" not in intervals or "insert" not in intervals:
            raise ValueError("duration_only analysis requires grasp and insert intervals_m")
        envelope = {
            "duration_only": True,
            "grasp_intervals_m": intervals["grasp"],
            "insert_intervals_m": intervals["insert"],
            "checks": {
                "continuous_ik": "not_applied",
                "velocity_limits": "not_applied",
                "collision": "unverified",
                "cable_length": "unverified" if request.get("cable_length_m") in (None, "") else "configured",
            },
        }
        return intervals["grasp"], intervals["insert"], envelope
    if model is None or metadata is None:
        model, metadata = load_robot(request["robot"]["model"])
    tool = [float(value) for value in metadata["tool_xyz_m"]]
    if request["robot"]["tool_xyz_m"] != tool:
        raise ValueError("Requested tool does not match the registered station tool")
    working = dict(scene)
    working["mount_xyz_m"] = request["robot"]["mount_xyz_m"]
    if request["robot"].get("q") is not None:
        working["nominal_q"] = request["robot"]["q"]
    speed = max(
        abs(float(request["lower_motion"].get("speed_m_s", 0.0))),
        abs(float(request["upper_motion"].get("speed_m_s", 0.0))),
    )
    envelope = load_cached_envelope(model, metadata, working, speed)
    return envelope["grasp_intervals_m"], envelope["insert_intervals_m"], envelope


def _span(intervals):
    if not intervals:
        return None
    return round(sum(float(end) - float(start) for start, end in intervals), 4)


def layout_summary(request, grasp_intervals, insert_intervals, work_s) -> dict:
    """Turn a mount and a line speed into a length and the time that length can spare."""
    speed = abs(float(request["lower_motion"].get("speed_m_s") or 0.0))
    grasp_m = _span(grasp_intervals)
    insert_m = _span(insert_intervals)
    constant = request["lower_motion"].get("mode") == "constant_velocity" and speed > 1e-6

    def seconds(length):
        if length is None or not constant:
            return None
        return round(length / speed, 4)

    grasp_s = seconds(grasp_m)
    return {
        "mount_xyz_m": request["robot"]["mount_xyz_m"],
        "grasp_length_m": grasp_m,
        "insert_length_m": insert_m,
        "speed_m_s": speed,
        "grasp_time_s": grasp_s,
        "insert_time_s": seconds(insert_m),
        "task_s": work_s,
        "time_margin_s": None if grasp_s is None else round(grasp_s - work_s, 4),
        "note": "安装平移把任务点换到新的基座坐标后再做逆解。匀速时，可达长度除以洗衣机速度就是这段能分到的时间。",
    }


def _poses(scene):
    if not scene.get("grasp_xyz_m"):
        return None
    insert = (scene.get("insert_poses_m") or {}).get("insert", scene.get("insert_xyz_m"))
    if insert is None:
        return None
    return {"grasp": scene["grasp_xyz_m"], "insert": insert}


def _insufficient(request, gap):
    return {
        "schema": 1,
        "clock": "photo_trigger",
        "source": request["source"],
        "source_label": SOURCE_LABEL[request["source"]],
        "event_id": request["event_id"],
        "carrier_id": request["carrier_id"],
        "socket_type": request["socket_type"],
        "upper_carrier_id": request["upper_carrier_id"],
        "verdict": "insufficient_data",
        "verdict_label": VERDICT_LABEL["insufficient_data"],
        "limiting_phase": None,
        "limiting_reason": gap,
        "limiting_label": REASONS.get(gap, gap),
        "plan": [],
        "track": [],
        "start_intervals_s": [],
        "later_window": False,
        "lower": {"intervals_m": [], "windows": []},
        "upper": {"intervals_m": [], "windows": []},
        "productive_time_s": 0.0,
    }


def analyze_request(raw: dict, scene: dict, model=None, metadata=None) -> dict:
    request = normalize_request(raw, scene)
    if request["pairing_gap"]:
        return _insufficient(request, request["pairing_gap"])
    if request["horizon_s"] <= 0:
        raise ValueError("horizon_s must be positive")
    phases = resolve_phases(request, scene)
    grasp_intervals, insert_intervals, envelope = resolve_geometry(request, scene, model, metadata)
    solved = solve(request, phases, grasp_intervals, insert_intervals, envelope, _poses(scene))
    checks = dict(envelope.get("checks") or {})
    if envelope.get("duration_only"):
        checks["continuous_ik"] = "not_applied"
    elif solved["verdict"] == "can_start":
        checks["continuous_ik"] = "passed_or_interior"
    fingerprint = sha256(json.dumps({
        "robot": request["robot"]["model"],
        "mount": request["robot"]["mount_xyz_m"],
        "lower": request["lower_motion"],
        "upper": request["upper_motion"],
        "lower_y0_m": request["lower_y0_m"],
        "upper_y0_m": request["upper_y0_m"],
        "intervals": [grasp_intervals, insert_intervals],
    }, sort_keys=True).encode()).hexdigest()[:16]
    return {
        "schema": 1,
        "clock": "photo_trigger",
        "source": request["source"],
        "source_label": SOURCE_LABEL[request["source"]],
        "event_id": request["event_id"],
        "trigger_time_s": request["trigger_time_s"],
        "carrier_id": request["carrier_id"],
        "upper_carrier_id": request["upper_carrier_id"],
        "socket_type": request["socket_type"],
        "robot": request["robot"]["model"],
        "now_s": request["now_s"],
        "scan_step_s": request["scan_step_s"],
        "time_resolution_s": request["time_resolution_s"],
        "resolution_note": (
            f"启动时刻按 {request['scan_step_s']:.2f} s 扫描，边界细化到 "
            f"{request['time_resolution_s']:.2f} s。不要把更细的小数当成模型精度。"
        ),
        "fingerprint": fingerprint,
        "verdict": solved["verdict"],
        "verdict_label": VERDICT_LABEL[solved["verdict"]],
        "limiting_phase": solved["limiting_phase"],
        "limiting_phase_label": None if solved["limiting_phase"] is None else LABELS.get(solved["limiting_phase"]),
        "limiting_reason": solved["limiting_reason"],
        "limiting_label": solved["limiting_label"],
        "latest_start_s": solved["latest_start_s"],
        "start_margin_s": solved["start_margin_s"],
        "predicted_retreat_s": solved["predicted_retreat_s"],
        "arm_free_after_reset_s": solved["arm_free_after_reset_s"],
        "work_duration_s": solved["work_duration_s"],
        "productive_time_s": solved["productive_time_s"],
        "later_window": solved["later_window"],
        "start_intervals_s": solved["start_intervals_s"],
        "plan": solved["plan"],
        "phases": phases,
        "evidence": evidence(phases),
        "checks": checks,
        "emergency_policy": solved["emergency_policy"],
        "lower": solved["lower"],
        "upper": solved["upper"],
        "track": solved["track"],
        "track_note": "轨迹点来自 simulation.conveyor.trajectory.ConveyorReference，网页只插值这些点。",
        "zones": {
            "grasp_m": grasp_intervals,
            "insert_m": insert_intervals,
        },
        "layout": layout_summary(request, grasp_intervals, insert_intervals, solved["work_duration_s"]),
        "geometry": "schematic" if request["duration_only"] else "ik_envelope",
        "echo": {
            "lower_motion": request["lower_motion"],
            "upper_motion": request["upper_motion"],
            "lower_y0_m": request["lower_y0_m"],
            "upper_y0_m": request["upper_y0_m"],
            "photo_to_reference_m": raw.get("lower", {}).get("photo_to_reference_m", scene.get("photo_to_reference_m", 0.0)),
            "encoder_m": raw.get("lower", {}).get("encoder_m", 0.0),
            "phase_offset_m": (raw.get("pairing") or scene.get("pairing") or {}).get("phase_offset_m"),
            "pairing_mode": request["pairing_mode"],
            "free_at_s": request["free_at_s"],
            "horizon_s": request["horizon_s"],
            "duration_only": request["duration_only"],
            "intervals_m": request.get("intervals_m") if request["duration_only"] else None,
            "phases": {
                phase["name"]: {"duration_s": phase["duration_s"], "source": phase["source"]}
                for phase in phases
            } if request["duration_only"] else None,
        },
    }


def analyze_document(document: dict, scene: dict, model=None, metadata=None) -> dict:
    if isinstance(document.get("events"), list):
        rows = []
        for item in dedupe_events(document["events"]):
            if item.get("duplicate"):
                rows.append(item)
            else:
                request = dict(item)
                request.setdefault("source", document.get("source", "replay"))
                rows.append(analyze_request(request, scene, model, metadata))
        return {"schema": 1, "records": rows}
    return analyze_request(document, scene, model, metadata)


def run_cli(scene_path, event_path, output: Path | None) -> dict:
    scene = load_scene(scene_path)
    document = json.loads(Path(event_path).read_text())
    report = analyze_document(document, scene)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")
    else:
        print(text)
    return report
