"""Photoeye, encoder, and carrier-pairing inputs shared by the web, CLI, and a future PLC adapter.

Times in an analysis request are seconds after the photo trigger. The trigger itself is 0.
"""

from __future__ import annotations

from math import isfinite


MOTION_KEYS = {"mode", "speed_m_s", "event_s", "ramp_s", "dwell_s", "brake_decel_m_s2"}
SOURCES = {"simulated", "replay"}


def _finite(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _motion(raw, label):
    if not isinstance(raw, dict) or "mode" not in raw:
        raise ValueError(f"{label} motion needs a mode")
    motion = {"mode": raw["mode"]}
    for key in MOTION_KEYS - {"mode"}:
        if raw.get(key) is not None:
            motion[key] = _finite(raw[key], f"{label}.{key}")
    if "speed_m_s" not in motion:
        motion["speed_m_s"] = 0.0
    return motion


def _xyz(raw, name):
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"{name} must be xyz")
    return [_finite(value, name) for value in raw]


def normalize_request(raw: dict, scene: dict) -> dict:
    """Merge one trigger with the workcell scene. Incomplete pairing is a result, not an exception."""
    if not isinstance(raw, dict):
        raise ValueError("Event request must be an object")
    source = raw.get("source", "simulated")
    if source not in SOURCES:
        raise ValueError("source must be simulated or replay")
    event = raw.get("event") or {}
    if not isinstance(event, dict) or not str(event.get("event_id", "")).strip():
        raise ValueError("event.event_id is required")
    if not str(event.get("carrier_id", "")).strip():
        raise ValueError("event.carrier_id is required")
    lower = raw.get("lower") or {}
    upper = raw.get("upper") or {}
    if not isinstance(lower, dict) or not isinstance(upper, dict):
        raise ValueError("lower and upper must be objects")
    photo = lower.get("photo_to_reference_m", scene.get("photo_to_reference_m", 0.0))
    encoder = lower.get("encoder_m", 0.0)
    lower_y = _finite(encoder, "lower.encoder_m") + _finite(photo, "lower.photo_to_reference_m")
    lower_motion = _motion(lower.get("motion") or scene.get("lower_motion") or {"mode": "constant_velocity", "speed_m_s": 0.05}, "lower")
    upper_motion = _motion(upper.get("motion") or lower.get("motion") or scene.get("upper_motion") or lower_motion, "upper")
    pairing = dict(scene.get("pairing") or {})
    if isinstance(raw.get("pairing"), dict):
        pairing.update(raw["pairing"])
    mode = pairing.get("mode")
    gap = None
    upper_y = None
    if mode == "phase_offset":
        if pairing.get("phase_offset_m") is None:
            gap = "missing_phase_offset"
        else:
            upper_y = lower_y + _finite(pairing["phase_offset_m"], "pairing.phase_offset_m")
    elif mode == "explicit":
        pair_id = pairing.get("pair_id")
        position = upper.get("position_m", upper.get("encoder_m"))
        if not pair_id or not upper.get("carrier_id") or position is None:
            gap = "missing_explicit_pair"
        elif pair_id not in {event["carrier_id"], upper.get("carrier_id"), pairing.get("pair_id")}:
            gap = "missing_explicit_pair"
        else:
            upper_y = _finite(position, "upper.position_m")
    else:
        gap = "missing_pairing"
    robot = dict(scene.get("robot_state") or {})
    if isinstance(raw.get("robot"), dict):
        robot.update(raw["robot"])
    robot.setdefault("model", scene.get("robot", "flexiv_rizon4"))
    robot.setdefault("mount_xyz_m", scene.get("mount_xyz_m", [0, 0, 0]))
    robot.setdefault("tool_xyz_m", scene.get("tool_xyz_m", [0, 0, 0.12]))
    robot.setdefault("tool_quaternion_xyzw", scene.get("tool_quaternion_xyzw", [0, 0, 0, 1]))
    robot["mount_xyz_m"] = _xyz(robot["mount_xyz_m"], "robot.mount_xyz_m")
    robot["tool_xyz_m"] = _xyz(robot["tool_xyz_m"], "robot.tool_xyz_m")
    if robot.get("q") is not None:
        robot["q"] = [_finite(value, "robot.q") for value in robot["q"]]
    free_at = _finite(robot.get("free_at_s", raw.get("free_at_s", 0.0)), "robot.free_at_s")
    return {
        "source": source,
        "event_id": str(event["event_id"]),
        "trigger_time_s": _finite(event.get("trigger_time_s", 0.0), "event.trigger_time_s"),
        "carrier_id": str(event["carrier_id"]),
        "lower_y0_m": lower_y,
        "upper_y0_m": upper_y,
        "lower_motion": lower_motion,
        "upper_motion": upper_motion,
        "pairing_mode": mode,
        "pairing_gap": gap,
        "upper_carrier_id": upper.get("carrier_id"),
        "socket_type": upper.get("socket_type", scene.get("socket_type", "cn3")),
        "robot": robot,
        "free_at_s": free_at,
        "now_s": _finite(raw.get("now_s", 0.0), "now_s"),
        "horizon_s": _finite(raw.get("horizon_s", scene.get("horizon_s", 20.0)), "horizon_s"),
        "phases": raw.get("phases") or scene.get("phases"),
        "duration_only": bool(raw.get("duration_only", scene.get("duration_only", False))),
        "intervals_m": raw.get("intervals_m") or scene.get("intervals_m"),
        "cable_length_m": raw.get("cable_length_m", scene.get("cable_length_m")),
        "scan_step_s": _finite(raw.get("scan_step_s", scene.get("scan_step_s", 0.05)), "scan_step_s"),
        "time_resolution_s": _finite(raw.get("time_resolution_s", scene.get("time_resolution_s", 0.01)), "time_resolution_s"),
    }


def dedupe_events(requests: list[dict]) -> list[dict]:
    """Keep the first request for each event id and mark later copies."""
    seen = set()
    rows = []
    for request in requests:
        event_id = str((request.get("event") or {}).get("event_id", ""))
        if event_id and event_id in seen:
            rows.append({
                "event_id": event_id,
                "duplicate": True,
                "verdict": "duplicate",
                "verdict_label": "重复事件已忽略",
            })
            continue
        if event_id:
            seen.add(event_id)
        rows.append(request)
    return rows
