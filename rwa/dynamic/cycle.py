"""Play every washer on the loop, from the photoeye through grasp and insertion.

Twelve machines share one pitch. Each photoeye crossing starts that washer's
grasp, carry, insert, release and retreat. The arm starts the next one only
after it has reset.
"""

from __future__ import annotations

import json

import numpy as np

from simulation.mujoco.line_scene import LINE_COUNT, PERIMETER

from .analyze import analyze_request
from .photoeye import photoeye_for_trigger
from .window import reference_from
from rwa.model import pose
from rwa.registry import load_robot


PITCH_M = float(PERIMETER / LINE_COUNT)
BEATS = {
    "photo": "光电到位",
    "wait": "等待进入",
    "grasp": "抓线",
    "transfer": "带线转运",
    "sync_align": "同步对准",
    "insert": "插入",
    "release": "松爪",
    "retreat": "退出",
    "reset": "关节复位",
    "missed": "窗口已错过",
}


def travel_time(motion: dict, distance_m: float) -> float | None:
    speed = float(motion.get("speed_m_s") or 0.0)
    if motion.get("mode") in {"static", "emergency_stop"} or speed <= 1e-6:
        return None
    if motion.get("mode") == "constant_velocity":
        return distance_m / speed
    reference = reference_from(motion)
    if reference.sample(0.0)[0] >= distance_m:
        return 0.0
    lo, hi = 0.0, max(distance_m / max(speed, 1e-3) * 4, 1.0)
    if reference.sample(hi)[0] < distance_m:
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        if reference.sample(mid)[0] < distance_m:
            lo = mid
        else:
            hi = mid
    return hi


def _next_id(carrier: str, suffix: str) -> str:
    if carrier.startswith("washer-") and carrier[7:].isdigit():
        return f"washer-{int(carrier[7:]) + 1}"
    return f"{carrier}-{suffix}"


def _links(model, joints) -> list | None:
    frames = model.link_frames(joints)
    if len(frames) == 7:
        frames = [*frames, frames[-1]]
    if len(frames) != 8:
        return None
    return np.asarray(frames).round(4).tolist()


def _pose_q(model, xyz, quaternion, carrier_y, seed):
    target = pose([xyz[0], float(carrier_y) + xyz[1], xyz[2]], quaternion)
    row = model.inverse_kinematics(target, seed, max_nfev=80)
    if row["status"] != "pose_found":
        return None
    return row["q"]


def _arm_keyframes(scene, beats, model, metadata):
    if model is None or not scene.get("grasp_xyz_m"):
        return []
    quaternion = scene.get("quaternion_xyzw", [0.5, 0.5, 0.5, 0.5])
    seed = np.asarray(scene.get("nominal_q") or (model.limits[:, 0] + model.limits[:, 1]) / 2, dtype=float)
    home = _links(model, seed)
    insert_pose = (scene.get("insert_poses_m") or {}).get("insert")
    retreat_pose = (scene.get("insert_poses_m") or {}).get("retreat", insert_pose)
    frames = []
    grasp_q = None
    insert_q = None
    solved = {}
    for beat in beats:
        kind = beat["phase"]
        q = None
        if kind in {"photo", "wait", "reset", "missed"}:
            q = seed
        elif kind == "grasp":
            key = ("grasp", round(beat["lower_y_m"], 3))
            q = solved.get(key)
            if q is None and key not in solved:
                q = _pose_q(model, scene["grasp_xyz_m"], quaternion, beat["lower_y_m"], seed)
                solved[key] = q
            else:
                q = solved.get(key)
            grasp_q = q or grasp_q
            if grasp_q is not None:
                start = float(beat["t_s"])
                end = float(beat.get("until_s", start + 0.8))
                goal = np.asarray(grasp_q, dtype=float)
                for frac in (0.35, 0.7, 1.0):
                    joints = (1.0 - frac) * seed + frac * goal
                    stepped = _links(model, joints)
                    if stepped is None:
                        continue
                    frames.append({
                        "t_s": round(start + (end - start) * frac, 4),
                        "phase": "grasp",
                        "label": "抓线",
                        "source": "approach_to_grasp_ik",
                        "links": stepped,
                    })
            continue
        elif kind == "retreat" and retreat_pose is not None:
            key = ("retreat", round(beat["lower_y_m"], 3))
            if key not in solved:
                solved[key] = _pose_q(model, retreat_pose, quaternion, beat["lower_y_m"], grasp_q or seed)
            q = solved[key]
        elif kind in {"sync_align", "insert", "release"} and insert_pose is not None:
            key = ("insert", round(beat["lower_y_m"], 3))
            if key not in solved:
                solved[key] = _pose_q(model, insert_pose, quaternion, beat["lower_y_m"], grasp_q or seed)
            q = solved[key]
            insert_q = q or insert_q
        elif kind == "transfer" and grasp_q is not None and insert_pose is not None:
            if insert_q is None:
                insert_q = _pose_q(model, insert_pose, quaternion, beat["lower_y_m"], grasp_q)
            if insert_q is not None:
                blend = np.asarray(grasp_q) + 0.5 * (np.asarray(insert_q) - np.asarray(grasp_q))
                q = blend
        links = _links(model, q) if q is not None else home
        if links is None:
            continue
        frames.append({
            "t_s": beat["t_s"],
            "phase": kind,
            "label": beat["label"],
            "source": "fixed_orientation_ik" if kind in {"grasp", "transfer", "sync_align", "insert", "release", "retreat"} else "nominal_joints",
            "links": links,
        })
    return frames


def _beats_for(record, trigger_s, y_at):
    beats = []
    carrier = record["carrier_id"]
    photo_y = y_at(trigger_s)
    beats.append({
        "t_s": round(trigger_s, 4), "carrier_id": carrier, "phase": "photo",
        "label": BEATS["photo"], "lower_y_m": round(photo_y, 4),
    })
    plan = record.get("plan") or []
    if not plan:
        beats.append({
            "t_s": round(trigger_s, 4), "carrier_id": carrier, "phase": "missed",
            "label": record.get("verdict_label") or BEATS["missed"], "lower_y_m": round(photo_y, 4),
        })
        return beats
    start = trigger_s + plan[0]["start_s"]
    if start > trigger_s + 0.05:
        beats.append({
            "t_s": round(trigger_s, 4), "carrier_id": carrier, "phase": "wait",
            "label": BEATS["wait"], "lower_y_m": round(photo_y, 4), "until_s": round(start, 4),
        })
    for phase in plan:
        when = trigger_s + phase["start_s"]
        beats.append({
            "t_s": round(when, 4),
            "until_s": round(trigger_s + phase["end_s"], 4),
            "carrier_id": carrier,
            "phase": phase["name"],
            "label": BEATS.get(phase["name"], phase["label"]),
            "source": phase.get("source"),
            "lower_y_m": round(y_at(when), 4),
        })
    return beats


def _light(record, trigger_s) -> dict:
    kept = (
        "carrier_id", "event_id", "verdict", "verdict_label", "limiting_reason", "limiting_label",
        "plan", "work_duration_s", "arm_free_after_reset_s", "predicted_retreat_s",
        "start_margin_s", "latest_start_s", "zones", "layout", "geometry", "source_label",
    )
    light = {key: record[key] for key in kept if key in record}
    light["trigger_s"] = round(trigger_s, 4)
    return light


def analyze_cycle(raw: dict, scene: dict, model=None, metadata=None, count: int | None = None) -> dict:
    motion = (raw.get("lower") or {}).get("motion") or scene.get("lower_motion") or {}
    gap = travel_time(motion, PITCH_M)
    if model is None and not scene.get("duration_only") and not raw.get("duration_only"):
        model, metadata = load_robot((raw.get("robot") or {}).get("model") or scene.get("robot", "flexiv_rizon4"))
    first_raw = json.loads(json.dumps(raw))
    first_raw["now_s"] = 0.0
    if gap is None:
        first = analyze_request(first_raw, scene, model, metadata)
        origin = (first.get("echo") or {}).get("lower_y0_m", first.get("lower", {}).get("y_m", 0.0))
        return {
            "schema": 1,
            "pitch_m": round(PITCH_M, 6),
            "carriers": [first],
            "beats": _beats_for(first, 0.0, lambda _t: origin),
            "track": [],
            "arm": [],
            "duration_s": first.get("arm_free_after_reset_s") or 0.0,
            "note": "线没有向前走，下一台洗衣机不会到达光电。",
        }
    horizon = max(float(first_raw.get("horizon_s") or scene.get("horizon_s") or 30), gap + 20)
    first_raw["horizon_s"] = horizon
    first = analyze_request(first_raw, scene, model, metadata)
    if "echo" not in first:
        return {
            "schema": 1,
            "pitch_m": round(PITCH_M, 6),
            "carriers": [first],
            "beats": [],
            "track": [],
            "arm": [],
            "duration_s": 0.0,
            "note": first.get("limiting_label") or "第一台缺少配对，无法安排下一台。",
        }
    machines = LINE_COUNT if count is None else int(count)
    if machines < 1:
        raise ValueError("cycle count must be positive")
    y0 = first["echo"]["lower_y0_m"]
    upper0 = first["echo"]["upper_y0_m"]
    offset = float(first["echo"].get("photo_to_reference_m") or 0.0)
    eye = photoeye_for_trigger(y0, offset)
    reference = reference_from(first["echo"]["lower_motion"])
    upper_reference = reference_from(first["echo"]["upper_motion"])
    base_id = first["carrier_id"]
    arm_free_global = 0.0
    carriers = []
    beats = []
    triggers = []
    for index in range(machines):
        trigger = gap * index
        triggers.append(round(trigger, 4))
        free_at = max(0.0, arm_free_global - trigger)
        if index == 0:
            record = first
        else:
            carrier = _next_id(base_id, str(index)) if index else base_id
            # Number the twelve machines in order, starting from the first id.
            if base_id.startswith("washer-") and base_id[7:].isdigit():
                carrier = f"washer-{int(base_id[7:]) + index}"
            else:
                carrier = f"{base_id}-{index + 1}"
            request = json.loads(json.dumps(first_raw))
            request["event"]["event_id"] = carrier
            request["event"]["carrier_id"] = carrier
            request.setdefault("upper", {})["carrier_id"] = "socket-" + carrier.replace("washer-", "")
            request.setdefault("robot", {})["free_at_s"] = round(free_at, 4)
            request["horizon_s"] = max(20.0, horizon)
            record = analyze_request(request, scene, model, metadata)
        carriers.append(_light(record, trigger))
        beats.extend(_beats_for(
            record, trigger, lambda stamp, shift=trigger: y0 + reference.sample(max(0.0, stamp - shift))[0],
        ))
        if record.get("plan") and record.get("arm_free_after_reset_s") is not None:
            arm_free_global = trigger + record["arm_free_after_reset_s"]
    beats.sort(key=lambda item: (item["t_s"], item["phase"] != "photo"))
    end = arm_free_global
    if beats:
        end = max(end, max(item.get("until_s", item["t_s"]) for item in beats))
    end = round(end + 0.5, 4)
    step = 0.1
    track = [
        {
            "t_s": round(index * step, 4),
            "line_y_m": round(y0 + reference.sample(index * step)[0], 4),
            "line_upper_y_m": round(upper0 + upper_reference.sample(index * step)[0], 4),
        }
        for index in range(int(end / step) + 1)
    ]
    second_free = 0.0 if first.get("arm_free_after_reset_s") is None else max(0.0, first["arm_free_after_reset_s"] - gap)
    photoeye = eye.to_dict()
    photoeye["triggers_s"] = triggers
    return {
        "schema": 1,
        "clock": "first_photo",
        "count": machines,
        "pitch_m": round(PITCH_M, 6),
        "second_photo_s": round(gap, 4),
        "arm_free_before_second_s": round(second_free, 4),
        "duration_s": end,
        "photoeye": photoeye,
        "carriers": carriers,
        "beats": beats,
        "track": track,
        "arm": _arm_keyframes(scene, beats, model, metadata),
        "zones": first.get("zones"),
        "layout": first.get("layout"),
        "arm_note": "每台在同一工位从抓线做到插入和退出。姿态是该阶段的固定逆解，不是 MuJoCo 连续抓线轨迹。",
        "note": f"{machines} 台间距 {PITCH_M:.3f} m。光电光束在 Y {eye.beam_y_m:.3f} m，每台基准点经过一次。",
    }
