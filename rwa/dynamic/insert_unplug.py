"""Schedule insertion and unplug stations on a common conveyor clock."""
import argparse
import json
import numpy as np
from pathlib import Path

from rwa.registry import load_robot
from simulation.mujoco.line_scene import LINE_COUNT, PERIMETER
from .analyze import load_scene, resolve_phases
from .envelope import load_cached_envelope
from .window import occupancy, reference_from, scan_starts

PITCH = float(PERIMETER / LINE_COUNT)
DOWN = ("unplug_follow", "unplug", "stow", "unplug_retreat", "reset")
LABELS = dict(zip(DOWN, ("跟随夹持", "拔出", "归线", "退离", "复位")))


def crossing(ref, distance, horizon):
    if distance <= 0:
        return 0.0
    if ref.sample(horizon)[0] < distance:
        return None
    lo, hi = 0.0, horizon
    for _ in range(40):
        mid = (lo + hi) / 2
        if ref.sample(mid)[0] < distance:
            lo = mid
        else:
            hi = mid
    return hi


def first_excess(lower, upper, phase, limit, start, end):
    cuts = sorted({start, end, *(t for t in (*lower.times, *upper.times) if start < t < end)})

    def excess(t):
        return abs(phase + upper.sample(t)[0] - lower.sample(t)[0]) > limit + 1e-9

    if excess(start):
        return start
    for a, b in zip(cuts, cuts[1:]):
        va = upper.sample(a)[1] - lower.sample(a)[1]
        vb = upper.sample(b)[1] - lower.sample(b)[1]
        pieces = [a, a + (b - a) * va / (va - vb), b] if va * vb < 0 else [a, b]
        for lo, hi in zip(pieces, pieces[1:]):
            if not excess(hi):
                continue
            for _ in range(35):
                mid = (lo + hi) / 2
                if excess(mid):
                    hi = mid
                else:
                    lo = mid
            return hi
    return None


def schedule(phases, windows, ready, deadline, emergency, step, resolution):
    def evaluate(start):
        plan = []
        for phase in phases:
            name = phase["name"]
            end = start + phase["duration_s"]
            if name != "reset" and end > emergency:
                return [], name, "emergency_stop"
            if end > deadline:
                return [], name, "prediction_horizon"
            if name in windows and not any(w["enter_s"] <= start + 1e-8 and
                    end <= w["leave_s"] + 1e-8 for w in windows[name]):
                return [], name, "stage_window"
            plan.append(dict(phase, start_s=round(start, 4), end_s=round(end, 4)))
            start = end
        return plan, None, None

    first = windows[phases[0]["name"]]
    if first:
        ready = max(ready, first[0]["enter_s"])
        stop = min(deadline, first[-1]["leave_s"])
        if stop >= ready:
            intervals = scan_starts(lambda dt: bool(evaluate(ready + dt)[0]),
                                    stop - ready, step, resolution)
            if intervals:
                plan, _, _ = evaluate(ready + intervals[0][0])
                return {"plan": plan, "start_intervals_s": [
                    [round(ready + a, 4), round(ready + b, 4)] for a, b in intervals],
                    "latest_start_s": round(ready + intervals[0][1], 4),
                    "margin_s": round(intervals[0][1] - intervals[0][0], 4)}
    _, phase, reason = evaluate(ready)
    return {"plan": [], "limiting_phase": phase or phases[0]["name"],
            "reason": reason or "stage_window"}


def job(trigger, ready, busy, phases, windows, args):
    result = schedule(phases, windows, max(ready, busy), *args)
    if not result["plan"] and busy > ready and schedule(phases, windows, ready, *args)["plan"]:
        result["reason"] = "station_busy"
    return dict(result, trigger_s=round(trigger, 4), ready_s=round(max(ready, busy), 4),
                windows=windows)


def phase_end(result, name):
    return next(row["end_s"] for row in result["plan"] if row["name"] == name)


def station(scene, robot, mount, speed, offset):
    if not isinstance(mount, list) or len(mount) != 3 or not all(
        isinstance(value, (int, float)) and np.isfinite(value) for value in mount
    ):
        raise ValueError("基座位置需要三个有限数值。")
    model, meta = load_robot(robot)
    working = dict(scene, mount_xyz_m=mount)
    if robot != scene["robot"]:
        working.pop("nominal_q", None)
    envelope = load_cached_envelope(model, meta, working, speed)
    seed = working.get("nominal_q", model.limits.mean(axis=1))
    poses = scene["insert_poses_m"]
    samples = dict(zip(poses, envelope["samples"]["insert"], strict=True))
    samples["washer"] = envelope["samples"]["grasp"]
    coordinates = dict(poses, washer=scene["grasp_xyz_m"])
    reach_samples = {}
    for key, rows in samples.items():
        x, y, z = coordinates[key]
        reach_samples[key] = [[x, y + row["y_m"], z, row["ok"]] for row in rows]
    return {"offset_m": offset, "photo_m": offset,
            "robot": robot, "mount": mount, "home_q": np.asarray(seed).tolist(),
            "animation_q": {
                key: [[row["y_m"], row["q"]] for row in rows] for key, rows in samples.items()
            },
            "reach_samples": reach_samples,
            "washer_xyz_m": scene["grasp_xyz_m"],
            "socket_xyz_m": poses["insert"] if "insert" in poses else poses["seated"],
            "lower": envelope["grasp_intervals_m"], "upper": envelope["insert_intervals_m"],
            "checks": {"ik": "固定姿态采样", "speed": envelope["checks"]["velocity_limits"],
                       "collision": "未验证", "cable": "仅筛查接合段相对位移"}}


def analyze_insert_unplug(raw, scene):
    config = scene["insert_unplug"]
    distance = float(raw.get("distance_m", config["distance_m"]))
    phase = float(raw.get("phase_m", 0))
    limit = float(raw.get("relative_limit_m", config["relative_limit_m"]))
    stow = float(raw.get("stow_s", config["durations_s"]["stow"]))
    reset = float(raw.get("unplug_reset_s", config["durations_s"]["reset"]))
    if not 0 <= reset <= 180:
        raise ValueError("复位耗时须在 0–180 秒。")
    laps = int(raw.get("laps", 2))
    if not (0.9 <= distance <= 2.7 and 0 <= limit <= 1 and abs(phase) <= 1
            and 1 <= laps <= 4 and 0 < stow <= 180):
        raise ValueError("工位间距 0.9–2.7 m，相位 ±1 m，位移限值 0–1 m，圈数 1–4，归线耗时 0–180 s。")
    lower = reference_from(raw.get("lower_motion", scene["lower_motion"]))
    upper = reference_from(raw.get("upper_motion", scene["upper_motion"]))
    speeds = (*lower.speeds, *upper.speeds)
    if min(speeds) < 0 or max(speeds) > 1:
        raise ValueError("仅支持正向输送，最高 1 m/s。")
    speed = max(speeds)
    robot = raw.get("robot", scene["robot"])
    washer_top = float(raw.get("washer_top_m", config["washer_top_m"]))
    socket_center = float(raw.get("socket_center_m", config["socket_center_m"]))
    deck = float(config["deck_z_m"])
    if not (deck + 0.3 <= washer_top <= deck + 2.5 and -0.5 <= socket_center <= 2.5):
        raise ValueError("洗衣机顶面须高出输送带 0.30–2.50 m，插座中心 Z 须在 −0.50–2.50 m。")
    clip = [*config["top_clip_xy_m"], washer_top + config["top_clip_clearance_m"]]
    socket_delta = socket_center - float(scene["insert_poses_m"]["insert"][2])

    def shifted(poses):
        return {name: [x, y, z + socket_delta] for name, (x, y, z) in poses.items()}

    insert_scene = dict(scene, grasp_xyz_m=clip, insert_poses_m=shifted(scene["insert_poses_m"]))
    pull_scene = dict(scene, grasp_xyz_m=clip, insert_poses_m=shifted(config["unplug_poses_m"]))
    up = station(insert_scene, robot, raw.get("mount_xyz_m", scene["mount_xyz_m"]), speed, 0)
    down = station(pull_scene, raw.get("unplug_robot", robot),
                   raw.get("unplug_mount_xyz_m", config["mount_xyz_m"]), speed, distance)
    for station_data, level, lead_key in ((up, "lower", "insert_photo_lead_m"),
                                           (down, "upper", "unplug_photo_lead_m")):
        lead = float(config[lead_key])
        if not np.isfinite(lead) or lead <= 0:
            raise ValueError(f"{lead_key} must be a positive distance")
        intervals = station_data[level]
        entry = intervals[0][0] if intervals else scene["sample_y_m"][0]
        station_data.update(photo_m=station_data["offset_m"] + entry - lead,
                            photo_level=level, photo_lead_m=lead)
    phases = resolve_phases({}, scene)
    pull_phases = [{"name": name, "label": LABELS[name], "source": "config_estimate",
                    "duration_s": {"stow": stow, "reset": reset}.get(name, config["durations_s"][name])} for name in DOWN]
    horizon = min(3600, max(120, (laps * float(PERIMETER) + distance + 2)
                            / max(lower.speeds[-1], 0.01) + 60))
    emergency = min((r.event_s for r in (lower, upper) if r.mode == "emergency_stop"), default=float("inf"))
    args = (horizon, emergency, scene["scan_step_s"], scene["time_resolution_s"])
    origin = up["photo_m"]
    records, blocked = [], set()
    free_up = free_down = 0.0
    for index in range(laps * LINE_COUNT):
        slot = index % LINE_COUNT
        trigger = crossing(lower, index * PITCH, horizon)
        if trigger is None:
            break
        # The first beam detects the washer; the second detects its paired socket carrier.
        downstream_trigger = crossing(upper, index * PITCH + down["photo_m"] - origin - phase, horizon)
        y = origin - index * PITCH
        record = {"washer": slot + 1, "socket": slot + 1, "lap": index // LINE_COUNT + 1,
                  "trigger_s": round(trigger, 4), "insert": None, "unplug": None,
                  "unplug_trigger_s": None if downstream_trigger is None else round(downstream_trigger, 4),
                  "transit": None, "plug_state": "socket" if slot in blocked else "washer"}
        records.append(record)
        if slot in blocked:
            record["status"] = "previous_cycle_incomplete"
            continue

        grasp = occupancy(lower, y, up["lower"], horizon)
        socket = occupancy(upper, y + phase, up["upper"], horizon)
        windows = {"grasp": grasp, **dict.fromkeys(("sync_align", "insert", "release", "retreat"), socket)}
        first = record["insert"] = job(trigger, trigger, free_up, phases, windows, args)
        if not first["plan"]:
            record["status"] = "insert_window_missed"
            continue
        free_up = phase_end(first, "reset")
        inserted = phase_end(first, "insert")
        record["plug_state"] = "socket"
        second = None
        if downstream_trigger is not None:
            pull = occupancy(upper, y + phase - distance, down["upper"], horizon)
            store = occupancy(lower, y - distance, down["lower"], horizon)
            windows = {"unplug_follow": pull, "unplug": pull, "stow": store, "unplug_retreat": store}
            ready = max(downstream_trigger, phase_end(first, "retreat"))
            second = record["unplug"] = job(downstream_trigger, ready, free_down, pull_phases, windows, args)
        unplugged = bool(second and second["plan"])
        next_lap = crossing(lower, (index + LINE_COUNT) * PITCH, horizon)
        end = phase_end(second, "unplug") if unplugged else (next_lap or horizon)
        excess = first_excess(lower, upper, phase, limit, inserted, max(inserted, end))
        record["transit"] = {"start_s": inserted, "end_s": round(end, 4),
                             "first_excess_s": None if excess is None else round(excess, 4)}
        if excess is not None:
            record["status"] = "connected_transport_infeasible"
            if unplugged:
                second["candidate_plan"] = second["plan"]
                second["plan"] = []
            blocked.add(slot)
        elif unplugged:
            free_down = phase_end(second, "reset")
            record["status"] = "planned_complete"
            record["plug_state"] = "stowed"
        else:
            record["status"] = "unplug_window_missed"
            blocked.add(slot)
    end = max((max(r["trigger_s"], r["transit"]["end_s"] if r["transit"] else 0,
                   *(p["end_s"] for k in ("insert", "unplug") for p in (r[k] or {}).get("plan", [])))
               for r in records), default=0.0)
    times = [n / 10 for n in range(int(end * 10) + 1)]
    if end > times[-1]:
        times.append(end)
    track = [[t, origin + lower.sample(t)[0], origin + phase + upper.sample(t)[0]] for t in times]
    return {"clock": "global_conveyor", "distance_m": distance, "count": LINE_COUNT, "pitch_m": PITCH,
            "duration_s": end, "records": records, "track": track,
            "geometry": {"washer_top_m": washer_top, "socket_center_m": socket_center,
                         "deck_z_m": deck},
            "stations": {"insert": up, "unplug": down}, "inputs": raw}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("workcells/washer_line/dynamic_window.yaml"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze_insert_unplug(json.loads(args.input.read_text()), load_scene(args.scene))
    report = json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
