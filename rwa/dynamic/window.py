"""Map spatial intervals through the shared conveyor model and scan start times.

Constant speed uses the same linear motion as ConveyorReference.sample. Other profiles
sample that object and bisect the edges. Start times move on ``scan_step_s`` and stop on
``time_resolution_s``. Reported start instants are not finer than that resolution.
"""

from __future__ import annotations

import math

import numpy as np

from simulation.conveyor.trajectory import ConveyorReference

from .envelope import range_is_continuous
from .task import REASONS, WORK, work_duration


def reference_from(motion: dict) -> ConveyorReference:
    kwargs = {"speed_m_s": float(motion.get("speed_m_s", 0.0))}
    for key in ("event_s", "ramp_s", "dwell_s", "brake_decel_m_s2"):
        if motion.get(key) is not None:
            kwargs[key] = float(motion[key])
    return ConveyorReference(motion["mode"], **kwargs)


def position_of(reference, y0, time_s) -> float:
    return float(y0) + reference.sample(max(0.0, time_s))[0]


def _inside(reference, y0, interval, time_s) -> bool:
    y = position_of(reference, y0, time_s) if time_s >= 0 else _extrapolate(reference, y0, time_s)
    return interval[0] - 1e-9 <= y <= interval[1] + 1e-9


def _extrapolate(reference, y0, time_s):
    """Position before the trigger. Constant-speed profiles stay on the same slope."""
    if time_s >= 0:
        return position_of(reference, y0, time_s)
    if reference.mode == "constant_velocity":
        return float(y0) + reference.speeds[0] * time_s
    return position_of(reference, y0, 0.0)


def _bisect(left, right, inside):
    for _ in range(40):
        mid = (left + right) / 2
        if inside(mid):
            left = mid
        else:
            right = mid
    return right


def _analytic_constant(reference, y0, interval, horizon):
    speed = float(reference.speeds[0])
    lo, hi = interval
    if abs(speed) < 1e-12:
        if lo - 1e-9 <= y0 <= hi + 1e-9:
            return [(0.0, horizon, True, None)]
        return []
    if speed > 0:
        enter = (lo - y0) / speed
        leave = (hi - y0) / speed
    else:
        enter = (hi - y0) / speed
        leave = (lo - y0) / speed
    if leave <= enter:
        return []
    return [(enter, leave, False, leave - enter)]


def _sampled_runs(reference, y0, interval, horizon):
    def inside(stamp):
        return _inside(reference, y0, interval, stamp)

    # The profile is defined from the trigger. Do not invent motion before t = 0.
    step = 0.02
    times = list(np.arange(0.0, horizon + step, step))
    if times[-1] < horizon:
        times.append(horizon)
    flags = [inside(stamp) for stamp in times]
    runs = []
    index = 0
    while index < len(flags):
        if not flags[index]:
            index += 1
            continue
        if index == 0:
            begin = 0.0
            entered_before = True
        else:
            begin = _bisect(times[index - 1], times[index], lambda stamp: not inside(stamp))
            entered_before = False
        end_index = index
        while end_index + 1 < len(flags) and flags[end_index + 1]:
            end_index += 1
        if end_index + 1 == len(flags):
            bounded = True
            end = horizon
            transit = None
        else:
            bounded = False
            end = _bisect(times[end_index], times[end_index + 1], inside)
            transit = end - begin
        if entered_before and reference.mode != "constant_velocity":
            transit = None
        runs.append((begin, end, bounded, transit))
        index = end_index + 1
    return runs


def occupancy(reference, y0, intervals, horizon):
    windows = []
    for interval in intervals:
        if reference.mode == "constant_velocity":
            runs = _analytic_constant(reference, y0, interval, horizon)
        elif reference.mode == "static":
            runs = _analytic_constant(reference, y0, interval, horizon)
        else:
            runs = _sampled_runs(reference, y0, interval, horizon)
        for enter, leave, bounded, transit in runs:
            usable_leave = min(leave, horizon)
            if usable_leave <= max(enter, 0.0) and enter >= horizon:
                continue
            if leave <= 0:
                continue
            windows.append({
                "interval_m": [round(float(interval[0]), 6), round(float(interval[1]), 6)],
                "geometric_enter_s": round(float(enter), 6),
                "geometric_leave_s": None if bounded and transit is None else round(float(leave), 6),
                "enter_s": round(max(float(enter), 0.0), 6),
                "leave_s": round(float(usable_leave), 6),
                "zone_transit_s": None if transit is None else round(float(transit), 6),
                "bounded_by_horizon": bool(bounded or leave > horizon + 1e-9),
            })
    return windows


def _covers(windows, start, end):
    return any(window["enter_s"] <= start + 1e-9 and window["leave_s"] + 1e-9 >= end for window in windows)


def _map(phases):
    return {phase["name"]: phase for phase in phases}


def _estop(reference, time_s) -> bool:
    return reference.mode == "emergency_stop" and time_s > reference.event_s + 1e-12


def _holds(windows, duration) -> bool:
    return any(window["leave_s"] - window["enter_s"] + 1e-9 >= duration for window in windows)


def _cable_ok(start, phases, lower_ref, upper_ref, y_lower, y_upper, length, poses) -> bool:
    mapped = _map(phases)
    grasp_end = start + mapped["grasp"]["duration_s"]
    transfer_end = grasp_end + mapped["transfer"]["duration_s"]
    grasp = np.asarray(poses["grasp"], dtype=float)
    insert = np.asarray(poses["insert"], dtype=float)

    def point(local, reference, origin, stamp):
        return np.array([local[0], origin + reference.sample(max(0.0, stamp))[0] + local[1], local[2]])

    origin_grasp = point(grasp, lower_ref, y_lower, grasp_end)
    goal = point(insert, upper_ref, y_upper, transfer_end)
    for stamp in np.linspace(grasp_end, transfer_end, 5):
        fraction = 0.0 if transfer_end == grasp_end else (stamp - grasp_end) / (transfer_end - grasp_end)
        washer = point(grasp, lower_ref, y_lower, stamp)
        tcp = origin_grasp + fraction * (goal - origin_grasp)
        if float(np.linalg.norm(tcp - washer)) > float(length) + 1e-9:
            return False
    return True


def evaluate_start(start, phases, lower_windows, upper_windows, free_at, lower_ref, upper_ref, y_lower, y_upper, cable, poses):
    if start + 1e-12 < free_at:
        return _fail("grasp", "arm_occupied")
    mapped = _map(phases)
    cursor = float(start)
    plan = []
    for name in WORK:
        phase = mapped[name]
        end = cursor + phase["duration_s"]
        if _estop(lower_ref, end) or _estop(upper_ref, end):
            return _fail(name, "emergency_stop_abort")
        if name == "grasp" and not _covers(lower_windows, cursor, end):
            return _fail(name, "lower_window")
        if name not in {"grasp", "transfer"} and not _covers(upper_windows, cursor, end):
            return _fail(name, "upper_window")
        plan.append({
            "name": name,
            "label": phase["label"],
            "source": phase["source"],
            "start_s": cursor,
            "end_s": end,
        })
        cursor = end
    if cable not in (None, "") and poses is not None:
        if not _cable_ok(start, phases, lower_ref, upper_ref, y_lower, y_upper, cable, poses):
            return _fail("transfer", "cable_length")
    return {
        "ok": True,
        "phase": None,
        "reason": None,
        "retreat_s": cursor,
        "arm_free_s": cursor + mapped["reset"]["duration_s"],
        "plan": plan,
    }


def _fail(phase, reason):
    return {"ok": False, "phase": phase, "reason": reason, "retreat_s": None, "arm_free_s": None, "plan": []}


def _near_edge(span, intervals, step) -> bool:
    lo, hi = min(span), max(span)
    for start, end in intervals:
        if min(abs(lo - start), abs(lo - end), abs(hi - start), abs(hi - end)) <= step + 1e-9:
            return True
    return False


def _continuous(stamp, phases, envelope, lower_ref, upper_ref, y_lower, y_upper) -> bool:
    if envelope is None or envelope.get("duration_only"):
        return True
    mapped = _map(phases)
    grasp_end = stamp + mapped["grasp"]["duration_s"]
    retreat_end = stamp + work_duration(phases)
    align = mapped["grasp"]["duration_s"] + mapped["transfer"]["duration_s"]
    y_grasp = (
        position_of(lower_ref, y_lower, stamp),
        position_of(lower_ref, y_lower, grasp_end),
    )
    y_insert = (
        position_of(upper_ref, y_upper, stamp + align),
        position_of(upper_ref, y_upper, retreat_end),
    )
    step = float(envelope["sample_step_m"])
    if not _near_edge(y_grasp, envelope["grasp_intervals_m"], step) and not _near_edge(y_insert, envelope["insert_intervals_m"], step):
        return True
    limit = float(envelope.get("continuity_rad", 0.75))
    grasp_ok = range_is_continuous(envelope["samples"]["grasp"], *y_grasp, limit)
    insert_ok = all(
        range_is_continuous(samples, *y_insert, limit) for samples in envelope["samples"]["insert"]
    )
    return grasp_ok and insert_ok


def _grid(stop, step):
    count = int(math.floor(stop / step + 1e-9))
    values = [round(index * step, 10) for index in range(count + 1)]
    if not values or values[-1] < stop - 1e-9:
        values.append(round(stop, 10))
    return values


def _snap_down(value, resolution):
    units = value / resolution
    if abs(units - round(units)) < 1e-6:
        units = round(units)
    return round(math.floor(units + 1e-9) * resolution, 10)


def _snap_up(value, resolution):
    units = value / resolution
    if abs(units - round(units)) < 1e-6:
        units = round(units)
    return round(math.ceil(units - 1e-9) * resolution, 10)


def scan_starts(feasible, horizon, step, resolution):
    if step <= 0 or resolution <= 0 or resolution > step + 1e-12:
        raise ValueError("time_resolution_s must be positive and no larger than scan_step_s")
    grid = _grid(horizon, step)
    flags = [feasible(stamp) for stamp in grid]
    intervals = []
    index = 0
    while index < len(flags):
        if not flags[index]:
            index += 1
            continue
        end_index = index
        while end_index + 1 < len(flags) and flags[end_index + 1]:
            end_index += 1
        if index == 0:
            begin = grid[0] if feasible(grid[0]) else None
        else:
            left, right = grid[index - 1], grid[index]
            for _ in range(24):
                if right - left <= resolution:
                    break
                mid = (left + right) / 2
                if feasible(mid):
                    right = mid
                else:
                    left = mid
            begin = _snap_up(right, resolution)
            if not feasible(begin):
                begin = _snap_up(begin + resolution * 0.5, resolution)
        if end_index + 1 < len(grid):
            left, right = grid[end_index], grid[end_index + 1]
            for _ in range(24):
                if right - left <= resolution:
                    break
                mid = (left + right) / 2
                if feasible(mid):
                    left = mid
                else:
                    right = mid
            end = _snap_down(left, resolution)
            if not feasible(end):
                end = _snap_down(end - resolution * 0.5, resolution)
        else:
            end = _snap_down(grid[end_index], resolution)
        if begin is not None and end + 1e-9 >= begin and feasible(begin) and feasible(end):
            intervals.append([round(begin, 4), round(end, 4)])
        index = end_index + 1
    return intervals


def _binding(windows, now):
    if not windows:
        return None
    current = [window for window in windows if window["geometric_enter_s"] <= now <= window["leave_s"]]
    if current:
        return min(current, key=lambda window: window["leave_s"])
    upcoming = [window for window in windows if window["geometric_enter_s"] > now]
    if upcoming:
        return min(upcoming, key=lambda window: window["geometric_enter_s"])
    return windows[-1]


def _line_state(reference, y0, intervals, windows, now):
    y = _extrapolate(reference, y0, now) if now < 0 else position_of(reference, y0, now)
    window = _binding(windows, now)
    entered = remaining = transit = None
    bounded = False
    if window is not None:
        transit = window["zone_transit_s"]
        lo = window["interval_m"][0]
        if window["geometric_enter_s"] <= now <= window["leave_s"] and y + 1e-9 >= lo:
            entered = y - lo
            remaining = window["leave_s"] - now
            bounded = window["bounded_by_horizon"]
    return {
        "y_m": round(float(y), 6),
        "intervals_m": intervals,
        "windows": windows,
        "entered_m": None if entered is None else round(float(entered), 6),
        "remaining_transit_s": None if remaining is None else round(float(remaining), 6),
        "zone_transit_s": transit,
        "bounded_by_horizon": bool(bounded),
    }


def _track(lower_ref, upper_ref, y_lower, y_upper, horizon, step):
    count = int(math.floor(horizon / step + 1e-9)) + 1
    return [
        {
            "t_s": round(index * step, 6),
            "lower_y_m": round(position_of(lower_ref, y_lower, index * step), 6),
            "upper_y_m": round(position_of(upper_ref, y_upper, index * step), 6),
        }
        for index in range(count)
    ]


def _later_window(intervals, current, now, verdict) -> bool:
    if verdict == "window_missed":
        return any(item[0] > now + 1e-9 for item in intervals)
    if current is None:
        return len(intervals) > 1
    return any(item[0] > current[1] + 1e-9 for item in intervals)


def solve(request, phases, lower_intervals, upper_intervals, envelope=None, poses=None) -> dict:
    lower_ref = reference_from(request["lower_motion"])
    upper_ref = reference_from(request["upper_motion"])
    horizon = float(request["horizon_s"])
    now = float(request["now_s"])
    lower_windows = occupancy(lower_ref, request["lower_y0_m"], lower_intervals, horizon)
    upper_windows = occupancy(upper_ref, request["upper_y0_m"], upper_intervals, horizon)
    cable = request.get("cable_length_m")
    y_lower = request["lower_y0_m"]
    y_upper = request["upper_y0_m"]

    def feasible(stamp):
        result = evaluate_start(
            stamp, phases, lower_windows, upper_windows, request["free_at_s"],
            lower_ref, upper_ref, y_lower, y_upper, cable, poses,
        )
        if not result["ok"]:
            return False
        return _continuous(stamp, phases, envelope, lower_ref, upper_ref, y_lower, y_upper)

    intervals = scan_starts(feasible, horizon, float(request["scan_step_s"]), float(request["time_resolution_s"]))
    duration = work_duration(phases)
    current = next((item for item in intervals if item[0] - 1e-9 <= now <= item[1] + 1e-9), None)
    upcoming = next((item for item in intervals if item[0] > now + 1e-9), None)
    chosen = current or upcoming
    if current is not None and now + 1e-12 >= request["free_at_s"]:
        verdict = "can_start"
        plan_start = now
    elif chosen is not None:
        verdict = "wait_to_enter"
        plan_start = chosen[0]
    else:
        verdict = "window_missed"
        plan_start = None
    planned = evaluate_start(
        plan_start, phases, lower_windows, upper_windows, request["free_at_s"],
        lower_ref, upper_ref, y_lower, y_upper, cable, poses,
    ) if plan_start is not None else None
    probed = evaluate_start(
        max(now, request["free_at_s"]), phases, lower_windows, upper_windows, request["free_at_s"],
        lower_ref, upper_ref, y_lower, y_upper, cable, poses,
    )
    reason = None
    limiting = None
    if verdict == "window_missed":
        limiting = probed["phase"]
        reason = probed["reason"] or "no_interval"
        busy = request["free_at_s"]
        if busy > now + 1e-9 and reason != "emergency_stop_abort":
            request["free_at_s"] = now
            try:
                earlier = scan_starts(
                    feasible, horizon, float(request["scan_step_s"]), float(request["time_resolution_s"])
                )
            finally:
                request["free_at_s"] = busy
            if earlier:
                limiting = "grasp"
                reason = "arm_occupied"
        mapped = _map(phases)
        upper_duration = sum(mapped[name]["duration_s"] for name in ("sync_align", "insert", "release", "retreat"))
        if reason not in {"emergency_stop_abort", "arm_occupied"} and _holds(lower_windows, mapped["grasp"]["duration_s"]) and _holds(upper_windows, upper_duration):
            limiting = "transfer"
            reason = "transfer_misses_insert_window"
    elif verdict == "wait_to_enter" and now + 1e-12 < request["free_at_s"]:
        limiting = "grasp"
        reason = "arm_occupied"
    plan = []
    retreat_s = None
    arm_free = None
    if planned and planned["ok"]:
        plan = [
            dict(item, start_s=round(item["start_s"], 4), end_s=round(item["end_s"], 4))
            for item in planned["plan"]
        ]
        reset = _map(phases)["reset"]
        plan.append({
            "name": "reset",
            "label": reset["label"],
            "source": reset["source"],
            "start_s": round(planned["retreat_s"], 4),
            "end_s": round(planned["arm_free_s"], 4),
            "counts_as": "arm_occupancy",
        })
        retreat_s = round(planned["retreat_s"], 4)
        arm_free = round(planned["arm_free_s"], 4)
    lower_state = _line_state(lower_ref, y_lower, lower_intervals, lower_windows, now)
    upper_state = _line_state(upper_ref, y_upper, upper_intervals, upper_windows, now)
    if chosen is not None:
        margin = round(chosen[1] - max(now, chosen[0]), 4)
    elif lower_state["remaining_transit_s"] is not None:
        margin = round(lower_state["remaining_transit_s"] - duration, 4)
    else:
        margin = None
    aborted = reason == "emergency_stop_abort" and verdict == "window_missed"
    return {
        "verdict": verdict,
        "limiting_phase": limiting,
        "limiting_reason": reason,
        "limiting_label": None if reason is None else REASONS.get(reason, reason),
        "latest_start_s": None if chosen is None else chosen[1],
        "start_intervals_s": intervals,
        "start_margin_s": margin,
        "predicted_retreat_s": retreat_s,
        "arm_free_after_reset_s": arm_free,
        "work_duration_s": round(duration, 4),
        "productive_time_s": 0.0 if aborted or not plan else round(duration, 4),
        "later_window": _later_window(intervals, current, now, verdict),
        "plan": plan,
        "lower": lower_state,
        "upper": upper_state,
        "track": _track(lower_ref, upper_ref, y_lower, y_upper, horizon, float(request["time_resolution_s"])),
        "emergency_policy": "abort_push_and_retreat" if lower_ref.mode == "emergency_stop" or upper_ref.mode == "emergency_stop" else None,
    }
