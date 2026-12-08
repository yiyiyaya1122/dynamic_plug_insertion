"""Metrics recomputed from one saved run."""

from __future__ import annotations

import numpy as np

from interfaces.frames import normalize


def _rmse(values, mask) -> float:
    sample = np.asarray(values, dtype=float)[mask]
    return float(np.sqrt(np.mean(np.square(sample))))


def compute_metrics(arrays, config, outcome, reason) -> dict:
    time = np.asarray(arrays["time_s"], dtype=float)
    states = np.asarray(arrays["state"]).astype(str)
    start = float(config["metrics"]["tracking_start_s"])
    end = float(time[-1])
    leaving = np.isin(states, ["retreat", "failed"])
    if leaving.any():
        end = float(time[np.flatnonzero(leaving)[0]])
    settled = (time >= start) & (time <= end + 1e-12)
    if not settled.any():
        settled = np.ones(len(time), dtype=bool)
    whole = np.ones(len(time), dtype=bool)
    insertion = normalize(config["insertion_axis_world"])
    conveyor = normalize(config["conveyor_axis_world"])
    alignment = np.cross(insertion, conveyor)
    position_error = np.asarray(arrays["tcp_position_m"]) - np.asarray(arrays["socket_position_m"])
    velocity_error = np.asarray(arrays["tcp_velocity_m_s"]) - np.asarray(arrays["socket_velocity_m_s"])
    conveyor_error = position_error @ conveyor
    alignment_error = position_error @ alignment
    relative_velocity = velocity_error @ conveyor
    force = np.asarray(arrays["wrench_world_at_force_sensor_n"])[:, :3]
    axial = force @ insertion
    lateral = np.linalg.norm(force - axial[:, None] * insertion, axis=1)
    servo = np.asarray(arrays["conveyor_joint_command_m"]) - np.asarray(arrays["conveyor_joint_actual_m"])
    depth = np.asarray(arrays["effective_insertion_depth_m"])
    blade_depths = np.asarray(arrays.get("blade_tip_depths_m", []))
    seated = states == "hold"
    peak = int(np.argmax(depth))
    result = {
        "backend": config.get("backend", "mujoco"),
        "execution": config.get("execution", "mujoco_task"),
        "scene": config.get("scene", "insertion_bench"),
        "outcome": outcome,
        "reason": reason,
        "units": "m, s, m/s, N, rad",
        "frames": {
            "positions": "world; nominal mount makes world and robot base the same",
            "tracking_error": "truth TCP origin minus truth socket-mouth origin",
            "conveyor_axis_world": conveyor.tolist(),
            "insertion_axis_world": insertion.tolist(),
            "alignment_axis_world": alignment.tolist(),
            "force_on_plug": "contact force at the force_sensor point, world axes",
            "observation": config["observation_sources"],
        },
        "tracking_window_s": [float(time[settled][0]), float(time[settled][-1])],
        "force_window_s": [float(time[0]), float(time[-1])],
        "conveyor_position_rmse_m": _rmse(conveyor_error, settled),
        "conveyor_position_rmse_full_run_m": _rmse(conveyor_error, whole),
        "relative_velocity_rmse_m_s": _rmse(relative_velocity, settled),
        "alignment_position_rmse_m": _rmse(alignment_error, settled),
        "final_tip_depth_m": float(arrays["tip_depth_m"][-1]),
        "final_full_diameter_depth_m": float(arrays["full_diameter_depth_m"][-1]),
        "final_effective_insertion_depth_m": float(arrays["effective_insertion_depth_m"][-1]),
        "final_radial_error_m": float(arrays["radial_error_m"][-1]),
        "peak_compressive_axial_force_n": float(np.max(np.maximum(-axial, 0.0))),
        "peak_lateral_force_n": float(np.max(lateral)),
        "slide_servo_rmse_m": _rmse(servo, whole),
        "samples": int(len(time)),
        "peak_effective_insertion_depth_m": float(depth[peak]),
    }
    if blade_depths.size:
        reference = np.flatnonzero(seated)[-1] if seated.any() else peak
        contacts = np.linalg.norm(np.asarray(arrays["blade_contact_forces_n"]), axis=2)
        started = np.flatnonzero(np.max(contacts, axis=1) > 0.3)
        result.update(
            conveyor_profile=config["conveyor"]["mode"],
            phase_first_time_s={phase: float(time[np.flatnonzero(arrays["phase"] == phase)[0]])
                                for phase in dict.fromkeys(arrays["phase"])},
            blade_contact_peaks_n=np.max(contacts, axis=0).tolist(),
            first_contact_blades=(np.flatnonzero(contacts[started[0]] > 0.3)+1).tolist() if started.size else [],
            blade_depths_at_seating_m=blade_depths[reference].tolist() if seated.any() else None,
            final_blade_tip_depths_m=blade_depths[-1].tolist(),
            withdrawal_completed=bool(
                states[-1] == "done" or (
                    states[-1] == "failed" and "retreat" in states
                    and arrays["deepest_blade_m"][-1] <= -config["insertion"]["withdraw_clearance_m"]
                )
            ),
        )
    if "plug_released" in arrays:
        released = np.asarray(arrays["plug_released"], dtype=bool)
        plug_depths = np.asarray(arrays["plug_blade_tip_depths_m"])
        relative = np.asarray(arrays["plug_position_m"]) - np.asarray(arrays["socket_position_m"])
        retained = bool(released[-1])
        result.update(
            plug_released=retained,
            final_plug_blade_depths_m=plug_depths[-1].tolist(),
            release_time_s=float(time[np.flatnonzero(released)[0]]) if retained else None,
            plug_socket_drift_m=float(np.max(np.linalg.norm(relative[released]-relative[-1], axis=1))) if retained else None,
            arm_returned_to_start=bool(states[-1] == "done" and arrays["arm_reset"][-1]),
            final_arm_reset_error_rad=float(arrays["arm_reset_error_rad"][-1]),
        )
    if "online_observation_status" in arrays:
        status = np.asarray(arrays["online_observation_status"], dtype=str)
        transitions = np.flatnonzero(np.r_[True, status[1:] != status[:-1]])
        stops = np.flatnonzero(arrays["coordinated_stop_requested"])
        after_stop = np.asarray(arrays["command_linear_m_s"])[stops[0]:] @ insertion if stops.size else None
        result["safety"] = {
            "status_transitions": [{"time_s": float(time[index]), "status": status[index]} for index in transitions],
            "coordinated_stop_requested_at_s": float(time[stops[0]]) if stops.size else None,
            "positive_axial_command_after_coordinated_stop": bool(np.any(after_stop > 1e-10)) if stops.size else None,
            "peak_observed_force_n": float(np.max(np.linalg.norm(arrays["wrench_observed_world_n"][:, :3], axis=1))),
            "peak_observed_torque_nm": float(np.max(np.linalg.norm(arrays["wrench_observed_world_n"][:, 3:], axis=1))),
            "withdrawal_completed": result.get("withdrawal_completed"),
        }
        result["target_available_fraction"] = float(np.mean(arrays["online_target_valid"]))
    return result
