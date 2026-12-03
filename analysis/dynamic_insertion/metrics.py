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
    return {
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
    }
