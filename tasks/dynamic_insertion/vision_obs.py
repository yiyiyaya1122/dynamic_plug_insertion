"""Combine an encoder observation with a vision estimate. The policy stays unchanged."""

from __future__ import annotations

import numpy as np


def merge_vision_observation(observation: dict, estimate: dict, config: dict) -> dict:
    merged = dict(observation)
    merged["vision"] = estimate
    merged["socket_source"] = config.get("observation_source", "encoder")
    merged["alignment_from_vision"] = False
    if config.get("observation_source") != "vision":
        return merged
    socket = np.array(observation["socket_position_m"], dtype=float)
    velocity = np.array(observation["socket_velocity_m_s"], dtype=float)
    if estimate.get("valid"):
        if config["vision"]["position_axes"].get("y") == "camera":
            socket[1] = float(estimate["position_m"])
        if config["vision"]["velocity_axes"].get("y") == "camera":
            velocity = np.zeros(3)
            velocity[1] = float(estimate["velocity_m_s"])
        merged["alignment_from_vision"] = True
    else:
        if config["vision"]["position_axes"].get("y") == "camera":
            socket[1] = np.nan
        if config["vision"]["velocity_axes"].get("y") == "camera":
            velocity[1] = np.nan
    merged["target_valid"] = merged["alignment_from_vision"]
    merged["socket_position_m"] = socket
    merged["socket_velocity_m_s"] = velocity
    return merged
