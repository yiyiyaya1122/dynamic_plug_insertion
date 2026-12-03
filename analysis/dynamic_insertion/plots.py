"""Offline plots of one insertion record."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from interfaces.frames import normalize


def plot_run(arrays, config, path: Path, title: str):
    time = np.asarray(arrays["time_s"])
    conveyor = normalize(config["conveyor_axis_world"])
    insertion = normalize(config["insertion_axis_world"])
    tcp = np.asarray(arrays["tcp_position_m"])
    socket = np.asarray(arrays["socket_position_m"])
    error = (tcp - socket) @ conveyor
    force = np.asarray(arrays["wrench_world_at_force_sensor_n"])[:, :3]
    axial = force @ insertion
    lateral = np.linalg.norm(force - axial[:, None] * insertion, axis=1)
    figure, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(time, socket @ conveyor, label="socket truth")
    axes[0].plot(time, tcp @ conveyor, label="TCP truth")
    axes[0].set_ylabel("conveyor position (m)")
    axes[0].legend()
    axes[1].plot(time, error * 1e3)
    axes[1].set_ylabel("conveyor error (mm)")
    axes[2].plot(time, np.asarray(arrays["tip_depth_m"]) * 1e3, label="tip depth")
    axes[2].plot(time, axial, label="axial force (N)")
    axes[2].plot(time, lateral, label="lateral force (N)")
    axes[2].set_ylabel("depth (mm) / force (N)")
    axes[2].set_xlabel("time (s)")
    axes[2].legend()
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_comparison(runs: dict, path: Path):
    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for name, (arrays, config) in runs.items():
        time = np.asarray(arrays["time_s"])
        conveyor = normalize(config["conveyor_axis_world"])
        error = (np.asarray(arrays["tcp_position_m"]) - np.asarray(arrays["socket_position_m"])) @ conveyor
        velocity = (
            np.asarray(arrays["tcp_velocity_m_s"]) - np.asarray(arrays["socket_velocity_m_s"])
        ) @ conveyor
        axes[0].plot(time, error * 1e3, label=name)
        axes[1].plot(time, velocity, label=name)
    axes[0].set_ylabel("conveyor error (mm)")
    axes[1].set_ylabel("relative velocity (m/s)")
    axes[1].set_xlabel("time (s)")
    axes[0].legend()
    axes[1].legend()
    figure.suptitle("PID and velocity-feedforward PID")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
