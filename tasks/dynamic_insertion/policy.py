"""Follow and insertion policy. Inputs are observations, not simulator objects."""

from __future__ import annotations

import numpy as np

from algorithms.control.admittance import axial_insert_speed, lateral_velocity
from algorithms.control.orientation import orientation_velocity
from algorithms.control.pid import AxisPID
from interfaces.frames import normalize, project_axes
from interfaces.messages import CartesianVelocityCommand


class InsertionPolicy:
    """PID or velocity-feedforward PID on the conveyor and alignment axes.

    Both controllers use the same admittance map. Plain PID ignores socket
    velocity even when that measurement is present.
    """

    def __init__(self, config: dict):
        period = float(config["control_period_s"])
        pid = config["pid"]
        self.conveyor_axis = normalize(config["conveyor_axis_world"])
        self.insertion_axis = normalize(config["insertion_axis_world"])
        self.alignment_axis = np.cross(self.insertion_axis, self.conveyor_axis)
        self.use_target_velocity = config["controller"] == "pid_velocity_feedforward"
        self.period = period
        self.limit = float(pid["output_limit_m_s"])
        self.conveyor = AxisPID(pid["kp"], pid["ki"], pid["kd"], self.limit, period)
        self.alignment = AxisPID(pid["kp"], pid["ki"], pid["kd"], self.limit, period)
        self.axial_gain = float(pid["kp"])
        self.admittance = config["admittance"]
        self.insertion = config["insertion"]
        self.orientation_kp = float(config["orientation_kp"])
        self.orientation_limit = float(config["orientation_limit_rad_s"])
        self.target_xyzw = np.asarray(config["tcp_quaternion_xyzw"], dtype=float)
        self.panel_x = float(config["panel_x_m"])
        self.mode = config["mode"]

    def reset(self):
        self.conveyor.reset()
        self.alignment.reset()

    def command(self, observation: dict, state: str) -> CartesianVelocityCommand:
        if not observation.get("target_valid", True) or not observation.get("wrench_valid", True):
            self.reset()
            linear = np.zeros(3)
            if state == "retreat" and observation.get("conveyor_stopped", False):
                linear = -float(self.insertion["retreat_speed_m_s"]) * self.insertion_axis
            return CartesianVelocityCommand(
                stamp_s=float(observation["stamp_s"]), valid_for_s=self.period, frame="world",
                linear_m_s=linear, angular_rad_s=np.zeros(3),
            )
        tcp = np.asarray(observation["tcp_position_m"], dtype=float)
        socket = np.asarray(observation["socket_position_m"], dtype=float)
        force = np.asarray(observation["wrench_world_n"], dtype=float)
        feedforward = 0.0
        if self.use_target_velocity:
            feedforward = float(np.dot(observation["socket_velocity_m_s"], self.conveyor_axis))
        conveyor_error = float(np.dot(socket - tcp, self.conveyor_axis))
        alignment_error = float(np.dot(socket - tcp, self.alignment_axis))
        lateral = self.conveyor.step(conveyor_error, feedforward) * self.conveyor_axis
        lateral += self.alignment.step(alignment_error) * self.alignment_axis
        _, lateral_force = project_axes(force, self.insertion_axis)
        lateral += lateral_velocity(
            lateral_force,
            self.admittance["lateral_gain_m_s_per_n"],
            self.admittance["output_limit_m_s"],
        )
        axial_force, _ = project_axes(force, self.insertion_axis)
        observed_depth = float(np.dot(tcp, self.insertion_axis) - self.panel_x)
        axial = self._axial(state, observed_depth, axial_force, lateral_force, observation)
        linear = lateral + axial * self.insertion_axis
        angular = orientation_velocity(
            observation["tcp_quaternion_xyzw"],
            self.target_xyzw,
            self.orientation_kp,
            self.orientation_limit,
        )
        return CartesianVelocityCommand(
            stamp_s=float(observation["stamp_s"]),
            valid_for_s=self.period,
            frame="world",
            linear_m_s=linear,
            angular_rad_s=angular,
        )

    def _axial(self, state, observed_depth, axial_force, lateral_force, observation) -> float:
        if state == "retreat":
            return -float(self.insertion["retreat_speed_m_s"])
        if state in {"hold", "success", "release"}:
            return float(np.clip(4.0 * (self.insertion["target_tip_depth_m"] - observed_depth), -0.008, 0.008))
        if self.mode == "follow_only" or state == "sync":
            return float(np.clip(self.axial_gain * observation["axial_hold_error_m"], -self.limit, self.limit))
        nominal = float(
            self.insertion["approach_speed_m_s"] if state == "approach" else self.insertion["insert_speed_m_s"]
        )
        if np.linalg.norm(lateral_force) > float(self.admittance["lateral_force_slowdown_n"]):
            nominal *= float(self.admittance["slowdown_scale"])
        if state == "insert" or abs(axial_force) >= float(self.admittance["contact_on_n"]):
            return axial_insert_speed(
                nominal,
                axial_force,
                self.admittance["desired_contact_force_n"],
                self.admittance["axial_gain_m_s_per_n"],
                self.admittance["output_limit_m_s"],
            )
        return nominal
