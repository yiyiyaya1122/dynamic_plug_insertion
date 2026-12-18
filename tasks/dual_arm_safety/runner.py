"""Run two shuttles, stopped probe testing and selection of a free overhead outlet."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from tasks.dual_arm_safety.audit import TrajectoryAudit
from tasks.dual_arm_safety.plant import SafetyLinePlant
from tasks.dual_arm_safety.scene import INSERTION_AXIS, TCP_ROTATION, R1_INSERT, R1_TIP, PICK_ROTATION

DEPTH_M = .011
SHUTTLE_STANDOFF_M = .052


class TaskFailure(RuntimeError):
    """The operation stopped at a measured gate."""


def smooth(s):
    return s * s * (3 - 2 * s)


class SafetyLineTask:
    def __init__(self, config, cycles, *, test_result="pass", on_frame=None, audit=False):
        self.config = config
        self.plant = SafetyLinePlant(config, cycles)
        self.cycles = cycles
        self.test_result = test_result
        self.on_frame = on_frame
        self.control_dt = float(config["control_period_s"])
        self.step_dt = float(config["physics_period_s"])
        self.physics_per_tick = round(self.control_dt / self.step_dt)
        if self.physics_per_tick < 1 or not math.isclose(self.control_dt, self.physics_per_tick * self.step_dt):
            raise ValueError("The control period must be a positive multiple of the physics period")
        self.target = {
            "r1": np.array([.383, config["load_y_m"], .995]),
            "r2": np.array([.34, config["test_y_m"], .88]),
        }
        self.orientations = dict.fromkeys(self.target, TCP_ROTATION)
        self.plant.initialize(self.target)
        # Keep the parked wrist clear of the shuttles during transport.
        self.idle = {
            "r1": np.array([.383, config["load_y_m"], .995]),
            "r2": self.target["r2"].copy(),
        }
        self.audit = TrajectoryAudit(self.plant) if audit else None
        self.axis_goal = {name: self.plant.axis_state(name)[0] for name in self.plant.axes}
        self.belt_departure = None
        self.belt_speed = 0.
        self.events = []
        self.rows = []
        self.completed = 0
        self.current_cycle = 0
        self.stage = "initializing"
        self.ticks = 0
        self.max_transfer_error_m = 0.
        self.probe_peak_n = 0.
        self.max_cord_error = 0.

    @property
    def time(self):
        return float(self.plant.data.time)

    def event(self, stage, **details):
        self.stage = stage
        event = {"time_s": round(self.time, 6), "cycle": self.current_cycle + 1, "stage": stage, **details}
        self.events.append(event)

    def advance(self, duration, motion=None, monitor=None):
        ticks = math.ceil(duration / self.control_dt - 1e-10)
        plant = self.plant
        for tick in range(ticks):
            axes = motion((tick + 1) * self.control_dt) if motion is not None else {}
            master = f"washer_{self.current_cycle}"
            if master in axes:
                y, self.belt_speed = axes.pop(master)
                plant.belt_travel_m += y - plant.washer_reference(self.current_cycle)
            elif self.belt_departure is not None:
                started, phase_at_start = self.belt_departure
                elapsed = self.time + self.control_dt - started
                ramp = .45
                running_time = max(0., elapsed - ramp)
                u = min(elapsed / ramp, 1.)
                speed = self.config["upper_speed_m_s"]
                self.belt_speed = speed * u
                plant.belt_travel_m = phase_at_start + speed * (running_time + ramp * u*u / 2)
            else:
                self.belt_speed = 0.
            for i in range(self.cycles):
                name = f"washer_{i}"
                axes[name] = plant.washer_reference(i), self.belt_speed
            for name, (y, speed) in axes.items():
                self.axis_goal[name] = y
            for name, y in self.axis_goal.items():
                plant.drive(name, *axes.get(name, (y, 0.)))
            plant.update_upper()
            plant.update_background()
            for name, arm in plant.arms.items():
                arm.track(self.target[name], self.orientations[name], self.control_dt)
            if self.audit is None:
                plant.mujoco.mj_step(plant.model, plant.data, nstep=self.physics_per_tick)
            else:
                for _ in range(self.physics_per_tick):
                    plant.mujoco.mj_step(plant.model, plant.data)
                    self.audit.observe(self.stage, self.current_cycle)
            self.ticks += 1
            if monitor is not None:
                monitor()
            if self.ticks % 4 == 0:
                self.sample()

    def sample(self):
        plant = self.plant
        plant.update_visuals()
        nominal = self.config["pickup"]["cord_length_m"]
        errors = [abs(length - nominal) for length in plant.cord_lengths if length > 0]
        self.max_cord_error = max([self.max_cord_error, *errors])
        point, quat = plant._plug_pose(plant.owners[self.current_cycle])
        row = {
            "plug_tip_m": point.tolist(), "plug_quat_wxyz": quat.tolist(),
            "cord_lengths_m": plant.cord_lengths.tolist(),
            "time_s": round(self.time, 6), "cycle": self.current_cycle + 1, "stage": self.stage,
            "r1_tcp_m": plant.arms["r1"].position.tolist(),
            "r2_tcp_m": plant.arms["r2"].position.tolist(),
            "shuttle_y_m": [plant.axis_state(f"shuttle_{i}")[0] for i in range(2)],
            "washer_y_m": [plant.axis_state(f"washer_{i}")[0] for i in range(self.cycles)],
            "plug_ownership": [list(owner) for owner in plant.owners],
            "upper_selection": plant.selected_upper,
            "line_travel_m": plant.belt_travel_m, "line_speed_m_s": self.belt_speed,
            "upper_socket_0_y_m": float(plant.upper_position(0)[1]),
            "upper_socket_0_s_m": float(plant.upper_distance(0)),
        }
        self.rows.append(row)
        if self.stage != "stopped" and self.max_cord_error > .001:
            raise TaskFailure(f"Cord routing outside length budget by {self.max_cord_error:.4f} m")
        if self.audit is not None:
            self.audit.attachments.observe(self.stage)
        if self.on_frame is not None:
            self.on_frame(self)

    def move(self, arm, destination, duration, settle=.28, *, track_frame=False, rotation=None):
        origin = self.target[arm].copy()
        start_rotation = self.orientations[arm]
        if rotation is not None:
            delta = (rotation * start_rotation.inv()).as_rotvec()
        reference = destination() if track_frame else None

        def move_target(elapsed):
            endpoint = destination() if callable(destination) else destination
            fraction = smooth(min(elapsed / duration, 1.))
            if track_frame:
                origin_now = origin + (endpoint - reference)
            else:
                origin_now = origin
            if rotation is not None:
                self.orientations[arm] = Rotation.from_rotvec(fraction * delta) * start_rotation
            self.target[arm] = origin_now + fraction * (endpoint - origin_now)
            return {}

        self.advance(duration + settle, move_target)

    def move_slide(self, name, start, stop, duration):
        def motion(elapsed):
            s = min(elapsed / duration, 1.)
            return {name: (start + (stop - start) * smooth(s), (stop - start) * 6 * s * (1 - s) / duration)}

        self.advance(duration + .33, motion)

    def assert_point(self, arm, target, label, limit=.006):
        error = float(np.linalg.norm(self.plant.arms[arm].position - target))
        if error > limit:
            raise TaskFailure(f"{label}: TCP error {error:.4f} m")
        return error

    def assert_seated(self, arm, mouth, label):
        point, attitude = self.plant.held_pose(arm)
        delta = point - mouth
        depth = float(delta @ INSERTION_AXIS)
        radial = float(np.linalg.norm(delta - depth * INSERTION_AXIS))
        tilt = float((TCP_ROTATION * attitude.inv()).magnitude())
        if not (.007 <= depth <= .014 and radial <= .003 and tilt <= .055):
            raise TaskFailure(f"{label}: depth={depth:.4f} m, radial={radial:.4f} m, tilt={tilt:.4f} rad")
        return {"depth_m": depth, "radial_m": radial, "tilt_rad": tilt}

    def assert_stopped(self, washer, shuttle):
        expected = self.config["test_y_m"]
        values = [self.plant.axis_state(name) for name in (washer, shuttle)]
        if self.belt_speed or any(abs(y - expected) > .005 or abs(speed) > .002 for y, speed in values):
            raise TaskFailure(f"R2 station was not reached and stopped: {values}")

    def transfer(self, washer, active, empty):
        load_y, test_y = self.config["load_y_m"], self.config["test_y_m"]
        duration = self.config["transfer_time_s"]
        distance = test_y - load_y
        tracking = []

        def move_axes(elapsed):
            fraction = min(elapsed / duration, 1.)
            delta = distance * smooth(fraction)
            speed = distance * 6 * fraction * (1 - fraction) / duration
            return {washer: (load_y + delta, speed), active: (load_y + delta, speed),
                    empty: (test_y - delta, -speed)}

        def record():
            tracking.append(abs(self.plant.axis_state(washer)[0] - self.plant.axis_state(active)[0]))

        self.advance(duration + .40, move_axes, record)
        peak = max(tracking)
        self.max_transfer_error_m = max(self.max_transfer_error_m, peak)
        if peak > .012:
            raise TaskFailure(f"Test shuttle and washer lost synchronization: peak {peak:.4f} m")
        self.assert_stopped(washer, active)
        if abs(self.plant.axis_state(empty)[0] - load_y) > .005:
            raise TaskFailure("The empty shuttle did not return to R1")
        return peak

    def detect(self, index, active_axis):
        self.assert_stopped(f"washer_{index}", active_axis)
        plant = self.plant
        probe_at = plant.probe_target(index)
        safe = probe_at - [.075, 0, 0]
        bypass = np.array([.196, probe_at[1] + .033, .795])
        self.move("r2", bypass, 1.08)
        self.move("r2", safe, 1.05)
        plant.probe(True)
        self.move("r2", probe_at, .58, .20)

        continuous = peak_time = 0.
        def observe():
            nonlocal continuous, peak_time
            self.assert_stopped(f"washer_{index}", active_axis)
            force = plant.probe_force(index)
            self.probe_peak_n = max(self.probe_peak_n, force)
            continuous = continuous + self.control_dt if force > .05 else 0.
            peak_time = max(peak_time, continuous)

        self.advance(self.config["probe_hold_s"] + .12, monitor=observe)
        self.move("r2", safe, .42, .12)
        plant.probe(False)
        self.move("r2", bypass, 1.25)
        if peak_time + 1e-8 < self.config["probe_hold_s"]:
            raise TaskFailure(f"Probe did not maintain contact: {peak_time:.3f} s")
        return peak_time

    def r1_grip(self, opened):
        def actuate(elapsed):
            fraction = smooth(min(1., elapsed / .24))
            self.plant.arms["r1"].jaw_open(fraction if opened else 1. - fraction)
            return {}

        self.advance(.24, actuate)

    def load_plug(self, index, active_index):
        plant = self.plant
        pickup = self.config["pickup"]
        tip = plant.parked_plug(index)
        grasp = tip - TCP_ROTATION.apply(R1_TIP)
        above = grasp + [0., 0., pickup["lift_m"]]
        self.event("r1_observe", source="simulation_pose", tip_m=tip.tolist())
        self.move("r1", above - [.125, 0, 0], 1.18)
        self.event("r1_pregrasp")
        self.move("r1", above, .88)
        self.event("r1_pick")
        self.move("r1", grasp, .65, .4)
        self.event("r1_grip")
        self.r1_grip(False)
        point, attitude = plant.held_pose("r1")
        error = float(np.linalg.norm(point - tip))
        angle = float((attitude * PICK_ROTATION.inv()).magnitude())
        if error > .002 or angle > .025:
            raise TaskFailure(f"R1 shell alignment: {error:.4f} m, {angle:.4f} rad")
        plant.owners[index] = ("r1", index)
        self.event("r1_lift", pick_error_m=error, pick_angle_rad=angle)
        self.move("r1", above, .65)
        self.assert_point("r1", above, "R1 lift")
        self.event("r1_clear_rim")
        outside = above - [pickup["pullback_m"], 0., 0.]
        self.move("r1", outside, 1.25)
        self.assert_point("r1", outside, "R1 rim clearance")
        self.event("r1_reorient")
        mouth = plant.shuttle_position(active_index)
        approach = mouth - SHUTTLE_STANDOFF_M * INSERTION_AXIS - R1_INSERT.apply(R1_TIP)
        turn = approach + [0, 0, .105]
        pivot = np.array([.224, self.config["load_y_m"], .790])
        self.move("r1", pivot, 2.65, .40, rotation=R1_INSERT)
        self.move("r1", turn, .58)
        self.assert_point("r1", turn, "R1 turn")
        angle = float((plant.held_pose("r1")[1] * TCP_ROTATION.inv()).magnitude())
        if angle > .025:
            raise TaskFailure(f"R1 plug did not turn to the socket: {angle:.4f} rad")
        self.event("r1_align", angle_error_rad=angle)
        self.move("r1", approach, .85)
        self.event("r1_insert_test_socket")
        self.move("r1", mouth + DEPTH_M * INSERTION_AXIS - R1_INSERT.apply(R1_TIP), .96, .42)
        seated = self.assert_seated("r1", plant.shuttle_position(active_index), "R1 test socket")
        plant.owners[index] = ("shuttle", active_index)
        self.event("test_socket_seated", **seated)
        self.r1_grip(True)
        self.event("r1_release_clear")
        self.move("r1", turn + [(DEPTH_M+SHUTTLE_STANDOFF_M), 0., 0.], .87)
        self.move("r1", turn, .65)
        self.move("r1", pivot, .58)
        self.move("r1", self.idle["r1"], 2.65, .45, rotation=TCP_ROTATION)

    def cycle(self, index):
        self.current_cycle = index
        plant = self.plant
        washer = f"washer_{index}"
        active_index, empty_index = index % 2, (index + 1) % 2
        active, empty = f"shuttle_{active_index}", f"shuttle_{empty_index}"
        load_y = self.config["load_y_m"]
        plant.model.geom_rgba[plant.tester_lamp] = [.12, .30, .29, 1]
        self.event("washer_arrives_r1", test_socket=active_index + 1)
        self.move_slide(washer, self.axis_goal[washer], load_y, 1.65 if index else 1.15)
        self.load_plug(index, active_index)

        self.event("synchronized_transfer", outbound_socket=active_index + 1, returning_socket=empty_index + 1)
        transfer_error = self.transfer(washer, active, empty)
        self.event("r2_stopped_probe_test", transfer_peak_error_m=transfer_error)
        contact_s = self.detect(index, active)
        if self.test_result == "fail":
            plant.model.geom_rgba[plant.tester_lamp] = [.9, .18, .11, 1]
            self.event("electrical_test_failed", probe_contact_s=contact_s)
            self.advance(.5)
            raise TaskFailure("Simulated electrical test did not pass")
        plant.model.geom_rgba[plant.tester_lamp] = [.19, .74, .41, 1]
        self.event("electrical_test_passed", probe_contact_s=contact_s)
        mouth = plant.shuttle_position(active_index)
        approach = mouth - SHUTTLE_STANDOFF_M * INSERTION_AXIS
        seated_target = mouth + DEPTH_M * INSERTION_AXIS
        self.move("r2", approach, 1.18, .38)
        self.move("r2", seated_target, 1.04, .44)
        grab_error = self.assert_point("r2", seated_target, "R2 take plug")
        plant.arms["r2"].jaw_open(False)
        plant.owners[index] = ("r2", index)
        self.event("r2_unplug_test_socket", pick_error_m=grab_error)
        self.move("r2", approach, 1.22, .42)
        overhead_ready = np.array([.35, self.config["test_y_m"] - .10, .99])
        self.move("r2", overhead_ready, 1.40, .48)
        self.assert_point("r2", overhead_ready, "R2 ready for overhead tracking")
        upper = plant.select_free_upper(3.1)
        if upper is None:
            raise TaskFailure("No free overhead socket in the R2 window at the stopped line phase")
        plant.selected_upper = upper
        self.belt_departure = self.time, plant.belt_travel_m
        self.event("r2_track_selected_socket", overhead_socket=upper + 1)
        self.move("r2", lambda: plant.upper_position(upper) - [.09, 0, 0], 1.15, .30, track_frame=True)
        self.move("r2", lambda: plant.upper_position(upper) + [DEPTH_M, 0, 0], 1.04, .41, track_frame=True)
        seated = self.assert_seated("r2", plant.upper_position(upper), "R2 overhead socket")
        plant.occupied.add(upper)
        plant.owners[index] = ("upper", upper)
        plant.arms["r2"].jaw_open(True)
        self.event("overhead_socket_seated", overhead_socket=upper + 1, **seated)
        self.move("r2", lambda: plant.upper_position(upper) - [.10, 0, 0], .58, .15, track_frame=True)
        self.move("r2", self.idle["r2"], .81, .10)
        self.belt_departure = None
        y = plant.washer_reference(index)
        speed = self.config["upper_speed_m_s"]
        brake_s = .42

        def brake(elapsed):
            t = min(elapsed, brake_s)
            return {washer: (y + speed * (t - t*t / (2 * brake_s)), speed * (1 - t / brake_s))}

        self.advance(brake_s + .30, brake)
        self.completed += 1
        self.event("cycle_complete", next_socket=empty_index + 1)
        self.advance(.30)

    def run(self):
        error = None
        try:
            if self.audit is not None:
                self.audit.observe(self.stage, self.current_cycle)
            self.sample()
            for index in range(self.cycles):
                self.cycle(index)
        except TaskFailure as failure:
            self.plant.probe(False)
            error = str(failure)
            self.event("stopped", reason=error)
            self.sample()
        return {
            "status": "success" if error is None else "stopped",
            "requested_cycles": self.cycles, "completed_cycles": self.completed,
            "reason": error, "elapsed_s": round(self.time, 6),
            "peak_transfer_error_m": self.max_transfer_error_m,
            "peak_probe_force_n": self.probe_peak_n,
            "test_shuttles": [event["test_socket"] for event in self.events if event["stage"] == "washer_arrives_r1"],
            "overhead_sockets": [event["overhead_socket"] for event in self.events if event["stage"] == "overhead_socket_seated"],
            "robot_models": {name: arm.robot_id for name, arm in self.plant.arms.items()},
            "probe_model": "physical MuJoCo probe-to-metal contact plus configured electrical verdict",
            "connector_model": "kinematic grasp/retention with measured TCP depth, radial and angle checks",
            "cable_model": "fixed-length geometric S and side-channel slack, no force dynamics",
            "peak_cord_length_error_m": float(self.max_cord_error),
        }
