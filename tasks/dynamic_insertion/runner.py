"""Headless dynamic-insertion trials."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from analysis.dynamic_insertion.metrics import compute_metrics
from analysis.dynamic_insertion.plots import plot_comparison, plot_run
from interfaces.frames import normalize, project_axes, rotate_wrench, transport_wrench
from interfaces.messages import CartesianVelocityCommand
from recording.provenance import file_sha256, repository_version
from recording.store import write_json, write_streams
from rwa.model import pose
from rwa.registry import load_robot
from simulation.conveyor.trajectory import ConveyorReference, servo_velocity
from simulation.mujoco.plant import InsertionPlant
from simulation.scheduling.sensors import PeriodicTrigger
from simulation.sensors.insertion import InsertionSensorSampler
from tasks.dynamic_insertion.config import ROOT, load_scenario
from tasks.dynamic_insertion.criteria import full_diameter_depth
from tasks.dynamic_insertion.evaluator import GroundTruthEvaluator
from tasks.dynamic_insertion.policy import InsertionPolicy
from tasks.dynamic_insertion.state_machine import InsertionObservation, InsertionStateMachine

STATE_ORDER = ("sync", "approach", "insert", "hold", "success", "release", "retreat", "reset", "done", "failed")


def _tilt(rotation, axis) -> float:
    pin_axis = np.asarray(rotation, dtype=float)[:, 2]
    cosine = float(np.clip(np.dot(pin_axis, axis), -1.0, 1.0))
    return float(np.arccos(cosine))


def _row(time_s, state, truth, observation, command, command_source, control_updated, fsm_updated, joint_command, joint_velocity,
         conveyor_velocity, config, insertion_axis, progress, emergency_active, conveyor_stopped, arm_reset, joint_targets, judge):
    tcp = truth["tcp_position_m"]
    mouth = truth["socket_position_m"]
    delta = tcp - mouth
    tip_depth = float(np.dot(delta, insertion_axis))
    radial = float(np.linalg.norm(delta - tip_depth * insertion_axis))
    tilt = _tilt(truth["tcp_rotation"], insertion_axis)
    force, torque = truth["wrench_world_n"]
    axial_force, _ = project_axes(force, insertion_axis)
    observed_force = np.asarray(observation.get("wrench_world_n", np.zeros(3)), dtype=float)
    observed_axial, _ = project_axes(observed_force, insertion_axis)
    observed_delta = np.asarray(observation["tcp_position_m"]) - np.asarray(observation["socket_position_m"])
    observed_depth = float(np.dot(observed_delta, insertion_axis))
    observed_lateral = float(np.linalg.norm(observed_delta - observed_depth * insertion_axis))
    sensor_force, sensor_torque = rotate_wrench(force, torque, truth["sensor_rotation"])
    tcp_force, tcp_torque = transport_wrench(force, torque, tcp - truth["sensor_position_m"])
    depths, deepest, blades_fit = progress
    plug_depths, plug_fits = depths, blades_fit
    plug_radial, plug_tilt = radial, tilt
    if truth["plug_released"]:
        plug_depths, _, plug_fits = _blade_progress(
            truth["plug_position_m"], truth["plug_rotation"], truth["socket_position_m"], config,
        )
        plug_delta = truth["plug_position_m"] - mouth
        plug_radial = float(np.linalg.norm(plug_delta - np.dot(plug_delta, insertion_axis) * insertion_axis))
        plug_tilt = _tilt(truth["plug_rotation"], insertion_axis)
    tip_depth = float(np.min(depths))
    effective = max(0.0, full_diameter_depth(tip_depth, radial, config)) if blades_fit else 0.0
    linear = np.zeros(3) if command is None else command.linear_m_s
    angular = np.zeros(3) if command is None else command.angular_rad_s
    return {
        "time_s": time_s,
        "state": state,
        "phase": stage_name(state),
        "online_observation_status": judge.decision_status,
        "online_target_valid": observation["target_valid"],
        "robot_state_capture_s": observation["robot_state_capture_s"],
        "encoder_capture_s": observation["encoder_capture_s"],
        "force_capture_s": observation.get("force_capture_s", -1.0),
        "force_available_s": observation.get("force_available_s", -1.0),
        "wrench_valid": observation["wrench_valid"],
        "wrench_saturated": observation.get("wrench_saturated", False),
        "control_updated": control_updated,
        "state_machine_updated": fsm_updated,
        "command_source": command_source,
        "command_issued_s": command.stamp_s if command is not None else -1.0,
        "command_executed_s": time_s if command is not None else -1.0,
        "online_seating_verified": judge.seat_verified,
        "coordinated_stop_requested": judge.coordinated_stop_requested,
        "conveyor_emergency_active": emergency_active,
        "conveyor_stopped": conveyor_stopped,
        "blade_tip_depths_m": depths.tolist(),
        "plug_blade_tip_depths_m": plug_depths.tolist(),
        "plug_blades_fit": plug_fits,
        "plug_radial_error_m": plug_radial,
        "plug_tilt_rad": plug_tilt,
        "plug_position_m": truth["plug_position_m"].tolist(),
        "plug_released": truth["plug_released"],
        "gripper_opening": truth["gripper_opening"],
        "arm_reset": arm_reset,
        "arm_reset_error_rad": truth["reset_error_rad"],
        "arm_joint_targets_rad": joint_targets.tolist(),
        "blades_fit": blades_fit,
        "deepest_blade_m": deepest,
        "blade_contact_forces_n": truth["blade_contact_forces_n"].tolist(),
        "tcp_position_m": tcp.tolist(),
        "tcp_velocity_m_s": truth["tcp_velocity_m_s"].tolist(),
        "tcp_position_observed_m": np.asarray(observation["tcp_position_m"]).tolist(),
        "socket_position_m": mouth.tolist(),
        "socket_velocity_m_s": truth["socket_velocity_m_s"].tolist(),
        "socket_position_observed_m": np.asarray(observation["socket_position_m"]).tolist(),
        "socket_velocity_observed_m_s": np.asarray(observation["socket_velocity_m_s"]).tolist(),
        "wrench_world_at_force_sensor_n": np.concatenate([force, torque]).tolist(),
        "wrench_world_at_tcp_n": np.concatenate([tcp_force, tcp_torque]).tolist(),
        "wrench_sensor_frame_n": np.concatenate([sensor_force, sensor_torque]).tolist(),
        "wrench_observed_world_n": np.r_[observed_force, observation.get("torque_world_nm", np.zeros(3))].tolist(),
        "wrench_raw_sensor": np.asarray(observation.get("wrench_raw_sensor", np.zeros(6))).tolist(),
        "wrench_compensated_sensor": np.asarray(observation.get("wrench_compensated_sensor", np.zeros(6))).tolist(),
        "wrench_filtered_sensor": np.asarray(observation.get("wrench_filtered_sensor", np.zeros(6))).tolist(),
        "wrench_filtered_world_at_tcp": np.asarray(observation.get("wrench_filtered_world_at_tcp", np.zeros(6))).tolist(),
        "site_sensor_raw": truth["site_sensor_raw"].tolist(),
        "command_linear_m_s": np.asarray(linear, dtype=float).tolist(),
        "command_angular_rad_s": np.asarray(angular, dtype=float).tolist(),
        "conveyor_joint_command_m": joint_command,
        "conveyor_velocity_command_m_s": joint_velocity,
        "conveyor_actuator_command_m_s": conveyor_velocity,
        "conveyor_joint_actual_m": truth["slide_position_m"],
        "conveyor_joint_velocity_actual_m_s": truth["slide_velocity_m_s"],
        "tip_depth_m": tip_depth,
        "full_diameter_depth_m": tip_depth - float(config["nose_radius_m"]),
        "effective_insertion_depth_m": effective,
        "radial_error_m": radial,
        "tilt_rad": tilt,
        "compressive_axial_force_n": max(0.0, -axial_force),
        "observed_lateral_m": observed_lateral,
        "observed_tip_depth_m": observed_depth,
        "observed_compressive_n": max(0.0, -observed_axial),
        "arm_q_rad": np.asarray(truth["arm_q_rad"], dtype=float).tolist(),
        "vision_velocity_m_s": float((observation.get("vision") or {}).get("velocity_m_s") or 0.0),
        "vision_position_m": float((observation.get("vision") or {}).get("position_m") or 0.0),
        "vision_valid": 1.0 if (observation.get("vision") or {}).get("valid") else 0.0,
        "vision_age_s": float((observation.get("vision") or {}).get("age_s") or 0.0),
        "vision_latency_s": float((observation.get("vision") or {}).get("latency_s") or 0.0),
        "vision_feature_reason": str((observation.get("vision") or {}).get("feature_reason") or ""),
        "vision_reason": str((observation.get("vision") or {}).get("reason") or ""),
        "vision_capture_time_s": float((observation.get("vision") or {}).get("capture_time_s") or 0.0),
        "vision_available_time_s": _vision_time(observation, "available_time_s"),
        "vision_last_delivered_capture_time_s": _vision_time(observation, "last_delivered_capture_time_s"),
        "vision_last_valid_measurement_time_s": _vision_time(observation, "last_valid_measurement_time_s"),
        "vision_state_time_s": _vision_time(observation, "state_time_s"),
    }


def _vision_time(observation, key):
    value = (observation.get("vision") or {}).get(key)
    return float(value) if value is not None else -1.0


def run_trial(config: dict, output_dir: Path, on_frame=None, frame_period_s: float = 0.05) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    insertion_axis = normalize(config["insertion_axis_world"])
    robot, _ = load_robot("flexiv_rizon4")
    mount = np.asarray(config["mount_xyz_m"], dtype=float)
    initial_error = np.asarray(config["initial_tcp_error_m"], dtype=float)
    world_target = np.array(
        [
            config["panel_x_m"] - float(config["tcp_standoff_m"]),
            config["start_y_m"],
            config["panel_z_m"],
        ],
        dtype=float,
    ) + initial_error
    solution = robot.inverse_kinematics(pose(world_target - mount, config["tcp_quaternion_xyzw"]), max_nfev=500)
    if solution["status"] != "pose_found":
        raise RuntimeError(f"No insertion IK solution: {solution}")
    plant = InsertionPlant(config)
    plant.reset(solution["q"])
    line_view = None
    if config.get("show_line"):
        from simulation.mujoco.line_scene import bind_line_view, update_task_cord, update_task_line

        line_view = bind_line_view(plant.model, plant.mujoco)
    vision_loop = None
    if config.get("observation_source") in {"vision", "vision_shadow"}:
        from tasks.dynamic_insertion.vision_loop import VisionLoop

        vision_loop = VisionLoop(plant, config)
        if config["vision"].get("rwa_overlay"):
            from tasks.dynamic_insertion.rwa_overlay import station_reachability

            reachability = station_reachability(robot, config, solution["q"])
            write_json(output_dir / "rwa_overlay.json", reachability)
            vision_loop.monitor.set_reachability(reachability)
    policy = InsertionPolicy(config)
    reference = ConveyorReference(**config["conveyor"])
    judge = InsertionStateMachine(config)
    axial_reference = float(np.dot(world_target, insertion_axis))
    sampler = InsertionSensorSampler(config, axial_reference, insertion_axis, plant)
    control_period = float(config["control_period_s"])
    control_clock = PeriodicTrigger(control_period)
    fsm_clock = PeriodicTrigger(config["timing"]["state_machine_period_s"])
    command_delay = config["timing"]["command_delay_s"]
    command_queue = deque()
    active_command = None
    dt = float(config["physics_period_s"])
    steps = int(round(float(config["duration_s"]) / dt))
    truth = plant.truth()
    if line_view is not None:
        phase, speed = config["line"]["washer_phase_m"], config["line"]["washer_speed_m_s"]
        update_task_line(line_view, plant.data, truth["socket_position_m"], 0.0, phase, speed)
        update_task_cord(plant.model, plant.data, 0.0, phase, speed,
                         truth["plug_position_m"], truth["plug_rotation"], plant.mujoco)
        plant.mujoco.mj_kinematics(plant.model, plant.data)
    flange_tcp = truth["flange_position_m"] + truth["flange_rotation"] @ np.array([0.0, 0.0, config["tool_z_m"]])
    if not np.allclose(flange_tcp, truth["tcp_position_m"], atol=1e-8):
        raise RuntimeError("Flange to TCP offset was not applied exactly once")
    if not np.allclose(truth["tcp_position_m"], robot.forward_kinematics(solution["q"])[:3, 3] + mount, atol=1e-6):
        raise RuntimeError("MuJoCo TCP does not match RWA FK plus the station mount")
    rows = []
    transitions = []
    previous = None
    for step in range(steps + 1):
        time_s = step * dt
        observation = sampler.poll(truth, time_s)
        if vision_loop is not None:
            from tasks.dynamic_insertion.vision_obs import merge_vision_observation

            if vision_loop.monitor is not None:
                vision_loop.monitor.line_speed_m_s = truth["slide_velocity_m_s"]
            observation = merge_vision_observation(observation, vision_loop.poll(observation, time_s), config)
        emergency_active = reference.emergency_active(time_s)
        online = _online_observation(observation, config, insertion_axis, emergency_active)
        fsm_updated = (
            fsm_clock.due(time_s) or emergency_active or not online.target_valid
            or not online.wrench_valid or online.limit_violation is not None
        )
        state = judge.update(online) if fsm_updated else judge.state
        state_changed = state != previous
        if state_changed:
            command_queue.clear()
            active_command = None
            transitions.append(
                {"time_s": time_s, "from": previous, "to": state, "reason": judge.last_reason}
            )
            if state == "retreat" and previous == "release":
                if judge.outcome == "success":
                    plant.open_gripper(1.0)
                    plant.retain_plug_in_socket()
                else:
                    plant.open_gripper(0.0)
                truth = plant.truth()
            if vision_loop is not None and vision_loop.monitor is not None:
                vision_loop.monitor.task_state = f"{stage_name(state)} · {state}"
            previous = state
        if state == "release":
            gripper_open_s = config["insertion"].get("gripper_open_s", .25)
            plant.open_gripper(judge.release_elapsed / gripper_open_s)
            truth["gripper_opening"] = plant.gripper_opening
        joint_command, joint_velocity = reference.sample(time_s)
        actuator = 0.0
        command = None
        command_source = "none"
        control_updated = False
        control_due = control_clock.due(time_s)
        if state not in {"failed", "done"} and step < steps:
            actuator = servo_velocity(
                joint_command,
                joint_velocity,
                observation["encoder_joint_m"],
                config["conveyor_servo"]["kp"],
                config["conveyor_servo"]["velocity_limit_m_s"],
            )
            if judge.coordinated_stop_requested:
                actuator = 0.0
            if state == "reset":
                command_source = "joint_reset"
                plant.apply_reset(actuator)
            else:
                stop_pending = judge.coordinated_stop_requested and not online.conveyor_stopped
                if not online.target_valid or not online.wrench_valid or stop_pending:
                    command_queue.clear()
                    active_command = None
                    if stop_pending:
                        # During coordinated braking only, use the independent
                        # drive feedback to match the decelerating carrier.
                        command = CartesianVelocityCommand(
                            time_s, dt, "world",
                            observation["supervisor_encoder_velocity_m_s"] * policy.conveyor_axis,
                            np.zeros(3),
                        )
                    else:
                        command = policy.command(observation, state)
                    command_source = "safety"
                else:
                    if control_due or state_changed:
                        proposed = policy.command(observation, state)
                        control_updated = True
                        command_queue.append((
                            time_s + command_delay,
                            replace(proposed, valid_for_s=control_period + command_delay),
                        ))
                    while command_queue and command_queue[0][0] <= time_s:
                        _, active_command = command_queue.popleft()
                    if active_command is not None and active_command.fresh(time_s):
                        command = active_command
                        command_source = "controller"
                plant.apply(command, actuator, time_s)
        progress = _blade_progress(truth["tcp_position_m"], truth["tcp_rotation"], truth["socket_position_m"], config)
        rows.append(
            _row(
                time_s, state, truth, observation, command, command_source, control_updated, fsm_updated, joint_command, joint_velocity,
                actuator, config, insertion_axis, progress, emergency_active, online.conveyor_stopped,
                online.arm_reset, plant.data.ctrl[plant.index.arm_actuators], judge,
            )
        )
        if on_frame is not None and step % max(int(round(frame_period_s / dt)), 1) == 0:
            on_frame(plant, time_s)
        if state in {"failed", "done"} or step == steps:
            break
        plant.step()
        if plant.slide_position_writes != 1:
            raise RuntimeError("The conveyor slide position was written after reset")
        truth = plant.truth()
        if line_view is not None:
            washer_phase = phase
            washer_speed = speed
            if config["line"]["sync_with_socket_command"]:
                washer_phase += truth["slide_position_m"]
                washer_speed = 0.0
            update_task_line(
                line_view, plant.data, truth["socket_position_m"], (step + 1) * dt,
                washer_phase, washer_speed,
            )
            update_task_cord(plant.model, plant.data, (step + 1) * dt, washer_phase, washer_speed,
                             truth["plug_position_m"], truth["plug_rotation"], plant.mujoco)
    if vision_loop is not None:
        vision_loop.close()
        vision_loop.save_images(output_dir / "camera")
    outcome, reason = judge.finish()
    if judge.state != previous:
        transitions.append(
            {"time_s": rows[-1]["time_s"], "from": previous, "to": judge.state, "reason": judge.last_reason}
        )
    arrays = write_streams(output_dir / "streams.npz", rows)
    online_outcome, online_reason = outcome, reason
    evaluator = GroundTruthEvaluator(config)
    for row in rows:
        evaluator.update(row)
    evaluation = evaluator.finish(judge.seat_verified)
    if outcome == "success":
        if not evaluation["release_while_physically_seated"]:
            outcome, reason = "failed", "physical_seating_not_verified"
        elif not evaluation["modeled_pose_retained"]:
            outcome, reason = "failed", "released_pose_not_retained"
    version = repository_version(ROOT)
    metadata = {
        "run_id": output_dir.name,
        "outcome": outcome,
        "reason": reason,
        "code": version,
        "mujoco_version": plant.mujoco.__version__,
        "model_sha256": {
            relative: file_sha256(ROOT / relative) for relative in config["sources"].values()
        },
        "seed": int(config["seed"]),
        "ik": {
            "status": solution["status"],
            "q_rad": solution["q"],
            "position_error_m": solution["position_error_m"],
            "orientation_error_rad": solution["orientation_error_rad"],
            "world_target_m": world_target.tolist(),
        },
        "controller_inputs": config["controller_inputs"],
        "ignored_by_this_controller": (
            ["socket_velocity_observed_along_conveyor"] if config["controller"] == "pid" else []
        ),
        "command": {
            "frame": "world",
            "valid_for_s": control_period + command_delay,
            "delivery_delay_s": command_delay,
            "quaternion": "xyzw",
            "transform": "T_parent_child maps child coordinates into the parent",
        },
        "limits": {
            "cartesian_speed_m_s": config["pid"]["output_limit_m_s"],
            "joint_velocity_rad_s": config["joint_velocity_limit_rad_s"],
            "joint_velocity_note": "Software limit. The Rizon registry has no sourced joint-velocity limits.",
            "desired_contact_force_n": config["admittance"]["desired_contact_force_n"],
            "desired_contact_sign": "positive magnitude; reaction on the plug along +insertion is negative",
        },
        "collision": "Three blades collide with the three aperture walls and cavity depth stops.",
        "withdrawal_mode": "release_to_socket_then_reset_on_success; hold_plug_on_failure",
        "seated_retention": "fixed relative to the socket carriage after release; latch friction is not modeled",
        "state_order": list(STATE_ORDER),
        "backend": "mujoco",
        "execution": "mujoco_task",
        "scene": config["scene"],
        "panel_swing": "visual_only",
        "physical_contact": ["three plug blades", "three socket openings and cavity walls"],
        "display_only": (
            ["washer bodies", "background panels", "socket-type pads", "rails", "floor"]
            if config.get("show_line") else []
        ),
        "observation_source": config.get("observation_source", "encoder"),
        "vision_axes": (config.get("vision") or {}).get("position_axes"),
        "camera": (config.get("cameras") or [None])[0],
        "online_outcome": online_outcome,
        "online_reason": online_reason,
        "evaluation": evaluation,
        "force_sensor_mode": config["force_sensor"]["mode"],
        "force_sensor_load_calibration": sampler.load_calibration,
        "online_judge_inputs": "nominal geometry, sampled robot feedback, selected target source, wrench observation and conveyor interlock",
        "sim_score_inputs": "actual MuJoCo mouth pose, blade depths, fit, tilt and modeled release; offline only",
        "physical_socket": "socket_carriage slide joint; the scored mouth site is on this body",
        "active_panel": "station scene locks panel 0 to the physical mouth and does not swing it",
        "line": config.get("line"),
    }
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "metadata.json", metadata)
    write_json(output_dir / "transitions.json", transitions)
    metrics = compute_metrics(arrays, config, outcome, reason)
    metrics.update(online_outcome=online_outcome, online_reason=online_reason, evaluation=evaluation)
    write_json(output_dir / "metrics.json", metrics)
    plot_run(arrays, config, output_dir / "plot.png", f"{config['name']} {config['controller']} {outcome}")
    (output_dir / "scene.xml").write_text(plant.spec.to_xml())
    if vision_loop is not None and vision_loop.monitor is not None:
        print(f"Camera results: {output_dir / 'camera'}", flush=True)
        vision_loop.monitor.finish()
    return {"output": str(output_dir), "metrics": metrics, "metadata": metadata, "arrays": arrays, "config": config}


def _blade_progress(position, rotation, mouth, connector):
    # The slot plane is world YZ. Check the rotated corners at each tip and
    # where each blade edge crosses the mouth, in its own slot coordinates.
    centers = np.asarray(connector["blade_centers_m"], dtype=float)
    a = np.radians(connector["blade_angles_deg"])
    slot_axes = np.stack((np.cos(a), np.sin(a), -np.sin(a), np.cos(a)), axis=1).reshape(-1, 2, 2)
    corners = np.array([[-1,-1],[-1,1],[1,-1],[1,1]]) * [
        connector["blade_half_width_m"], connector["blade_half_height_m"],
    ]
    tips = centers[:,None,:] + corners @ slot_axes
    tip_world = np.pad(tips, ((0,0),(0,0),(0,1))) @ rotation.T
    tip_world += position - mouth
    depth = np.min(tip_world[:,:,0], axis=1)
    axial = rotation[:,2]
    reach = np.clip(tip_world[:,:,0] / max(axial[0], 1e-6), 0.0, connector["blade_length_m"])
    at_mouth = tip_world - reach[:,:,None] * axial
    limits = [connector["slot_half_width_m"], connector["slot_half_height_m"]]
    tip_coordinates = (tip_world[:,:,1:]-centers[:,None,:]) @ np.swapaxes(slot_axes,1,2)
    mouth_coordinates = (at_mouth[:,:,1:]-centers[:,None,:]) @ np.swapaxes(slot_axes,1,2)
    fits = bool(np.all(np.abs(tip_coordinates) <= limits) and np.all(np.abs(mouth_coordinates) <= limits))
    return depth, float(np.max(tip_world[:,:,0])), fits


def _online_observation(observation, config, insertion_axis, emergency_stop):
    tcp = observation["tcp_position_m"]
    mouth = observation["socket_position_m"]
    rotation = Rotation.from_quat(observation["tcp_quaternion_xyzw"]).as_matrix()
    # Blade tip depths depend on the insertion-axis position. The workcell's
    # nominal face X remains available for withdrawal after losing vision Y.
    axial_delta = float(np.dot(tcp, insertion_axis) - config["panel_x_m"])
    relative = tcp - mouth if observation["target_valid"] else insertion_axis * axial_delta
    depth = float(np.dot(relative, insertion_axis))
    lateral = float(np.linalg.norm(relative - depth * insertion_axis))
    estimated_mouth = tcp - relative
    depths, deepest, _ = _blade_progress(tcp, rotation, estimated_mouth, config)
    force = observation.get("wrench_world_n", np.zeros(3))
    limit_violation = None
    if observation["wrench_valid"]:
        torque = observation.get("torque_world_nm", np.zeros(3))
        for kind, value, limit in (
            ("force", force, config["safety"]["max_force_n"]),
            ("torque", torque, config["safety"]["max_torque_nm"]),
        ):
            if limit is not None and np.linalg.norm(value) > limit:
                limit_violation = f"excessive_{kind}"
                break
    return InsertionObservation(
        time_s=observation["stamp_s"],
        lateral_m=lateral,
        tip_depth_m=float(min(depths)),
        deepest_blade_m=deepest,
        tilt_rad=_tilt(rotation, insertion_axis),
        compressive_n=max(0.0, -float(np.dot(force, insertion_axis))),
        target_valid=observation["target_valid"],
        emergency_stop=emergency_stop,
        conveyor_stopped=observation["conveyor_stopped"],
        arm_reset=observation["arm_reset"],
        gripper_opening=observation["gripper_opening"],
        wrench_valid=observation["wrench_valid"],
        limit_violation=limit_violation,
    )


def stage_name(state):
    return {
        "sync": "synchronize", "approach": "align_approach",
        "insert": "compliant_insert", "hold": "compliant_insert", "success": "compliant_insert",
        "release": "withdraw", "retreat": "withdraw", "reset": "withdraw",
        "done": "withdraw", "failed": "failed",
    }[state]


def run_scenario(path, output_dir=None, seed=None, controller=None, scene=None,
                 observation_source=None, camera_id=None, feature_method=None, strict_model=False, show_camera=False,
                 conveyor_profile=None, event_at=None, rwa_overlay=False, force_sensor_mode=None) -> dict:
    from tasks.dynamic_insertion.config import apply_force_sensor_mode, apply_observation_source, apply_scene

    config = load_scenario(path)
    if scene is not None:
        apply_scene(config, scene)
    if force_sensor_mode is not None:
        apply_force_sensor_mode(config, force_sensor_mode)
    if conveyor_profile is not None:
        config["conveyor"]["mode"] = conveyor_profile
    if event_at is not None:
        config["conveyor"]["event_s"] = event_at
    if observation_source or camera_id or feature_method or strict_model:
        source = observation_source or config["observation_source"]
        if source == "encoder" and (camera_id or feature_method or strict_model):
            raise ValueError("Select vision or vision_shadow to configure visual detection")
        apply_observation_source(
            config, source, camera_id, feature_method=feature_method, strict_model=strict_model,
        )
    if show_camera:
        if config["observation_source"] == "encoder":
            raise ValueError("--show-camera requires vision or vision_shadow")
        config["vision"]["show_camera"] = True
        config["vision"]["rwa_overlay"] = rwa_overlay
    if seed is not None:
        config["seed"] = int(seed)
    if controller is not None:
        if controller not in {"pid", "pid_velocity_feedforward"}:
            raise ValueError(controller)
        config["controller"] = controller
        config["controller_inputs"] = {
            "pid": [
                "tcp_position_observed", "tcp_orientation_observed", "socket_position_observed",
                "wrench_observed",
            ],
            "pid_velocity_feedforward": [
                "tcp_position_observed", "tcp_orientation_observed", "socket_position_observed",
                "socket_velocity_observed_along_conveyor", "wrench_observed",
            ],
        }[controller]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory = Path(output_dir) if output_dir else ROOT / "results/dynamic_insertion" / f"{stamp}-{config['name']}"
    if not directory.is_absolute():
        directory = ROOT / directory
    result = run_trial(config, directory)
    result.pop("arrays", None)
    return result


def run_comparison(path, output_dir=None, scene=None) -> dict:
    base = load_scenario(path)
    controllers = base.get("comparison_controllers", ["pid", "pid_velocity_feedforward"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root = Path(output_dir) if output_dir else ROOT / "results/dynamic_insertion" / f"{stamp}-compare"
    if not root.is_absolute():
        root = ROOT / root
    root.mkdir(parents=True, exist_ok=False)
    results = {}
    plotted = {}
    for controller in controllers:
        trial = run_scenario(path, root / controller, controller=controller, scene=scene)
        results[controller] = {"output": trial["output"], "metrics": trial["metrics"]}
        directory = Path(trial["output"])
        plotted[controller] = (
            np.load(directory / "streams.npz"),
            json.loads((directory / "config.json").read_text()),
        )
    plot_comparison(plotted, root / "comparison.png")
    summary = {
        "backend": "mujoco",
        "execution": "mujoco_task",
        "scene": scene or base["scene"],
        "scenario": base["sources"]["scenario"],
        "shared": {
            "seed": base["seed"],
            "robot": "flexiv_rizon4",
            "tool_z_m": base["tool_z_m"],
            "duration_s": base["duration_s"],
            "noise": base["observation"],
            "limits": base["pid"]["output_limit_m_s"],
            "admittance": base["admittance"],
            "conveyor": base["conveyor"],
            "socket_mount_error_m": base["socket_mount_error_m"],
        },
        "controllers": results,
        "note": "One comparison is not a success rate. Each controller is a single run.",
    }
    write_json(root / "comparison.json", summary)
    for controller in plotted:
        plotted[controller][0].close()
    return summary


def run_repeats(path, repeats, output_dir=None, controller=None, scene=None) -> dict:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root = Path(output_dir) if output_dir else ROOT / "results/dynamic_insertion" / f"{stamp}-repeats"
    if not root.is_absolute():
        root = ROOT / root
    root.mkdir(parents=True, exist_ok=False)
    base = load_scenario(path)
    trials = []
    for index in range(repeats):
        seed = int(base["seed"]) + index
        result = run_scenario(path, root / f"seed-{seed}", seed=seed, controller=controller, scene=scene)
        trials.append(
            {"seed": seed, "outcome": result["metrics"]["outcome"], "reason": result["metrics"]["reason"],
             "output": result["output"]}
        )
    successes = sum(trial["outcome"] == "success" for trial in trials)
    summary = {
        "scenario": base["sources"]["scenario"],
        "repeats": repeats,
        "successes": successes,
        "success_rate": successes / repeats,
        "trials": trials,
        "note": "This rate is separate from any single-run metrics.json.",
    }
    write_json(root / "repeat_summary.json", summary)
    return summary
