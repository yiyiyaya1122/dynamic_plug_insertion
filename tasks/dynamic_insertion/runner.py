"""Headless dynamic-insertion trials."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np

from analysis.dynamic_insertion.metrics import compute_metrics
from analysis.dynamic_insertion.plots import plot_comparison, plot_run
from interfaces.frames import normalize, project_axes, rotate_wrench, transport_wrench
from recording.provenance import file_sha256, repository_version
from recording.store import write_json, write_streams
from rwa.model import pose
from rwa.registry import load_robot
from simulation.conveyor.trajectory import ConveyorReference, servo_velocity
from simulation.mujoco.plant import InsertionPlant
from tasks.dynamic_insertion.config import ROOT, load_scenario
from tasks.dynamic_insertion.criteria import TrialJudge, full_diameter_depth
from tasks.dynamic_insertion.policy import InsertionPolicy

STATE_ORDER = ("sync", "approach", "insert", "hold", "success", "release", "retreat", "reset", "done", "failed")


def _tilt(rotation, axis) -> float:
    pin_axis = np.asarray(rotation, dtype=float)[:, 2]
    cosine = float(np.clip(np.dot(pin_axis, axis), -1.0, 1.0))
    return float(np.arccos(cosine))


def _observe(truth, time_s, rng, config, axial_reference, insertion_axis):
    noise = config["observation"]
    tcp = truth["tcp_position_m"] + rng.normal(0.0, float(noise["tcp_position_noise_std_m"]), 3)
    encoder = float(truth["slide_position_m"] + rng.normal(0.0, float(noise["encoder_position_noise_std_m"])))
    encoder_velocity = float(
        truth["slide_velocity_m_s"] + rng.normal(0.0, float(noise["encoder_velocity_noise_std_m_s"]))
    )
    force = truth["wrench_world_n"][0] + rng.normal(0.0, float(noise["force_noise_std_n"]), 3)
    socket = np.array([config["panel_x_m"], config["start_y_m"] + encoder, config["panel_z_m"]], dtype=float)
    return {
        "stamp_s": time_s,
        "tcp_position_m": tcp,
        "tcp_quaternion_xyzw": truth["tcp_quaternion_xyzw"],
        "socket_position_m": socket,
        "socket_velocity_m_s": np.array([0.0, encoder_velocity, 0.0]),
        "wrench_world_n": force,
        "axial_hold_error_m": axial_reference - float(np.dot(tcp, insertion_axis)),
        "encoder_joint_m": encoder,
    }


def _row(time_s, state, truth, observation, command, joint_command, joint_velocity,
         conveyor_velocity, config, insertion_axis, progress, emergency_active, conveyor_stopped, arm_reset, joint_targets):
    tcp = truth["tcp_position_m"]
    mouth = truth["socket_position_m"]
    delta = tcp - mouth
    tip_depth = float(np.dot(delta, insertion_axis))
    radial = float(np.linalg.norm(delta - tip_depth * insertion_axis))
    tilt = _tilt(truth["tcp_rotation"], insertion_axis)
    force, torque = truth["wrench_world_n"]
    axial_force, _ = project_axes(force, insertion_axis)
    observed_force = np.asarray(observation["wrench_world_n"], dtype=float)
    observed_axial, _ = project_axes(observed_force, insertion_axis)
    observed_delta = np.asarray(observation["tcp_position_m"]) - np.asarray(observation["socket_position_m"])
    observed_depth = float(np.dot(observed_delta, insertion_axis))
    observed_lateral = float(np.linalg.norm(observed_delta - observed_depth * insertion_axis))
    sensor_force, sensor_torque = rotate_wrench(force, torque, truth["sensor_rotation"])
    tcp_force, tcp_torque = transport_wrench(force, torque, tcp - truth["sensor_position_m"])
    depths, deepest, blades_fit = progress
    plug_depths = depths
    if truth["plug_released"]:
        plug_depths, _, _ = _blade_progress(truth, config, plug=True)
    tip_depth = float(np.min(depths))
    effective = max(0.0, full_diameter_depth(tip_depth, radial, config)) if blades_fit else 0.0
    linear = np.zeros(3) if command is None else command.linear_m_s
    angular = np.zeros(3) if command is None else command.angular_rad_s
    return {
        "time_s": time_s,
        "state": state,
        "phase": stage_name(state),
        "conveyor_emergency_active": emergency_active,
        "conveyor_stopped": conveyor_stopped,
        "blade_tip_depths_m": depths.tolist(),
        "plug_blade_tip_depths_m": plug_depths.tolist(),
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
        "wrench_observed_world_n": np.concatenate([observed_force, torque]).tolist(),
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
        "observed_tip_depth_m": float(np.dot(observation["tcp_position_m"], insertion_axis) - config["panel_x_m"]),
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
    }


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
    judge = TrialJudge(config)
    rng = np.random.default_rng(int(config["seed"]))
    axial_reference = float(np.dot(world_target, insertion_axis))
    dt = float(config["control_period_s"])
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
        observation = _observe(truth, time_s, rng, config, axial_reference, insertion_axis)
        if vision_loop is not None:
            from tasks.dynamic_insertion.vision_obs import merge_vision_observation

            if vision_loop.monitor is not None:
                vision_loop.monitor.line_speed_m_s = truth["slide_velocity_m_s"]
            observation = merge_vision_observation(observation, vision_loop.poll(truth, time_s), config)
        observed_delta = observation["socket_position_m"] - observation["tcp_position_m"]
        observed_axial = float(np.dot(observed_delta, insertion_axis))
        observed_lateral = float(np.linalg.norm(observed_delta - observed_axial * insertion_axis))
        if config.get("observation_source") == "vision" and not observation.get("alignment_from_vision", False):
            observed_lateral = 1.0
        progress = _blade_progress(truth, config)
        emergency_active = reference.emergency_active(time_s)
        conveyor_stopped = abs(truth["slide_velocity_m_s"]) <= .0005
        arm_reset = truth["reset_error_rad"] <= .005 and truth["reset_speed_rad_s"] <= .015
        state = judge.update(
            observed_lateral,
            float(np.dot(observation["tcp_position_m"], insertion_axis) - config["panel_x_m"]),
            max(0.0, -float(np.dot(observation["wrench_world_n"], insertion_axis))),
            *_truth_progress(truth, insertion_axis, progress),
            emergency_stop=emergency_active,
            conveyor_stopped=conveyor_stopped,
            arm_reset=arm_reset,
        )
        if state != previous:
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
        if state not in {"failed", "done"} and step < steps:
            actuator = servo_velocity(
                joint_command,
                joint_velocity,
                truth["slide_position_m"],
                config["conveyor_servo"]["kp"],
                config["conveyor_servo"]["velocity_limit_m_s"],
            )
            if state == "reset":
                plant.apply_reset(actuator)
            else:
                command = policy.command(observation, state)
                plant.apply(command, actuator, time_s)
        rows.append(
            _row(
                time_s, state, truth, observation, command, joint_command, joint_velocity,
                actuator, config, insertion_axis, progress, emergency_active, conveyor_stopped,
                arm_reset, plant.data.ctrl[plant.index.arm_actuators],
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
    replay = TrialJudge(config).replay(rows)
    if replay != (outcome, reason):
        raise RuntimeError(f"Recorded trial does not replay: {replay} vs {(outcome, reason)}")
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
            "valid_for_s": dt,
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
        "online_judge_inputs": "timestamped socket observation and measured wrench; stale vision cannot open the sync gate",
        "sim_score_inputs": "MuJoCo mouth pose, tip depth, radial error, and contact wrench",
        "physical_socket": "socket_carriage slide joint; the scored mouth site is on this body",
        "active_panel": "station scene locks panel 0 to the physical mouth and does not swing it",
        "line": config.get("line"),
    }
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "metadata.json", metadata)
    write_json(output_dir / "transitions.json", transitions)
    metrics = compute_metrics(arrays, config, outcome, reason)
    write_json(output_dir / "metrics.json", metrics)
    plot_run(arrays, config, output_dir / "plot.png", f"{config['name']} {config['controller']} {outcome}")
    (output_dir / "scene.xml").write_text(plant.spec.to_xml())
    if vision_loop is not None and vision_loop.monitor is not None:
        print(f"Camera results: {output_dir / 'camera'}", flush=True)
        vision_loop.monitor.finish()
    return {"output": str(output_dir), "metrics": metrics, "metadata": metadata, "arrays": arrays, "config": config}


def _blade_progress(truth, connector, *, plug=False):
    # The slot plane is world YZ. Check the rotated corners at each tip and
    # where each blade edge crosses the mouth, in its own slot coordinates.
    centers = np.asarray(connector["blade_centers_m"], dtype=float)
    a = np.radians(connector["blade_angles_deg"])
    slot_axes = np.stack((np.cos(a), np.sin(a), -np.sin(a), np.cos(a)), axis=1).reshape(-1, 2, 2)
    corners = np.array([[-1,-1],[-1,1],[1,-1],[1,1]]) * [
        connector["blade_half_width_m"], connector["blade_half_height_m"],
    ]
    tips = centers[:,None,:] + corners @ slot_axes
    rotation = truth["plug_rotation" if plug else "tcp_rotation"]
    position = truth["plug_position_m" if plug else "tcp_position_m"]
    tip_world = np.pad(tips, ((0,0),(0,0),(0,1))) @ rotation.T
    tip_world += position - truth["socket_position_m"]
    depth = np.min(tip_world[:,:,0], axis=1)
    axial = rotation[:,2]
    reach = np.clip(tip_world[:,:,0] / max(axial[0], 1e-6), 0.0, connector["blade_length_m"])
    at_mouth = tip_world - reach[:,:,None] * axial
    limits = [connector["slot_half_width_m"], connector["slot_half_height_m"]]
    tip_coordinates = (tip_world[:,:,1:]-centers[:,None,:]) @ np.swapaxes(slot_axes,1,2)
    mouth_coordinates = (at_mouth[:,:,1:]-centers[:,None,:]) @ np.swapaxes(slot_axes,1,2)
    fits = bool(np.all(np.abs(tip_coordinates) <= limits) and np.all(np.abs(mouth_coordinates) <= limits))
    return depth, float(np.max(tip_world[:,:,0])), fits


def _truth_progress(truth, insertion_axis, progress):
    depths, deepest, fits = progress
    delta = truth["tcp_position_m"] - truth["socket_position_m"]
    depth = float(np.dot(delta, insertion_axis))
    radial = float(np.linalg.norm(delta - depth * insertion_axis))
    axial, _ = project_axes(truth["wrench_world_n"][0], insertion_axis)
    return float(min(depths)), radial, _tilt(truth["tcp_rotation"], insertion_axis), max(0.0, -axial), fits, deepest


def stage_name(state):
    return {
        "sync": "synchronize", "approach": "align_approach",
        "insert": "compliant_insert", "hold": "compliant_insert", "success": "compliant_insert",
        "release": "withdraw", "retreat": "withdraw", "reset": "withdraw",
        "done": "withdraw", "failed": "failed",
    }[state]


def run_scenario(path, output_dir=None, seed=None, controller=None, scene=None,
                 observation_source=None, camera_id=None, feature_method=None, strict_model=False, show_camera=False,
                 conveyor_profile=None, event_at=None, rwa_overlay=False) -> dict:
    from tasks.dynamic_insertion.config import apply_observation_source, apply_scene

    config = load_scenario(path)
    if scene is not None:
        apply_scene(config, scene)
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
                "tcp_position_observed", "tcp_orientation_sim_truth", "socket_position_observed",
                "wrench_observed",
            ],
            "pid_velocity_feedforward": [
                "tcp_position_observed", "tcp_orientation_sim_truth", "socket_position_observed",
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
