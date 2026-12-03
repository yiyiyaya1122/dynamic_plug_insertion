"""Resolve a scenario against the workcell and the washer-line orientation."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STATION_PATH = ROOT / "workcells/washer_line/station.json"
GEOMETRY_PATH = ROOT / "workcells/washer_line/pin_socket.json"
ORIENTATION_PATH = ROOT / "rwa/examples/washer_line.yaml"
ROBOT_XML = ROOT / "robot_models/flexiv_rizon4/flexiv_rizon4.xml"

CONTROLLERS = {"pid", "pid_velocity_feedforward"}
MODES = {"insert", "follow_only"}
SCENES = {"insertion_bench", "station"}


def load_scenario(path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    scenario = yaml.safe_load(path.read_text())
    station = json.loads(STATION_PATH.read_text())
    geometry = json.loads(GEOMETRY_PATH.read_text())
    orientation = yaml.safe_load(ORIENTATION_PATH.read_text())["quaternion_xyzw"]
    if scenario["controller"] not in CONTROLLERS:
        raise ValueError(f"Unsupported controller: {scenario['controller']}")
    if scenario["mode"] not in MODES:
        raise ValueError(f"Unsupported mode: {scenario['mode']}")
    periods = (float(scenario["control_period_s"]), float(scenario["physics_period_s"]))
    if abs(periods[0] - periods[1]) > 1e-12:
        raise ValueError("control_period_s and physics_period_s must be equal in this version")
    mount_error = scenario.get("socket_mount_error_m", [0.0, 0.0, 0.0])
    scene = scenario.get("scene", "insertion_bench")
    if scene not in SCENES:
        raise ValueError(f"Unsupported scene: {scene}")
    resolved = {
        **{key: geometry[key] for key in (
            "pin_radius_m", "pin_length_m", "nose", "nose_radius_m", "bore_depth_m",
            "face_thickness_m", "outer_radius_m", "bore_segments", "insertion_axis_world",
            "conveyor_axis_world",
        )},
        "radial_clearance_m": scenario.get("radial_clearance_m", geometry["radial_clearance_m"]),
        "chamfer_radial_m": scenario.get("chamfer_radial_m", geometry["chamfer_radial_m"]),
        "friction": scenario.get("friction", geometry["friction"]),
        "panel_x_m": station["panel_x_m"],
        "panel_z_m": station["panel_z_m"],
        "tool_z_m": station["tool_z_m"],
        "mount_xyz_m": station["mount_xyz_m"],
        "start_y_m": station["initial_y_m"] if scenario.get("start_y_m") is None else scenario["start_y_m"],
        "tcp_standoff_m": station["follow_gap_m"] if scenario.get("tcp_standoff_m") is None else scenario["tcp_standoff_m"],
        "tcp_quaternion_xyzw": list(orientation),
        "robot_xml": str(ROBOT_XML),
        "socket_mount_error_m": list(mount_error),
        "scene": scene,
        "backend": "mujoco",
        "execution": "mujoco_task",
        "show_line": scene == "station",
        "panel_swing": "visual_only",
        "sources": {
            "scenario": str(path.relative_to(ROOT)),
            "station": str(STATION_PATH.relative_to(ROOT)),
            "geometry": str(GEOMETRY_PATH.relative_to(ROOT)),
            "orientation": str(ORIENTATION_PATH.relative_to(ROOT)),
            "robot_model": str(ROBOT_XML.relative_to(ROOT)),
        },
    }
    for key in (
        "name", "seed", "duration_s", "control_period_s", "physics_period_s", "controller",
        "mode", "conveyor", "initial_tcp_error_m", "pid", "admittance", "insertion",
        "success", "observation", "conveyor_servo", "metrics", "orientation_kp",
        "orientation_limit_rad_s", "joint_velocity_limit_rad_s",
    ):
        resolved[key] = scenario[key]
    if "comparison_controllers" in scenario:
        resolved["comparison_controllers"] = list(scenario["comparison_controllers"])
    resolved["observation_sources"] = {
        "world": "MuJoCo world. Origin is the nominal robot base because mount_xyz_m is the station mount.",
        "tcp_position": "sim_truth_world plus configured Gaussian noise",
        "tcp_orientation": "sim_truth_world, no orientation noise in this version",
        "socket_position": "workcell panel_x/panel_z plus conveyor encoder Y; mount error is not observed",
        "socket_velocity": "conveyor slide velocity along world Y, plus configured noise",
        "wrench": "contact wrench on the plug at the force_sensor point, world frame, plus force noise",
        "site_sensor_raw": "MuJoCo force/torque site sensor; includes parent-joint load and is not used for control",
        "conveyor_reference": "open-loop command profile; not an input to the arm controller",
    }
    resolved["controller_inputs"] = {
        "pid": [
            "tcp_position_observed", "tcp_orientation_sim_truth", "socket_position_observed",
            "wrench_observed",
        ],
        "pid_velocity_feedforward": [
            "tcp_position_observed", "tcp_orientation_sim_truth", "socket_position_observed",
            "socket_velocity_observed_along_conveyor", "wrench_observed",
        ],
    }[resolved["controller"]]
    line = scenario.get("line", {})
    conveyor_speed = float(resolved["conveyor"].get("speed_m_s", 0.0))
    resolved["line"] = {
        "washer_speed_m_s": float(line.get("washer_speed_m_s", conveyor_speed)),
        "washer_phase_m": float(line.get("washer_phase_m", resolved["start_y_m"])),
        "sync_with_socket_command": bool(line.get("sync_with_socket_command", True)),
        "active_panel": "physical_mouth",
        "panel_swing": "visual_only",
    }
    return resolved


def apply_scene(config: dict, scene: str) -> dict:
    if scene not in SCENES:
        raise ValueError(f"Unsupported scene: {scene}")
    config["scene"] = scene
    config["show_line"] = scene == "station"
    config["backend"] = "mujoco"
    config["execution"] = "mujoco_task"
    return config
