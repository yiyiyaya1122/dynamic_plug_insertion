"""Resolve a scenario against the workcell and the washer-line orientation."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STATION_PATH = ROOT / "workcells/washer_line/station.json"
GEOMETRY_PATH = ROOT / "workcells/washer_line/pin_socket.json"
CAMERAS_PATH = ROOT / "workcells/washer_line/cameras.yaml"
ORIENTATION_PATH = ROOT / "rwa/examples/washer_line.yaml"
ROBOT_XML = ROOT / "robot_models/flexiv_rizon4/flexiv_rizon4.xml"

CONTROLLERS = {"pid", "pid_velocity_feedforward"}
MODES = {"insert", "follow_only"}
SCENES = {"insertion_bench", "station"}
OBSERVATION_SOURCES = {"encoder", "vision_shadow", "vision"}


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
    resolved["observation_source"] = scenario.get("observation_source", "encoder")
    if resolved["observation_source"] not in OBSERVATION_SOURCES:
        raise ValueError(f"Unsupported observation source: {resolved['observation_source']}")
    resolved["line"] = {
        "washer_speed_m_s": float(line.get("washer_speed_m_s", conveyor_speed)),
        "washer_phase_m": float(line.get("washer_phase_m", resolved["start_y_m"])),
        "sync_with_socket_command": bool(line.get("sync_with_socket_command", True)),
        "active_panel": "physical_mouth",
        "panel_swing": "visual_only",
    }
    if resolved["observation_source"] != "encoder":
        _attach_vision(resolved, scenario.get("vision", {}))
    return resolved


def _attach_vision(config: dict, overrides: dict):
    catalog = yaml.safe_load(CAMERAS_PATH.read_text())
    camera_id = overrides.get("camera_id", "cam0")
    cameras = catalog["cameras"]
    if camera_id not in cameras:
        raise ValueError(f"Unknown camera_id: {camera_id}")
    selected = dict(cameras[camera_id])
    selected.update({key: overrides[key] for key in overrides if key in selected})
    config["cameras"] = [selected]
    patch = dict(catalog["feature"])
    requested = overrides.get("feature", {})
    method = requested.get("method", "panel_patch")
    feature = dict(patch)
    if method in {"holes_geometry", "holes_s3"} or requested.get("socket_type"):
        socket_type = requested.get("socket_type", "cn3")
        profiles = catalog.get("socket_profiles", {})
        if socket_type not in profiles:
            raise ValueError(f"Unsupported socket type: {socket_type}")
        profile = profiles[socket_type]
        feature.update(profile)
        feature.update(socket_type=socket_type, face_offset_m=profile["offset_in_socket_m"])
    feature.update(requested)
    feature["patch_offset_m"] = patch["offset_in_socket_m"]
    if method == "panel_patch":
        feature["offset_in_socket_m"] = requested.get("patch_offset_m",patch["offset_in_socket_m"])
    estimator = dict(catalog["estimator"])
    estimator.update(overrides.get("estimator", {}))
    config["vision_feature"] = feature
    config["vision"] = {
        "camera_id": camera_id,
        "feature": feature,
        "estimator": estimator,
        "position_axes": overrides.get("position_axes", {"x": "workcell", "y": "camera", "z": "workcell"}),
        "velocity_axes": overrides.get("velocity_axes", {"x": "zero", "y": "camera", "z": "zero"}),
        "delivery_delay_s": float(overrides.get("delivery_delay_s", 0.0)),
    }
    config["sources"]["cameras"] = str(CAMERAS_PATH.relative_to(ROOT))


def apply_scene(config: dict, scene: str) -> dict:
    if scene not in SCENES:
        raise ValueError(f"Unsupported scene: {scene}")
    config["scene"] = scene
    config["show_line"] = scene == "station"
    config["backend"] = "mujoco"
    config["execution"] = "mujoco_task"
    return config


def apply_observation_source(
    config: dict, source: str, camera_id: str | None = None, *,
    feature_method: str | None = None, strict_model: bool = False,
) -> dict:
    if source not in OBSERVATION_SOURCES:
        raise ValueError(f"Unsupported observation source: {source}")
    config["observation_source"] = source
    if source == "encoder":
        config.pop("cameras", None)
        config.pop("vision", None)
        config.pop("vision_feature", None)
        return config
    overrides = dict(config.get("vision", {}))
    if config.get("cameras") and camera_id in (None, overrides.get("camera_id")):
        overrides.update(config["cameras"][0])
    if config.get("cameras") and camera_id in (None, overrides.get("camera_id")):
        overrides.update(config["cameras"][0])
    if camera_id:
        overrides["camera_id"] = camera_id
    feature = dict(overrides.get("feature", {}))
    if feature_method and feature_method != feature.get("method"):
        feature["method"] = feature_method
        feature.pop("offset_in_socket_m", None)
    if strict_model:
        if feature.get("method") != "holes_s3":
            raise ValueError("Strict model mode requires holes_s3")
        feature["allow_full_frame"] = False
    overrides["feature"] = feature
    _attach_vision(config, overrides)
    return config
