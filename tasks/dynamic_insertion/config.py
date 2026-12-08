"""Resolve a scenario against the workcell and the washer-line orientation."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path

import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
STATION_PATH = ROOT / "workcells/washer_line/station.json"
GEOMETRY_PATH = ROOT / "workcells/washer_line/cn3_socket.json"
CAMERAS_PATH = ROOT / "workcells/washer_line/cameras.yaml"
ORIENTATION_PATH = ROOT / "rwa/examples/washer_line.yaml"
ROBOT_XML = ROOT / "robot_models/flexiv_rizon4/flexiv_rizon4.xml"

CONTROLLERS = {"pid", "pid_velocity_feedforward"}
MODES = {"insert", "follow_only"}
SCENES = {"insertion_bench", "station"}
OBSERVATION_SOURCES = {"encoder", "vision_shadow", "vision"}
FORCE_SENSOR_MODES = {"ideal_contact", "raw_ft_sensor", "compensated_ft_sensor"}


def load_scenario(path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    scenario = yaml.safe_load(path.read_text())
    station = json.loads(STATION_PATH.read_text())
    geometry = json.loads(GEOMETRY_PATH.read_text())
    orientation = yaml.safe_load(ORIENTATION_PATH.read_text())["quaternion_xyzw"]
    if tilt := scenario.get("tcp_alignment_tilt_deg", 0.0):
        orientation = (Rotation.from_euler("y", tilt, degrees=True) * Rotation.from_quat(orientation)).as_quat().tolist()

    if scenario["controller"] not in CONTROLLERS:
        raise ValueError(f"Unsupported controller: {scenario['controller']}")
    if scenario["mode"] not in MODES:
        raise ValueError(f"Unsupported mode: {scenario['mode']}")
    physics_period = float(scenario["physics_period_s"])
    control_period = float(scenario["control_period_s"])
    if not (isfinite(physics_period) and isfinite(control_period) and 0 < physics_period <= control_period):
        raise ValueError("Periods must be finite and control_period_s must be at least physics_period_s")
    timing = dict(scenario.get("timing", {}))
    for name in ("robot_state_period_s", "encoder_period_s", "force_sensor_period_s", "state_machine_period_s"):
        timing[name] = float(timing.get(name, physics_period if name != "state_machine_period_s" else control_period))
        if not isfinite(timing[name]) or timing[name] < physics_period:
            raise ValueError(f"{name} must be finite and at least physics_period_s")
    timing["command_delay_s"] = float(timing.get("command_delay_s", 0.0))
    if not isfinite(timing["command_delay_s"]) or timing["command_delay_s"] < 0:
        raise ValueError("command_delay_s must be finite and nonnegative")
    safety = {}
    for name in ("max_force_n", "max_torque_nm"):
        limit = scenario.get("safety", {}).get(name)
        if limit is not None:
            limit = float(limit)
            if not isfinite(limit) or limit <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        safety[name] = limit
    mount_error = scenario.get("socket_mount_error_m", [0.0, 0.0, 0.0])
    scene = scenario.get("scene", "insertion_bench")
    if scene not in SCENES:
        raise ValueError(f"Unsupported scene: {scene}")
    resolved = {
        **geometry,
        "nose_radius_m": 0.0,  # compatibility with the archived depth field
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
        "timing": timing,
        "safety": safety,
        "force_sensor": _force_sensor(scenario.get("force_sensor", {}), timing["force_sensor_period_s"]),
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
        "tcp_orientation": "simulated robot feedback, no orientation noise in this version",
        "socket_position": "workcell panel_x/panel_z plus conveyor encoder Y; mount error is not observed",
        "socket_velocity": "conveyor slide velocity along world Y, plus configured noise",
        "wrench": resolved["force_sensor"]["mode"],
        "site_sensor_raw": "MuJoCo force/torque site sensor reporting parent-on-child wrench in site axes",
        "conveyor_reference": "open-loop command profile; not an input to the arm controller",
    }
    resolved["controller_inputs"] = {
        "pid": [
            "tcp_position_observed", "tcp_orientation_observed", "socket_position_observed",
            "wrench_observed",
        ],
        "pid_velocity_feedforward": [
            "tcp_position_observed", "tcp_orientation_observed", "socket_position_observed",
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



def apply_force_sensor_mode(config, mode):
    settings = {**config["force_sensor"], "mode": mode}
    config["force_sensor"] = _force_sensor(settings, config["timing"]["force_sensor_period_s"])
    config["observation_sources"]["wrench"] = mode
    return config


def _force_sensor(overrides, period_s):
    mode = overrides.get("mode", "ideal_contact")
    if mode not in FORCE_SENSOR_MODES:
        raise ValueError(f"Unknown force sensor mode: {mode}")
    if overrides.get("inertia_compensation"):
        raise ValueError("Dynamic inertial compensation is unavailable for this model")
    config = {"mode": mode}
    for key in ("bias", "noise_std", "bias_drift_per_s", "saturation"):
        values = overrides.get(key, None if key == "saturation" else [0.] * 6)
        if values is None and key == "saturation":
            config[key] = None
            continue
        vector = list(map(float, values))
        if (len(vector) != 6 or not all(map(isfinite, vector))
                or (key == "noise_std" and min(vector) < 0)
                or (key == "saturation" and min(vector) <= 0)):
            raise ValueError(f"Invalid six-axis force sensor {key}")
        config[key] = vector
    for key, default in (("low_pass_hz", 0.), ("delay_s", 0.), ("max_age_s", 3 * period_s)):
        value = float(overrides.get(key, default))
        if not isfinite(value) or value < 0:
            raise ValueError(f"Invalid force sensor {key}")
        config[key] = value
    if mode != "ideal_contact" and config["max_age_s"] < config["delay_s"] + period_s - 1e-12:
        raise ValueError("Force sensor max_age_s must cover delay_s plus one sample period")
    mass = overrides.get("mass_kg")
    com = overrides.get("com_sensor_m")
    if (mass is None) != (com is None):
        raise ValueError("Specify both force sensor mass_kg and com_sensor_m")
    if mass is not None:
        mass = float(mass)
        com = list(map(float, com))
        if not isfinite(mass) or mass < 0 or len(com) != 3 or not all(map(isfinite, com)):
            raise ValueError("Invalid force sensor load calibration")
    config.update(mass_kg=mass, com_sensor_m=com)
    return config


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
    if config.get("geometry") == "cn3":
        feature["face_offset_m"] = [0.0, 0.0, 0.0]
        if method != "panel_patch":
            feature["offset_in_socket_m"] = [0.0, 0.0, 0.0]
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
        "delivery_jitter_std_s": float(overrides.get("delivery_jitter_std_s", 0.0)),
        "drop_probability": float(overrides.get("drop_probability", 0.0)),
        "faults": [dict(fault) for fault in overrides.get("faults", [])],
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
