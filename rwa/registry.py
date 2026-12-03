"""Load repository model assets and expose their provenance."""

from hashlib import sha256
from dataclasses import dataclass
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml
import numpy as np

from .model import Joint, RobotModel, load_urdf, pose, vector

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = Path(__file__).with_name("robots")


@dataclass(frozen=True)
class RobotSpec:
    id: str
    config: dict

    @property
    def path(self) -> Path | None:
        value = self.config["model"]
        return ROOT / value if value else None


def local_registry():
    return Path(os.environ.get("RWA_REGISTRY", Path.home() / ".local/share/rwa/robots"))


def names() -> list[str]:
    return sorted(
        {
            path.stem
            for directory in (REGISTRY, local_registry())
            for path in directory.glob("*.yaml")
        }
    )


def read_spec(name: str) -> RobotSpec:
    if name not in names():
        raise ValueError(f"Unknown robot: {name}")
    entry = REGISTRY / f"{name}.yaml"
    if not entry.is_file():
        entry = local_registry() / entry.name
    config = yaml.safe_load(entry.read_text())
    required = {"format", "model", "base", "flange", "tool_xyz_m", "source", "license"}
    required |= {
        "schema_version",
        "manufacturer",
        "model_name",
        "expected_dof",
        "model_status",
        "parameter_sources",
    }
    optional = {
        "position_overrides",
        "tool_quaternion_xyzw",
        "mesh_dir",
        "mesh_root",
        "hardware_revision",
    }
    if (
        not isinstance(config, dict)
        or not required <= config.keys()
        or config.keys() - required - optional
        or config["schema_version"] != 1
        or type(config["expected_dof"]) is not int
        or config["expected_dof"] < 1
        or not isinstance(config["parameter_sources"], dict)
        or any(
            not isinstance(config[key], str) or not config[key].strip()
            for key in (
                "base",
                "flange",
                "source",
                "license",
                "manufacturer",
                "model_name",
                "model_status",
            )
        )
        or config["format"] not in ("urdf", "mjcf")
        or any(
            config.get(key) is not None and not isinstance(config[key], str)
            for key in ("model", "mesh_root", "mesh_dir")
        )
        or not isinstance(config.get("position_overrides", {}), dict)
    ):
        raise ValueError(f"Invalid registry entry: {name}")
    return RobotSpec(name, config)


def load_robot(name: str) -> tuple[RobotModel, dict]:
    return load_spec(read_spec(name))


def load_spec(spec: RobotSpec) -> tuple[RobotModel, dict]:
    name, config, path = spec.id, spec.config, spec.path
    if path is None or not path.is_file():
        raise FileNotFoundError(f"{name}: missing_assets: {path}")
    tool = pose(config["tool_xyz_m"], config.get("tool_quaternion_xyzw", [0, 0, 0, 1]))
    if config["format"] == "urdf":
        model = load_urdf(
            path,
            config["base"],
            config["flange"],
            tool,
            config.get("position_overrides", {}),
        )
    elif config["format"] == "mjcf" and name == "flexiv_rizon4":
        # The bundled Rizon model has a serial chain of one origin-centered hinge per body.
        root = ET.parse(path).getroot()
        body = next(
            (
                node
                for node in root.findall("worldbody/body")
                if node.get("name") == config["base"]
            ),
            None,
        )
        if root.tag != "mujoco" or body is None:
            raise ValueError("Invalid Rizon MJCF or unknown base body")
        chain = []
        while body.get("name") != config["flange"]:
            children = body.findall("body")
            if len(children) != 1 or len(children[0].findall("joint")) != 1:
                raise ValueError("Unexpected Rizon serial chain")
            body = children[0]
            joint = body.find("joint")
            if joint.get("type", "hinge") != "hinge" or np.any(
                vector(joint.get("pos", "0 0 0"), 3)
            ):
                raise ValueError("Expected origin-centered Rizon hinge")
            axis = vector(joint.get("axis"), 3)
            if not np.isclose(np.linalg.norm(axis), 1):
                raise ValueError("Expected a unit Rizon hinge axis")
            origin = pose(
                body.get("pos", "0 0 0"),
                np.roll(vector(body.get("quat", "1 0 0 0"), 4), -1),
            )
            chain.append(
                Joint(
                    joint.get("name"),
                    "revolute",
                    origin,
                    axis,
                    tuple(vector(joint.get("range"), 2)),
                )
            )
        model = RobotModel(chain, tool)
    else:
        raise ValueError(f"Unsupported model format for {name}")
    if not all(model.joint_names) or len(set(model.joint_names)) != len(
        model.joint_names
    ):
        raise ValueError(f"{name}: missing or duplicate active joint name")
    if len(model.limits) != config["expected_dof"]:
        raise ValueError(
            f"{name}: expected {config['expected_dof']} active joints, found {len(model.limits)}"
        )
    unavailable = {
        key: "unavailable"
        for key in ("collision", "acceleration", "torque", "dynamics")
    }
    return model, dict(
        **config,
        robot=name,
        model_sha256=sha256(path.read_bytes()).hexdigest(),
        joint_names=model.joint_names,
        position_limits=model.limits.tolist(),
        velocity_limits=model.velocity_limits,
        velocity_limits_status="unavailable"
        if any(v is None for v in model.velocity_limits)
        else "available_in_model",
        checks=unavailable,
    )
