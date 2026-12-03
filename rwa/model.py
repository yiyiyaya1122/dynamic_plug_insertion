"""Serial-chain kinematics. Poses map local coordinates into the robot base."""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def vector(value, size: int) -> np.ndarray:
    values = value.split() if isinstance(value, str) else value
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {size} finite scalar values")
    return result


def pose(xyz, xyzw) -> np.ndarray:
    result = np.eye(4)
    result[:3, 3] = vector(xyz, 3)
    result[:3, :3] = Rotation.from_quat(vector(xyzw, 4)).as_matrix()
    return result


@dataclass
class Joint:
    name: str
    kind: str
    origin: np.ndarray
    axis: np.ndarray | None = None
    bounds: tuple[float, float] | None = None
    velocity: float | None = None


@dataclass
class RobotModel:
    chain: list[Joint]
    tool: np.ndarray

    def __post_init__(self):
        moving = [joint for joint in self.chain if joint.kind != "fixed"]
        self.joint_names = [joint.name for joint in moving]
        self.limits = np.asarray([joint.bounds for joint in moving], dtype=float)
        self.velocity_limits = [joint.velocity for joint in moving]
        if (
            not moving
            or not np.isfinite(self.limits).all()
            or np.any(self.limits[:, 0] >= self.limits[:, 1])
        ):
            raise ValueError("Expected finite, increasing limits for all moving joints")

    def within_limits(self, q) -> bool:
        q = vector(q, len(self.limits))
        return bool(np.all((q >= self.limits[:, 0]) & (q <= self.limits[:, 1])))

    def _evaluate(self, q: np.ndarray, jacobian=False, frames=None):
        transform = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        if frames is not None:
            frames.append(transform[0].copy())
        axes, centers, kinds = [], [], []
        index = 0
        for joint in self.chain:
            transform = transform @ joint.origin
            if joint.kind == "fixed":
                if frames is not None:
                    frames.append(transform[0].copy())
                continue
            rotation = transform[:, :3, :3]
            axis_base = rotation @ joint.axis
            if jacobian:
                axes.append(axis_base)
                centers.append(transform[:, :3, 3].copy())
                kinds.append(joint.kind)
            displacement = q[:, index, None]
            if joint.kind == "prismatic":
                transform[:, :3, 3] += axis_base * displacement
            else:
                rotation[:] = (
                    rotation
                    @ Rotation.from_rotvec(displacement * joint.axis).as_matrix()
                )
            index += 1
            if frames is not None:
                frames.append(transform[0].copy())
        tcp = transform @ self.tool
        if not jacobian:
            return tcp
        return np.column_stack(
            [
                np.r_[axis[0], np.zeros(3)]
                if kind == "prismatic"
                else np.r_[np.cross(axis[0], tcp[0, :3, 3] - center[0]), axis[0]]
                for axis, center, kind in zip(axes, centers, kinds)
            ]
        )

    def forward_batch(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if (
            q.ndim != 2
            or q.shape[1] != len(self.limits)
            or not len(q)
            or not np.isfinite(q).all()
        ):
            raise ValueError("Expected a nonempty, finite joint matrix")
        return self._evaluate(q)

    def forward_kinematics(self, q) -> np.ndarray:
        return self._evaluate(vector(q, len(self.limits))[None])[0]

    def link_frames(self, q) -> list[np.ndarray]:
        """Base frame followed by each chain joint's child-link frame."""
        frames = []
        self._evaluate(vector(q, len(self.limits))[None], frames=frames)
        return frames

    def jacobian(self, q) -> np.ndarray:
        """Geometric TCP Jacobian in base axes: [linear; angular]."""
        return self._evaluate(vector(q, len(self.limits))[None], jacobian=True)

    def inverse_kinematics(
        self, target: np.ndarray, q_init=None, *, max_nfev=200
    ) -> dict:
        lower, upper = self.limits.T
        seed = (lower + upper) / 2 if q_init is None else vector(q_init, len(lower))
        if not self.within_limits(seed):
            raise ValueError("IK seed is outside joint limits")

        def residual(q):
            current = self.forward_kinematics(q)
            rotation = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T)
            return np.r_[current[:3, 3] - target[:3, 3], rotation.as_rotvec()]

        solution = least_squares(
            residual,
            seed,
            bounds=(lower, upper),
            method="dogbox",
            max_nfev=max_nfev,
            gtol=1e-10,
        )
        p_error = float(np.linalg.norm(solution.fun[:3]))
        r_error = float(np.linalg.norm(solution.fun[3:]))
        success = p_error <= 0.001 and r_error <= np.deg2rad(1)
        return dict(
            status="pose_found" if success else "ik_not_found",
            position_error_m=p_error,
            orientation_error_rad=r_error,
            q=solution.x.tolist(),
            evaluations=solution.nfev,
        )


def load_urdf(
    path: Path, base: str, flange: str, tool: np.ndarray, overrides: dict
) -> RobotModel:
    root = ET.parse(path).getroot()
    links = [node.get("name") for node in root.findall("link")]
    joints = root.findall("joint")
    joint_names = [node.get("name") for node in joints]
    if (
        root.tag != "robot"
        or not all(links)
        or len(set(links)) != len(links)
        or not all(joint_names)
        or len(set(joint_names)) != len(joints)
        or not {base, flange} <= set(links)
    ):
        raise ValueError("Invalid URDF or unknown base/flange link")
    link_set = set(links)
    by_child = {}
    for node in joints:
        parent, child = node.find("parent"), node.find("child")
        if parent is None or child is None:
            raise ValueError(f"Missing URDF joint parent/child: {node.get('name')}")
        source, target = parent.get("link"), child.get("link")
        if source not in link_set or target not in link_set or target in by_child:
            raise ValueError(f"Invalid URDF joint parent/child: {node.get('name')}")
        by_child[target] = node
    for link in links:
        seen = set()
        while link in by_child:
            if link in seen:
                raise ValueError("URDF contains a joint cycle")
            seen.add(link)
            link = by_child[link].find("parent").get("link")
    if len(links) - len(by_child) != 1:
        raise ValueError("URDF must have a single root link")
    link, chain, seen = flange, [], set()
    while link != base:
        if link in seen or link not in by_child:
            raise ValueError(f"No valid chain from {base} to {flange}")
        seen.add(link)
        node = by_child[link]
        name, kind = node.get("name"), node.get("type")
        if (
            kind not in {"fixed", "revolute", "prismatic"}
            or node.find("mimic") is not None
        ):
            raise ValueError(f"Unsupported joint {name}: {kind} or mimic constraint")
        origin = node.find("origin")
        attrs = {} if origin is None else origin.attrib
        rotation = Rotation.from_euler("xyz", vector(attrs.get("rpy", "0 0 0"), 3))
        joint = Joint(name, kind, pose(attrs.get("xyz", "0 0 0"), rotation.as_quat()))
        if kind != "fixed":
            axis = node.find("axis")
            joint.axis = vector("1 0 0" if axis is None else axis.get("xyz"), 3)
            norm = np.linalg.norm(joint.axis)
            if norm == 0:
                raise ValueError(f"Zero joint axis: {name}")
            joint.axis /= norm
            limit = node.find("limit")
            if limit is None:
                raise ValueError(f"Missing joint limits: {name}")
            joint.bounds = tuple(vector([limit.get("lower"), limit.get("upper")], 2))
            if name in overrides:
                lower, upper = vector(overrides[name], 2)
                if lower < joint.bounds[0] or upper > joint.bounds[1]:
                    raise ValueError(f"Override expands URDF limits: {name}")
                joint.bounds = (lower, upper)
            velocity = float(limit.get("velocity", "nan"))
            joint.velocity = (
                velocity if np.isfinite(velocity) and velocity > 0 else None
            )
        chain.append(joint)
        link = node.find("parent").get("link")
    model = RobotModel(chain[::-1], tool)
    if set(overrides) - set(model.joint_names):
        raise ValueError("Limit override references an unknown joint")
    return model
