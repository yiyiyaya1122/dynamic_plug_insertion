"""SI frames for the nominal washer-line insertion workcell.

Units are metres, seconds, radians, newtons, and newton-metres.
Quaternions are ``xyzw``. ``T_parent_child`` maps child coordinates into the
parent, so ``T_base_tcp = T_base_flange @ T_flange_tcp``. The flange-to-TCP
translation is applied in that product once.

``world`` is the MuJoCo world, Z up. At the nominal mount it coincides with
``base`` (the robot base). ``flange`` is Rizon ``link7``. ``force_sensor`` is
fixed to the flange with zero offset. ``tcp`` and the plug nose share an origin
one tool length along flange +Z. ``conveyor`` moves on world +Y. ``socket`` has
its origin at the hole mouth; socket +X points into the bore, which is world +X
when the tool quaternion maps flange +Z onto world +X.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def as_vec3(value) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite 3-vector")
    return vector


def normalize(vector) -> np.ndarray:
    vector = as_vec3(vector)
    length = float(np.linalg.norm(vector))
    if length == 0:
        raise ValueError("Cannot normalize a zero vector")
    return vector / length


def xyzw_to_wxyz(xyzw) -> np.ndarray:
    quaternion = np.asarray(xyzw, dtype=float)
    if quaternion.shape != (4,):
        raise ValueError("Expected an xyzw quaternion")
    return quaternion[[3, 0, 1, 2]]


def wxyz_to_xyzw(wxyz) -> np.ndarray:
    quaternion = np.asarray(wxyz, dtype=float)
    if quaternion.shape != (4,):
        raise ValueError("Expected a wxyz quaternion")
    return quaternion[[1, 2, 3, 0]]


def transform(translation, quaternion_xyzw) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=float)).as_matrix()
    result[:3, 3] = as_vec3(translation)
    return result


def translation_of(matrix) -> np.ndarray:
    return np.asarray(matrix, dtype=float)[:3, 3].copy()


def quaternion_xyzw_of(matrix) -> np.ndarray:
    return Rotation.from_matrix(np.asarray(matrix, dtype=float)[:3, :3]).as_quat()


def world_rotation_error(current_xyzw, target_xyzw) -> np.ndarray:
    """Rotvec, in world, that rotates the current frame onto the target."""
    current = Rotation.from_quat(np.asarray(current_xyzw, dtype=float))
    target = Rotation.from_quat(np.asarray(target_xyzw, dtype=float))
    return (target * current.inv()).as_rotvec()


def transport_wrench(force, torque, point_from_to):
    """Move a wrench from point A to point B in the same coordinate frame.

    ``point_from_to`` is the vector from A to B. Force is unchanged and
    ``torque_B = torque_A - r_A→B × force``.
    """
    force = as_vec3(force)
    torque = as_vec3(torque)
    offset = as_vec3(point_from_to)
    return force.copy(), torque - np.cross(offset, force)


def rotate_wrench(force, torque, rotation_world_from_frame):
    """Express a wrench at the same point in the given frame."""
    rotation = np.asarray(rotation_world_from_frame, dtype=float)
    return rotation.T @ as_vec3(force), rotation.T @ as_vec3(torque)


def project_axes(vector, axis) -> tuple[float, np.ndarray]:
    """Return the scalar along ``axis`` and the perpendicular residual."""
    axis = normalize(axis)
    vector = as_vec3(vector)
    axial = float(np.dot(vector, axis))
    return axial, vector - axial * axis
