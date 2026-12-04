"""Recessed three-slot socket faces built from non-overlapping solid strips."""
from __future__ import annotations

import numpy as np


def add_socket_face(socket, feature, mujoco, *, name="vision_cn3", connector=None):
    if feature["socket_type"] != "cn3":
        raise ValueError(f"No simulated face for {feature['socket_type']}")
    origin = np.asarray(feature["face_offset_m"], dtype=float)
    centers = ((0., .012), (-.012, -.006), (.012, -.006))
    angles = (0., 30., -30.)
    half_width, half_height, cavity_depth = .0019, .005, .006
    if connector is not None:
        centers = connector["blade_centers_m"]
        angles = connector["blade_angles_deg"]
        half_width = connector["slot_half_width_m"]
        half_height = connector["slot_half_height_m"]
        cavity_depth = connector["socket_depth_m"]
    step = .0005
    coords = np.arange(-49, 50)*step
    yy, zz = np.meshgrid(coords, coords)
    solid = np.ones(yy.shape, bool)
    for (y, z), angle in zip(centers, angles):
        a = np.radians(angle)
        u, v = yy-y, zz-z
        solid &= ~((abs(u*np.cos(a)+v*np.sin(a)) < half_width) &
                   (abs(-u*np.sin(a)+v*np.cos(a)) < half_height))

    def box(suffix, offset, size, gray):
        physical = connector is not None
        return socket.add_geom(
            name=f"{name}_{suffix}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(origin+offset).tolist(), size=size, rgba=[gray, gray, gray, 1],
            contype=2 if physical else 0, conaffinity=1 if physical else 0,
            density=250 if physical else 0,
            friction=connector["friction"] if physical else [0.0, 0.0, 0.0],
            solref=[.009, 1.0], solimp=[.90, .95, .001, .5, 2.0],
        )

    half = coords.size*step/2
    box("cavity", [cavity_depth+.001, 0, 0], [.001, half, half], .025)
    thickness = cavity_depth if connector is not None else .001
    start = 0
    for end in range(1, len(coords)+1):
        if end < len(coords) and np.array_equal(solid[end], solid[start]):
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, solid[start], False]))
        for left, right in edges.reshape(-1, 2):
            box(f"face_{start}_{left}", [thickness/2, (coords[left]+coords[right-1])/2,
                                        (coords[start]+coords[end-1])/2],
                [thickness/2, (right-left)*step/2, (end-start)*step/2], .87)
        start = end
