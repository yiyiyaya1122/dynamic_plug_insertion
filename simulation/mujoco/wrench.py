"""External contact wrench on a body, expressed at a chosen world point."""

from __future__ import annotations

import numpy as np


def contact_wrench(model, data, body_id, point_world, *, geometry_forces=None):
    """Force and torque applied to ``body_id`` by contacts, about ``point_world``.

    ``mj_contactForce`` stores a non-negative normal force in the contact frame.
    In MuJoCo 3.3 the contact normal points from geom1 toward geom2, and
    ``frame.T @ force`` is the repulsive force on geom2. The equal-and-opposite
    force is used when the body is geom1.
    """
    import mujoco

    force = np.zeros(3)
    torque = np.zeros(3)
    point_world = np.asarray(point_world, dtype=float)
    for index in range(data.ncon):
        contact = data.contact[index]
        body_1 = int(model.geom_bodyid[contact.geom1])
        body_2 = int(model.geom_bodyid[contact.geom2])
        if body_id not in (body_1, body_2):
            continue
        raw = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, raw)
        on_second = np.array(contact.frame, dtype=float).reshape(3, 3).T @ raw[:3]
        torque_on_second = np.array(contact.frame, dtype=float).reshape(3, 3).T @ raw[3:]
        if body_2 == body_id:
            contact_force, contact_torque = on_second, torque_on_second
        else:
            contact_force, contact_torque = -on_second, -torque_on_second
        if geometry_forces is not None:
            geom_id = contact.geom2 if body_2 == body_id else contact.geom1
            if geom_id in geometry_forces:
                geometry_forces[geom_id] += contact_force
        arm = np.asarray(contact.pos, dtype=float) - point_world
        force += contact_force
        torque += contact_torque + np.cross(arm, contact_force)
    return force, torque
