"""Build the Rizon pin-and-socket scene from the workcell files."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class SceneIndex:
    model: object
    tcp: int
    force_sensor: int
    mouth: int
    flange: int
    plug: int
    arm_actuators: np.ndarray
    arm_qpos: np.ndarray
    arm_dof: np.ndarray
    slide_qpos: int
    slide_dof: int
    conveyor_actuator: int
    position_gain: np.ndarray
    velocity_gain: np.ndarray
    joint_limits: np.ndarray


def _ring(body, name, inner, outer, x0, x1, segments, friction, mujoco):
    if x1 - x0 <= 1e-6 or outer - inner <= 1e-6:
        return
    mid = 0.5 * (inner + outer)
    half_radial = 0.5 * (outer - inner)
    half_x = 0.5 * (x1 - x0)
    half_tangent = mid * np.tan(np.pi / segments) * 1.3
    center_x = 0.5 * (x0 + x1)
    for index in range(segments):
        angle = 2 * np.pi * index / segments
        quaternion = Rotation.from_euler("x", angle).as_quat()
        geom = body.add_geom(
            name=f"{name}_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[half_x, half_radial, half_tangent],
            pos=[center_x, mid * np.cos(angle), mid * np.sin(angle)],
            quat=[float(quaternion[3]), float(quaternion[0]), float(quaternion[1]), float(quaternion[2])],
        )
        _contact(geom, friction)


def _contact(geom, friction):
    geom.friction = list(friction)
    geom.condim = 3
    geom.contype = 1
    geom.conaffinity = 1
    geom.solref = [0.012, 1.0]
    geom.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
    geom.density = 250


def build_scene(spec_source: str, geometry: dict, mount_xyz, start_y, mount_error, with_line=False):
    """Compile a model. Robot link collision is disabled; the pin and socket collide."""
    import mujoco

    spec = mujoco.MjSpec.from_file(spec_source)
    for key in list(spec.keys):
        spec.delete(key)
    spec.option.timestep = float(geometry["physics_period_s"])
    base = spec.body("base")
    base.pos[:] = np.asarray(mount_xyz, dtype=float) + np.asarray(base.pos)

    tool_z = float(geometry["tool_z_m"])
    radius = float(geometry["pin_radius_m"])
    length = float(geometry["pin_length_m"])
    friction = geometry["friction"]
    link7 = spec.body("link7")
    link7.add_site(name="force_sensor", pos=[0, 0, 0], size=[0.002, 0, 0])
    plug = link7.add_body(name="plug", pos=[0, 0, tool_z])
    plug.gravcomp = 1
    shank_half = 0.5 * (length - radius)
    shank = plug.add_geom(
        name="pin_shank",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, shank_half, 0],
        pos=[0, 0, -(length + radius) / 2],
    )
    nose = plug.add_geom(
        name="pin_nose",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        pos=[0, 0, -radius],
    )
    for geom in (shank, nose):
        _contact(geom, friction)
        geom.density = 400
    plug.add_site(name="tcp", pos=[0, 0, 0], size=[0.002, 0, 0])

    panel = np.asarray(mount_error, dtype=float) + np.array(
        [geometry["panel_x_m"], 0.0, geometry["panel_z_m"]]
    )
    carriage = spec.worldbody.add_body(name="socket_carriage", pos=[0, float(start_y), 0])
    slide = carriage.add_joint(
        name="conveyor_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0]
    )
    slide.range = [-0.5, 0.5]
    slide.damping = 1.0
    socket = carriage.add_body(name="socket", pos=panel.tolist())
    socket.add_site(name="socket_mouth", pos=[0, 0, 0], size=[0.002, 0, 0])
    hole = radius + float(geometry["radial_clearance_m"])
    segments = int(geometry["bore_segments"])
    _ring(
        socket, "face", hole, float(geometry["outer_radius_m"]),
        -float(geometry["face_thickness_m"]), 0.0, segments, friction, mujoco,
    )
    chamfer = float(geometry["chamfer_radial_m"])
    if chamfer > 0:
        _ring(socket, "chamfer", hole, hole + chamfer, 0.0, chamfer, segments, friction, mujoco)
        bore_start = chamfer
    else:
        bore_start = 0.0
    _ring(
        socket, "bore", hole, hole + 0.004, bore_start,
        float(geometry["bore_depth_m"]), segments, friction, mujoco,
    )
    cameras = []
    if geometry.get("cameras"):
        from interfaces.vision import load_camera
        from simulation.mujoco.cameras import add_cameras

        cameras = [load_camera(item) for item in geometry["cameras"]]
        add_cameras(
            spec,
            cameras,
            geometry.get("vision_feature"),
            mujoco,
        )
    cn3_follow = geometry.get("mode") == "follow_only" and (
        geometry.get("vision_feature", {}).get("socket_type") == "cn3"
    )
    if with_line:
        from simulation.mujoco.line_scene import add_line

        add_line(spec, mujoco, task_scene=True)
        if cn3_follow:
            from simulation.mujoco.line_scene import _add_free_cord, _box, add_task_socket_panel, add_tool_visuals

            add_tool_visuals(spec, link7, mujoco, cameras[0] if cameras else None)
            _add_free_cord(spec, mujoco)
            _box(plug, "held_plug_shell", [0.018, 0.017, 0.016], [0, 0, -0.033],
                 [0.89, 0.72, 0.29, 1], mujoco)
            for index, (u, v, angle) in enumerate(((0, .013, 0), (-.010, -.006, -27.5), (.010, -.006, 27.5))):
                pin = _box(plug, f"held_plug_blade_{index}", [0.0015, 0.003, 0.009],
                           [u, v, -0.009], [0.73, 0.63, 0.44, 1], mujoco)
                tilt = np.radians(angle) / 2
                pin.quat = [np.cos(tilt), 0, 0, np.sin(tilt)]
            face = np.asarray(geometry["vision_feature"]["face_offset_m"], dtype=float)
            add_task_socket_panel(socket, face, mujoco)
    for geom in spec.geoms:
        name = geom.name or ""
        if cn3_follow and (
            name in {"pin_shank", "pin_nose"}
            or name.startswith(("face_", "bore_", "chamfer_", "panel_0_"))
        ):
            geom.rgba[3] = 0
        if name not in {"pin_shank", "pin_nose"} and not name.startswith(("face_", "bore_", "chamfer_")):
            geom.contype = 0
            geom.conaffinity = 0

    actuator = spec.add_actuator(name="conveyor_velocity", target="conveyor_slide")
    actuator.set_to_velocity(kv=120)
    actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
    actuator.ctrllimited = 1
    actuator.ctrlrange = [-0.2, 0.2]
    actuator.forcelimited = 1
    actuator.forcerange = [-80, 80]
    for name, kind in (("ft_force", mujoco.mjtSensor.mjSENS_FORCE), ("ft_torque", mujoco.mjtSensor.mjSENS_TORQUE)):
        sensor = spec.add_sensor()
        sensor.name = name
        sensor.type = kind
        sensor.objtype = mujoco.mjtObj.mjOBJ_SITE
        sensor.objname = "force_sensor"

    model = spec.compile()
    arm_actuators = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"joint{i}") for i in range(1, 8)],
        dtype=int,
    )
    arm_joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
    slide_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conveyor_slide")
    position_gain = model.actuator_gainprm[arm_actuators, 0].copy()
    velocity_gain = -model.actuator_biasprm[arm_actuators, 2].copy()
    return SceneIndex(
        model=model,
        tcp=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp"),
        force_sensor=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "force_sensor"),
        mouth=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "socket_mouth"),
        flange=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link7"),
        plug=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plug"),
        arm_actuators=arm_actuators,
        arm_qpos=np.array([model.jnt_qposadr[joint] for joint in arm_joints], dtype=int),
        arm_dof=np.array([model.jnt_dofadr[joint] for joint in arm_joints], dtype=int),
        slide_qpos=int(model.jnt_qposadr[slide_joint]),
        slide_dof=int(model.jnt_dofadr[slide_joint]),
        conveyor_actuator=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "conveyor_velocity"),
        position_gain=position_gain,
        velocity_gain=velocity_gain,
        joint_limits=model.jnt_range[arm_joints].copy(),
    ), spec
