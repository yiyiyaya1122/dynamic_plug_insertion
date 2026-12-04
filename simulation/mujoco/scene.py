"""Build the Rizon and three-blade connector on the workcell slide."""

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


def _contact(geom, friction):
    geom.friction = list(friction)
    geom.condim = 3
    geom.contype = 1
    geom.conaffinity = 1
    geom.solref = [0.012, 1.0]
    geom.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
    geom.density = 250


def _connector(body, geometry, mujoco, *, seated=False):
    from simulation.mujoco.line_scene import _box

    prefix = "seated" if seated else "plug"
    length = float(geometry["blade_length_m"])
    for index, ((u, v), angle) in enumerate(zip(geometry["blade_centers_m"], geometry["blade_angles_deg"])):
        blade = body.add_geom(
            name=f"{prefix}_blade_{index}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[geometry["blade_half_width_m"], geometry["blade_half_height_m"], length/2],
            pos=[u, v, -length/2], quat=np.roll(Rotation.from_euler("z", angle, degrees=True).as_quat(), 1),
            rgba=[.78, .67, .39, 0 if seated else 1], density=0,
        )
        if not seated:
            _contact(blade, geometry["friction"])
            blade.contype, blade.conaffinity = 1, 2
            blade.density = 400
    _box(body, f"{prefix}_plug_shell" if seated else "held_plug_shell",
         [.018, .020, .013], [0, 0, -length-.013], [.89, .72, .29, 0 if seated else 1], mujoco)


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
    link7 = spec.body("link7")
    link7.add_site(name="force_sensor", pos=[0, 0, 0], size=[0.002, 0, 0])
    plug = link7.add_body(name="plug", pos=[0, 0, tool_z])
    plug.gravcomp = 1
    from simulation.mujoco.socket_faces import add_socket_face

    _connector(plug, geometry, mujoco)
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
    seated = socket.add_body(name="seated_plug", pos=[0, 0, 0])
    _connector(seated, geometry, mujoco, seated=True)
    add_socket_face(socket, {"socket_type": "cn3", "face_offset_m": [0, 0, 0]}, mujoco,
                    name="cn3_socket", connector=geometry)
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
            include_face=False,
        )
    if with_line:
        from simulation.mujoco.line_scene import (
            _add_free_cord, add_line, add_task_socket_panel, add_tool_visuals,
        )

        add_line(spec, mujoco, task_scene=True)
        add_tool_visuals(spec, link7, mujoco, cameras[0] if cameras else None)
        _add_free_cord(spec, mujoco)
        add_task_socket_panel(socket, [0, 0, 0], mujoco)
    for geom in spec.geoms:
        name = geom.name or ""
        if name.startswith("panel_0_"):
            geom.rgba[3] = 0
        if not name.startswith(("plug_blade_", "cn3_socket_")):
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
