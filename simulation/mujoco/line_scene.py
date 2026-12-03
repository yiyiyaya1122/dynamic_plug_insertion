"""Stadium line, three socket families, and the three station arms in MuJoCo.

The path, station hinge, and socket offsets follow robot_web/robot.js. Washer and
panel bodies are the same layout with fewer parts. Arm meshes come from the
existing MJCF and URDF files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
LINE_LEFT = 1.04
LINE_RADIUS = 2.30
LINE_HALF = 3.50
LINE_COUNT = 12
LINE_SPEED = 0.018
PERIMETER = 4 * LINE_HALF + 2 * np.pi * LINE_RADIUS
FACE_X = 0.65
HINGE_Z = 0.48 + 0.155
WASHER_TOP_Z = 0.24
PANEL_LENGTH = 0.155
SOCKETS = {
    "flat2": -0.090,
    "cn3": 0.0,
    "eu2": 0.090,
}
ROBOTS = {
    "flexiv_rizon4": {
        "joints": [f"joint{i}" for i in range(1, 8)],
        "flange": "link7",
        "replay": ROOT / "robot_web/replay.json",
        "seed": np.array([0.3, -0.6, 0.1, 2.4, 0.4, 3.1, 1.5]),
    },
    "dobot_pulsa7": {
        "joints": [f"J{i}" for i in range(1, 7)],
        "flange": "flange",
        "replay": ROOT / "robot_web/replays/dobot_pulsa7/replay.json",
        "seed": np.radians([-35, -15, 135, -50, -45, 130]),
    },
    "aubo_is7(FT)": {
        "joints": [
            "shoulder_joint", "upperArm_joint", "foreArm_joint",
            "wrist1_joint", "wrist2_joint", "wrist3_joint",
        ],
        "flange": "wrist3_Link",
        "replay": ROOT / "robot_web/replays/aubo_is7(FT)/replay.json",
        "seed": np.radians([10, -40, -105, 30, -80, 70]),
    },
}


def path_at(distance):
    """Return x, y, yaw of the stadium centerline. Yaw faces the machine outward."""
    straight = 2 * LINE_HALF
    arc = np.pi * LINE_RADIUS
    s = float(distance) % PERIMETER
    if s < straight:
        return LINE_LEFT, s - LINE_HALF, 0.0
    s -= straight
    if s < arc:
        angle = s / LINE_RADIUS
        return LINE_LEFT + LINE_RADIUS * (1 - np.cos(angle)), LINE_HALF + LINE_RADIUS * np.sin(angle), -angle
    s -= arc
    if s < straight:
        return LINE_LEFT + 2 * LINE_RADIUS, LINE_HALF - s, -np.pi
    angle = (s - straight) / LINE_RADIUS
    return (
        LINE_LEFT + LINE_RADIUS * (1 + np.cos(angle)),
        -LINE_HALF - LINE_RADIUS * np.sin(angle),
        -np.pi - angle,
    )


def machine_distance(phase, index):
    return LINE_HALF + float(phase) + index * PERIMETER / LINE_COUNT


def hinge_pose(distance, swing):
    x, y, yaw = path_at(distance)
    local_x = FACE_X - LINE_LEFT
    pos = np.array([
        x + np.cos(yaw) * local_x,
        y + np.sin(yaw) * local_x,
        HINGE_Z,
    ])
    ca, sa = np.cos(yaw), np.sin(yaw)
    c, s = np.cos(swing), np.sin(swing)
    rotation = np.array([
        [ca * c, -sa, -ca * s],
        [sa * c, ca, -sa * s],
        [s, 0.0, c],
    ])
    xyzw = Rotation.from_matrix(rotation).as_quat()
    return pos, np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _box(body, name, size, pos, rgba, mujoco):
    geom = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=rgba)
    geom.density = 0
    geom.contype = 0
    geom.conaffinity = 0
    return geom


def add_line(spec, mujoco):
    """Add the circulating washers, panels, sockets, and rail. No new joints."""
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), 960)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), 540)
    spec.worldbody.add_light(pos=[1.5, -2.0, 3.0], dir=[-0.2, 0.3, -1.0])
    floor = spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[8, 8, 0.1], pos=[2.2, 0, -0.9],
        rgba=[0.10, 0.15, 0.19, 1],
    )
    floor.contype = 0
    floor.conaffinity = 0
    sections = 48
    for index in range(sections):
        x, y, yaw = path_at((index + 0.5) * PERIMETER / sections)
        rail = spec.worldbody.add_geom(
            name=f"rail_{index}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.04, PERIMETER / sections * 0.55, 0.025],
            pos=[x + np.cos(yaw) * (FACE_X + 0.095 - LINE_LEFT), y + np.sin(yaw) * (FACE_X + 0.095 - LINE_LEFT), 0.70],
            quat=yaw_quat(yaw).tolist(), rgba=[0.89, 0.50, 0.16, 1],
        )
        rail.contype = 0
        rail.conaffinity = 0
    enamels = ([0.80, 0.83, 0.83, 1], [0.70, 0.76, 0.80, 1], [0.83, 0.80, 0.76, 1])
    for index in range(LINE_COUNT):
        washer = spec.worldbody.add_body(name=f"washer_{index}", mocap=True, pos=[0, 0, 0.2])
        _box(washer, f"washer_{index}_body", [0.30, 0.30, 0.40], [0, 0, 0], enamels[index % 3], mujoco)
        _box(washer, f"washer_{index}_door", [0.02, 0.22, 0.22], [0.32, 0, 0.05], [0.12, 0.21, 0.25, 1], mujoco)
        panel = spec.worldbody.add_body(name=f"panel_{index}", mocap=True, pos=[0, 0, 0.6])
        _box(panel, f"panel_{index}_board", [0.018, 0.14, 0.05], [0.02, 0, -PANEL_LENGTH], [0.69, 0.75, 0.73, 1], mujoco)
        for name, offset in SOCKETS.items():
            _box(
                panel, f"panel_{index}_{name}", [0.006, 0.028, 0.028],
                [0.012, offset, -PANEL_LENGTH], [0.91, 0.89, 0.83, 1], mujoco,
            )
    plug = spec.worldbody.add_body(name="held_plug", mocap=True, pos=[0.4, -0.1, 0.48])
    _box(plug, "plug_flat2", [0.012, 0.016, 0.008], [0, 0, 0], [0.94, 0.76, 0.44, 1], mujoco)
    _box(plug, "plug_cn3", [0.012, 0.018, 0.016], [0, 0, 0], [0.83, 0.74, 0.38, 1], mujoco)
    _box(plug, "plug_eu2", [0.012, 0.020, 0.010], [0, 0, 0], [0.95, 0.84, 0.55, 1], mujoco)


def bind_line_view(model, mujoco):
    """Cache mocap ids. The returned object only moves display bodies."""
    def mocap(name):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        return int(model.body_mocapid[body])

    plug_geoms = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"plug_{name}") for name in SOCKETS
    ]
    for geom in plug_geoms:
        model.geom_rgba[geom, 3] = 0
    return {
        "washer": [mocap(f"washer_{index}") for index in range(LINE_COUNT)],
        "panel": [mocap(f"panel_{index}") for index in range(LINE_COUNT)],
    }


def update_task_line(view, data, mouth, time_s, washer_phase_m, washer_speed_m_s):
    """Move background carriers on their own profile. Lock panel 0 to the physical mouth.

    Panel swing is not applied. The physical socket has no swing joint.
    """
    phase = float(washer_phase_m) + float(washer_speed_m_s) * float(time_s)
    for index in range(LINE_COUNT):
        distance = machine_distance(phase, index)
        x, y, yaw = path_at(distance)
        data.mocap_pos[view["washer"][index]] = [x, y, WASHER_TOP_Z - 0.42]
        data.mocap_quat[view["washer"][index]] = yaw_quat(yaw)
        position, quaternion = hinge_pose(distance, 0.0)
        data.mocap_pos[view["panel"][index]] = position
        data.mocap_quat[view["panel"][index]] = quaternion
    mouth = np.asarray(mouth, dtype=float)
    data.mocap_pos[view["panel"][0]] = mouth + np.array([-0.012, 0.0, PANEL_LENGTH])
    data.mocap_quat[view["panel"][0]] = [1.0, 0.0, 0.0, 0.0]


def place_line(model, data, phase, swing, active_socket, plug_position, plug_quat, mujoco, hide_station_panel=False):
    for index in range(LINE_COUNT):
        distance = machine_distance(phase, index)
        x, y, yaw = path_at(distance)
        washer_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"washer_{index}")]
        data.mocap_pos[washer_id] = [x, y, WASHER_TOP_Z - 0.42]
        data.mocap_quat[washer_id] = yaw_quat(yaw)
        panel_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"panel_{index}")]
        pos, quat = hinge_pose(distance, swing if index == 0 else 0.15 * np.sin(index))
        data.mocap_pos[panel_id] = pos
        data.mocap_quat[panel_id] = quat
        for name in SOCKETS:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"panel_{index}_{name}")
            highlight = index == 0 and name == active_socket and not hide_station_panel
            model.geom_rgba[geom] = [0.06, 0.90, 0.70, 1] if highlight else [0.91, 0.89, 0.83, 1]
            if index == 0 and hide_station_panel:
                model.geom_rgba[geom, 3] = 0
        if hide_station_panel:
            board = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"panel_{index}_board")
            if index == 0:
                model.geom_rgba[board, 3] = 0
    plug_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "held_plug")]
    if plug_position is None:
        model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "plug_flat2"), 3] = 0
        model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "plug_cn3"), 3] = 0
        model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "plug_eu2"), 3] = 0
        return
    data.mocap_pos[plug_id] = plug_position
    data.mocap_quat[plug_id] = plug_quat
    for name in SOCKETS:
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"plug_{name}")
        model.geom_rgba[geom, 3] = 1.0 if name == active_socket else 0.0


def robot_spec(robot_id):
    import mujoco

    if robot_id == "flexiv_rizon4":
        spec = mujoco.MjSpec.from_file(str(ROOT / "robot_models/flexiv_rizon4/flexiv_rizon4.xml"))
        for key in list(spec.keys):
            spec.delete(key)
        return spec
    if robot_id == "dobot_pulsa7":
        meshdir = ROOT / "robot_models/dobot_pulsa7/meshes"
        source = ROOT / "robot_models/dobot_pulsa7/pulsa7.urdf"
        text = source.read_text().replace("package://dobot_pulsa7_description/meshes/", "")
        text = text.replace(
            '<robot name="dobot_pulsa7_cad">',
            '<robot name="dobot_pulsa7_cad"><mujoco><compiler meshdir="'
            + str(meshdir) + '" discardvisual="false" inertiafromgeom="true"/></mujoco>',
            1,
        )
    else:
        meshdir = ROOT / "robot_models/aubo_is7(FT)/meshes/aubo_iS7/collision"
        source = ROOT / "robot_models/aubo_is7(FT)/urdf/aubo_iS7.urdf"
        text = source.read_text().replace("package://aubo_description/meshes/aubo_iS7/collision/", "")
        text = text.replace(
            "<robot  name=\"aubo_iS7\">",
            "<robot name=\"aubo_iS7\"><mujoco><compiler meshdir=\""
            + str(meshdir) + "\" discardvisual=\"true\"/></mujoco>",
            1,
        )
    temporary = Path("/tmp") / f"line-show-{robot_id}.urdf"
    temporary.write_text(text)
    spec = mujoco.MjSpec.from_file(str(temporary))
    for body in spec.bodies:
        if float(body.mass) <= 0:
            body.mass = 1.0
            body.inertia[:] = [0.01, 0.01, 0.01]
    return spec


def build_show_model(robot_id):
    import mujoco

    spec = robot_spec(robot_id)
    spec.compiler.discardvisual = False
    spec.option.gravity[:] = [0, 0, 0]
    add_line(spec, mujoco)
    model = spec.compile()
    data = mujoco.MjData(model)
    joints = []
    for name in ROBOTS[robot_id]["joints"]:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0:
            raise RuntimeError(f"{robot_id} is missing joint {name}")
        joints.append(joint)
    return model, data, np.array([model.jnt_qposadr[joint] for joint in joints], dtype=int)


_ARMS = {}


def _station_arm(robot_id):
    from robot_models.station_kinematics import StationArm

    if robot_id not in _ARMS:
        if robot_id == "dobot_pulsa7":
            _ARMS[robot_id] = StationArm(
                ROOT / "robot_models/dobot_pulsa7/pulsa7.urdf", "flange", [-35, -15, 135, -50, -45, 130]
            )
        else:
            _ARMS[robot_id] = StationArm(
                ROOT / "robot_models/aubo_is7(FT)/urdf/aubo_iS7.urdf", "wrist3_Link",
                [10, -40, -105, 30, -80, 70], elbow_degrees=162,
            )
    return _ARMS[robot_id]


def track_configuration(robot_id, q, tcp, flange_rotation):
    """Move q onto the recorded TCP and flange rotation. q is updated in place."""
    q = np.asarray(q, dtype=float)
    tcp = np.asarray(tcp, dtype=float)
    flange_rotation = np.asarray(flange_rotation, dtype=float)
    if robot_id == "flexiv_rizon4":
        from simulation.kinematic import rizon_replay

        try:
            rizon_replay.solve(q, tcp, flange_rotation)
        except ValueError:
            from rwa.model import pose
            from rwa.registry import load_robot

            solution = load_robot("flexiv_rizon4")[0].inverse_kinematics(
                pose(tcp, Rotation.from_matrix(flange_rotation).as_quat()), max_nfev=200,
            )
            if solution["status"] != "pose_found":
                raise ValueError(solution["status"])
            q[:] = solution["q"]
        return q
    arm = _station_arm(robot_id)
    converged = False
    for _ in range(12):
        frames, tip = arm.forward(q)
        residual = np.r_[
            tcp - tip,
            Rotation.from_matrix(flange_rotation @ frames[-1][:3, :3].T).as_rotvec(),
        ]
        if np.linalg.norm(residual) < 1e-5:
            converged = True
            break
        axes = np.einsum("ijk,ik->ij", frames[1:7, :3, :3], arm.axis)
        jac = np.vstack([np.cross(axes, tip - frames[1:7, :3, 3]).T, axes.T])
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-7 * np.eye(6), residual)
        q[:] = np.clip(q + delta, *arm.limits.T)
    if converged:
        return q
    from scipy.optimize import least_squares

    solved = least_squares(
        lambda angles: _arm_residual(arm, angles, tcp, flange_rotation),
        q, bounds=(arm.limits[:, 0], arm.limits[:, 1]), method="dogbox", max_nfev=80,
    )
    q[:] = solved.x
    return q


def _arm_residual(arm, angles, tcp, flange_rotation):
    frames, tip = arm.forward(angles)
    return np.r_[
        tcp - tip,
        Rotation.from_matrix(flange_rotation @ frames[-1][:3, :3].T).as_rotvec(),
    ]
