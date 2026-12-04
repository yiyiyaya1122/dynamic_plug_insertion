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
# Face coordinates mirror robot_web/robot.js, in metres and degrees.
CONNECTOR_PINS = {
    "flat2": [(-0.007, 0, 0), (0.007, 0, 0)],
    "cn3": [(0, 0.013, 0), (-0.010, -0.006, -27.50), (0.010, -0.006, 27.50)],
    "eu2": [(-0.0095, 0, 0), (0.0095, 0, 0)],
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


def _cylinder(body, name, radius, half_depth, pos, rgba, mujoco):
    return body.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, half_depth, 0], pos=pos, quat=[2**-0.5, 0, 2**-0.5, 0],
        rgba=rgba, density=0, contype=0, conaffinity=0,
    )


def _cord(body, name, points, mujoco):
    for index, (start, end) in enumerate(zip(points, points[1:])):
        body.add_geom(
            name=f"{name}_{index}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[*start, *end], size=[0.005, 0, 0], rgba=[0.07, 0.08, 0.09, 1],
            density=0, contype=0, conaffinity=0,
        )


CORD_EXIT = np.array([-0.318, 0.03, 0.21])
FREE_CORD_SEGMENTS = 12


def _add_free_cord(spec, mujoco):
    for index in range(FREE_CORD_SEGMENTS):
        segment = spec.worldbody.add_body(name=f"free_cord_{index}", mocap=True, pos=[0, 0, -2])
        segment.add_geom(
            name=f"free_cord_geom_{index}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.005, 0.04, 0], rgba=[0.16, 0.17, 0.19, 1],
            density=0, contype=0, conaffinity=0,
        )


def _place_free_cord(model, data, washer_frame, plug_position, plug_quat, mujoco):
    if plug_position is not None:
        x, y, yaw = washer_frame
        start = np.array([x, y, WASHER_TOP_Z - 0.42]) + Rotation.from_euler("z", yaw).apply(CORD_EXIT)
        rotation = Rotation.from_quat(np.roll(plug_quat, -1))
        end = np.asarray(plug_position) + rotation.apply([0.0, -0.015, -0.035])
        t = np.linspace(0.0, 1.0, FREE_CORD_SEGMENTS + 1)[:, None]
        sag = np.array([0.0, 0.0, -0.16])
        points = (1 - t) * start + t * end + 4 * t * (1 - t) * sag
    for index in range(FREE_CORD_SEGMENTS):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"free_cord_{index}")
        if body < 0:
            return
        geom = model.body_geomadr[body]
        mocap = model.body_mocapid[body]
        if plug_position is None:
            data.mocap_pos[mocap] = [0, 0, -2]
            model.geom_rgba[geom, 3] = 0
            continue
        start, end = points[index:index + 2]
        direction = end - start
        # The capsule's local Z axis runs along the segment.
        quaternion = np.r_[np.cross([0, 0, 1], direction), np.linalg.norm(direction) + direction[2]]
        norm = np.linalg.norm(quaternion)
        data.mocap_quat[mocap] = np.roll(quaternion / norm, 1) if norm > 1e-10 else [0, 1, 0, 0]
        data.mocap_pos[mocap] = (start + end) / 2
        model.geom_size[geom, 1] = np.linalg.norm(direction) / 2
        model.geom_rgba[geom, 3] = 1


def _washer_details(washer, name, enamel, mujoco):
    trim = [0.20, 0.24, 0.27, 1]
    _box(washer, f"{name}_body", [0.30, 0.30, 0.40], [0, 0, 0], enamel, mujoco)
    _box(washer, f"{name}_base", [0.295, 0.295, 0.025], [0, 0, -0.375], trim, mujoco)
    _box(washer, f"{name}_lid", [0.305, 0.304, 0.012], [0, 0, 0.405], enamel, mujoco)
    _box(washer, f"{name}_fascia", [0.01, 0.286, 0.061], [0.303, 0, 0.313], trim, mujoco)
    _box(washer, f"{name}_display", [0.008, 0.079, 0.021], [0.315, 0.138, 0.314],
         [0.03, 0.20, 0.24, 1], mujoco)
    _cylinder(washer, f"{name}_dial", 0.033, 0.013, [0.319, -0.16, 0.313], enamel, mujoco)
    _cylinder(washer, f"{name}_door", 0.217, 0.022, [0.314, 0, 0.025], trim, mujoco)
    _cylinder(washer, f"{name}_door_rim", 0.202, 0.008, [0.338, 0, 0.025],
              [0.62, 0.69, 0.73, 1], mujoco)
    _cylinder(washer, f"{name}_glass", 0.175, 0.009, [0.347, 0, 0.025],
              [0.07, 0.16, 0.22, 1], mujoco)
    _box(washer, f"{name}_handle", [0.014, 0.013, 0.041], [0.362, 0.151, 0.025], trim, mujoco)
    _box(washer, f"{name}_backplate", [0.007, 0.235, 0.292], [-0.304, 0, 0.035], trim, mujoco)
    cord = [
        (-0.318, y, z - 0.43)
        for y, z in [(0.16, 0.70), (0.19, 0.54), (0.18, 0.35), (0.12, 0.295),
                     (0.05, 0.33), (0.025, 0.48), (0.03, 0.64)]
    ]
    cord[-1] = CORD_EXIT
    _cord(washer, f"{name}_cord", cord, mujoco)
    # Park the plug on the service cover, just above the cable exit.
    plug_center = CORD_EXIT + np.array([-0.011, 0.0, 0.018])
    _box(washer, f"{name}_parked_plug", [0.015, 0.017, 0.018],
         plug_center.tolist(), [0.87, 0.70, 0.29, 1], mujoco)
    steel = [0.77, 0.72, 0.56, 1]
    for socket_type, pins in CONNECTOR_PINS.items():
        for index, (u, v, angle) in enumerate(pins):
            pin_name = f"{name}_parked_{socket_type}_pin_{index}"
            pin_center = (plug_center + [-0.020, u, v]).tolist()
            if socket_type == "eu2":
                pin = _cylinder(washer, pin_name, 0.0024, 0.008, pin_center, steel, mujoco)
            else:
                pin = _box(washer, pin_name, [0.007, 0.0016, 0.004], pin_center, steel, mujoco)
                tilt = np.radians(angle) / 2
                pin.quat = [np.cos(tilt), np.sin(tilt), 0, 0]
            pin.rgba[3] = float(socket_type == "cn3")
    for index, y in enumerate((0.19, 0.03)):
        _box(washer, f"{name}_cable_clip_{index}", [0.010, 0.014, 0.008],
             [-0.32, y, 0.10], [0.69, 0.70, 0.67, 1], mujoco)
    _box(washer, f"{name}_pallet", [0.34, 0.345, 0.026], [0, 0, -0.427], trim, mujoco)


def _socket_details(panel, name, socket_type, offset, mujoco):
    """Build the face in strips with open apertures and a recessed cavity."""
    spacing = 0.001
    coordinates = np.arange(-27, 28) * spacing
    y, z = np.meshgrid(coordinates, coordinates)
    solid = np.ones(y.shape, dtype=bool)
    if socket_type == "eu2":
        for center, _, _ in CONNECTOR_PINS[socket_type]:
            solid &= (y - center)**2 + z**2 > 0.0035**2
    else:
        half_width, half_length = (0.002, 0.006) if socket_type == "flat2" else (0.0022, 0.0048)
        for center_y, center_z, angle in CONNECTOR_PINS[socket_type]:
            cosine, sine = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            dy, dz = y - center_y, z - center_z
            slot = (abs(dy * cosine + dz * sine) < half_width) & (
                abs(-dy * sine + dz * cosine) < half_length
            )
            solid &= ~slot
    _box(panel, f"{name}_cavity", [0.001, 0.0275, 0.0275],
         [0.015, offset, -PANEL_LENGTH], [0.027, 0.032, 0.038, 1], mujoco)
    start = 0
    for end in range(1, len(coordinates) + 1):
        if end < len(coordinates) and np.array_equal(solid[end], solid[start]):
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, solid[start], False]))
        for left, right in edges.reshape(-1, 2):
            center_y = (coordinates[left] + coordinates[right - 1]) / 2
            center_z = (coordinates[start] + coordinates[end - 1]) / 2
            _box(panel, f"{name}_face_{start}_{left}",
                 [0.0015, (right-left)*spacing/2, (end-start)*spacing/2],
                 [0.006, offset+center_y, -PANEL_LENGTH+center_z],
                 [0.90, 0.88, 0.81, 1], mujoco)
        start = end


def _add_outlet_panel(panel, prefix, mujoco, *, cn3_already_present=False):
    """Build the same trolley, hangers, backing and three outlets for each carrier."""
    trim = [0.35, 0.43, 0.46, 1]
    _box(panel, f"{prefix}_board", [0.010, 0.131, 0.045],
         [0.034, 0, -PANEL_LENGTH], trim, mujoco)
    for name, offset in SOCKETS.items():
        _box(panel, f"{prefix}_{name}", [0.004, 0.031, 0.030],
             [0.024, offset, -PANEL_LENGTH], [0.69, 0.75, 0.73, 1], mujoco)
        if name != "cn3":
            _socket_details(panel, f"{prefix}_{name}", name, offset, mujoco)
        elif not cn3_already_present:
            from simulation.mujoco.socket_faces import add_socket_face

            add_socket_face(panel, {"socket_type": "cn3", "face_offset_m": [0.006, offset, -PANEL_LENGTH]}, mujoco, name=f"{prefix}_cn3_opening")

    for side in (-1, 1):
        _box(panel, f"{prefix}_hanger_{side}", [0.008, 0.009, 0.083],
             [0.036, side * 0.098, -0.040], trim, mujoco)
    _box(panel, f"{prefix}_crossbar", [0.051, 0.107, 0.013],
         [0.059, 0, 0.056], trim, mujoco)
    # The trolley spans the rail underside, including when a panel tilts.
    _box(panel, f"{prefix}_trolley", [0.031, 0.038, 0.021],
         [0.098, 0, 0.070], [0.22, 0.28, 0.31, 1], mujoco)


def add_task_socket_panel(socket, face, mujoco):
    """Use the carrier assembly on the physical slide without duplicating CN3."""
    face = np.asarray(face, dtype=float)
    panel = socket.add_body(name="task_outlet_panel", pos=(face + [-0.006, 0, PANEL_LENGTH]).tolist())
    _add_outlet_panel(panel, "task_panel", mujoco, cn3_already_present=True)


def _conveyor_and_pedestal(spec, mujoco):
    belt_top = WASHER_TOP_Z - 0.42 - 0.453
    count = 96
    pitch = PERIMETER / count
    for index in range(count):
        x, y, yaw = path_at((index + 0.5) * pitch)
        deck = _box(spec.worldbody, f"belt_deck_{index}", [0.395, pitch * 0.60, 0.039],
                    [x, y, belt_top - 0.039], [0.18, 0.23, 0.27, 1], mujoco)
        deck.quat = yaw_quat(yaw).tolist()
        for side in (-1, 1):
            edge_x = x + side * 0.39 * np.cos(yaw)
            edge_y = y + side * 0.39 * np.sin(yaw)
            edge = _box(spec.worldbody, f"belt_edge_{index}_{side}", [0.015, pitch * 0.60, 0.033],
                        [edge_x, edge_y, belt_top - 0.038], [0.49, 0.57, 0.61, 1], mujoco)
            edge.quat = yaw_quat(yaw).tolist()
            if index % 4 == 0:
                _box(spec.worldbody, f"belt_leg_{index}_{side}", [0.027, 0.027, 0.10],
                     [edge_x, edge_y, -0.797], [0.31, 0.37, 0.41, 1], mujoco)

    base = spec.body("base") or spec.body("base_link")
    x, y, z = np.asarray(base.pos) if base is not None else (0, 0, 0)
    floor_z = -0.9
    for name, half_width, bottom, top, color in (
        ("foot", 0.28, floor_z, floor_z + 0.035, [0.31, 0.38, 0.42, 1]),
        ("column", 0.165, floor_z + 0.035, z - 0.045, [0.26, 0.32, 0.37, 1]),
        ("plate", 0.235, z - 0.045, z, [0.47, 0.56, 0.62, 1]),
    ):
        _box(spec.worldbody, f"robot_pedestal_{name}", [half_width, half_width, (top-bottom)/2],
             [x, y, (bottom+top)/2], color, mujoco)


def add_line(spec, mujoco, *, task_scene=False):
    """Add the circulating washers, panels, sockets, and rail. No new joints."""
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), 960)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), 540)
    spec.worldbody.add_light(
        pos=[1.5, -2.0, 3.0], dir=[-0.2, 0.3, -1.0],
        diffuse=[0.78, 0.80, 0.84], specular=[0.24, 0.24, 0.24],
    )
    spec.worldbody.add_light(
        pos=[-1.6, 2.4, 2.8], dir=[0.5, -0.3, -1.0],
        diffuse=[0.35, 0.38, 0.43], castshadow=False,
    )
    floor = spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[8, 8, 0.1], pos=[2.2, 0, -0.9],
        rgba=[0.10, 0.15, 0.19, 1],
    )
    floor.contype = 0
    floor.conaffinity = 0
    _conveyor_and_pedestal(spec, mujoco)
    sections = 96
    for index in range(sections):
        x, y, yaw = path_at((index + 0.5) * PERIMETER / sections)
        rail = spec.worldbody.add_geom(
            name=f"rail_{index}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.04, PERIMETER / sections * 0.59, 0.025],
            pos=[x + np.cos(yaw) * (FACE_X + 0.095 - LINE_LEFT), y + np.sin(yaw) * (FACE_X + 0.095 - LINE_LEFT), 0.70],
            quat=yaw_quat(yaw).tolist(), rgba=[0.89, 0.50, 0.16, 1],
        )
        rail.contype = 0
        rail.conaffinity = 0
    enamels = ([0.80, 0.83, 0.83, 1], [0.70, 0.76, 0.80, 1], [0.83, 0.80, 0.76, 1])
    for index in range(LINE_COUNT):
        washer = spec.worldbody.add_body(name=f"washer_{index}", mocap=True, pos=[0, 0, 0.2])
        _washer_details(washer, f"washer_{index}", enamels[index % 3], mujoco)
        panel = spec.worldbody.add_body(name=f"panel_{index}", mocap=True, pos=[0, 0, 0.6])
        _add_outlet_panel(panel, f"panel_{index}", mujoco)
    if not task_scene:
        _add_free_cord(spec, mujoco)
    plug = spec.worldbody.add_body(name="held_plug", mocap=True, pos=[0.4, -0.1, 0.48])
    for name in SOCKETS:
        _box(plug, f"plug_{name}", [0.018, 0.017, 0.018], [0, 0, -0.031],
             [0.89, 0.72, 0.29, 1], mujoco)
        for index, (u, v, tilt) in enumerate(CONNECTOR_PINS[name]):
            steel = [0.78, 0.71, 0.53, 1]
            pin_name = f"plug_{name}_pin_{index}"
            if name == "eu2":
                pin = _cylinder(plug, pin_name, 0.0024, 0.008, [u, v, -0.008], steel, mujoco)
                pin.quat = [1, 0, 0, 0]
            else:
                pin = _box(plug, pin_name, [0.0015, 0.003, 0.007], [u, v, -0.008], steel, mujoco)
                pin.quat = yaw_quat(np.radians(tilt)).tolist()


def _plug_geoms(model, mujoco):
    return {
        name: [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            for geom_name in [f"plug_{name}", *(
                f"plug_{name}_pin_{index}" for index in range(len(CONNECTOR_PINS[name]))
            )]
        ]
        for name in SOCKETS
    }


def add_tool_visuals(spec, flange, mujoco, camera=None):
    trim = [0.21, 0.27, 0.31, 1]
    plate = _cylinder(flange, "tool_adapter", 0.029, 0.016, [0, 0, 0.017], trim, mujoco)
    plate.quat = [1, 0, 0, 0]
    _box(flange, "gripper_body", [0.024, 0.021, 0.016], [0, 0, 0.048], trim, mujoco)
    for side in (-1, 1):
        _box(flange, f"gripper_jaw_{side}", [0.005, 0.011, 0.018],
             [side * 0.018, 0, 0.076], [0.64, 0.48, 0.33, 1], mujoco)
    if camera is not None and camera.mount == "wrist":
        parent = spec.body(camera.parent_body)
        transform = camera.matrix()
        xyz = camera.xyz_m
        offset = transform[:3, :3] @ np.array([0, 0, -0.010])
        housing_center = xyz + offset
        housing = _box(parent, "d405_housing", [0.022, 0.012, 0.009], housing_center.tolist(),
                       [0.70, 0.74, 0.77, 1], mujoco)
        housing.quat = np.roll(camera.quaternion_xyzw, 1).tolist()
        face = _box(parent, "d405_front", [0.020, 0.010, 0.001],
                    (xyz - transform[:3, 2] * 0.0015).tolist(), [0.09, 0.12, 0.15, 1], mujoco)
        face.quat = housing.quat
        anchor = np.array([0.024, 0.0, 0.018])
        direction = housing_center - anchor
        bracket = _cylinder(parent, "d405_mount", 0.008, np.linalg.norm(direction)/2,
                            ((anchor+housing_center)/2).tolist(), trim, mujoco)
        rotation, _ = Rotation.align_vectors([direction / np.linalg.norm(direction)], [[0, 0, 1]])
        bracket.quat = np.roll(rotation.as_quat(), 1).tolist()
        for index, x in enumerate((-0.013, 0.0, 0.013)):
            lens_pos = xyz + transform[:3, :3] @ np.array([x, 0, -0.0007])
            lens = _cylinder(parent, f"d405_lens_{index}", 0.0036, 0.001,
                             lens_pos.tolist(), [0.06, 0.18, 0.24, 1], mujoco)
            lens.quat = housing.quat


def bind_line_view(model, mujoco):
    """Cache mocap ids. The returned object only moves display bodies."""
    def mocap(name):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        return int(model.body_mocapid[body])

    for geoms in _plug_geoms(model, mujoco).values():
        model.geom_rgba[geoms, 3] = 0
    _set_parked_plug(model, 0, "cn3", False, mujoco)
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


def update_task_cord(model, data, time_s, washer_phase_m, washer_speed_m_s, plug_position, plug_rotation, mujoco):
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "free_cord_0") < 0:
        return
    phase = float(washer_phase_m) + float(washer_speed_m_s) * float(time_s)
    washer = path_at(machine_distance(phase, 0))
    quat = np.roll(Rotation.from_matrix(plug_rotation).as_quat(), 1)
    _place_free_cord(model, data, washer, plug_position, quat, mujoco)


def _set_parked_plug(model, index, socket_type, visible, mujoco):
    def set_alpha(suffix, alpha):
        name = f"washer_{index}_parked_{suffix}"
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        model.geom_rgba[geom, 3] = float(alpha)

    set_alpha("plug", visible)
    for name, pins in CONNECTOR_PINS.items():
        for pin in range(len(pins)):
            set_alpha(f"{name}_pin_{pin}", visible and name == socket_type)


def place_line(model, data, phase, swing, active_socket, plug_position, plug_quat, mujoco, hide_station_panel=False):
    for index in range(LINE_COUNT):
        distance = machine_distance(phase, index)
        x, y, yaw = path_at(distance)
        washer_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"washer_{index}")]
        data.mocap_pos[washer_id] = [x, y, WASHER_TOP_Z - 0.42]
        data.mocap_quat[washer_id] = yaw_quat(yaw)
        panel_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"panel_{index}")
        panel_id = model.body_mocapid[panel_body]
        pos, quat = hinge_pose(distance, swing if index == 0 else 0.15 * np.sin(index))
        data.mocap_pos[panel_id] = pos
        data.mocap_quat[panel_id] = quat
        if index == 0:
            first = model.body_geomadr[panel_body]
            count = model.body_geomnum[panel_body]
            model.geom_rgba[first:first + count, 3] = float(not hide_station_panel)
    plug_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "held_plug")]
    if plug_position is not None:
        data.mocap_pos[plug_id] = plug_position
        data.mocap_quat[plug_id] = plug_quat
    for name, geoms in _plug_geoms(model, mujoco).items():
        model.geom_rgba[geoms, 3] = float(plug_position is not None and name == active_socket)
    _place_free_cord(model, data, path_at(machine_distance(phase, 0)), plug_position, plug_quat, mujoco)
    for index in range(LINE_COUNT):
        parked = index != 0 or (plug_position is None and not hide_station_panel)
        _set_parked_plug(model, index, active_socket, parked, mujoco)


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
    camera = None
    if robot_id == "flexiv_rizon4":
        import yaml
        from interfaces.vision import load_camera

        camera_spec = yaml.safe_load((ROOT / "workcells/washer_line/cameras.yaml").read_text())
        camera = load_camera(camera_spec["cameras"]["cam0"])
    add_tool_visuals(spec, spec.body(ROBOTS[robot_id]["flange"]), mujoco, camera)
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
