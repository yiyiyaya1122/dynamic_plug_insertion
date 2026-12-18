"""Build the dual-arm safety workcell on a closed stadium conveyor."""

from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from simulation.mujoco.line_scene import ROBOTS, _box, _cylinder, add_tool_visuals, robot_spec, yaw_quat
from simulation.mujoco.scene import _connector
from simulation.mujoco.socket_faces import add_socket_face
from tasks.dynamic_insertion.config import ROOT
from tasks.dual_arm_safety.factory import PANEL, STEEL, TRIM, upper_panel, washer_details

DEFAULT_CONFIG = ROOT / "workcells/washer_line/dual_arm_safety.yaml"
TCP_ROTATION = Rotation.from_quat([.5, .5, .5, .5])
TCP_QUAT_WXYZ = np.roll(TCP_ROTATION.as_quat(), 1)
INSERTION_AXIS = np.array([1., 0., 0.])
PROBE_OFFSET = np.array([.040, 0., .016])
ARM_COLOURS = ([.69, .74, .77, 1], [.26, .33, .38, 1])
SHUTTLE_COLOURS = ([.10, .51, .54, 1], [.32, .43, .58, 1])
UPPER_IDLE = [.075, .29, .13, 1]
UPPER_ACTIVE = [.12, .92, .38, 1]
CORD_SEGMENTS = 56
# Local plug origin is the blade tip. R1 grips across the insulated shell
# with stepped fingers. R2 retains the axial tool used in the transfer.
PICK_ROTATION = Rotation.from_euler("y", -90, degrees=True) * TCP_ROTATION
R1_INSERT = Rotation.from_euler("y", 90, degrees=True) * TCP_ROTATION
R1_GRASP = TCP_ROTATION.inv() * PICK_ROTATION
R1_TIP = np.array([0., .073, -.010])


def load_config(path=DEFAULT_CONFIG):
    return yaml.safe_load(Path(path).read_text())


def loop_geometry(config, *, upper=False):
    """Return stadium loop parameters (left_x, half_straight, radius, perimeter)."""
    left_x = float(config["washer_x_m"])
    half = float(config.get("loop_straight_half_m", 2.45))
    radius = float(config.get("loop_radius_m", 1.45))
    if upper:
        radius += left_x - config["upper_socket_x_m"]
        left_x = config["upper_socket_x_m"]
    perimeter = 4.0 * half + 2.0 * np.pi * radius
    return left_x, half, radius, perimeter


def stadium_path_at(distance, config, *, upper=False):
    """Return (x, y, yaw) along the closed stadium loop; yaw=0 on the working +Y straight."""
    left_x, half, radius, perimeter = loop_geometry(config, upper=upper)
    straight = 2.0 * half
    arc = np.pi * radius
    s = float(distance) % perimeter
    if s < straight:
        return left_x, s - half, 0.0
    s -= straight
    if s < arc:
        angle = s / radius
        return left_x + radius * (1.0 - np.cos(angle)), half + radius * np.sin(angle), -angle
    s -= arc
    if s < straight:
        return left_x + 2.0 * radius, half - s, -np.pi
    angle = (s - straight) / radius
    return (
        left_x + radius * (1.0 + np.cos(angle)),
        -half - radius * np.sin(angle),
        -np.pi - angle,
    )


def upper_spacing(config):
    return loop_geometry(config, upper=True)[3] / config["upper_socket_count"]


def _rail_axis(spec, mujoco, name, x, z, mass):
    body = spec.worldbody.add_body(name=name, pos=[x, 0, z])
    body.mass = mass
    body.inertia = [1., 1., 1.]
    body.explicitinertial = True
    joint = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0])
    joint.damping = 18
    actuator = spec.add_actuator(name=name, target=name)
    actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
    actuator.set_to_position(kp=9000, kv=700)
    return body


def arm_settings(config, name):
    y = config["load_y_m"] if name == "r1" else config["test_y_m"]
    settings = {
        "model": "flexiv_rizon4",
        "mount_xyz_m": [0., y, config["base_height_m"]],
        "yaw_deg": 0.,
    }
    settings.update(config.get("arms", {}).get(name, {}))
    return settings


def _robot(parent, mujoco, prefix, settings, colour, *, probe):
    robot_id = settings["model"]
    child = robot_spec(robot_id)
    for light in list(child.lights):
        child.delete(light)
    if robot_id == "flexiv_rizon4":
        child.material("robot").rgba = colour
    elif robot_id == "dobot_pulsa7":
        for material in child.materials:
            material.rgba = colour
        # The sourced PULSA asset describes geometry and joints. The
        # actuator and inertia used by this scene are simulation assumptions.
        for body in child.bodies:
            if body.name and body.name != "world":
                body.gravcomp = 1.
            if len(body.joints):
                body.mass = 2.
                body.inertia = [.025, .025, .018]
                body.explicitinertial = True
        child.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
        for name in ROBOTS[robot_id]["joints"]:
            actuator = child.add_actuator(name=name, target=name)
            actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
            actuator.set_to_position(kp=430, kv=47)
    else:
        raise ValueError(f"Unsupported robot in safety cell: {robot_id}")
    for geom in child.geoms:
        geom.contype = 0
        geom.conaffinity = 0
    flange = child.body(ROBOTS[robot_id]["flange"])
    tool_offset = .081 if robot_id == "flexiv_rizon4" else 0.
    add_tool_visuals(child, flange, mujoco)
    for geom in flange.geoms:
        if geom.name.startswith(("tool_adapter", "gripper_")):
            geom.pos[2] += tool_offset
    if prefix == "r1_":
        _box(flange, "finger_slide", [.041, .013, .005], [0., 0., tool_offset+.059],
             [.15, .19, .22, 1], mujoco)
    for side in (-1, 1):
        jaw = child.geom(f"gripper_jaw_{side}")
        jaw.pos[0] = side * .023
        if prefix == "r1_":
            # Bent fingers reach over the near lip and keep the wrist
            # behind the vertical socket when the pins face forward.
            jaw.pos[1:] = [.040, tool_offset + .102]
            jaw.size[:] = [.005, .007, .021]
            for part, size, y, z in (
                ("root", [.005, .009, .004], 0., .068),
                ("bridge", [.005, .028, .006], .019, .076),
            ):
                _box(flange, f"finger_{part}_{side}", size, [side*.023, y, tool_offset+z],
                     [.34, .41, .44, 1], mujoco)
    flange.add_site(name="tcp", pos=[0, 0, .12 + tool_offset], size=[.002, 0, 0], rgba=[.75, .9, 1., .35])
    if probe:
        # Force detection is limited to this tip and the washer target.
        flange.add_geom(
            name="probe_shaft", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[.040, 0, .044, .040, 0, .134], size=[.003, 0, 0],
            rgba=[.18, .64, .48, 1], contype=0, conaffinity=0, density=0,
        )
        flange.add_geom(
            name="probe_tip", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[.040, 0, .136],
            size=[.008, 0, 0], rgba=[.32, .85, .62, 1],
            contype=4, conaffinity=0, density=0, solref=[.025, 1],
        )
    x, y, z = settings["mount_xyz_m"]
    quat = np.roll(Rotation.from_euler("z", settings["yaw_deg"], degrees=True).as_quat(), 1)
    placement = parent.worldbody.add_frame(pos=[x, y, z], quat=quat)
    parent.attach(child, prefix=prefix, frame=placement)
    _box(parent.worldbody, f"{prefix}pedestal", [.136, .137, z / 2], [x, y, z / 2],
         [.21, .27, .33, 1], mujoco)


def _socket(body, name, colour, mujoco, connector, *, upper=False):
    if upper:
        upper_panel(body, name, .274, mujoco)
    else:
        _box(body, f"{name}_housing", [.006, .050, .034], [.021, 0, 0], colour, mujoco)
    for side in (-1, 1):
        _box(body, f"{name}_face_flank_{side}", [.010, .004, .031],
             [.010, side * .029, 0], PANEL, mujoco)
        _box(body, f"{name}_face_cap_{side}", [.010, .025, .003],
             [.010, 0, side * .028], PANEL, mujoco)
    visual_connector = {**connector, "slot_half_width_m": .0025, "slot_half_height_m": .0056}
    previous = len(body.geoms)
    add_socket_face(body, {"socket_type": "cn3", "face_offset_m": [0, 0, 0]},
                    mujoco, name=f"{name}_cn3", connector=visual_connector)
    for geom in list(body.geoms)[previous:]:
        geom.contype = geom.conaffinity = 0
        geom.density = 0
        if "_face_" in geom.name:
            geom.size[0] = geom.pos[0] = .0012
        else:
            geom.pos[0] = .0165


def _add_factory_environment(spec, config, mujoco):
    """Add concrete factory floor, safety lane markings, safety mesh fence, and lighting."""
    spec.visual.headlight.ambient = [.36, .37, .38]
    spec.visual.headlight.diffuse = [.46, .46, .45]
    spec.visual.headlight.specular = [.18, .18, .18]
    spec.add_texture(
        name="factory_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[.65, .73, .81], rgb2=[.84, .88, .92], width=256, height=256,
    )
    spec.add_texture(
        name="concrete_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[.76, .76, .73], rgb2=[.74, .74, .71],
        mark=mujoco.mjtMark.mjMARK_RANDOM, markrgb=[.64, .64, .62],
        width=256, height=256,
    )
    floor_mat = spec.add_material(name="concrete_floor")
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "concrete_tex"
    floor_mat.texrepeat = [24, 24]
    floor_mat.reflectance = 0.005
    floor_mat.roughness = 0.88

    spec.worldbody.add_light(
        name="bay_key_light", pos=[-1.2, -0.8, 3.8], dir=[0.35, 0.15, -1.0],
        diffuse=[.72, .72, .70], specular=[.25, .25, .25],
    )
    spec.worldbody.add_light(
        name="bay_fill_light", pos=[2.8, 1.5, 3.4], dir=[-0.4, -0.2, -1.0],
        diffuse=[.38, .40, .44], castshadow=False,
    )

    w = spec.worldbody
    w.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[6.5, 6.5, 0.025], pos=[2.2, 0.0, -0.025],
        material="concrete_floor", contype=0, conaffinity=0, density=0,
    )

    # Yellow-black factory safety lane boundary stripes around the dual-arm cell
    yellow = [.92, .76, .12, 1]
    dark = [.14, .16, .18, 1]
    for i, y in enumerate(np.linspace(-2.2, 2.2, 28)):
        _box(w, f"lane_front_{i}", [.032, .068, .0012], [-0.88, y, .0012],
             yellow if i % 2 == 0 else dark, mujoco)
    for y_end in (-2.2, 2.2):
        for i, x in enumerate(np.linspace(-0.85, 0.45, 9)):
            _box(w, f"lane_side_{y_end}_{i}", [.064, .032, .0012], [x, y_end, .0012],
                 yellow if i % 2 == 0 else dark, mujoco)

    # Industrial safety mesh fence behind the robot pedestals (yellow-capped posts + mesh bars)
    fence_x = -0.96
    fence_h = 1.48
    post_ys = [-1.85, -0.95, 0.0, 0.95, 1.85]
    frame_col = [.20, .23, .27, 1]
    mesh_col = [.16, .19, .22, 0.85]
    for idx, py in enumerate(post_ys):
        _box(w, f"fence_post_{idx}", [.024, .024, fence_h / 2], [fence_x, py, fence_h / 2], frame_col, mujoco)
        _box(w, f"fence_cap_{idx}", [.027, .027, .045], [fence_x, py, fence_h + .02], yellow, mujoco)
    for z_rail in (0.14, 0.78, fence_h - 0.04):
        _box(w, f"fence_rail_{z_rail:.2f}", [.014, 1.85, .016], [fence_x, 0.0, z_rail], frame_col, mujoco)
    for idx, y_bar in enumerate(np.linspace(-1.75, 1.75, 29)):
        _box(w, f"fence_vmesh_{idx}", [.004, .004, (fence_h - 0.18) / 2],
             [fence_x, y_bar, 0.14 + (fence_h - 0.18) / 2], mesh_col, mujoco)
    for idx, z_bar in enumerate(np.linspace(0.28, fence_h - 0.14, 7)):
        _box(w, f"fence_hmesh_{idx}", [.004, 1.84, .004], [fence_x, 0.0, z_bar], mesh_col, mujoco)


def _add_stadium_conveyor_and_overhead(spec, config, mujoco):
    """Build the closed stadium-loop roller/slat conveyor and closed overhead socket rail."""
    w = spec.worldbody
    left_x, half, radius, perimeter = loop_geometry(config)
    rail_col = [.34, .41, .48, 1]
    leg_col = [.24, .29, .34, 1]
    deck_col = [.17, .21, .26, 1]
    roller_col = [.64, .69, .73, 1]

    # 1. Working front straight leg: precision stainless rollers (zero overlap with test shuttles!)
    for side_x in (left_x - 0.34, left_x + 0.34):
        _box(w, f"belt_rail_{side_x:.2f}", [.022, half, .026], [side_x, 0.0, .118], rail_col, mujoco)
        for y_leg in np.linspace(-half + 0.25, half - 0.25, 6):
            _box(w, f"leg_{side_x:.2f}_{y_leg:.2f}", [.026, .026, .058], [side_x, y_leg, .058], leg_col, mujoco)
    for i, y in enumerate(np.linspace(-half + 0.06, half - 0.06, 68)):
        roller = _cylinder(w, f"roller_{i}", .022, .316, [left_x, y, .112], roller_col, mujoco)
        roller.quat = [.7071067812, 0, .7071067812, 0]

    # 2. Curved ends + return straight leg to complete the closed stadium loop (RWA-style)
    n_seg = 96
    seg_len = perimeter / n_seg
    straight = 2.0 * half
    for i in range(n_seg):
        s_mid = (i + 0.5) * seg_len
        if s_mid < straight - 0.04:
            continue  # Working straight already built with detailed rollers above
        x, y, yaw = stadium_path_at(s_mid, config)
        q = yaw_quat(yaw).tolist()
        deck = _box(w, f"loop_deck_{i}", [0.34, seg_len * 0.55, 0.022], [x, y, 0.110], deck_col, mujoco)
        deck.quat = q
        for side in (-1, 1):
            ex = x + side * 0.34 * np.cos(yaw)
            ey = y + side * 0.34 * np.sin(yaw)
            edge = _box(w, f"loop_rail_{i}_{side}", [0.020, seg_len * 0.55, 0.026], [ex, ey, 0.118], rail_col, mujoco)
            edge.quat = q
            if i % 6 == 0:
                _box(w, f"loop_leg_{i}_{side}", [0.026, 0.026, 0.058], [ex, ey, 0.058], leg_col, mujoco)

    # The upper face path has its own wider radius with the same curve centres.
    # The hanger sits 63 mm behind the face so its rollers meet the rail.
    upper_x = config["upper_socket_x_m"]
    rail_z = config["upper_socket_z_m"] + .274
    _, _, upper_radius, _ = loop_geometry(config, upper=True)
    rail_color = [.10, .27, .24, 1]
    for index, (x, sign) in enumerate(((upper_x, 1), (upper_x + 2 * upper_radius, -1))):
        _box(w, f"upper_rail_straight_{index}", [.037, half, .039],
             [x + sign * .063, 0., rail_z], rail_color, mujoco)
        _box(w, f"upper_bus_straight_{index}", [.010, half, .010],
             [x + sign * .112, 0., rail_z + .012], STEEL, mujoco)
    arc = np.pi * upper_radius
    arc_step = arc / 45
    for side, start in enumerate((2 * half, 4 * half + arc)):
        for i in range(45):
            x, y, yaw = stadium_path_at(start + (i + .5) * arc_step, config, upper=True)
            normal = np.array([np.cos(yaw), np.sin(yaw)])
            rx, ry = np.array([x, y]) + normal * .063
            span = (upper_radius - .063) * np.tan(arc_step / (2 * upper_radius))
            rail = _box(w, f"upper_rail_arc_{side}_{i}", [.037, span, .039],
                        [rx, ry, rail_z], rail_color, mujoco)
            rail.quat = yaw_quat(yaw)

    for y in (-2.20, 0., 2.20):
        post_x = left_x + .44
        _box(w, f"upper_post_front_{y}", [.025, .025, rail_z / 2],
             [post_x, y, rail_z / 2], STEEL, mujoco)
        span = post_x - (upper_x + .063)
        _box(w, f"upper_support_front_{y}", [span / 2, .025, .025],
             [post_x - span / 2, y, rail_z + .041], STEEL, mujoco)
    ret_x = upper_x + 2 * loop_geometry(config, upper=True)[2] - .063
    for y in (-1.80, 1.80):
        _box(w, f"upper_post_return_{y}", [.025, .025, rail_z / 2],
             [ret_x, y, rail_z / 2], STEEL, mujoco)

    for i in range(config["loop_background_washers"]):
        body = w.add_body(name=f"loop_washer_{i}", mocap=True, pos=[0., 0., -3.])
        washer_details(body.add_body(quat=[0, 0, 0, 1]), f"loop_washer_{i}", mujoco)


def build_scene(config, cycles):
    import mujoco

    spec = mujoco.MjSpec()
    spec.option.timestep = config["physics_period_s"]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.add_material(name='brushed_metal', rgba=[.58, .62, .62, 1],
                      specular=.60, shininess=.61, reflectance=.18)
    _add_factory_environment(spec, config, mujoco)
    _add_stadium_conveyor_and_overhead(spec, config, mujoco)
    w = spec.worldbody
    connector = json.loads((ROOT / "workcells/washer_line/cn3_socket.json").read_text())
    for i, x in enumerate(config["test_socket_x_m"]):
        _box(w, f"test_rail_{i}", [.026, .79, .022], [x, 0, .515],
             [.30, .57, .62, 1] if i == 0 else [.39, .50, .64, 1], mujoco)
        for y in (-.72, .72):
            _box(w, f"test_rail_leg_{i}_{y}", [.020, .032, .25], [x, y, .251],
                 [.37, .49, .56, 1], mujoco)
        body = _rail_axis(spec, mujoco, f"shuttle_{i}", x, config["test_socket_z_m"], 8.)
        _socket(body, f"shuttle_{i}", SHUTTLE_COLOURS[i], mujoco, connector)
        _box(body, f"carriage_{i}", [.020, .064, .014], [.013, 0, -.045],
             SHUTTLE_COLOURS[i], mujoco)
        _box(body, f"carriage_{i}_post", [.013, .021, .044], [0, 0, -.101],
             STEEL, mujoco)
        # Guarded bus along each test rail and its sliding pickup.
        _box(w, f"test_rail_feed_{i}", [.012, .77, .008], [x, 0, .474], TRIM, mujoco)
        _box(body, f"carriage_{i}_pickup", [.009, .023, .027], [0, -.044, -.168],
             TRIM, mujoco)
        _box(body, f"carriage_{i}_pickup_mount", [.012, .041, .010], [0, -.022, -.141],
             SHUTTLE_COLOURS[i], mujoco)

    upper_x, upper_z = config["upper_socket_x_m"], config["upper_socket_z_m"]
    for i in range(config["upper_socket_count"]):
        body = w.add_body(name=f"upper_{i}", mocap=True, pos=[upper_x, 0., upper_z])
        _socket(body, f"upper_{i}", UPPER_IDLE, mujoco, connector, upper=True)

    for i in range(cycles):
        name = f"washer_{i}"
        washer = _rail_axis(spec, mujoco, name, config["washer_x_m"], config["washer_center_z_m"], 35.)
        front = washer.add_body(name=f"{name}_front", quat=[0, 0, 0, 1])
        _box(front, f"{name}_probe_mount", [.007, .038, .034], [.317, -.185, .231],
             [.30, .40, .43, 1], mujoco)
        front.add_geom(
            name=f"{name}_metal", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[.328, -.185, .231], size=[.005, .020, .020],
            density=0, rgba=[.85, .71, .35, 1], contype=0, conaffinity=4, solref=[.025, 1],
        )
        washer_details(front, name, mujoco)
        returned = w.add_body(name=f"returned_{i}", mocap=True, pos=[0, 0, -3.])
        washer_details(returned.add_body(quat=[0, 0, 0, 1]), f"returned_{i}", mujoco)
        plug = w.add_body(name=f"plug_visual_{i}", mocap=True, pos=[0, 0, -1])
        _connector(plug, connector, mujoco)
        plug.add_geom(name="strain_relief", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      fromto=[0, -.014, -.033, 0, -.032, -.033], size=[.006, 0, 0],
                      rgba=TRIM, density=0, contype=0, conaffinity=0)
        for geom in plug.geoms:
            geom.name = f"plug_{i}_{geom.name}"
            if geom.name.endswith(("_shell", "strain_relief")):
                geom.rgba = [.95, .94, .89, 1]
            geom.contype = 0
            geom.conaffinity = 0
        for segment in range(CORD_SEGMENTS):
            body = w.add_body(name=f"cord_{i}_{segment}", mocap=True, pos=[0, 0, -1])
            body.add_geom(name=f"cord_geom_{i}_{segment}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                          size=[.0036, .025, 0], rgba=[.89, .886, .84, 1],
                          density=0, contype=0, conaffinity=0)
    _box(w, "tester", [.125, .129, .175], [.22, 1.22, .175], [.21, .30, .42, 1], mujoco)
    _box(w, "tester_indicator", [.005, .067, .022], [.094, 1.22, .268], [.12, .30, .29, 1], mujoco)
    # Fixed cable leaves the tester at floor height and feeds each rail.
    _box(w, "tester_feed_floor", [.077, .012, .009], [.326, 1.215, .021], TRIM, mujoco)
    for i, x in enumerate(config["test_socket_x_m"]):
        _box(w, f"test_rail_supply_floor_{i}", [.010, .246, .008], [x, .973, .022], TRIM, mujoco)
        _box(w, f"test_rail_supply_riser_{i}", [.011, .011, .226], [x, .735, .249], TRIM, mujoco)
    _robot(spec, mujoco, "r1_", arm_settings(config, "r1"), ARM_COLOURS[0], probe=False)
    _robot(spec, mujoco, "r2_", arm_settings(config, "r2"), ARM_COLOURS[1], probe=True)
    return spec
