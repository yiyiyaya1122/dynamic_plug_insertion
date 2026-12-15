"""Build the factory-grade mixed-arm safety station on a closed stadium-loop conveyor."""

from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from simulation.mujoco.line_scene import ROBOTS, _box, _cylinder, robot_spec, yaw_quat
from simulation.mujoco.scene import _connector
from simulation.mujoco.socket_faces import add_socket_face
from tasks.dynamic_insertion.config import ROOT

DEFAULT_CONFIG = ROOT / "workcells/washer_line/dual_arm_safety.yaml"
TCP_ROTATION = Rotation.from_quat([.5, .5, .5, .5])
TCP_QUAT_WXYZ = np.roll(TCP_ROTATION.as_quat(), 1)
PROBE_OFFSET = np.array([.040, 0., .016])

# Realistic industrial finishes (pearl-white robots, red/white test sockets, stainless steel).
SHUTTLE_COLOURS = ([.84, .28, .24, 1], [.76, .24, .22, 1])
UPPER_COLOUR = [.88, .90, .93, 1]
SELECTED_COLOUR = [.16, .68, .54, 1]
CORD_SEGMENTS = 14


def load_config(path=DEFAULT_CONFIG):
    return yaml.safe_load(Path(path).read_text())


def loop_geometry(config):
    """Return stadium loop parameters (left_x, half_straight, radius, perimeter)."""
    left_x = float(config["washer_x_m"])
    half = float(config.get("loop_straight_half_m", 2.45))
    radius = float(config.get("loop_radius_m", 1.45))
    perimeter = 4.0 * half + 2.0 * np.pi * radius
    return left_x, half, radius, perimeter


def stadium_path_at(distance, config):
    """Return (x, y, yaw) along the closed stadium loop; yaw=0 on the working +Y straight."""
    left_x, half, radius, perimeter = loop_geometry(config)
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


def _add_factory_tooling(flange, mujoco, *, probe):
    """Add DH-style electric gripper with yellow fingers + wrist D405 camera (+ optional probe)."""
    dark_metal = [.18, .21, .25, 1]
    anodized = [.26, .30, .35, 1]
    yellow_jaw = [.95, .79, .14, 1]
    cam_silver = [.76, .79, .82, 1]
    cam_glass = [.07, .09, .12, 1]

    # Flange adapter collar & cylindrical electric gripper housing
    adapter = _cylinder(flange, "tool_adapter", 0.030, 0.014, [0, 0, 0.014], dark_metal, mujoco)
    adapter.quat = [1, 0, 0, 0]
    body_cyl = _cylinder(flange, "gripper_cyl", 0.022, 0.022, [0, 0, 0.044], anodized, mujoco)
    body_cyl.quat = [1, 0, 0, 0]
    _box(flange, "gripper_body", [0.024, 0.019, 0.012], [0, 0, 0.064], dark_metal, mujoco)
    # Bright yellow 3D-printed parallel gripper jaws (matching real factory tooling)
    for side in (-1, 1):
        _box(flange, f"gripper_jaw_{side}", [0.0055, 0.011, 0.017],
             [side * 0.018, 0, 0.085], yellow_jaw, mujoco)

    # Wrist-mounted Intel RealSense D405 camera on top-side L-bracket (flange +Y -> world +Z)
    _box(flange, "d405_bracket_arm", [0.012, 0.020, 0.004], [0, 0.026, 0.022], dark_metal, mujoco)
    _box(flange, "d405_bracket_tip", [0.014, 0.004, 0.012], [0, 0.044, 0.032], dark_metal, mujoco)
    _box(flange, "d405_housing", [0.020, 0.010, 0.011], [0, 0.044, 0.047], cam_silver, mujoco)
    _box(flange, "d405_visor", [0.018, 0.009, 0.0015], [0, 0.044, 0.058], cam_glass, mujoco)
    for offset_x in (-0.009, 0.009):
        lens = _cylinder(flange, f"d405_lens_{offset_x:+.3f}", 0.0035, 0.0012,
                         [offset_x, 0.044, 0.059], [.12, .45, .62, 1], mujoco)
        lens.quat = [1, 0, 0, 0]

    flange.add_site(name="tcp", pos=[0, 0, .12], size=[.002, 0, 0], rgba=[.35, .9, 1., .35])

    if probe:
        # Retractable safety test probe mounted on +X flange side (world -Z).
        _box(flange, "probe_mount", [0.012, 0.010, 0.008], [0.030, 0, 0.036], dark_metal, mujoco)
        flange.add_geom(
            name="probe_shaft", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[.040, 0, .042, .040, 0, .134], size=[.0032, 0, 0],
            rgba=[.16, .68, .50, 1], contype=0, conaffinity=0, density=0,
        )
        flange.add_geom(
            name="probe_tip", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[.040, 0, .136],
            size=[.008, 0, 0], rgba=[.92, .76, .24, 1],
            contype=4, conaffinity=0, density=0, solref=[.025, 1],
        )


def _robot(parent, mujoco, prefix, settings, *, probe):
    robot_id = settings["model"]
    child = robot_spec(robot_id)
    for light in list(child.lights):
        child.delete(light)
    if robot_id == "flexiv_rizon4":
        # Pearl-white factory finish with subtle cool sheen
        child.material("robot").rgba = [.86, .89, .92, 1]
    elif robot_id == "dobot_pulsa7":
        for idx, material in enumerate(child.materials):
            # Base and wrist link in dark anodized slate; arm covers in industrial pearl-white
            material.rgba = [.34, .39, .45, 1] if idx in (0, 6) else [.92, .94, .96, 1]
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
            actuator.set_to_position(kp=360, kv=42)
    else:
        raise ValueError(f"Unsupported robot in safety cell: {robot_id}")

    for geom in child.geoms:
        geom.contype = 0
        geom.conaffinity = 0
    flange = child.body(ROBOTS[robot_id]["flange"])
    _add_factory_tooling(flange, mujoco, probe=probe)

    x, y, z = settings["mount_xyz_m"]
    quat = np.roll(Rotation.from_euler("z", settings["yaw_deg"], degrees=True).as_quat(), 1)
    placement = parent.worldbody.add_frame(pos=[x, y, z], quat=quat)
    parent.attach(child, prefix=prefix, frame=placement)

    # Industrial enclosed robot pedestal cabinet (light gray cabinet + brushed steel top plate + dark plinth)
    _box(parent.worldbody, f"{prefix}pedestal_plinth", [.18, .18, .025], [x, y, .025],
         [.20, .24, .29, 1], mujoco)
    _box(parent.worldbody, f"{prefix}pedestal", [.165, .165, (z - .07) / 2], [x, y, .05 + (z - .07) / 2],
         [.76, .79, .82, 1], mujoco)
    _box(parent.worldbody, f"{prefix}pedestal_plate", [.178, .178, .012], [x, y, z - .012],
         [.44, .49, .54, 1], mujoco)
    # Accent stripe matching robot identity (cyan for R1 Rizon, amber for R2 PULSA)
    accent = [.12, .72, .85, 1] if prefix == "r1_" else [.92, .56, .16, 1]
    _box(parent.worldbody, f"{prefix}pedestal_accent", [.167, .167, .009], [x, y, z - .042],
         accent, mujoco)


def _open_top_washer(parent, name, body_colour, mujoco):
    """Build a detailed factory open-top drum washer (matching deployment video & high-fi sim)."""
    dark_trim = [.18, .21, .25, 1]
    steel = [.58, .63, .67, 1]
    drum_white = [.90, .92, .93, 1]
    counterweight = [.15, .16, .18, 1]

    # Heavy steel pallet resting flush on conveyor rollers (bottom at z_local = -0.43)
    _box(parent, f"{name}_pallet", [0.325, 0.335, 0.020], [0, 0, -0.418], dark_trim, mujoco)
    _box(parent, f"{name}_base", [0.295, 0.295, 0.024], [0, 0, -0.374], [.22, .25, .29, 1], mujoco)

    # Open-top sheet-metal cabinet walls (leaving a crisp open top cavity showing the inner drum!)
    _box(parent, f"{name}_wall_front", [0.016, 0.296, 0.375], [0.282, 0, 0.025], body_colour, mujoco)
    _box(parent, f"{name}_wall_back", [0.016, 0.296, 0.375], [-0.282, 0, 0.025], body_colour, mujoco)
    _box(parent, f"{name}_wall_left", [0.298, 0.016, 0.375], [0, -0.282, 0.025], body_colour, mujoco)
    _box(parent, f"{name}_wall_right", [0.298, 0.016, 0.375], [0, 0.282, 0.025], body_colour, mujoco)
    # Brushed top flange rim around the open cabinet
    for side in (-1, 1):
        _box(parent, f"{name}_rim_x_{side}", [0.298, 0.020, 0.008], [0, side * 0.278, 0.402], steel, mujoco)
        _box(parent, f"{name}_rim_y_{side}", [0.020, 0.298, 0.008], [side * 0.278, 0, 0.402], steel, mujoco)

    # Visible internal white outer tub cylinder + black molded concrete counterweight block
    tub = _cylinder(parent, f"{name}_tub", 0.232, 0.205, [-0.01, 0.0, 0.135], drum_white, mujoco)
    tub.quat = [.7071067812, 0, .7071067812, 0]
    _box(parent, f"{name}_counterweight", [0.090, 0.125, 0.036], [-0.06, -0.02, 0.335], counterweight, mujoco)
    _box(parent, f"{name}_dispenser", [0.095, 0.085, 0.038], [0.155, 0.155, 0.335], [.88, .90, .92, 1], mujoco)
    _box(parent, f"{name}_control_pcb", [0.065, 0.090, 0.022], [0.165, -0.145, 0.340], [.12, .42, .30, 1], mujoco)

    # Front control fascia, digital display, rotary dial, and porthole glass door (at +X local)
    _box(parent, f"{name}_fascia", [0.010, 0.282, 0.058], [0.301, 0, 0.318], dark_trim, mujoco)
    _box(parent, f"{name}_display", [0.006, 0.078, 0.020], [0.312, 0.130, 0.318], [.04, .28, .36, 1], mujoco)
    _cylinder(parent, f"{name}_dial", 0.030, 0.012, [0.314, -0.155, 0.318], steel, mujoco)
    _cylinder(parent, f"{name}_door", 0.205, 0.016, [0.306, 0, 0.030], dark_trim, mujoco)
    _cylinder(parent, f"{name}_door_rim", 0.190, 0.007, [0.323, 0, 0.030], steel, mujoco)
    _cylinder(parent, f"{name}_glass", 0.162, 0.007, [0.330, 0, 0.030], [.06, .14, .20, 1], mujoco)
    _box(parent, f"{name}_handle", [0.010, 0.012, 0.038], [0.338, 0.142, 0.030], dark_trim, mujoco)


def _socket(body, name, colour, mujoco, *, upper=False):
    """Build a detailed industrial red/white test outlet or overhead power-socket module."""
    if upper:
        # Overhead industrial aluminum trolley + white faceplate + status collar
        carrier = _box(body, f"{name}_housing", [.036, .068, .038], [.038, 0, 0], colour, mujoco)
        _box(body, f"{name}_bezel", [.006, .066, .038], [.009, 0, 0], [.93, .94, .95, 1], mujoco)
        add_socket_face(body, {"socket_type": "cn3", "face_offset_m": [0, 0, 0]},
                        mujoco, name=f"{name}_cn3")
        _box(body, f"{name}_hanger_stem", [.012, .014, .082], [.042, 0, .112], [.40, .46, .52, 1], mujoco)
        _box(body, f"{name}_trolley", [.034, .042, .020], [.046, 0, .195], [.20, .24, .29, 1], mujoco)
    else:
        # Red-clamped white test socket block (matching 1012.mp4 factory shuttle sockets)
        carrier = _box(body, f"{name}_housing", [.036, .062, .038], [.038, 0, 0], [.92, .93, .95, 1], mujoco)
        for side in (-1, 1):
            _box(body, f"{name}_clamp_{side}", [.038, .012, .040], [.038, side * .060, 0], colour, mujoco)
        _box(body, f"{name}_bezel", [.006, .054, .036], [.009, 0, 0], [.22, .26, .31, 1], mujoco)
        add_socket_face(body, {"socket_type": "cn3", "face_offset_m": [0, 0, 0]},
                        mujoco, name=f"{name}_cn3")
    return carrier


def _add_factory_environment(spec, config, mujoco):
    """Add concrete factory floor, safety lane markings, safety mesh fence, and lighting."""
    spec.visual.headlight.ambient = [.36, .37, .38]
    spec.visual.headlight.diffuse = [.46, .46, .45]
    spec.visual.headlight.specular = [.18, .18, .18]
    spec.add_texture(
        name="factory_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[.26, .30, .35], rgb2=[.44, .49, .55], width=256, height=256,
    )
    spec.add_texture(
        name="concrete_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[.49, .50, .48], rgb2=[.46, .47, .45],
        mark=mujoco.mjtMark.mjMARK_RANDOM, markrgb=[.42, .43, .41],
        width=256, height=256,
    )
    floor_mat = spec.add_material(name="concrete_floor")
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "concrete_tex"
    floor_mat.texrepeat = [24, 24]
    floor_mat.reflectance = 0.025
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
    floor = w.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[6.5, 6.5, 0.025], pos=[2.2, 0.0, -0.025],
        material="concrete_floor", contype=0, conaffinity=0, density=0,
    )
    _ = floor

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
        deck = _box(w, f"loop_deck_{i}", [0.34, seg_len * 0.56, 0.022], [x, y, 0.110], deck_col, mujoco)
        deck.quat = q
        for side in (-1, 1):
            ex = x + side * 0.34 * np.cos(yaw)
            ey = y + side * 0.34 * np.sin(yaw)
            edge = _box(w, f"loop_rail_{i}_{side}", [0.020, seg_len * 0.56, 0.026], [ex, ey, 0.118], rail_col, mujoco)
            edge.quat = q
            if i % 6 == 0:
                _box(w, f"loop_leg_{i}_{side}", [0.026, 0.026, 0.058], [ex, ey, 0.058], leg_col, mujoco)

    # 3. Closed stadium-loop overhead power-socket busbar rail & clean outer portal gantries
    upper_x, upper_z = float(config["upper_socket_x_m"]), float(config["upper_socket_z_m"])
    offset_x = upper_x - left_x  # negative (inward toward robots on front straight)
    rail_z = upper_z + 0.205
    over_col = [.28, .36, .42, 1]
    post_col = [.34, .40, .46, 1]
    for i in range(n_seg):
        s_mid = (i + 0.5) * seg_len
        x, y, yaw = stadium_path_at(s_mid, config)
        rx = x + np.cos(yaw) * (offset_x + 0.046)
        ry = y + np.sin(yaw) * (offset_x + 0.046)
        seg = _box(w, f"upper_rail_{i}", [0.030, seg_len * 0.58, 0.026], [rx, ry, rail_z], over_col, mujoco)
        seg.quat = yaw_quat(yaw).tolist()

    # Clean L-shaped gantry supports on the outside of the conveyor (flush top, never protruding or clipping!)
    for y_post in (-2.20, 0.0, 2.20):
        px = left_x + 0.44  # cleanly outside conveyor outer rail (1.18 -> 1.28)
        _box(w, f"upper_post_front_{y_post:.1f}", [.028, .028, rail_z / 2], [px, y_post, rail_z / 2], post_col, mujoco)
        span_x = px - (upper_x + 0.046)
        _box(w, f"upper_arm_front_{y_post:.1f}", [span_x / 2, .026, .026],
             [upper_x + 0.046 + span_x / 2, y_post, rail_z], post_col, mujoco)
    # Return-leg support posts
    ret_rx = left_x + 2.0 * radius - (offset_x + 0.046)
    for y_post in (-1.80, 1.80):
        _box(w, f"upper_post_ret_{y_post:.1f}", [.028, .028, rail_z / 2], [ret_rx, y_post, rail_z / 2], post_col, mujoco)

    # Background circulating washers on the stadium loop (mocap bodies moved in plant.update_visuals)
    bg_enamels = ([.28, .31, .35, 1], [.82, .85, .88, 1], [.36, .39, .43, 1])
    for i in range(int(config.get("loop_background_washers", 9))):
        bw = w.add_body(name=f"loop_washer_{i}", mocap=True, pos=[left_x + 2 * radius, 0, config["washer_center_z_m"]])
        _open_top_washer(bw, f"loop_washer_{i}", bg_enamels[i % len(bg_enamels)], mujoco)


def _add_test_shuttle_workbench(spec, config, mujoco):
    """Build the factory stainless-steel dual-rail test shuttle table + drag chains + safety tester."""
    w = spec.worldbody
    xs = [float(x) for x in config["test_socket_x_m"]]
    mid_x = 0.5 * (xs[0] + xs[1])  # 0.34 m
    table_top_z = 0.445

    # Enclosed white/light-gray industrial cabinet underneath (zero overlap with conveyor X>=0.488!)
    _box(w, "test_table_cabinet", [.120, .74, table_top_z / 2], [mid_x - .010, 0, table_top_z / 2],
         [.84, .86, .88, 1], mujoco)
    _box(w, "test_table_top", [.132, .77, .012], [mid_x - .005, 0, table_top_z],
         [.68, .72, .75, 1], mujoco)
    # Black recessed cabinet door handles (matching 1012.mp4 frame_4)
    for sy in (-0.28, 0.28):
        _box(w, f"test_table_handle_{sy:+.2f}", [.008, .048, .010],
             [mid_x - .131, sy, table_top_z - .055], [.14, .16, .19, 1], mujoco)

    # Two parallel aluminum linear actuator rails + servo drive motors + black drag chains
    for i, x in enumerate(xs):
        _box(w, f"test_rail_{i}", [.022, .75, .018], [x, 0, table_top_z + .024],
             [.56, .60, .64, 1], mujoco)
        _box(w, f"test_rail_motor_{i}", [.022, .040, .022], [x, -.78, table_top_z + .026],
             [.18, .21, .25, 1], mujoco)
        # Black energy drag chain strip along outer/inner side of rail
        chain_x = x - .034 if i == 0 else x + .034
        _box(w, f"test_dragchain_{i}", [.009, .62, .013], [chain_x, -.04, table_top_z + .020],
             [.13, .15, .18, 1], mujoco)
        body = _rail_axis(spec, mujoco, f"shuttle_{i}", x, config["test_socket_z_m"], 8.)
        _socket(body, f"shuttle_{i}", SHUTTLE_COLOURS[i], mujoco)
        _box(body, f"carriage_{i}", [.022, .052, .086], [.034, 0, -.116],
             [.48, .53, .58, 1], mujoco)

    # Blue-and-white electrical safety tester console (安规综合测试仪 from 1012.mp4)
    tx, ty = 0.14, 1.24
    _box(w, "tester", [.145, .150, .230], [tx, ty, .230], [.14, .42, .72, 1], mujoco)
    _box(w, "tester_top_cap", [.148, .153, .014], [tx, ty, .462], [.88, .90, .93, 1], mujoco)
    # Front-facing white bezel + dark screen + glowing status lamp visible from cell & aisle views
    _box(w, "tester_panel_side", [.006, .125, .170], [tx + .146, ty, .250], [.88, .90, .93, 1], mujoco)
    _box(w, "tester_screen_side", [.006, .088, .062], [tx + .150, ty, .305], [.08, .22, .32, 1], mujoco)
    _box(w, "tester_panel", [.125, .006, .170], [tx, ty + .151, .250], [.88, .90, .93, 1], mujoco)
    _box(w, "tester_screen", [.088, .006, .062], [tx, ty + .155, .305], [.08, .22, .32, 1], mujoco)
    _box(w, "tester_indicator", [.080, .080, .016], [tx, ty, .482], [.12, .30, .29, 1], mujoco)


def build_scene(config, cycles):
    import mujoco

    spec = mujoco.MjSpec()
    spec.option.timestep = config["physics_period_s"]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    _add_factory_environment(spec, config, mujoco)
    _add_stadium_conveyor_and_overhead(spec, config, mujoco)
    _add_test_shuttle_workbench(spec, config, mujoco)

    w = spec.worldbody
    upper_x, upper_z = float(config["upper_socket_x_m"]), float(config["upper_socket_z_m"])
    for i in range(int(config["upper_socket_count"])):
        body = w.add_body(name=f"upper_{i}", mocap=True, pos=[upper_x, 0., upper_z])
        _socket(body, f"upper_{i}", UPPER_COLOUR, mujoco, upper=True)

    connector = json.loads((ROOT / "workcells/washer_line/cn3_socket.json").read_text())
    washer_colours = ([.26, .29, .33, 1], [.84, .87, .90, 1])
    for i in range(cycles):
        name = f"washer_{i}"
        washer = _rail_axis(spec, mujoco, name, config["washer_x_m"], config["washer_center_z_m"], 35.)
        front = washer.add_body(name=f"{name}_front", quat=[0, 0, 0, 1])
        _open_top_washer(front, name, washer_colours[i % len(washer_colours)], mujoco)
        # Metallic grounding/safety test contact target cleanly mounted on front-left bezel
        _box(front, f"{name}_probe_mount", [.007, .038, .034], [.314, -.185, .231],
             [.26, .34, .38, 1], mujoco)
        front.add_geom(
            name=f"{name}_metal", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[.325, -.185, .231], size=[.005, .020, .020],
            density=0, rgba=[.90, .74, .28, 1], contype=0, conaffinity=4, solref=[.025, 1],
        )
        plug = w.add_body(name=f"plug_visual_{i}", mocap=True, pos=[0, 0, -1])
        _connector(plug, connector, mujoco)
        for geom in plug.geoms:
            geom.name = f"plug_{i}_{geom.name}"
            geom.contype = 0
            geom.conaffinity = 0
        for segment in range(CORD_SEGMENTS):
            body = w.add_body(name=f"cord_{i}_{segment}", mocap=True, pos=[0, 0, -1])
            body.add_geom(
                name=f"cord_geom_{i}_{segment}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[.0045, .025, 0], rgba=[.90, .92, .94, 1],
                density=0, contype=0, conaffinity=0,
            )

    _robot(spec, mujoco, "r1_", arm_settings(config, "r1"), probe=False)
    _robot(spec, mujoco, "r2_", arm_settings(config, "r2"), probe=True)
    return spec
