"""Two independent robot servos and the measured slide/probe signals."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from rwa.model import pose
from tasks.dual_arm_safety.cord import route
from tasks.dual_arm_safety.factory import CORD_EXIT
from rwa.registry import load_robot
from simulation.mujoco.line_scene import ROBOTS, yaw_quat
from tasks.dual_arm_safety.scene import (
    CORD_SEGMENTS, PROBE_OFFSET, TCP_QUAT_WXYZ, TCP_ROTATION, UPPER_ACTIVE, UPPER_IDLE,
    R1_GRASP, R1_TIP, PICK_ROTATION, INSERTION_AXIS, arm_settings, build_scene, loop_geometry, stadium_path_at, upper_spacing,
)


@dataclass
class Axis:
    qpos: int
    dof: int
    actuator: int


class Arm:
    def __init__(self, plant, prefix, settings):
        self.plant = plant
        self.robot_id = settings["model"]
        self.mount = np.array(settings["mount_xyz_m"])
        self.mount_rotation = Rotation.from_euler("z", settings["yaw_deg"], degrees=True)
        self.names = ROBOTS[self.robot_id]["joints"]
        self.seed = np.asarray(settings["seed_rad"]) if "seed_rad" in settings else None
        model = plant.model
        joints = [model.joint(f"{prefix}{name}").id for name in self.names]
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.limits = model.jnt_range[joints]
        self.actuators = [model.actuator(f"{prefix}{name}").id for name in self.names]
        self.site = model.site(f"{prefix}tcp").id
        self.jaws = [model.geom(f"{prefix}gripper_jaw_{side}").id for side in (-1, 1)]
        if prefix == "r1_":
            self.jaws.extend(model.geom(f"{prefix}finger_{part}_{side}").id
                             for part in ("bridge", "root") for side in (-1, 1))
        self.jaw_home = model.geom_pos[self.jaws, 0].copy()
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.lead = -model.actuator_biasprm[self.actuators, 2] / model.actuator_gainprm[self.actuators, 0]
        self.last_target = None
        self.last_rotation = TCP_ROTATION

    @property
    def position(self):
        return self.plant.data.site_xpos[self.site].copy()

    @property
    def rotation(self):
        return Rotation.from_matrix(self.plant.data.site_xmat[self.site].reshape(3, 3))

    def initialize(self, target):
        robot, _ = load_robot(self.robot_id)
        robot.tool[2, 3] = self.plant.model.site_pos[self.site, 2]
        inv_mount = self.mount_rotation.inv()
        transform = pose(inv_mount.apply(target - self.mount), (inv_mount * TCP_ROTATION).as_quat())
        result = robot.inverse_kinematics(transform, self.seed, max_nfev=500)
        if result["status"] != "pose_found":
            raise ValueError(f"No {self.robot_id} idle IK for {target.tolist()}: {result}")
        self.plant.data.qpos[self.qpos] = result["q"]
        self.plant.data.ctrl[self.actuators] = result["q"]
        self.last_target = target.copy()
        self.jaw_open(True)

    def jaw_open(self, opened):
        self.plant.model.geom_pos[self.jaws, 0] = self.jaw_home * (1. + .55 * float(opened))

    def track(self, target, rotation, dt):
        plant = self.plant
        position_error = target - self.position
        rot_error = (rotation * self.rotation.inv()).as_rotvec()
        angular_feedforward = (rotation * self.last_rotation.inv()).as_rotvec() / dt
        self.last_rotation = rotation
        feedforward = (target - self.last_target) / dt
        self.last_target = target.copy()
        twist = np.r_[np.clip(14 * position_error + feedforward, -.25, .25), 9 * rot_error + angular_feedforward]
        plant.mujoco.mj_jacSite(plant.model, plant.data, self.jacp, self.jacr, self.site)
        jacobian = np.vstack([self.jacp, self.jacr])[:, self.dofs]
        damping = jacobian @ jacobian.T + .00025 * np.eye(6)
        velocity = jacobian.T @ np.linalg.solve(damping, twist)
        limit = plant.config["joint_rate_limit_rad_s"]
        proposed = plant.data.qpos[self.qpos] + np.clip(velocity, -limit, limit) * (self.lead + dt)
        # Stay inside the CAD joint bounds even when a position actuator
        # settles with dynamics or integration error under load.
        guard = .006
        lower, upper = self.limits.T
        plant.data.ctrl[self.actuators] = np.clip(proposed, lower + guard, upper - guard)


class SafetyLinePlant:
    def __init__(self, config, cycles):
        import mujoco

        self.mujoco = mujoco
        self.config = config
        self.spec = build_scene(config, cycles)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.cycles = cycles
        self.belt_travel_m = 0.
        self.inlet_y = config["load_y_m"] - .29
        _, self.half_straight, _, self.lower_perimeter = loop_geometry(config)
        self.upper_perimeter = loop_geometry(config, upper=True)[3]
        self.upper_pitch = upper_spacing(config)
        self.washer_pitch = self.upper_pitch * config["washer_pitch_in_socket_intervals"]
        self.arms = {name: Arm(self, f"{name}_", arm_settings(config, name)) for name in ("r1", "r2")}
        self.axes = {
            name: Axis(int(self.model.joint(name).qposadr[0]), int(self.model.joint(name).dofadr[0]),
                       self.model.actuator(name).id)
            for name in [*(f"washer_{i}" for i in range(cycles)), "shuttle_0", "shuttle_1"]
        }
        self.upper_mocap = [self.model.body(f"upper_{i}").mocapid[0] for i in range(config["upper_socket_count"])]
        self.upper_lamps = [self.model.geom(f"upper_{i}_status").id for i in range(config["upper_socket_count"])]
        self.background_washers = [
            self.model.body(f"loop_washer_{i}").mocapid[0]
            for i in range(config["loop_background_washers"])
        ]
        self.returned_washers = [self.model.body(f"returned_{i}").mocapid[0] for i in range(cycles)]
        self.probe_tip = self.model.geom("r2_probe_tip").id
        self.probe_shaft = self.model.geom("r2_probe_shaft").id
        self.metal = [self.model.geom(f"washer_{i}_metal").id for i in range(cycles)]
        self.tester_lamp = self.model.geom("tester_indicator").id
        self.plugs = [self.model.body(f"plug_visual_{i}").mocapid[0] for i in range(cycles)]
        self.cords = [
            [(self.model.body(f"cord_{i}_{j}").mocapid[0], self.model.geom(f"cord_geom_{i}_{j}").id)
             for j in range(CORD_SEGMENTS)]
            for i in range(cycles)
        ]
        self.cord_lengths = np.zeros(cycles)
        self.cord_ids = [np.asarray(ids).T for ids in self.cords]
        self.owners = [("parked", i) for i in range(cycles)]
        self.visual_exit_y_m = self.half_straight
        self.washer_geoms = [
            [self.model.body_geomadr[body] + i for i in range(self.model.body_geomnum[body])]
            for body in (self.model.body(f"washer_{i}_front").id for i in range(cycles))
        ]
        self.selected_upper = None
        self.occupied = set()

    def initialize(self, idle):
        for name, arm in self.arms.items():
            arm.initialize(idle[name])
        for i in range(self.cycles):
            self.initialize_axis(f"washer_{i}", self.washer_reference(i))
        for i, y in enumerate((self.config["load_y_m"], self.config["test_y_m"])):
            self.initialize_axis(f"shuttle_{i}", y)
        self.probe(False)
        self.update_visuals()
        self.mujoco.mj_forward(self.model, self.data)

    def initialize_axis(self, name, y):
        axis = self.axes[name]
        self.data.qpos[axis.qpos] = y
        self.data.ctrl[axis.actuator] = y

    def axis_state(self, name):
        axis = self.axes[name]
        return float(self.data.qpos[axis.qpos]), float(self.data.qvel[axis.dof])

    def drive(self, name, y, speed):
        self.data.ctrl[self.axes[name].actuator] = y + .0778 * speed

    def washer_reference(self, index):
        return self.inlet_y - index * self.washer_pitch + self.belt_travel_m

    def upper_distance(self, index, advance_m=0.):
        phase = self.belt_travel_m + self.config["upper_socket_phase_offset_m"] + advance_m
        return (phase + index * self.upper_pitch) % self.upper_perimeter

    def upper_pose(self, index, advance_m=0.):
        distance = self.upper_distance(index, advance_m)
        x, y, yaw = stadium_path_at(distance, self.config, upper=True)
        return np.array([x, y, self.config["upper_socket_z_m"]]), yaw

    def upper_position(self, index):
        return self.upper_pose(index)[0]

    def select_free_upper(self, insertion_time_s):
        test_y = self.config["test_y_m"]
        speed = self.config["upper_speed_m_s"]
        options = []
        for index in range(len(self.upper_mocap)):
            if index in self.occupied:
                continue
            start_pose, yaw = self.upper_pose(index)
            end_pose, end_yaw = self.upper_pose(index, speed * insertion_time_s)
            if abs(yaw) > 1e-6 or abs(end_yaw) > 1e-6:
                continue
            y, end = start_pose[1], end_pose[1]
            if test_y - .26 <= y <= test_y - .08 and end <= test_y + .18 and end > y:
                options.append((abs(y + speed * insertion_time_s / 2 - test_y), index))
        return min(options)[1] if options else None

    def parked_plug(self, index):
        y, _ = self.axis_state(f"washer_{index}")
        return np.array([self.config["washer_x_m"], y, self.config["washer_center_z_m"]]) + np.array(
            self.config["pickup"]["tip_offset_m"])

    def held_pose(self, name):
        arm = self.arms[name]
        if name == "r1":
            return arm.position + arm.rotation.apply(R1_TIP), arm.rotation * R1_GRASP
        return arm.position, arm.rotation

    def shuttle_position(self, index):
        y, _ = self.axis_state(f"shuttle_{index}")
        return np.array([self.config["test_socket_x_m"][index], y, self.config["test_socket_z_m"]])

    def probe_target(self, index):
        target = self.data.geom_xpos[self.metal[index]].copy()
        target[0] += .001 - self.model.geom_size[self.probe_tip, 0] - self.model.geom_size[self.metal[index], 0]
        return target - TCP_ROTATION.apply(PROBE_OFFSET)

    def probe(self, active):
        self.model.geom_contype[self.probe_tip] = 4 if active else 0
        self.model.geom_rgba[self.probe_tip, 3] = 1. if active else 0.
        self.model.geom_rgba[self.probe_shaft, 3] = 1. if active else 0.

    def probe_force(self, index):
        pair = {self.probe_tip, self.metal[index]}
        wrench = np.zeros(6)
        total = 0.
        for contact_id in range(self.data.ncon):
            contact = self.data.contact[contact_id]
            if {contact.geom1, contact.geom2} == pair:
                self.mujoco.mj_contactForce(self.model, self.data, contact_id, wrench)
                total += max(0., float(wrench[0]))
        return total

    def _plug_pose(self, owner):
        kind, index = owner
        rotation = TCP_QUAT_WXYZ
        if kind == "parked":
            position = self.parked_plug(index)
            rotation = np.roll(PICK_ROTATION.as_quat(), 1)
        elif kind == "shuttle":
            position = self.shuttle_position(index) + .011 * INSERTION_AXIS
        elif kind == "upper":
            position = self.upper_position(index) + .011 * INSERTION_AXIS
        else:
            position, attitude = self.held_pose(kind)
            rotation = np.roll(attitude.as_quat(), 1)
        return position, rotation

    def update_upper(self):
        distances = (self.belt_travel_m + self.config["upper_socket_phase_offset_m"]
                     + self.upper_pitch * np.arange(len(self.upper_mocap))) % self.upper_perimeter
        for distance, mocap in zip(distances, self.upper_mocap):
            x, y, yaw = stadium_path_at(distance, self.config, upper=True)
            self.data.mocap_pos[mocap] = [x, y, self.config["upper_socket_z_m"]]
            self.data.mocap_quat[mocap] = yaw_quat(yaw)

    def place_loop_washer(self, mocap, distance):
        x, y, yaw = stadium_path_at(distance, self.config)
        self.data.mocap_pos[mocap] = [x, y, self.config["washer_center_z_m"]]
        self.data.mocap_quat[mocap] = yaw_quat(yaw)

    def update_background(self):
        gap = (self.lower_perimeter - (self.cycles - 1) * self.washer_pitch) / (len(self.background_washers) + 1)
        first = self.half_straight + self.washer_reference(0)
        for index, mocap in enumerate(self.background_washers, 1):
            self.place_loop_washer(mocap, first + index * gap)

    def update_visuals(self):
        wash_y = [self.axis_state(f"washer_{i}")[0] for i in range(self.cycles)]
        self.update_background()
        discharged = {carrier for i, (kind, carrier) in enumerate(self.owners)
                      if kind == "upper" and wash_y[i] > self.visual_exit_y_m}
        self.update_upper()
        for index, lamp in enumerate(self.upper_lamps):
            active = index == self.selected_upper and index not in discharged
            self.model.geom_rgba[lamp] = UPPER_ACTIVE if active else UPPER_IDLE
        for index, owner in enumerate(self.owners):
            if owner[0] == "upper" and owner[1] in discharged:
                # Beyond the straight cell, the finished washer returns around
                # the ring. Electrical disconnection in that zone is illustrative.
                self.model.geom_rgba[self.washer_geoms[index], 3] = 0
                self.place_loop_washer(self.returned_washers[index], self.half_straight + wash_y[index])
                self.cord_lengths[index] = 0.
                self.data.mocap_pos[self.plugs[index]] = [0, 0, -2]
                for mocap, _ in self.cords[index]:
                    self.data.mocap_pos[mocap] = [0, 0, -2]
                continue
            point, rotation = self._plug_pose(owner)
            self.data.mocap_pos[self.plugs[index]] = point
            self.data.mocap_quat[self.plugs[index]] = rotation
            washer_x = self.config["washer_x_m"]
            washer_z = self.config["washer_center_z_m"]
            start = np.array([washer_x, wash_y[index], washer_z]) + CORD_EXIT
            plug_rotation = Rotation.from_quat(np.roll(rotation, -1))
            end = point + plug_rotation.apply([0, -.034, -.033])
            points = route(start, end, CORD_SEGMENTS, washer_x - .303, washer_z + .393,
                           plug_rotation.apply([0, -1, 0]), self.config["pickup"]["cord_length_m"])
            mocap, geom = self.cord_ids[index]
            direction = np.diff(points, axis=0)
            lengths = np.linalg.norm(direction, axis=1)
            self.cord_lengths[index] = lengths.sum()
            quaternion = np.column_stack((lengths + direction[:, 2], -direction[:, 1],
                                          direction[:, 0], np.zeros_like(lengths)))
            norm = np.linalg.norm(quaternion, axis=1)
            vertical = norm < 1e-10
            quaternion[vertical] = [0, 1, 0, 0]
            norm[vertical] = 1.
            self.model.geom_size[geom, 1] = lengths / 2
            self.data.mocap_quat[mocap] = quaternion / norm[:, None]
            self.data.mocap_pos[mocap] = (points[:-1] + points[1:]) / 2
        self.mujoco.mj_fwdPosition(self.model, self.data)
