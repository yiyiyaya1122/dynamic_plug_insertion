"""Two independent robot servos and the measured slide/probe signals."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from rwa.model import pose
from rwa.registry import load_robot
from simulation.mujoco.line_scene import ROBOTS
from tasks.dual_arm_safety.scene import (
    CORD_SEGMENTS, PROBE_OFFSET, SELECTED_COLOUR, TCP_QUAT_WXYZ, TCP_ROTATION,
    UPPER_COLOUR, arm_settings, build_scene, loop_geometry, stadium_path_at, yaw_quat,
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
        self.jaw_home = model.geom_pos[self.jaws, 0].copy()
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.lead = -model.actuator_biasprm[self.actuators, 2] / model.actuator_gainprm[self.actuators, 0]
        self.last_target = None

    @property
    def position(self):
        return self.plant.data.site_xpos[self.site].copy()

    @property
    def rotation(self):
        return Rotation.from_matrix(self.plant.data.site_xmat[self.site].reshape(3, 3))

    def initialize(self, target):
        robot, _ = load_robot(self.robot_id)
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
        self.plant.model.geom_pos[self.jaws, 0] = self.jaw_home * (1.55 if opened else 1.0)

    def track(self, target, dt):
        plant = self.plant
        position_error = target - self.position
        rot_error = (TCP_ROTATION * self.rotation.inv()).as_rotvec()
        feedforward = (target - self.last_target) / dt
        self.last_target = target.copy()
        twist = np.r_[np.clip(14 * position_error + feedforward, -.25, .25), 9 * rot_error]
        plant.mujoco.mj_jacSite(plant.model, plant.data, self.jacp, self.jacr, self.site)
        jacobian = np.vstack([self.jacp, self.jacr])[:, self.dofs]
        damping = jacobian @ jacobian.T + .00025 * np.eye(6)
        velocity = jacobian.T @ np.linalg.solve(damping, twist)
        limit = plant.config["joint_rate_limit_rad_s"]
        proposed = plant.data.qpos[self.qpos] + np.clip(velocity, -limit, limit) * (self.lead + dt)
        plant.data.ctrl[self.actuators] = np.clip(proposed, *self.limits.T)


class SafetyLinePlant:
    def __init__(self, config, cycles):
        import mujoco

        self.mujoco = mujoco
        self.config = config
        self.spec = build_scene(config, cycles)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.cycles = cycles
        self.arms = {name: Arm(self, f"{name}_", arm_settings(config, name)) for name in ("r1", "r2")}
        self.axes = {
            name: Axis(int(self.model.joint(name).qposadr[0]), int(self.model.joint(name).dofadr[0]),
                       self.model.actuator(name).id)
            for name in [*(f"washer_{i}" for i in range(cycles)), "shuttle_0", "shuttle_1"]
        }
        self.upper_mocap = [self.model.body(f"upper_{i}").mocapid[0] for i in range(config["upper_socket_count"])]
        self.upper_housings = [self.model.geom(f"upper_{i}_housing").id for i in range(config["upper_socket_count"])]
        self.loop_washers = [
            self.model.body(f"loop_washer_{i}").mocapid[0]
            for i in range(int(config.get("loop_background_washers", 9)))
        ]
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
        self.owners = [("parked", i) for i in range(cycles)]
        self.visual_exit_y_m = 2.25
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
            self.initialize_axis(f"washer_{i}", self.config["load_y_m"] - .29 - 1.02 * i)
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

    def upper_pose(self, index, time_s=None):
        config = self.config
        now = self.data.time if time_s is None else time_s
        left_x, _half, _radius, perimeter = loop_geometry(config)
        step = perimeter / int(config["upper_socket_count"])
        # Phase socket 0 near the working straight inlet so it rides the full front straight across 2 cycles.
        s = (0.35 + index * step + now * float(config["upper_speed_m_s"])) % perimeter
        x_c, y_c, yaw = stadium_path_at(s, config)
        offset_x = float(config["upper_socket_x_m"]) - left_x
        pos = np.array([
            x_c + np.cos(yaw) * offset_x,
            y_c + np.sin(yaw) * offset_x,
            float(config["upper_socket_z_m"]),
        ])
        return pos, yaw_quat(yaw), yaw

    def upper_position(self, index, time_s=None):
        return self.upper_pose(index, time_s)[0]

    def select_free_upper(self, insertion_time_s):
        test_y = self.config["test_y_m"]
        speed = self.config["upper_speed_m_s"]
        options = []
        for index in range(len(self.upper_mocap)):
            if index in self.occupied:
                continue
            pos_now, _q_now, yaw_now = self.upper_pose(index)
            pos_end, _q_end, yaw_end = self.upper_pose(index, self.data.time + insertion_time_s)
            if abs(yaw_now) > 1e-6 or abs(yaw_end) > 1e-6:
                continue
            y, end = float(pos_now[1]), float(pos_end[1])
            if test_y - .26 <= y <= test_y - .08 and end <= test_y + .18 and end > y:
                options.append((abs(y + speed * insertion_time_s / 2 - test_y), index))
        return min(options)[1] if options else None

    def parked_plug(self, index):
        y, _ = self.axis_state(f"washer_{index}")
        return np.array([self.config["washer_x_m"] - .285, y - .060,
                         self.config["washer_center_z_m"] + .455])

    def shuttle_position(self, index):
        y, _ = self.axis_state(f"shuttle_{index}")
        return np.array([self.config["test_socket_x_m"][index], y, self.config["test_socket_z_m"]])

    def probe_target(self, index):
        target = self.data.geom_xpos[self.metal[index]].copy()
        target[0] += .002 - self.model.geom_size[self.probe_tip, 0] - self.model.geom_size[self.metal[index], 0]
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
        elif kind == "shuttle":
            position = self.shuttle_position(index) + [.011, 0, 0]
        elif kind == "upper":
            position = self.upper_position(index) + [.011, 0, 0]
        else:
            arm = self.arms[kind]
            position, rotation = arm.position, np.roll(arm.rotation.as_quat(), 1)
        return position, rotation

    def update_upper(self):
        for index, mocap in enumerate(self.upper_mocap):
            pos, quat, _yaw = self.upper_pose(index)
            self.data.mocap_pos[mocap] = pos
            self.data.mocap_quat[mocap] = quat

    def update_loop_washers(self):
        if not self.loop_washers:
            return
        _left_x, half, _radius, perimeter = loop_geometry(self.config)
        straight = 2.0 * half
        s_min = straight + 0.50
        span = perimeter - straight - 1.00
        count = len(self.loop_washers)
        speed = float(self.config["upper_speed_m_s"])
        z = float(self.config["washer_center_z_m"])
        for idx, mocap in enumerate(self.loop_washers):
            s = s_min + (idx * (span / count) + self.data.time * speed) % span
            x, y, yaw = stadium_path_at(s, self.config)
            self.data.mocap_pos[mocap] = [x, y, z]
            self.data.mocap_quat[mocap] = yaw_quat(yaw + np.pi)

    def update_visuals(self):
        wash_y = [self.axis_state(f"washer_{i}")[0] for i in range(self.cycles)]
        discharged = {carrier for i, (kind, carrier) in enumerate(self.owners)
                      if kind == "upper" and wash_y[i] > self.visual_exit_y_m}
        self.update_upper()
        self.update_loop_washers()
        for index, housing in enumerate(self.upper_housings):
            active = index == self.selected_upper and index not in discharged
            self.model.geom_rgba[housing] = SELECTED_COLOUR if active else UPPER_COLOUR
        for index, owner in enumerate(self.owners):
            if owner[0] == "upper" and owner[1] in discharged:
                # The product already left the illustrated cell. Hide its
                # tether before the selected socket wraps to the inlet.
                self.model.geom_rgba[self.washer_geoms[index], 3] = 0
                self.data.mocap_pos[self.plugs[index]] = [0, 0, -2]
                for mocap, _ in self.cords[index]:
                    self.data.mocap_pos[mocap] = [0, 0, -2]
                continue
            point, rotation = self._plug_pose(owner)
            self.data.mocap_pos[self.plugs[index]] = point
            self.data.mocap_quat[self.plugs[index]] = rotation
            # Route the power cord smoothly out of the open-top washer cavity over the front rim
            # without clipping through the washer wall or test shuttles.
            wx = float(self.config["washer_x_m"])
            wz = float(self.config["washer_center_z_m"])
            p0 = np.array([wx - .18, wash_y[index] + .08, wz + .36])
            end = point - Rotation.from_quat(np.roll(rotation, -1)).apply([0, 0, .047])
            p1 = np.array([wx - .33, wash_y[index] + .05, wz + .48])
            if end[2] < wz + .40:
                p2 = np.array([end[0] - .03, 0.5 * (wash_y[index] + end[1]) + .03, max(end[2] + .16, wz + .30)])
            else:
                p2 = np.array([0.5 * (p1[0] + end[0]) - .05, 0.5 * (p1[1] + end[1]), 0.5 * (p1[2] + end[2]) - .04])
            t = np.linspace(0, 1, CORD_SEGMENTS + 1)[:, None]
            u = 1.0 - t
            points = (u**3) * p0 + 3 * (u**2) * t * p1 + 3 * u * (t**2) * p2 + (t**3) * end
            for (mocap, geom), left, right in zip(self.cords[index], points, points[1:]):
                direction = right - left
                length = np.linalg.norm(direction)
                quaternion = np.r_[length + direction[2], -direction[1], direction[0], 0.]
                norm = np.linalg.norm(quaternion)
                self.model.geom_size[geom, 1] = length / 2
                self.data.mocap_quat[mocap] = quaternion / norm if norm > 1e-10 else [0, 1, 0, 0]
                self.data.mocap_pos[mocap] = (left + right) / 2
        self.mujoco.mj_kinematics(self.model, self.data)
