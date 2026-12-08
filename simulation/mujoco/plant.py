"""MuJoCo plant adapter. Cartesian commands enter; joint targets stay inside."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.mujoco.scene import build_scene
from simulation.mujoco.wrench import contact_wrench


class InsertionPlant:
    """Rizon position actuators track a Cartesian twist. The slide is velocity-actuated.

    The position lead ``kv/kp`` is the steady velocity relationship of the bundled
    Rizon actuators. It is a plant detail, not part of the insertion controller.
    ``slide_position_writes`` counts direct writes of the slide coordinate and
    stays at one after reset.
    """

    def __init__(self, geometry: dict):
        self.geometry = geometry
        self.index, self.spec = build_scene(
            geometry["robot_xml"],
            geometry,
            geometry["mount_xyz_m"],
            geometry["start_y_m"],
            geometry["socket_mount_error_m"],
            with_line=bool(geometry.get("show_line")),
        )
        import mujoco

        self.mujoco = mujoco
        self.model = self.index.model
        self.data = mujoco.MjData(self.model)
        self.slide_position_writes = 0
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))
        if np.any(self.index.position_gain <= 0) or np.any(self.index.velocity_gain <= 0):
            raise RuntimeError("Rizon position actuators do not expose positive kp and kv")
        self._lead = self.index.velocity_gain / self.index.position_gain
        self.blades = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"plug_blade_{index}")
            for index in range(len(geometry["blade_centers_m"]))
        ]
        self.socket = self.model.body("socket").id
        self.seated_plug = self.model.body("seated_plug").id
        self.held_geoms = [*self.blades, self.model.geom("held_plug_shell").id]
        self.seated_geoms = [self.model.geom(f"seated_blade_{i}").id for i in range(len(self.blades))]
        self.seated_geoms.append(self.model.geom("seated_plug_shell").id)
        self.jaws = [
            index for side in (-1, 1)
            if (index := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"gripper_jaw_{side}")) >= 0
        ]
        self._closed_jaw_x = self.model.geom_pos[self.jaws, 0].copy()
        self.released = False
        self.gripper_opening = 0.0

    def reset(self, arm_q):
        arm_q = np.asarray(arm_q, dtype=float)
        self.released = False
        self.gripper_opening = 0.0
        self.model.geom_rgba[self.held_geoms, 3] = 1
        self.model.geom_rgba[self.seated_geoms, 3] = 0
        self.model.geom_contype[self.blades] = 1
        self.model.geom_conaffinity[self.blades] = 2
        self.model.geom_pos[self.jaws, 0] = self._closed_jaw_x
        self.reset_q = arm_q.copy()
        self.data.qpos[:] = 0
        self.data.qvel[:] = 0
        self.data.qpos[self.index.arm_qpos] = arm_q
        self.data.ctrl[:] = 0
        self.data.ctrl[self.index.arm_actuators] = arm_q
        self.slide_position_writes = 1
        self.mujoco.mj_forward(self.model, self.data)

    def open_gripper(self, fraction):
        self.gripper_opening = float(np.clip(fraction, 0.0, 1.0))
        self.model.geom_pos[self.jaws, 0] = (
            self._closed_jaw_x + np.sign(self._closed_jaw_x)*.010*self.gripper_opening
        )

    def retain_plug_in_socket(self):
        # Transfer the seated pose to the socket assembly. Retention is an
        # explicit simulation constraint, not a friction-based contact claim.
        socket_axes = self.data.xmat[self.socket].reshape(3, 3)
        plug_axes = self.data.xmat[self.index.plug].reshape(3, 3)
        self.model.body_pos[self.seated_plug] = socket_axes.T @ (
            self.data.xpos[self.index.plug] - self.data.xpos[self.socket]
        )
        self.model.body_quat[self.seated_plug] = np.roll(
            Rotation.from_matrix(socket_axes.T @ plug_axes).as_quat(), 1,
        )
        self.model.geom_rgba[self.held_geoms, 3] = 0
        self.model.geom_rgba[self.seated_geoms, 3] = 1
        self.model.geom_contype[self.blades] = 0
        self.model.geom_conaffinity[self.blades] = 0
        self.released = True
        self.mujoco.mj_kinematics(self.model, self.data)

    def apply_reset(self, conveyor_velocity):
        current = self.data.qpos[self.index.arm_qpos]
        rate_limit = min(.25, float(self.geometry["joint_velocity_limit_rad_s"]))
        # Use the same position actuators as Cartesian control and never teleport.
        rate = np.clip(5.0*(self.reset_q-current), -rate_limit, rate_limit)
        self.data.ctrl[self.index.arm_actuators] = np.clip(
            current + rate*self._lead, *self.index.joint_limits.T,
        )
        self.data.ctrl[self.index.conveyor_actuator] = float(conveyor_velocity)

    def _site_pose(self, site_id):
        rotation = self.data.site_xmat[site_id].reshape(3, 3).copy()
        return self.data.site_xpos[site_id].copy(), rotation

    def nominal_sensor_load(self):
        """Derive a rigid payload calibration from model mass properties at reset."""
        site = self.index.force_sensor
        body = self.model.site_bodyid[site]
        position, rotation = self._site_pose(site)
        mass = float(self.model.body_subtreemass[body])
        return mass, rotation.T @ (self.data.subtree_com[body] - position)

    def truth(self) -> dict:
        tcp_position, tcp_rotation = self._site_pose(self.index.tcp)
        sensor_position, sensor_rotation = self._site_pose(self.index.force_sensor)
        mouth, _ = self._site_pose(self.index.mouth)
        self.mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.index.tcp)
        tcp_velocity = self._jacp @ self.data.qvel
        self.mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.index.mouth)
        mouth_velocity = self._jacp @ self.data.qvel
        blade_forces = {blade: np.zeros(3) for blade in self.blades}
        force, torque = contact_wrench(
            self.model, self.data, self.index.plug, sensor_position, geometry_forces=blade_forces,
        )
        raw = self.data.sensordata[:6].copy()

        plug_body = self.seated_plug if self.released else self.index.plug
        return dict(
            plug_position_m=self.data.xpos[plug_body].copy(),
            plug_rotation=self.data.xmat[plug_body].reshape(3, 3).copy(),
            plug_released=self.released,
            gripper_opening=self.gripper_opening,
            reset_error_rad=float(np.max(np.abs(self.reset_q-self.data.qpos[self.index.arm_qpos]))),
            reset_speed_rad_s=float(np.max(np.abs(self.data.qvel[self.index.arm_dof]))),
            tcp_position_m=tcp_position,
            tcp_quaternion_xyzw=Rotation.from_matrix(tcp_rotation).as_quat(),
            tcp_rotation=tcp_rotation,
            tcp_velocity_m_s=tcp_velocity.copy(),
            flange_position_m=self.data.xpos[self.index.flange].copy(),
            flange_rotation=self.data.xmat[self.index.flange].reshape(3, 3).copy(),
            sensor_position_m=sensor_position,
            sensor_rotation=sensor_rotation,
            socket_position_m=mouth,
            socket_velocity_m_s=mouth_velocity.copy(),
            slide_position_m=float(self.data.qpos[self.index.slide_qpos]),
            slide_velocity_m_s=float(self.data.qvel[self.index.slide_dof]),
            wrench_world_n=(force, torque),
            blade_contact_forces_n=np.array([blade_forces[blade] for blade in self.blades]),
            site_sensor_raw=raw,
            arm_q_rad=self.data.qpos[self.index.arm_qpos].copy(),
        )

    def apply(self, command, conveyor_velocity, now_s):
        twist = np.zeros(6)
        if command is not None and command.fresh(now_s) and command.frame == "world":
            twist[:3] = command.linear_m_s
            twist[3:] = command.angular_rad_s
        self.mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.index.tcp)
        jacobian = np.vstack([self._jacp, self._jacr])[:, self.index.arm_dof]
        damping = jacobian @ jacobian.T + 1e-4 * np.eye(6)
        limit = float(self.geometry["joint_velocity_limit_rad_s"])
        joint_velocity = jacobian.T @ np.linalg.solve(damping, twist)
        joint_velocity = np.clip(joint_velocity, -limit, limit)
        current = self.data.qpos[self.index.arm_qpos]
        target = np.clip(current + joint_velocity * self._lead, self.index.joint_limits[:, 0], self.index.joint_limits[:, 1])
        self.data.ctrl[self.index.arm_actuators] = target
        self.data.ctrl[self.index.conveyor_actuator] = float(conveyor_velocity)

    def step(self):
        self.mujoco.mj_step(self.model, self.data)
