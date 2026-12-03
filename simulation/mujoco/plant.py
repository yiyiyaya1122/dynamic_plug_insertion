"""MuJoCo plant adapter. Cartesian commands enter; joint targets stay inside."""

from __future__ import annotations

import numpy as np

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

    def reset(self, arm_q):
        arm_q = np.asarray(arm_q, dtype=float)
        self.data.qpos[:] = 0
        self.data.qvel[:] = 0
        self.data.qpos[self.index.arm_qpos] = arm_q
        self.data.ctrl[:] = 0
        self.data.ctrl[self.index.arm_actuators] = arm_q
        self.slide_position_writes = 1
        self.mujoco.mj_forward(self.model, self.data)

    def _site_pose(self, site_id):
        rotation = self.data.site_xmat[site_id].reshape(3, 3).copy()
        return self.data.site_xpos[site_id].copy(), rotation

    def truth(self) -> dict:
        tcp_position, tcp_rotation = self._site_pose(self.index.tcp)
        sensor_position, sensor_rotation = self._site_pose(self.index.force_sensor)
        mouth, _ = self._site_pose(self.index.mouth)
        self.mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.index.tcp)
        tcp_velocity = self._jacp @ self.data.qvel
        self.mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.index.mouth)
        mouth_velocity = self._jacp @ self.data.qvel
        force, torque = contact_wrench(self.model, self.data, self.index.plug, sensor_position)
        raw = self.data.sensordata[:6].copy()
        from scipy.spatial.transform import Rotation

        return dict(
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
