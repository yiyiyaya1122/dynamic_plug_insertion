"""Sample simulated insertion devices on independently timestamped clocks."""

import numpy as np

from simulation.scheduling.sensors import DelayQueue, PeriodicTrigger, SensorMeasurement
from simulation.sensors.wrench import WrenchProcessor


class InsertionSensorSampler:
    """Sample each simulated device on its own cadence, with zero-order hold."""

    def __init__(self, config, axial_reference, insertion_axis, plant):
        self.config = config
        self.axial_reference = axial_reference
        self.insertion_axis = insertion_axis
        self.noise = config["observation"]
        self.rng = np.random.default_rng(int(config["seed"]))
        timing = config["timing"]
        self.robot_clock = PeriodicTrigger(timing["robot_state_period_s"])
        self.encoder_clock = PeriodicTrigger(timing["encoder_period_s"])
        self.force_clock = PeriodicTrigger(timing["force_sensor_period_s"])
        self.sample = {}
        self.force_config = config["force_sensor"]
        self.force_processor = None
        self.force_queue = DelayQueue()
        self.force_sequence = 0
        self.last_wrench_valid = False
        self.load_calibration = None
        if self.force_config["mode"] != "ideal_contact":
            mass, com = plant.nominal_sensor_load()
            source = "MuJoCo link7 subtree mass properties at reset"
            if self.force_config["mass_kg"] is not None:
                mass, com = self.force_config["mass_kg"], self.force_config["com_sensor_m"]
                source = "configured calibration"
            self.load_calibration = {"mass_kg": mass, "com_sensor_m": list(com), "source": source}
            self.force_processor = WrenchProcessor(
                self.force_config, mass, com, plant.model.opt.gravity,
                np.random.default_rng(np.random.SeedSequence([int(config["seed"]), 6])),
            )

    def poll(self, truth, time_s):
        if self.robot_clock.due(time_s):
            tcp = truth["tcp_position_m"] + self.rng.normal(0.0, float(self.noise["tcp_position_noise_std_m"]), 3)
            self.sample.update(
                tcp_position_m=tcp,
                tcp_quaternion_xyzw=truth["tcp_quaternion_xyzw"],
                flange_position_m=truth["flange_position_m"],
                flange_rotation=truth["flange_rotation"],
                axial_hold_error_m=self.axial_reference - float(np.dot(tcp, self.insertion_axis)),
                arm_reset=truth["reset_error_rad"] <= .005 and truth["reset_speed_rad_s"] <= .015,
                robot_state_capture_s=time_s,
            )
        if self.encoder_clock.due(time_s):
            encoder = float(truth["slide_position_m"] + self.rng.normal(0.0, float(self.noise["encoder_position_noise_std_m"])))
            velocity = float(truth["slide_velocity_m_s"] + self.rng.normal(0.0, float(self.noise["encoder_velocity_noise_std_m_s"])))
            self.sample.update(
                socket_position_m=np.array([self.config["panel_x_m"], self.config["start_y_m"] + encoder, self.config["panel_z_m"]]),
                socket_velocity_m_s=np.array([0.0, velocity, 0.0]),
                encoder_joint_m=encoder,
                supervisor_encoder_velocity_m_s=velocity,
                conveyor_stopped=abs(velocity) <= .0005,
                encoder_capture_s=time_s,
            )
        if self.force_clock.due(time_s):
            self._capture_wrench(truth, time_s)
        for measurement in self.force_queue.ready(time_s):
            self.last_wrench_valid = measurement.valid
            wrench = measurement.data
            if wrench is None:
                continue
            self.sample.update(
                wrench_world_n=wrench.world_at_sensor[:3],
                torque_world_nm=wrench.world_at_sensor[3:],
                force_capture_s=measurement.capture_time_s,
                force_available_s=measurement.available_time_s,
                wrench_raw_sensor=wrench.raw_sensor,
                wrench_compensated_sensor=wrench.compensated_sensor,
                wrench_filtered_sensor=wrench.filtered_sensor,
                wrench_filtered_world_at_tcp=wrench.world_at_tcp,
                wrench_saturated=wrench.saturated,
            )
        valid_wrench = (
            self.last_wrench_valid
            and time_s - self.sample.get("force_capture_s", -np.inf) <= self.force_config["max_age_s"] + 1e-12
        )
        return {
            **self.sample, "stamp_s": time_s, "target_valid": True, "wrench_valid": valid_wrench,
            "gripper_opening": truth["gripper_opening"],
        }

    def _capture_wrench(self, truth, time_s):
        if self.force_processor is None:
            force, torque = truth["wrench_world_n"]
            self.last_wrench_valid = True
            self.sample.update(
                wrench_world_n=force + self.rng.normal(0.0, float(self.noise["force_noise_std_n"]), 3),
                torque_world_nm=torque,
                force_capture_s=time_s,
                force_available_s=time_s,
            )
            return
        rotation = truth["sensor_rotation"]
        offset = truth["tcp_position_m"] - truth["sensor_position_m"]
        raw = truth["site_sensor_raw"]
        sample = self.force_processor.update(time_s, raw, rotation, offset) if np.isfinite(raw).all() else None
        self.force_queue.schedule(SensorMeasurement(
            time_s, time_s + self.force_config["delay_s"], self.force_sequence,
            "force_sensor", sample is not None and not sample.saturated, sample,
        ))
        self.force_sequence += 1
