"""Shadow the shared estimator on live topics and do not send motion.

Checked sources, not a live graph:
- This repo's camera entry uses /cam_0/color/image_rect_raw/compressed.
- anyplug d405_wrist.py names cameras cam_wrist_1 and cam_wrist_2, 640x480x30,
  and sets enable_depth false. A depth topic is therefore not provided by that launch.
- grasp_line keypoint detection subscribes to /camera_berxel/aligned_rgbd and only
  accepts an eye-to-hand T_base_camera. That extrinsic is not a wrist D405 calibration.

Defaults below are the topics a wrist D405 would use if depth were enabled.
Override them from the machine that actually publishes. The control period follows
the camera rate. The simulation 1 ms period is not a field rate.
"""

from __future__ import annotations

from algorithms.vision.socket_track import SocketVelocityPipeline
from tasks.dynamic_insertion.policy import InsertionPolicy
from tasks.dynamic_insertion.vision_obs import merge_vision_observation

COLOR_TOPIC = "/cam_0/color/image_raw"
DEPTH_TOPIC = "/cam_0/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/cam_0/color/camera_info"
FLANGE_TOPIC = "/flexiv_robot_node/flexiv_tcp_state"


def shadow_step(pipeline: SocketVelocityPipeline, policy: InsertionPolicy, observation: dict, rgb, depth, capture_time_s, arrival_time_s, parent_position_m, parent_quaternion_xyzw, config: dict):
    """Return the estimate and the command that would be sent. Nothing is published."""
    estimate = pipeline.update(
        rgb, depth, capture_time_s, arrival_time_s, parent_position_m, parent_quaternion_xyzw,
    )
    merged = merge_vision_observation(observation, estimate, {**config, "observation_source": "vision"})
    command = policy.command(merged, "sync")
    return {
        "estimate": estimate,
        "command_linear_m_s": command.linear_m_s.tolist(),
        "command_stamp_s": command.stamp_s,
        "command_valid_for_s": command.valid_for_s,
        "sent": False,
        "control_period_note": "Use the camera period on the robot. Do not copy the 1 ms simulation period.",
    }


def main(argv=None):
    try:
        import rclpy  # noqa: F401
    except ImportError:
        print("backend: ros2_shadow  status: unsupported  reason: rclpy is not installed in this environment")
        print(f"expected color: {COLOR_TOPIC}")
        print(f"expected depth: {DEPTH_TOPIC}")
        print(f"expected info: {INFO_TOPIC}")
        print(f"expected flange: {FLANGE_TOPIC}")
        return 2
    print("backend: ros2_shadow  status: ready  sent: false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
