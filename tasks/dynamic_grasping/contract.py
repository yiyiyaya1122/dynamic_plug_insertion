"""Dynamic grasping contract derived from the existing AnyPlug services.

This module does not run a grasp. It fixes the inputs, outputs, and the rule
that a closed gripper is not a successful grasp.
"""

from dataclasses import dataclass


SOURCES = {
    "coarse_to_fine_keypoints": {
        "path": "/home/midea/projects/anyplug-AI/grasp_line/src/keypoint_detection_service",
        "service": "/detect_keypoints",
        "srv": "plug_interface/srv/ComputeGripLinePoint",
        "disposition": "adapt",
        "condition": "Current service is eye-to-hand only and subscribes to a fixed Berxel RGBD topic. Wrist D405 eye-in-hand is not accepted.",
    },
    "grasp_pose_strategy": {
        "path": "/home/midea/projects/anyplug-AI/grasp_line/src/keypoint_detection_service/scripts/grasp_pose_strategy.py",
        "disposition": "reuse",
        "condition": "Pure function of machine category and grasp count. It has no target velocity, delay, or close-time prediction.",
    },
    "line_state_check": {
        "path": "/home/midea/projects/anyplug-AI/task_handle/src/compute_state/compute_state/state_detection/state_detection_service.py",
        "service": "plug_interface/srv/StatusRecognition",
        "disposition": "reuse",
        "condition": "S1 is the grasp-line check. It returns success from perception, not from a gripper command. Dynamic motion is not covered.",
    },
    "gripper": {
        "path": "/home/midea/projects/anyplug/src/end_grip_dahuan",
        "service": "plug_interface/srv/ToolDahunnCtrl",
        "disposition": "adapt",
        "condition": "grip_position and rot_degree command a Dahuan RGI. Command completion is not line retention.",
    },
    "wrist_d405": {
        "path": "/home/midea/projects/anyplug/src/camera_drivers/realsense_camera/scripts/d405_wrist.py",
        "disposition": "baseline",
        "condition": "Launch exists for wrist color cameras. The checked launch disables depth. No verified wrist hand-eye result was found.",
    },
    "hand_eye": {
        "path": "/home/midea/projects/anyplug-AI/grasp_line/src/calibration",
        "disposition": "baseline",
        "condition": "Stored results inspected are eye-to-hand Berxel calibrations, not a wrist D405 extrinsic.",
    },
    "behavior_tree": {
        "path": "/home/midea/projects/anyplug/src/bt_task/task_server/behavior_trees",
        "disposition": "baseline",
        "condition": "Static plug sequences. Dynamic following and close timing are not in those trees.",
    },
    "weights": {
        "path": "/home/midea/projects/anyplug-AI/grasp_line/src/keypoint_detection_service/weights",
        "disposition": "blocked_for_this_repo",
        "condition": "Local TensorRT/ONNX/PT files exist on this machine. They are not part of dynamic_plug_insertion and were not executed here.",
    },
}


M2_CASES = (
    {"id": "A", "name": "static_baseline", "motion": False, "close": True, "perception": "ideal_or_recorded"},
    {"id": "B", "name": "follow_only", "motion": True, "close": False, "perception": "ideal_grasp_point"},
    {"id": "C", "name": "timed_close", "motion": True, "close": True, "perception": "ideal_with_known_delay"},
    {"id": "D", "name": "end_to_end", "motion": True, "close": True, "perception": "d405_or_recording"},
    {"id": "E", "name": "expected_failures", "motion": True, "close": True, "perception": "occlusion_and_miss"},
)


@dataclass
class GraspCommand:
    stamp_s: float
    valid_for_s: float
    gripper_closed: bool
    line_check_passed: bool | None

    @property
    def success(self) -> bool:
        return self.line_check_passed is True


def unsupported(name: str) -> dict:
    return {"status": "unsupported", "capability": name}
