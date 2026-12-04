"""Vision speed and follow checks. Thresholds are declared before the runs.

Windows start at 0.45 s so the three-sample velocity fit has locked.
Ego-motion limit is 3 mm/s: one quarter of the 12 mm/s task speed.
Speed RMSE limit is 5 mm/s. Position bias limit is 2 mm.
Vision follow RMSE limit is 3 mm after 0.5 s. The encoder baseline on the
same follow scene is about 0.12 mm; vision is allowed to be looser, not unbounded.
Depth here is MuJoCo's ideal ray depth with zero delivery delay, not a real D405.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.pop("DISPLAY", None)

import numpy as np

from analysis.dynamic_insertion.vision_plot import save_vision_plot
from interfaces.vision import load_camera
from simulation.mujoco.cameras import CameraCapture
from simulation.mujoco.plant import InsertionPlant
from tasks.dynamic_insertion.config import apply_observation_source, load_scenario
from tasks.dynamic_insertion.runner import run_scenario, run_trial

THRESHOLDS = {
    "ego_velocity_abs_m_s": 0.003,
    "speed_rmse_m_s": 0.005,
    "position_bias_m": 0.002,
    "follow_rmse_m": 0.003,
}


def _late(streams, start=0.45):
    mask = (streams["time_s"] > start) & (streams["vision_valid"] > 0.5)
    return mask


def _shadow(speed, error, duration):
    config = apply_observation_source(load_scenario("scenarios/dynamic_insertion/follow.yaml"), "vision_shadow")
    config["duration_s"] = duration
    config["conveyor"]["speed_m_s"] = speed
    config["initial_tcp_error_m"] = error
    directory = Path(os.environ["VISION_CHECK_DIR"]) / f"shadow-{speed}-{error[1]}"
    run_trial(config, directory)
    streams = np.load(directory / "streams.npz")
    mask = _late(streams)
    valid_rate = float(np.mean(streams["vision_valid"] > 0.5))
    if not np.any(mask):
        streams.close()
        return {"velocity_mean_m_s": None, "velocity_rmse_m_s": None, "position_bias_m": None, "valid_rate": valid_rate}
    velocity = streams["vision_velocity_m_s"][mask]
    bias = streams["vision_position_m"][mask] - streams["socket_position_m"][mask, 1]
    streams.close()
    return {
        "velocity_mean_m_s": float(np.mean(velocity)),
        "velocity_rmse_m_s": float(np.sqrt(np.mean((velocity - speed) ** 2))),
        "position_bias_m": float(np.mean(bias)),
        "valid_rate": valid_rate,
    }


def _save_overlay(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from algorithms.perception.panel_feature import PanelFeatureTracker
    from rwa.model import pose
    from rwa.registry import load_robot

    config = apply_observation_source(load_scenario("scenarios/dynamic_insertion/follow.yaml"), "vision")
    plant = InsertionPlant(config)
    robot, _ = load_robot("flexiv_rizon4")
    target = np.array([config["panel_x_m"] - config["tcp_standoff_m"], config["start_y_m"], config["panel_z_m"]])
    plant.reset(robot.inverse_kinematics(pose(target, config["tcp_quaternion_xyzw"]))["q"])
    camera = load_camera(config["cameras"][0])
    capture = CameraCapture(plant.model, camera)
    frame = capture.render(plant.data, 0.0)
    feature = PanelFeatureTracker(config["vision"]["feature"]).locate(frame["rgb"], frame["depth_m"])
    capture.close()
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(frame["rgb"])
    if feature.get("pixel"):
        axis.scatter([feature["pixel"][0]], [feature["pixel"][1]], c="yellow", s=30)
    axis.set_title(f"cam0 feature {feature.get('reason')} depth {feature.get('depth_m')}")
    figure.tight_layout()
    figure.savefig(out / "cam0_feature.png")


def main():
    out = Path(os.environ["VISION_CHECK_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    _save_overlay(out)
    nominal = _shadow(0.012, [0, 0, 0], 1.2)
    ego = _shadow(0.0, [0, 0.02, 0], 0.9)
    reverse = _shadow(-0.02, [0, 0, 0], 1.0)
    assert nominal["valid_rate"] > 0.95, nominal
    assert abs(ego["velocity_mean_m_s"]) < THRESHOLDS["ego_velocity_abs_m_s"], ego
    assert nominal["velocity_rmse_m_s"] < THRESHOLDS["speed_rmse_m_s"], nominal
    assert reverse["velocity_mean_m_s"] < -0.01, reverse
    assert abs(nominal["position_bias_m"]) < THRESHOLDS["position_bias_m"], nominal

    follow = run_scenario("scenarios/dynamic_insertion/follow.yaml", out / "vision-follow", observation_source="vision")
    assert follow["metrics"]["conveyor_position_rmse_m"] < THRESHOLDS["follow_rmse_m"], follow["metrics"]
    save_vision_plot(follow["output"], out / "vision_sync.png", "vision follow: cam0 speed and TCP error")

    occluded = apply_observation_source(load_scenario("scenarios/dynamic_insertion/follow.yaml"), "vision")
    occluded["duration_s"] = 0.8
    occluded["vision"]["faults"] = [{"kind": "occlude", "start_s": 0.3, "duration_s": 0.2}]
    run_trial(occluded, out / "occlude")
    streams = np.load(out / "occlude" / "streams.npz")
    during = (streams["time_s"] > 0.42) & (streams["time_s"] < 0.48)
    after = streams["time_s"] > 0.7
    assert np.all(streams["vision_valid"][during] < 0.5)
    assert np.mean(streams["vision_valid"][after]) > 0.5
    streams.close()

    fixed = apply_observation_source(load_scenario("scenarios/dynamic_insertion/follow.yaml"), "vision", "cam_fixed")
    fixed["vision"]["feature"]["min_pixels"] = 4
    fixed["vision_feature"]["min_pixels"] = 4
    fixed["duration_s"] = 0.05
    run_trial(fixed, out / "fixed-camera")
    fixed_streams = np.load(out / "fixed-camera" / "streams.npz")
    assert np.mean(fixed_streams["vision_valid"]) > 0.5
    fixed_streams.close()

    report = {
        "thresholds": THRESHOLDS,
        "basis": "cam0 is the simulation view pose on the flange. The measured T_tcp_camera is kept on disk and is not the active extrinsic.",
        "nominal": nominal,
        "ego": ego,
        "reverse": reverse,
        "follow": {"output": follow["output"], **{k: follow["metrics"][k] for k in ("outcome", "reason", "conveyor_position_rmse_m")}},
        "camera_source": "simulation_assumption",
    }
    (out / "vision_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
