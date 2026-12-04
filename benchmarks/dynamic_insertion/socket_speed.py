"""Score socket velocity sources on the same encoder-controlled MuJoCo motion."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from recording.store import write_json
from tasks.dynamic_insertion.config import ROOT, load_scenario
from tasks.dynamic_insertion.runner import run_trial


def score(streams, method):
    t = streams["time_s"]
    cap = streams["vision_capture_time_s"]
    # One row per acquisition, after the velocity fit has filled its window.
    frame = (t > 0.5) & np.r_[True, np.diff(cap) > 0]
    truth = streams["socket_velocity_m_s"][:, 1]
    measured = streams["vision_velocity_m_s"]
    valid = frame & (streams["vision_valid"] > 0.5)
    if method == "encoder":
        valid = frame
        measured = streams["socket_velocity_observed_m_s"][:,1]
    error = (measured[valid]-truth[valid])*1000
    reasons, counts = np.unique(streams["vision_feature_reason"][frame],return_counts=True)
    return dict(frames=int(frame.sum()), valid=int(valid.sum()),
                mean_mm_s=float(measured[valid].mean()*1000) if len(error) else None,
                rmse_mm_s=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                detection_counts={} if method=="encoder" else dict(zip(reasons.tolist(),counts.tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed",type=float,default=0.012,help="Signed conveyor speed in m/s")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    output = args.output or ROOT/"results/socket_speed"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True,exist_ok=False)
    report = {}
    for method in ("holes_geometry","holes_s3","panel_patch"):
        config = load_scenario("scenarios/dynamic_insertion/cn3_follow.yaml")
        config["observation_source"] = "vision_shadow"
        config["conveyor"]["speed_m_s"] = args.speed
        feature = config["vision"]["feature"]
        feature.update(method=method, comparison_patch=True, allow_full_frame=False)
        if method=="panel_patch":
            feature["offset_in_socket_m"] = feature["patch_offset_m"]
        run_trial(config,output/method)
        with np.load(output/method/"streams.npz") as streams:
            report[method] = score(streams,method)
            if method=="holes_geometry":
                report["encoder"] = score(streams,"encoder")
    write_json(output/"comparison.json",report)
    for name,row in report.items():
        print(name,row)
    print(output)


if __name__=="__main__":
    main()
