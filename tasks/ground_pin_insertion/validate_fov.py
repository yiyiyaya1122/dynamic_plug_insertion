"""Offline geometry validation only. Never imports ROS or calls motion services."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from algorithms.vision.static_face import select_face
from algorithms.vision.static_socket import static_estimate
from algorithms.vision.station_plan import StationPlan
from algorithms.vision.panel_view import PanelView, border, MARGIN
from tasks.tcp_projection.__main__ import load_geometry


def simulate(r, g, view, row):
    """Fixed-scene prediction, independent of ROS and driver objects."""
    origin, socket = np.asarray(r["T_base_tool0"]), np.asarray(r["T_base_socket"])
    view = deepcopy(view)
    tool, travel = origin.copy(), 0.
    row["status"] = "limit"
    plan = StationPlan(r["standoff_mm"])
    for index in range(97):
        e = static_estimate(tool,socket,g["tool_m"],r["standoff_mm"])
        e.update(stamp=index, mode=r["mode"], static_checked=r["static_checked"], T_base_tool0=tool)
        row["remaining_mm"] = [e["gap_mm"],e["lateral_norm_mm"]]
        try:
            phase, goal = plan.step(e,origin,socket,travel,r["reference_error_px"],view)
        except ValueError as exc:
            row["status"] = str(exc)
            break
        if phase == "checkpoint":
            row["checkpoint_after_steps"] = len(row["steps"])
            continue
        if phase == "hold":
            row["status"] = "hold"
            break
        d = (goal[:3,3]-tool[:3,3])*1000
        margin = view.margin(d)
        if np.linalg.norm(d)>5.00001 or margin < MARGIN-1e-6:
            raise RuntimeError("越界")
        row["steps"].append(dict(phase=phase, delta_mm=d.tolist(), margin_px=margin))
        travel += np.linalg.norm(d)
        tool = goal
        view.points -= d @ view.R


def validate(folder, handeye):
    digest = hashlib.sha256(handeye.read_bytes()).hexdigest()
    rows = []
    previous = None
    for frame in sorted(folder.glob("frame-*")):
        r = json.loads((frame/"pose.json").read_text())
        if digest != r["handeye_sha256"] or r["mode"] != "live" or not r["static_checked"]:
            raise ValueError("未通过标定哈希或静止采集检查")
        g = load_geometry(handeye, r["tip_tool_mm"])
        im = cv2.imread(str(frame/"overlay.png"))
        if im is None or list(im.shape[1::-1]) != list(g["size"]):
            raise ValueError("缺少原尺寸图像")
        if "panel_corners_px" in r:
            corners = np.array(r["panel_corners_px"])
        else:
            # Burned-in TCP captions can merge into the white contour.
            caption = (cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:,:,1] > 100) & (np.indices(im.shape[:2])[0] > r["hole_px"][1]+30)
            im[caption] = 0
            corners = select_face(im)[0].panel_corners_px
        origin, socket = np.array(r["T_base_tool0"]), np.array(r["T_base_socket"])
        view = PanelView(origin, socket, g["transform"], g["K"], g["D"], g["size"], corners)
        row = dict(frame=frame.name, observed_margin=border(corners,g["size"]), steps=[])
        if previous is not None:
            v, t = previous
            predicted = v.pixels([(origin[:3,3]-t[:3,3])*1000])[0]
            row["previous_edge_error_px"] = float(np.max(np.abs(
                np.r_[predicted.min(0),predicted.max(0)]-np.r_[corners.min(0),corners.max(0)])))
        previous = deepcopy(view), origin
        simulate(r, g, view, row)
        rows.append(row)
    if not rows:
        raise ValueError("未找到存档帧")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("handeye", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.folder,args.handeye), ensure_ascii=False,indent=2,allow_nan=False))
