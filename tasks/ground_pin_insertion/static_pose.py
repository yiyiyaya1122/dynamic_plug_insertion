"""DPI-S1 stationary socket localization with an existing pivot TCP. Use --execute for real, bounded coarse approach."""
import argparse
import os
from collections import deque
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from algorithms.vision.static_socket import coarse_step, static_estimate, static_window
from algorithms.vision.tool_projection import project_tool_point, rigid
from algorithms.vision.ground_hole import measure_hole_pose
from algorithms.vision.static_face import static_measure, select_face
from algorithms.vision.station_plan import StationPlan
from algorithms.vision.panel_view import PanelView, check_panel
from tasks.tcp_projection.__main__ import load_geometry, camera_model

ROOT = Path(__file__).resolve().parents[2]


def load_reference(path):
    ref = json.loads(path.read_text())
    geo = load_geometry(path)
    geo["handeye_sha256"] = ref["handeye_sha256"]
    if (ref.get("tip_source") != "tcp_pivot" or ref.get("tcp_parent_frame") != "dobot_tool0"
            or not np.allclose(geo["tool_m"]*1000, ref["tcp_translation_mm_xyz"], atol=.001, rtol=0)):
        raise ValueError("需要同一 Tool 0 下的针尖 TCP 定点标定结果")
    _, pixel = project_tool_point(geo["tool_m"], geo["transform"], ref["K"], ref["D"])
    delta_px = float(np.linalg.norm(pixel-np.asarray(ref["pin_px"],float)))
    if not np.isfinite(delta_px):
        raise ValueError("无效的存档针尖标注")
    return ref, geo, delta_px


def replay(path, ref, geo):
    data = json.loads(path.read_text())
    if (data["handeye_sha256"] != ref["handeye_sha256"]
            or not np.allclose(data["tip_in_tool_m"], geo["tool_m"], atol=1e-8, rtol=0)):
        raise ValueError("存档的手眼或针尖偏移不匹配")
    tool = np.eye(4)
    xyzabc = np.asarray(data["tool_pose_mm_deg"], float)
    tool[:3, :3] = Rotation.from_euler("xyz", xyzabc[3:], degrees=True).as_matrix()
    tool[:3, 3] = xyzabc[:3]/1000
    bgr = cv2.imread(str(path.parent/"rgb.png"))
    depth = np.load(path.parent/"depth.npy", allow_pickle=False)
    if bgr is None or list(bgr.shape[1::-1]) != geo["size"]:
        raise ValueError("存档彩色图缺失或尺寸不匹配")
    K, D = np.array(ref["K"]), np.array(ref["D"])
    pose = measure_hole_pose(bgr, depth, K, D, tool@geo["transform"])
    return (bgr, pose, tool, K, D), dict(frames=1, mode="replay", static_checked=False,
                                      tool_source=data["tool_pose_source"], capture=str(path))


def station_geometry(handeye, tip_mm, observed):
    """Use only the selected machine's own, accepted Tool 0 hand-eye result."""
    data = json.loads(handeye.read_text())
    if (data.get("robot_reference_mode") != "flange" or data.get("robot_tool_reference") != "dobot_tool0"
            or (data.get("acceptance") or {}).get("passed") is not True):
        raise ValueError("当前工位需要验收通过的法兰系手眼标定")
    if tip_mm is not None or data.get("tcp_to_flange_mount"):
        geo = load_geometry(handeye, tip_mm)
    else:
        cam = data["camera_calibration"]
        geo = dict(frame=data["camera_optical_frame"], K=cam["camera_matrix"], D=cam["dist_coeffs"],
                   size=[cam["image_width"], cam["image_height"]], tool_m=None,
                   transform=rigid(data["methods"][data["recommended_method"]]["T_tcp_camera"]))
    geo["handeye_sha256"] = hashlib.sha256(handeye.read_bytes()).hexdigest()
    geo["calibration_sha256"] = geo["handeye_sha256"]
    ref = dict(K=geo["K"], D=geo["D"], handeye_sha256=geo["handeye_sha256"])
    residual = None
    if observed is not None:
        if geo["tool_m"] is None or not np.isfinite(observed).all() or not np.all(np.asarray(observed)>=0) or not np.all(np.asarray(observed)<geo["size"]):
            raise ValueError("需要有效 TCP 和当前夹持针尖图像坐标")
        _, uv = project_tool_point(geo["tool_m"],geo["transform"],ref["K"],ref["D"])
        residual = float(np.linalg.norm(uv-observed))
        geo["observed_px"] = observed
    return ref, geo, residual


def live(ref, geo, handeye, timeout, motion=None, *, output=None):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from cv_bridge import CvBridge
    from sensor_msgs.msg import CameraInfo, Image
    from tasks.socket_tracking.__main__ import FeedbackBuffer, read_handeye, seconds
    from tasks.socket_tracking.dobot_feedback import DobotFeedback, FEED_TOPIC, GET_POSE

    if handeye is None:
        files = (Path.home()/".ros/anyplug/calibration").glob("*/handeye_result.json")
        handeye = next((p for p in files if hashlib.sha256(p.read_bytes()).hexdigest()==ref["handeye_sha256"]),None)
    if handeye is None or hashlib.sha256(handeye.read_bytes()).hexdigest()!=ref["handeye_sha256"]:
        raise ValueError("缺少与 TCP 参考匹配的手眼文件，可用 --handeye 指定")
    data = json.loads(handeye.read_text())
    if (data.get("acceptance") or {}).get("passed") is False:
        raise ValueError("手眼独立验证未通过")
    camera, frame, _ = read_handeye(handeye, None, None, dobot=True)
    if frame != geo["frame"] or not np.allclose(camera,geo["transform"],atol=1e-8,rtol=0):
        raise ValueError("手眼光学坐标系或矩阵不一致")
    geo["rectified"] = data.get("color_rectified",False)
    geo["accepted"] = (data.get("acceptance") or {}).get("passed") is True
    if not geo["accepted"]:
        geo["warning"] = "手眼文件未记录验收通过，请独立核对 TCP 与手眼基准"
    ns = "/"+frame.removesuffix("_color_optical_frame")
    # Keep the ROS context alive until a pending MovL has received a Stop request.
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("dpi_s1_static_pose")
    try:
        buf = FeedbackBuffer()
        arm = DobotFeedback(node, buf, FEED_TOPIC, GET_POSE, 0.)
        colors, depths, infos = [deque(maxlen=12) for _ in range(3)]
        for kind, suffix, queue in [(Image,"/color/image_rect_raw",colors),
                                    (Image,"/aligned_depth_to_color/image_raw",depths),
                                    (CameraInfo,"/color/camera_info",infos)]:
            node.create_subscription(kind, ns+suffix, queue.append, qos_profile_sensor_data)
        cv2.setNumThreads(1)
        bridge = CvBridge()
        last_checked = None

        def video_ready(now):
            nonlocal last_checked
            if not all(q and 0 <= now-seconds(q[-1].header.stamp) <= .25 for q in (colors, depths)):
                return False
            if motion and motion[3] and colors[-1] is not last_checked:
                # Called before dispatch and inside move_once's Stop-protected loop.
                msg = colors[-1]
                if msg.header.frame_id != frame or [msg.width, msg.height] != geo["size"]:
                    raise ValueError("运动中相机几何变化")
                try:
                    detection, _ = select_face(bridge.imgmsg_to_cv2(msg, "bgr8"))
                    check_panel(detection.panel_corners_px, geo["size"])
                except Exception as exc:
                    raise ValueError(f"运动视野检查失败：{exc}") from exc
                last_checked = msg
            return True

        driver = None
        if motion:
            if not geo["accepted"]:
                raise ValueError("缺少通过验收的法兰手眼外参")
            from .static_motion import StaticMotion
            driver = StaticMotion(node, arm, video_ready)

        def acquire():
            # Require a fresh stationary verification for every observation.
            started = arm.now()
            colors.clear()
            depths.clear()
            deadline, last = time.monotonic()+timeout, -1.
            samples, captures = [], []
            depth_window = deque(maxlen=5)
            reason = "等待数据"
            last_error = ""
            snapshot = None
            while time.monotonic()<deadline and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=.03)
                now = arm.now()
                if not arm.stationary(now) or arm.state != "dobot_feedback_ready":
                    reason = "等待机械臂静止且 User 0 / Tool 0 已核对 · "+arm.state
                    samples.clear()
                    captures.clear()
                    depth_window.clear()
                    continue
                if arm.frame_source == "get_pose_verified" and (
                        arm.verified_at is None or arm.verified_at < started
                        or not 0 <= now-arm.verified_at <= 1.):
                    arm.check_tool_reference(refresh=True)
                    reason = "等待本段 GetPose 核对 User 0 / Tool 0"
                    samples.clear()
                    captures.clear()
                    depth_window.clear()
                    continue
                if not infos or not colors or not depths:
                    reason = f"等待 {ns} RGB、对齐深度和 CameraInfo"
                    continue
                for bgr_msg in reversed(colors):
                    stamp = seconds(bgr_msg.header.stamp)
                    if stamp <= last or not 0 <= now-stamp <= .25:
                        continue
                    tool = buf.at(stamp)
                    if tool is None:
                        reason = "等待曝光时刻的 Tool 0 反馈"
                        continue
                    dep = min(depths,key=lambda d:abs(seconds(d.header.stamp)-stamp))
                    if abs(seconds(dep.header.stamp)-stamp) <= .005:
                        break
                    reason = "等待同步 RGB-D"
                else:
                    continue
                last = stamp
                try:
                    info = infos[-1]
                    K,D = camera_model(info,geo)
                    if (bgr_msg.header.frame_id != frame or dep.header.frame_id != frame
                            or dep.encoding not in ("16UC1","32FC1") or [bgr_msg.width,bgr_msg.height] != geo["size"]
                            or (info.width,info.height)!=(bgr_msg.width,bgr_msg.height)
                            or not np.allclose(K,ref["K"],atol=.02,rtol=0) or not np.allclose(D,ref["D"])):
                        raise ValueError("相机坐标系、分辨率或内参与参考不符")
                    bgr = bridge.imgmsg_to_cv2(bgr_msg,"bgr8")
                    depth = bridge.imgmsg_to_cv2(dep,"passthrough")
                    if depth_window and stamp-depth_window[-1][0] > .10:
                        depth_window.clear()
                    depth_window.append((stamp, depth, seconds(dep.header.stamp)))
                    info_frame = dict(stamp=stamp, depth_stamps=[v[2] for v in depth_window],
                                      depth_encoding=dep.encoding, camera_frame=frame,
                                      K=K, D=D, T_base_tool0=tool, T_tool_camera=camera,
                                      handeye_sha256=ref["handeye_sha256"])
                    trace = {}
                    snapshot = (bgr, [v[1] for v in depth_window], None, info_frame, trace)
                    if len(depth_window) < 5:
                        reason = "等待 5 帧静止深度"
                        continue
                    # Only combine aligned depth while the wrist is stationary.
                    # Windows restart after each motion. Missing detections reset the pose checks.
                    z = np.stack(snapshot[1])
                    smoothed = np.partition(z, 2, axis=0)[2]
                    smoothed[(~np.isfinite(z) | (z<=0)).sum(axis=0)>=3] = 0
                    snapshot = (bgr, z, smoothed, info_frame, trace)
                    pose = static_measure(bgr,smoothed,K,D,tool@camera,trace=trace)
                    samples.append((stamp,tool,pose))
                    captures.append(((bgr,pose,tool,K,D), trace["stats"]))
                    reason = f"采集稳定帧 {len(samples)}/10"
                    if len(samples)>=10 and stamp-samples[0][0]>=.25:
                        idx,stats = static_window(samples)
                        if not 0 <= arm.now()-samples[idx][0] <= .5 or not arm.stationary(arm.now()):
                            raise ValueError("观测已过期")
                        return captures[idx][0],dict(stats,plane_fit=captures[idx][1],mode="live",static_checked=True,
                                                  stamp=samples[idx][0],tool_source=arm.frame_source,
                                                  verification_count=arm.verification_count,
                                                  verification_age_s=(arm.now()-arm.verified_at
                                                      if arm.verified_at is not None else None))
                except (ValueError,cv2.error) as error:
                    reason = last_error = str(error)
                    samples.clear()
                    captures.clear()
            missing = [topic for topic in (FEED_TOPIC, ns+"/color/image_rect_raw",
                       ns+"/aligned_depth_to_color/image_raw", ns+"/color/camera_info")
                       if not node.count_publishers(topic)]
            if last_error and last_error != reason:
                reason += " · " + last_error
            if missing:
                reason = "缺少发布者 " + ", ".join(missing)
            if colors:
                latest = bridge.imgmsg_to_cv2(colors[-1],"bgr8")
                if cv2.cvtColor(latest,cv2.COLOR_BGR2GRAY).max() < 10:
                    reason += "；cam0 彩色图近乎全黑，请检查照明、遮挡和相机曝光"
            if output is not None:
                from .plane_capture import save_failure
                save_failure(output, reason, snapshot)
            raise ValueError("未得到稳定的静态定位窗口："+reason)

        if driver is None:
            return acquire()
        return execute_static(acquire, driver, ref, geo, *motion)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def execute_static(acquire, driver, ref, geo, residual, gap_mm, output, wide=False, one_step=False):
    output.mkdir(parents=True, exist_ok=False)
    origin = initial_socket = None
    travelled = 0.
    log = output/"motion.jsonl"

    def record(event, **details):
        with log.open("a") as stream:
            stream.write(json.dumps(dict(event=event, wall=time.time(), **details),
                                    ensure_ascii=False, allow_nan=False)+"\n")

    try:
        station = StationPlan(gap_mm) if wide else None
        moves = 0
        limit = 96 if wide else 12
        for index in range(limit+1):
            sample, meta = acquire()
            folder = output/f"frame-{index:02d}"
            result = report(sample, meta, geo, residual, gap_mm, folder)
            tool = result["T_base_tool0"]
            if origin is None:
                origin, initial_socket = tool, result["T_base_socket"]
            view = None
            if wide:
                view = PanelView(tool, result["T_base_socket"], geo["transform"],
                                 sample[3], sample[4], geo["size"], result["panel_corners_px"])
                phase, goal = station.step(result, origin, initial_socket, travelled, residual, view)
            else:
                phase, goal = coarse_step(result, origin, initial_socket, travelled, residual)
            if (not geo.get("accepted") or not np.isfinite(result["plane_rms_mm"])
                    or result["plane_rms_mm"] > 2.5):
                raise ValueError("需要已验收的眼在手上外参和有效深度")
            if (not np.all(np.asarray(result["tip_predicted_px"]) >= 0)
                    or not np.all(np.asarray(result["tip_predicted_px"]) < sample[0].shape[1::-1])):
                raise ValueError("针尖投影超出当前画面")
            if phase in ("hold", "checkpoint"):
                actual, _ = driver.feedback(idle=True)
                if np.linalg.norm(actual[:3,3]-tool[:3,3]) > .0005:
                    raise ValueError("复测后机械臂位置改变")
                if phase == "checkpoint":
                    record("near_checkpoint", frame=index, gap_mm=result["gap_mm"], travel_mm=travelled)
                    print("近场切换点已静止，重新采集并检查姿态、孔位、间隙及视野。", flush=True)
                    if one_step and moves:
                        record("single_step_checked", frame=index, travel_mm=travelled)
                        return
                    continue
                record("coarse_hold", frame=index, travel_mm=travelled)
                print("静态粗接近完成，机械臂停在孔前。", flush=True)
                return
            if one_step and moves:
                driver.feedback(idle=True)
                record("single_step_checked", frame=index, travel_mm=travelled)
                print("首段到位，已重新定位，等待现场复核。", flush=True)
                return
            if index >= limit:
                raise ValueError("已达分段上限，粗定位未收敛")
            step = 1000*(goal[:3, 3]-tool[:3, 3])
            print(f"第 {moves+1} 段 {phase} · Base 修正 {step.round(3)} mm", flush=True)
            margin = view.margin(step) if wide else None
            if wide:
                print(f"面板预测最小边距 {margin:.1f} px", flush=True)
            record("planned", frame=index, phase=phase, delta_mm=step.tolist(), margin_px=margin)
            driver.move_once(tool, goal, meta["stamp"])
            moves += 1
            travelled += np.linalg.norm(step)
            record("settled", frame=index, travel_mm=travelled)
    except BaseException as error:
        record("aborted", reason=str(error) or type(error).__name__)
        raise


def report(sample, meta, geo, residual, gap_mm, folder):
    bgr, pose, tool, K, D = sample
    if geo["tool_m"] is None:
        folder.mkdir(parents=True,exist_ok=False)
        image = bgr.copy()
        point = tuple(np.rint(pose.detection.hole_px).astype(int))
        cv2.circle(image, point, 9, (50,255,90), 2, cv2.LINE_AA)
        cv2.putText(image, "Ground hole", (point[0]+13,point[1]+4), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (80,255,120), 1, cv2.LINE_AA)
        if not cv2.imwrite(str(folder/"overlay.png"),image):
            raise OSError("无法保存标注图")
        result = dict(meta, execute=False, pose_only=True, T_base_socket=pose.T_base_socket,
                      T_base_tool0=tool, hole_base_mm=pose.hole_base*1000,
                      hole_px=pose.detection.hole_px, normal_base=pose.normal_base,
                      plane_rms_mm=pose.plane_rms_m*1000, handeye_sha256=geo["handeye_sha256"])
        (folder/"pose.json").write_text(json.dumps(result,default=lambda v:v.tolist(),indent=2,allow_nan=False))
        print(f"地线孔中心 Base {np.round(pose.hole_base*1000,3)} mm · 法向 {pose.normal_base.round(4)}")
        print("尚未指定当前针尖 TCP，本次只定位插座。", folder)
        return result
    estimate = static_estimate(tool,pose.T_base_socket,geo["tool_m"],gap_mm)
    _, uv = project_tool_point(geo["tool_m"],geo["transform"],K,D)
    warnings = []
    if meta["mode"]=="replay" and "-3" in meta["tool_source"]:
        warnings.append("该帧采用 FeedInfo，采集时 GetPose 返回 -3，需在线复核 Tool 0")
    if residual is None:
        warnings.append("未核验本次 TCP 与图像投影，仅计算")
    elif residual>2:
        warnings.append(f"存档 TCP 投影和标注差 {residual:.2f} px，需核对同一夹持和手眼基准")
    if geo.get("warning"):
        warnings.append(geo["warning"])
    if estimate["gap_mm"] - gap_mm > 35 or estimate["lateral_norm_mm"] > 15:
        warnings.append("当前位置超出近场范围，须先完成远场修正")
    if estimate["gap_mm"] <= 0:
        warnings.append("估计针尖已到达或越过面板")
    if estimate["normal_to_base_x_deg"] > 3:
        warnings.append("面板法向与 Base X 偏差超过 3°，检查固定夹持姿态")
    if pose.plane_rms_m > .0025:
        warnings.append("面板拟合残差过大")
    if not np.all(uv >= 0) or not np.all(uv < bgr.shape[1::-1]):
        warnings.append("估计针尖位于画面之外")
    result = dict(meta, **estimate, execute=False, pose_only=True, physical_success_verified=False,
                  T_base_tool0=tool, tip_tool_mm=geo["tool_m"]*1000, reference_sha256=geo["calibration_sha256"],
                  handeye_sha256=geo["handeye_sha256"],
                  camera_frame=geo["frame"], plane_rms_mm=pose.plane_rms_m*1000,
                  face_samples=pose.face_samples, panel_corners_px=pose.detection.panel_corners_px,
                  hole_px=pose.detection.hole_px, tip_predicted_px=uv,
                  reference_error_px=residual, observed_tip_px=geo.get("observed_px"), warnings=warnings)
    folder.mkdir(parents=True,exist_ok=False)
    overlay=bgr.copy()
    def mark(point,color,label,offset):
        x,y=np.rint(point).astype(int)
        cv2.circle(overlay,(x,y),8,color,2,cv2.LINE_AA)
        cv2.putText(overlay,label,(x+offset,y-9),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    mark(pose.detection.hole_px,(110,255,90),"hole",-54)
    if geo.get("observed_px") is not None:
        mark(geo["observed_px"],(255,230,60),"tip observed",-100)
    if np.all(uv>=0) and np.all(uv<bgr.shape[1::-1]):
        mark(uv,(0,150,255),"TCP model",13)
    for i,desc in enumerate(["DPI-S1   "+meta["mode"]+"   |   MEASUREMENT",
            "Gap %.2f mm   |   Standoff %.1f mm"%(estimate["gap_mm"],gap_mm),
            "Base delta (mm)  %+.2f  %+.2f  %+.2f"%tuple(estimate["delta_base_mm"]),
            "Check TCP / hand-eye" if warnings else "Position estimate only"]):
        cv2.putText(overlay,desc,(12,overlay.shape[0]-88+i*23),cv2.FONT_HERSHEY_SIMPLEX,.52,
                    (40,178,255) if warnings and i==3 else (230,245,250),1,cv2.LINE_AA)
    if not cv2.imwrite(str(folder/"overlay.png"),overlay):
        raise OSError("无法保存标注图")
    (folder/"pose.json").write_text(json.dumps(result,default=lambda v:v.tolist(),indent=2,
                                              ensure_ascii=False,allow_nan=False)+"\n")
    for title,key in [("地线孔中心","hole_base_mm"),("当前针尖估计","tip_base_mm"),
                      ("孔前针尖目标","goal_tip_base_mm"),("Tool 0 目标","goal_tool0_base_mm"),
                      ("Base 修正量","delta_base_mm")]:
        print(f"{title}  {np.round(estimate[key],3)} mm")
    print(f"沿孔轴间隙 {estimate['gap_mm']:.2f} mm，横向偏差 {estimate['lateral_norm_mm']:.2f} mm")
    print(f"TCP 模型投影  {uv.round(2)} px，需独立核对")
    for warning in warnings:
        print("注意："+warning)
    print(folder)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--one-step", action="store_true", help="只运动一段，静止复测后退出")
    parser.add_argument("--wide", action="store_true", help="远场先到孔前 40 mm，较小目标需停稳复测后转近场")
    parser.add_argument("--execute", action="store_true", help="真机分段运动，停在孔前")
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--station",type=Path,help="本工位标定清单")
    parser.add_argument("--handeye",type=Path)
    parser.add_argument("--tip-mm", nargs=3, type=float, help="地线针尖相对 Tool 0 XYZ (mm)")
    parser.add_argument("--tip-px", nargs=2, type=float, help="当前固定夹持下独立观测到的针尖像素 u v")
    parser.add_argument("--gap-mm",type=float,help="目标 15–100 mm，工位默认 50 mm")
    parser.add_argument("--timeout",type=float,default=12.)
    parser.add_argument("--replay",type=Path,help="Directory with rgb.png, depth.npy and pose.json")
    parser.add_argument("--out",type=Path,help="New output directory")
    args = parser.parse_args()
    try:
        if args.station:
            if args.reference or args.replay or args.handeye:
                parser.error("工位配置禁止混用手眼、历史参考或回放")
            profile = json.loads(args.station.read_text())
            args.handeye = Path(profile["handeye"]).expanduser()
            if hashlib.sha256(args.handeye.read_bytes()).hexdigest() != profile["handeye_sha256"]:
                parser.error("工位手眼文件内容已变更，请更新工位记录")
            if args.tip_mm is None:
                if args.execute and profile.get("grasp_verified") is not True:
                    parser.error("旧工位夹持只可作估算，请先确认当前夹持的 TCP，显式传入 --tip-mm")
                args.tip_mm = profile["tip_mm"]
            args.wide = True
            if args.gap_mm is None:
                args.gap_mm = 50.
        if args.gap_mm is None:
            args.gap_mm = 15.
        if args.execute and args.wide and os.getenv("DPI_STATIC_SPEED_MM_S") not in {"2","3","4","5"}:
            parser.error("XYZ 视野约束模式请显式指定 DPI_STATIC_SPEED_MM_S 为 2、3、4 或 5")
        if args.one_step and not args.execute:
            parser.error("--one-step 需要 --execute")
        if args.replay and args.execute:
            parser.error("禁止回放触发机械臂运动")
        reference=args.reference
        if args.replay and (args.tip_mm or args.tip_px or args.handeye):
            parser.error("回放只能使用采集时的 TCP 和手眼")
        if reference and (args.tip_mm or args.tip_px):
            parser.error("已指定参考时禁止混用手动偏移")
        if args.execute and not reference and not args.replay and args.handeye and not args.tip_px:
            parser.error("请先核对当前夹持的 TCP，使用独立观测的 --tip-px u v 才能运动")
        if reference is None and (args.replay or args.handeye is None):
            refs=sorted((ROOT/"results/ground_pin_reference").glob("*/reference.json"))
            matches=[p for p in refs if json.loads(p.read_text()).get("tip_source")=="tcp_pivot"]
            if len(matches)!=1:
                parser.error("请用 --reference 指定本次夹持的 TCP 参考文件")
            reference=matches[0]
        if not np.isfinite(args.gap_mm) or not 15<=args.gap_mm<=100:
            parser.error("--gap-mm must be 15–100 mm")
        if not np.isfinite(args.timeout) or not 1<=args.timeout<=90:
            parser.error("--timeout must be 1–90 s")
        if reference is None:
            ref,geo,residual=station_geometry(args.handeye,args.tip_mm,args.tip_px)
        else:
            if args.tip_mm or args.tip_px:
                parser.error("--tip-mm/--tip-px 请配合当前 --handeye 独立使用")
            ref,geo,residual=load_reference(reference)
        output=args.out or ROOT/"results/static_socket_pose"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        if args.station and args.station.exists():
            geo["station_file"] = str(args.station)
        if args.execute:
            if residual is None or not np.isfinite(residual) or residual>2:
                parser.error(f"当前 TCP 投影复核未通过（{residual} px），禁止自动运动")
            print(f"DPI-S1 · 真机静态粗接近 · 孔前 {args.gap_mm:g} mm · {output}",flush=True)
            live(ref,geo,args.handeye,args.timeout,output=output,motion=(residual,args.gap_mm,output,args.wide,args.one_step))
            return
        print(f"DPI-S1 · 仅计算，保持当前姿态，孔前 {args.gap_mm:g} mm · {reference or args.handeye}",flush=True)
        if args.replay:
            sample,meta=replay(args.replay/"pose.json",ref,geo)
        else:
            sample,meta=live(ref,geo,args.handeye,args.timeout,output=output)
        result = report(sample,meta,geo,residual,args.gap_mm,output)
        if args.wide and not args.replay and residual is not None:
            from .validate_fov import simulate
            preview = dict(steps=[], execute=False, prediction_only=True)
            try:
                view = PanelView(result["T_base_tool0"], result["T_base_socket"],
                                 geo["transform"], sample[3], sample[4], geo["size"],
                                 result["panel_corners_px"])
                simulate(result, geo, view, preview)
            except ValueError as exc:
                preview["status"] = str(exc)
            (output/"preview.json").write_text(json.dumps(preview, indent=2, ensure_ascii=False,
                                                           allow_nan=False)+"\n")
            if preview["status"] == "hold":
                steps = preview["steps"]
                checkpoint = preview.get("checkpoint_after_steps")
                margin = min((v["margin_px"] for v in steps), default=view.margin(np.zeros(3)))
                print(f"只读几何推演：共 {len(steps)} 段，最小预测边距 {margin:.1f} px，"
                      f"终点间隙 {preview['remaining_mm'][0]:.2f} mm")
                if checkpoint is not None:
                    print(f"第 {checkpoint} 段后需静止复测，近场预计 {len(steps)-checkpoint} 段")
            else:
                print("只读推演未收敛：", preview["status"])
    except KeyboardInterrupt:
        raise SystemExit("操作中断，请核对机械臂状态")
    except (ValueError,RuntimeError,cv2.error,KeyError,ImportError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
