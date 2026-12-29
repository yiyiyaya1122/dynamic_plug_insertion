"""Read-only, eye-in-hand TCP projection inspector. No controller or arm dependencies."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import webbrowser

import cv2
import numpy as np

from algorithms.vision.tool_projection import project_tool_point, rigid



def load_geometry(path, tip_mm=None):
    """Read either a DPI capture or an eye-in-hand result from Control Center."""
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("标定文件须为 JSON 对象")
    if "T_tool_camera" in data:
        transform = data["T_tool_camera"]
        frame = data["camera_frame"]
        parent = data.get("tcp_parent_frame", "Tool 0")
        K, D, size = data["K"], data["D"], data["image_size"]
        if data.get("tool_frame") and data.get("tcp_parent_frame") and parent != data["tool_frame"]:
            raise ValueError("TCP 与手眼矩阵使用了不同工具系")
        offset = data.get("tip_in_tool_m")
        source = data.get("tip_source", "reference")
    else:
        if data.get("calibration_mode") != "eye-in-hand" or data.get("result_transform") != "T_tcp_camera":
            raise ValueError("需要眼在手上的 T_tcp_camera")
        transform = data["methods"][data["recommended_method"]]["T_tcp_camera"]
        frame = data["camera_optical_frame"]
        parent = data["robot_tool_reference"]
        mount = data.get("tcp_to_flange_mount") or {}
        offset = None
        if tip_mm is None and mount:
            if (data.get("robot_reference_mode") != "flange" or mount.get("parent_frame") != "flange"
                    or mount.get("child_frame") != "tcp"):
                raise ValueError("手眼与 TCP 的参考系不一致，请检查标定文件")
            offset = np.asarray(mount["translation_mm_xyz"], float) / 1000.
        source = "tcp_to_flange_mount"
        cam = data.get("camera_calibration") or {}
        if cam:
            K = cam["camera_matrix"]
            D = cam.get("dist_coeffs", cam.get("distortion", []))
            size = [cam["image_width"], cam["image_height"]]
        else:
            K = D = size = None
    if tip_mm is not None:
        offset = np.asarray(tip_mm, float) / 1000.
        source = "manual_mm"
    if offset is None:
        raise ValueError("文件未保存针尖偏移，请用 --tip-mm 指定同一工具系下的 XYZ（毫米）")
    offset = np.asarray(offset, float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("请输入三个有限的工具坐标")
    if not isinstance(frame, str) or not frame or not isinstance(parent, str) or not parent:
        raise ValueError("缺少光学坐标系或工具坐标系")
    warning = ""
    if data.get("tcp_note"):
        warning = "存档含 TCP 参考系备注，请核对手眼与工具偏移的基准。"
    elif "T_tool_camera" not in data and not (data.get("acceptance") or {}).get("passed"):
        warning = "手眼文件未记录验收通过，仅作投影诊断。"
    return dict(tool_m=offset, transform=rigid(transform), file=path.name,
                calibration_sha256=hashlib.sha256(raw).hexdigest(), warning=warning,
                frame=frame, parent=parent, source=source, K=K, D=D, size=size,
                color_topic=data.get("color_topic"), info_topic=data.get("camera_info_topic"),
                rectified=data.get("color_rectified", False))


def prediction(geometry, size, K, D, observed=None):
    if geometry["size"] is not None and list(size) != list(geometry["size"]):
        raise ValueError("图像分辨率与标定不一致，须使用原始分辨率")
    point = geometry["tool_m"]
    xyz, uv = project_tool_point(point, geometry["transform"], K, D)

    def inside(p):
        return bool(np.all(p >= 0) and np.all(p < size))

    result = dict(calibration_sha256=geometry["calibration_sha256"], file=geometry["file"],
                  warning=geometry["warning"], frame=geometry["frame"], tool_frame=geometry["parent"], source=geometry["source"],
                  tool_mm=(point*1000).tolist(), camera_mm=(xyz*1000).tolist(),
                  image_size=list(size), predicted_px=uv.tolist(), in_frame=inside(uv),
                  observed_px=None, delta_px=None, error_px=None)
    if observed is not None:
        mark = np.asarray(observed, float)
        if mark.shape != (2,) or not np.isfinite(mark).all() or not inside(mark):
            raise ValueError("标注点超出原图")
        result.update(observed_px=mark.tolist(), delta_px=(uv-mark).tolist(),
                      error_px=float(np.linalg.norm(uv-mark)))
    return result


def read_image(path, geometry, image=None):
    raw = path.read_bytes()
    data = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != geometry["calibration_sha256"]:
        raise ValueError("参考文件发生变化，请重新加载")
    if geometry["K"] is None:
        raise ValueError("旧手眼文件未保存内参，请用 --reference 或实时 CameraInfo")
    mark = None
    if image is None:
        if "image" not in data:
            raise ValueError("请用 --image 指定原始图像")
        image = path.parent / data["image"]
        content = image.read_bytes()
        if hashlib.sha256(content).hexdigest() != data["image_sha256"]:
            raise ValueError("参考图片校验失败，拒绝使用历史标注")
        mark = data.get("pin_px")
    else:
        content = image.read_bytes()
    bgr = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("无法读取图片")
    status = prediction(geometry, bgr.shape[1::-1], geometry["K"], geometry["D"], mark)
    return bgr, dict(status, image=image.name, image_sha256=hashlib.sha256(content).hexdigest(), intrinsics="存档 K + D", stamp=None)


def camera_model(info, geometry):
    if info.header.frame_id != geometry["frame"]:
        raise ValueError("CameraInfo 光学坐标系与标定不符")
    if geometry["rectified"]:
        return np.asarray(info.p, float).reshape(3, 4)[:, :3], np.zeros(5)
    if info.distortion_model not in ("plumb_bob", "rational_polynomial", ""):
        raise ValueError("当前工具只支持 OpenCV 针孔相机模型")
    return np.asarray(info.k, float).reshape(3, 3), np.asarray(info.d, float)


def live_feed(geometry):
    # All ROS imports are optional for offline inspection.
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from cv_bridge import CvBridge
    if not (geometry["color_topic"] and geometry["info_topic"]) and not geometry["frame"].endswith("_color_optical_frame"):
        raise ValueError("无法从光学坐标系推断彩色图像话题，请提供带 color_topic 的标定")
    rclpy.init(args=[])
    node = rclpy.create_node("tcp_projection_viewer")
    bridge = CvBridge()
    namespace = geometry["frame"].removesuffix("_color_optical_frame")
    topic = geometry["color_topic"] or f"/{namespace}/color/image_rect_raw"
    info_topic = geometry["info_topic"] or f"/{namespace}/color/camera_info"
    state = {"info": None, "image": None}

    def capture(msg):
        state["image"] = (time.monotonic(), msg)

    node.create_subscription(CameraInfo, info_topic, lambda msg: state.update(info=msg), qos_profile_sensor_data)
    node.create_subscription(Image, topic, capture, qos_profile_sensor_data)
    thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()
    print(f"只读 RGB  {topic}   {info_topic}", flush=True)

    def read():
        info, frame = state["info"], state["image"]
        if info is None or frame is None:
            raise ValueError("等待 RGB 和 CameraInfo · "+topic)
        received, msg = frame
        if time.monotonic() - received > 1:
            raise ValueError("相机画面已过期，请检查彩色图像流")
        if msg.header.frame_id != geometry["frame"] or (msg.width, msg.height) != (info.width, info.height):
            raise ValueError("彩色图像与相机标定的坐标系或尺寸不匹配")
        K, D = camera_model(info, geometry)
        result = prediction(geometry, (msg.width, msg.height), K, D)
        label = "P · rectified" if geometry["rectified"] else "K + D"
        stamp = f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}"
        try:
            bgr = bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as exc:
            raise ValueError(f"ROS image conversion failed: {exc}") from exc
        return bgr, dict(result, image=topic, intrinsics=label, stamp=stamp)

    def close():
        rclpy.shutdown()
        thread.join(timeout=2)
        node.destroy_node()
    return read, close


def encoded_frame(frame):
    photo, result = frame
    ok, data = cv2.imencode(".png", photo, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("无法编码图像")
    return json.dumps(dict(result, png=base64.b64encode(data).decode()), allow_nan=False)


def page(frame=None):
    html = Path(__file__).with_name("ui.html").read_text()
    if frame is not None:
        html = html.replace("const embedded=null;", "const embedded="+encoded_frame(frame).replace("<", r"\u003c")+";")
    return html.encode()


def serve(read, port, launch):
    html = page()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == "/":
                payload, kind = html, "text/html; charset=utf-8"
            elif self.path == "/frame":
                try:
                    payload = encoded_frame(read()).encode()
                except (ValueError, RuntimeError, cv2.error) as error:
                    payload = json.dumps(dict(error=str(error))).encode()
                kind = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"TCP 投影检查  {url}   Ctrl+C 退出", flush=True)
        if launch:
            webbrowser.open(url)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", type=Path, help="DPI reference.json")
    source.add_argument("--handeye", type=Path, help="Eye-in-hand handeye_result.json")
    parser.add_argument("--tip-mm", type=float, nargs=3, metavar=("X","Y","Z"), help="Override the tool point in mm")
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument("--image", type=Path, help="Unscaled color image in the same camera geometry")
    frames.add_argument("--live", action="store_true", help="ROS color + CameraInfo only")
    parser.add_argument("--html", type=Path, help="Write a self-contained offline inspection page")
    parser.add_argument("--print-json", action="store_true", help="Offline computation without a server")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    path = (args.reference or args.handeye).expanduser().resolve()
    close = None
    try:
        g = load_geometry(path, args.tip_mm)

        if args.live:
            if args.print_json or args.html:
                parser.error("--print-json and --html require an offline image")
            read, close = live_feed(g)
        else:
            frame = read_image(path, g, args.image)
            if args.html:
                with args.html.open("xb") as fp:
                    fp.write(page(frame))
                print(args.html.resolve())
            if args.print_json:
                print(json.dumps(frame[1], ensure_ascii=False, indent=2, allow_nan=False))
            if args.html or args.print_json:
                return

            def read():
                return frame
        serve(read, args.port, not args.no_browser)
    except KeyboardInterrupt:
        pass
    except (OSError, ImportError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as error:
        parser.error(str(error))
    finally:
        if close:
            close()


if __name__ == "__main__":
    main()
