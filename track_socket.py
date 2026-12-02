"""Track the socket S_front keypoint in cam0 image coordinates."""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from compute_state.plug_insertion.dual_center_offset_detector import DualCenterOffsetDetector


class Tracker:
    def __init__(self):
        self.stamp = None
        self.position = None
        self.velocity = np.zeros(2)

    def update(self, stamp, detection):
        socket = detection['socket']['alignment_xy']
        plug = detection['plug']['alignment_xy']
        result = {'valid': False, 'reason': 'socket_keypoint_missing'}
        if 'template_score' in detection:
            result['template_score'] = detection['template_score']
        if socket is None:
            result['reason'] = detection['socket']['keypoints']['S_front']['source']
            return result
        observed = np.asarray(socket, dtype=float)
        if not np.isfinite(observed).all():
            return {'valid': False, 'reason': 'nonfinite_keypoint'}
        if self.stamp is not None and stamp <= self.stamp:
            return {'valid': False, 'reason': 'nonmonotonic_frame'}
        if self.stamp is None or stamp - self.stamp > 0.25:
            self.position = observed.copy()
            self.velocity[:] = 0
        else:
            dt = stamp - self.stamp
            prediction = self.position + self.velocity * dt
            residual = observed - prediction
            self.position = prediction + 0.65 * residual
            self.velocity += 0.08 * residual / dt
        self.stamp = stamp
        return {
            **result,
            'valid': True,
            'reason': 'ok',
            'socket_uv': observed.tolist(),
            'filtered_socket_uv': self.position.tolist(),
            'image_velocity_px_s': self.velocity.tolist(),
            'plug_uv': plug,
            'delta_uv': (observed - plug).tolist() if plug is not None else None,
        }


class TemplateDetector:
    """Track a user-selected socket patch at an approximately fixed scale."""

    def __init__(self, roi):
        self.roi = roi
        self.template = None

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y, width, height = self.roi
        if self.template is None:
            if min(x, y) < 0 or min(width, height) < 12 or (
                x + width > gray.shape[1] or y + height > gray.shape[0]
            ):
                raise ValueError('Template ROI must fit inside the initial frame')
            self.template = gray[y:y + height, x:x + width].copy()
            if self.template.std() < 5:
                raise ValueError('Template ROI needs visible texture')
        score_map = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (left, top) = cv2.minMaxLoc(score_map)
        score_map[max(0, top - height // 2):top + height // 2 + 1,
                  max(0, left - width // 2):left + width // 2 + 1] = -1
        second = cv2.minMaxLoc(score_map)[1]
        point = None
        reason = 'template_low_confidence'
        if score >= 0.65 and score - second >= 0.08:
            point = [left + width / 2, top + height / 2]
            reason = 'visible'
        return {
            'socket': {'alignment_xy': point, 'keypoints': {'S_front': {'source': reason}}},
            'plug': {'alignment_xy': None},
            'template_score': float(score),
        }


def replay(path, detector, tracker):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f'Cannot read video or frame rate: {path}')
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            stamp = index / fps
            result = tracker.update(stamp, detector.detect(frame))
            print(json.dumps({'frame': index, 'video_time_s': stamp, **result}), flush=True)
            index += 1
        if not index:
            raise RuntimeError(f'No decodable video frames: {path}')
    finally:
        capture.release()


def run_ros(args, detector, tracker):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    class SocketNode(Node):
        def __init__(self):
            super().__init__('socket_tracking')
            self.pending = None
            self.last_received = None
            self.stale_reported = False
            self.output = self.create_publisher(String, '/socket_tracking/observation', 5)
            self.subscription = self.create_subscription(
                CompressedImage, args.topic, self.receive, qos_profile_sensor_data)
            self.timer = self.create_timer(1 / args.rate, self.process)

        def receive(self, message):
            self.last_received = time.monotonic()
            self.pending = (message, self.last_received)
            self.stale_reported = False

        def publish(self, observation):
            self.output.publish(String(data=json.dumps(observation)))

        def process(self):
            if self.pending is None:
                if not self.stale_reported and (
                    self.last_received is None or time.monotonic() - self.last_received > 0.3
                ):
                    self.publish({'valid': False, 'reason': 'camera_timeout'})
                    self.stale_reported = True
                return
            message, received = self.pending
            self.pending = None
            stamp = message.header.stamp
            stamp_ns = stamp.sec * 10**9 + stamp.nanosec
            frame = cv2.imdecode(np.frombuffer(message.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            result = {'valid': False, 'reason': 'decode_failed'}
            if frame is not None:
                detection = detector.detect(frame)
                if stamp_ns <= 0:
                    result = {'valid': False, 'reason': 'missing_image_stamp'}
                elif time.monotonic() - received > 0.3:
                    result = {'valid': False, 'reason': 'processing_timeout'}
                else:
                    result = tracker.update(stamp_ns / 1e9, detection)
            self.publish({'stamp_ns': stamp_ns, 'frame_id': message.header.frame_id, **result})

    rclpy.init()
    node = SocketNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_weights = (Path(__file__).resolve().parent.parent /
        'task_handle/src/compute_state/models/plug_center_delta/insertion.onnx')
    parser.add_argument('--weights', type=Path, default=default_weights)
    parser.add_argument('--video', type=Path, help='Replay a video and write JSONL to stdout')
    parser.add_argument('--template-roi', nargs=4, type=int, metavar=('X', 'Y', 'W', 'H'),
                        help='Initial socket patch in pixels; reports patch center')
    parser.add_argument('--topic', default='/cam_0/color/image_rect_raw/compressed')
    parser.add_argument('--rate', type=float, default=10)
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--keypoint-confidence', type=float, default=0.35)
    args = parser.parse_args()
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error('--rate must be finite and positive')
    detector = (TemplateDetector(args.template_roi) if args.template_roi else
                DualCenterOffsetDetector(str(args.weights), conf_thres=args.confidence,
                                         kpt_conf_thres=args.keypoint_confidence))
    tracker = Tracker()
    if args.video:
        replay(args.video, detector, tracker)
    else:
        run_ros(args, detector, tracker)


if __name__ == '__main__':
    main()
