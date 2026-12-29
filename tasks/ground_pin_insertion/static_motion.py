"""One bounded MovL per fresh observation. No enable, gripper, or insertion calls."""
import os
import time
from functools import partial

import numpy as np

from algorithms.vision.static_socket import check_path


class StaticMotion:
    def __init__(self, node, arm, video_ready):
        import rclpy
        from action_msgs.msg import GoalStatus, GoalStatusArray
        from rclpy.qos import QoSProfile, DurabilityPolicy
        from anyplug_interfaces.srv import MovL, Stop
        from tasks.socket_tracking.dobot_sweep import MOVE_SERVICE, STOP_SERVICE, TASK_TOPICS, cartesian_request

        self.node = node
        self.arm = arm
        self.video_ready = video_ready
        speed = int(os.environ.get("DPI_STATIC_SPEED_MM_S", "20"))
        # if speed not in (2, 3):
        #     raise ValueError("DPI_STATIC_SPEED_MM_S must be 2 or 3")
        self.request = partial(cartesian_request, MovL, speed_mm_s=speed)
        print(f"MovL speed={speed} mm/s", flush=True)
        self.stop_request = Stop.Request
        self.move = node.create_client(MovL, MOVE_SERVICE)
        self.stop = node.create_client(Stop, STOP_SERVICE)
        self.spin = partial(rclpy.spin_once, node, timeout_sec=.01)
        self.tasks = {}
        active = (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)
        for topic in TASK_TOPICS:
            def observe(msg, name=topic):
                self.tasks[name] = any(s.status in active for s in msg.status_list)
            node.create_subscription(GoalStatusArray, topic, observe,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def feedback(self, idle):
        arm = self.arm
        now = arm.now()
        if arm.state != "dobot_feedback_ready" or not arm.recent:
            raise ValueError(f"机械臂反馈未就绪：{arm.state}")
        age = now-arm.recent[-1][0]
        if not 0 <= age <= .12:
            raise ValueError(f"FeedInfo 延迟 {age*1000:.1f} ms，要求 0–120 ms")
        if arm.frame_source not in ("feed_ids", "get_pose_verified"):
            raise ValueError("缺少 User 0 / Tool 0 来源")
        if arm.frame_source == "get_pose_verified":
            if arm.verified_at is None:
                raise ValueError("未通过 User 0 / Tool 0 复核")
            if not 0 <= now-arm.verified_at <= 5:
                raise ValueError(f"User 0 / Tool 0 核验过期：{now-arm.verified_at:.2f} s")
        _, tool, mode = arm.recent[-1]
        if mode not in (5, 7) or (idle and (mode != 5 or not arm.stationary(now))):
            raise ValueError(f"机械臂模式 {mode}，起动前要求已使能且空闲 (5)")
        if any(self.tasks.values()):
            raise ValueError("其他任务正在使用机械臂")
        if not self.move.service_is_ready() or not self.stop.service_is_ready():
            raise ValueError("MovL 或 Stop 服务未就绪")
        if not self.video_ready(now):
            raise ValueError("相机 RGB-D 反馈过期")
        return tool, mode

    def halt(self):
        try:
            future = self.stop.call_async(self.stop_request())
            deadline = time.monotonic()+1.
            while not future.done() and time.monotonic() < deadline:
                self.spin()
            if future.done() and future.result().res == 0:
                print("控制器已应答 Stop，请核实机械臂停止。", flush=True)
                return
        except Exception as error:
            print("Stop 异常", error, flush=True)
        print("Stop 未确认，请立即使用现场停止装置！", flush=True)

    def move_once(self, start, goal, exposure):
        from tasks.socket_tracking.dobot_feedback import pose_difference
        check_path(start, goal, start)
        actual, _ = self.feedback(idle=True)
        distance, rotation = pose_difference(start, actual)
        if distance > .0005 or rotation > np.deg2rad(.2) or not 0 <= self.arm.now()-exposure <= .5:
            raise ValueError("定位后起点发生变化或图像已过期")
        request = self.request(goal)
        sent = time.monotonic()
        settled = None
        try:
            future = self.move.call_async(request)
            while True:
                self.spin()
                now = time.monotonic()
                actual, mode = self.feedback(idle=False)
                check_path(start, goal, actual)
                if now-sent > 6:
                    raise ValueError("MovL 到位超时")
                if not future.done():
                    if now-sent > 1:
                        raise ValueError("MovL 应答超时")
                    continue
                reply = future.result()
                if reply.res != 0:
                    raise ValueError(f"MovL 拒绝，返回码 {reply.res}")
                distance, rotation = pose_difference(goal, actual)
                if mode != 5 or distance > .0005 or rotation > np.deg2rad(.2):
                    settled = None
                elif settled is None:
                    settled = now
                elif now-settled >= .3 and self.arm.stationary(self.arm.now()):
                    return
        except BaseException:
            self.halt()
            raise
