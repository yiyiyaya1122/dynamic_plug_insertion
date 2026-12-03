"""One-axis eye-in-hand socket tracking simulation; no ROS or hardware calls."""
from collections import deque
import random

import numpy as np

from algorithms.estimation.alpha_beta import Tracker
from algorithms.control.lateral import velocity_command
from scenarios import SCENARIO, TIMES, target_position

DT = 0.01
CAMERA_PERIOD = 0.05
DELAY = 0.10
MAX_AGE = 0.25
PX_PER_M = 1400.0
CENTER = 320.0
MAX_SPEED = 0.05
MAX_ACCEL = 0.30


def detection(u):
    return {'socket': {'alignment_xy': None if u is None else [u, 240.0],
                       'keypoints': {'S_front': {'source': 'occluded'}}},
            'plug': {'alignment_xy': None}}


def simulate(feedforward, seed, trajectory=target_position):
    rng = random.Random(seed)
    tracker = Tracker()
    pending = deque()
    position = velocity = 0.0
    target_estimate = target_velocity = None
    last_stamp = None
    confirmed = 0
    rows = []
    for step in range(round(TIMES[-1] / DT) + 1):
        now = step * DT
        target = trajectory(now)
        visible = not (SCENARIO['occlusion_s'][0] <= now < SCENARIO['occlusion_s'][1])
        if step % round(CAMERA_PERIOD / DT) == 0:
            pixel = CENTER + PX_PER_M * (target - position) + rng.gauss(0, 0.7)
            pending.append((now, position, pixel if visible else None))
        while pending and pending[0][0] + DELAY <= now + 1e-9:
            stamp, exposure_position, pixel = pending.popleft()
            if pixel is None and (last_stamp is None or now - last_stamp > MAX_AGE):
                confirmed = 0
            # Camera sees relative motion. Remove wrist motion using exposure-time feedback.
            base_pixel = None if pixel is None else pixel + PX_PER_M * exposure_position
            sample = tracker.update(stamp, detection(base_pixel))
            if sample['valid']:
                if last_stamp is None or stamp - last_stamp > CAMERA_PERIOD * 1.5:
                    confirmed = 0
                confirmed += 1
                last_stamp = stamp
                target_estimate = (sample['filtered_socket_uv'][0] - CENTER) / PX_PER_M
                target_velocity = sample['image_velocity_px_s'][0] / PX_PER_M
        active = confirmed >= 2 and last_stamp is not None and now - last_stamp <= MAX_AGE
        command = 0.0
        if active:
            command = velocity_command(feedforward, target_estimate, target_velocity, now-last_stamp, position)
        command = float(np.clip(command, -MAX_SPEED, MAX_SPEED))
        rows.append(dict(time_s=now, target_m=target, tcp_m=position,
                         error_mm=(target - position) * 1000, velocity_m_s=velocity,
                         command_m_s=command, visible=int(visible), active=int(active)))
        velocity += float(np.clip(command - velocity, -MAX_ACCEL * DT, MAX_ACCEL * DT))
        position += velocity * DT
    return rows


