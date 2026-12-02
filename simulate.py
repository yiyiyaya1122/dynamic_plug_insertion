"""One-axis eye-in-hand socket tracking simulation; no ROS or hardware calls."""
import argparse
import csv
from collections import deque
from pathlib import Path
import random

import numpy as np

from track_socket import Tracker

DT = 0.01
CAMERA_PERIOD = 0.05
DELAY = 0.10
MAX_AGE = 0.25
PX_PER_M = 1400.0
CENTER = 320.0
MAX_SPEED = 0.05
MAX_ACCEL = 0.30


def target_position(t):
    if t < 1:
        return 0.0
    if t < 4:
        return 0.025 * (t - 1)
    if t < 5:
        return 0.075
    if t < 9:
        return 0.075 - 0.025 * (t - 5)
    return -0.025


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
    for step in range(1101):
        now = step * DT
        target = trajectory(now)
        visible = not (6.2 <= now < 6.85)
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
        if active:
            desired = target_estimate
            if feedforward:
                desired += target_velocity * (now - last_stamp)
            command = 4.0 * (desired - position)
            if feedforward:
                command += target_velocity
        else:
            command = 0.0
        command = float(np.clip(command, -MAX_SPEED, MAX_SPEED))
        rows.append(dict(time_s=now, target_m=target, tcp_m=position,
                         error_mm=(target - position) * 1000, velocity_m_s=velocity,
                         command_m_s=command, visible=int(visible), active=int(active)))
        velocity += float(np.clip(command - velocity, -MAX_ACCEL * DT, MAX_ACCEL * DT))
        position += velocity * DT
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('simulation.csv'))
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    with args.output.open('w', newline='') as stream:
        writer = None
        for mode, feedforward in [('p', False), ('p_ff', True)]:
            rows = simulate(feedforward, args.seed)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=['mode', *rows[0]])
                writer.writeheader()
            writer.writerows({'mode': mode, **row} for row in rows)
            errors = [abs(row['error_mm']) for row in rows if row['visible'] and row['active']]
            stale = [row for row in rows if not row['visible'] and not row['active']]
            recovery = next(row for row in rows if row['time_s'] >= 6.85 and row['active'])
            print(f'{mode}: visible/active MAE={np.mean(errors):.2f} mm, '
                  f'P95={np.percentile(errors, 95):.2f} mm, '
                  f'peak={max(errors):.2f} mm, '
                  f'hold at {stale[0]["time_s"]:.2f} s, '
                  f'reacquired at {recovery["time_s"]:.2f} s')


if __name__ == '__main__':
    main()
