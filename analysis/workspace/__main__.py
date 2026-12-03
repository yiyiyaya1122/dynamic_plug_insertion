"""Check sampled socket-follow poses for a translated, axis-aligned installation."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robot_models.station_kinematics import StationArm
from scenarios import TIMES, target_position
from simulation.kinematic import rizon_replay
from workcells import STATION

MODELS = Path(__file__).resolve().parents[2] / 'robot_models'
ALIGNMENT = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])


def models():
    def rizon_pose(q):
        frames, _, tcp = rizon_replay.forward(q)
        return frames, tcp

    yield 'flexiv_rizon4', rizon_pose, rizon_replay.limits, [.3, -.6, .1, 2.4, .4, 3.1, 1.5]
    for name, arm in [
        ('dobot_pulsa7', StationArm(MODELS/'dobot_pulsa7/pulsa7.urdf', 'flange', [-35,-15,135,-50,-45,130])),
        ('aubo_is7(FT)', StationArm(MODELS/'aubo_is7(FT)/urdf/aubo_iS7.urdf', 'wrist3_Link', [10,-40,-105,30,-80,70], elbow_degrees=162)),
    ]:
        yield name, arm.forward, arm.limits, arm.initial


def evaluate(forward, limits, seed, mount, times):
    samples = []
    q = np.asarray(seed)
    for t in times:
        y = STATION['initial_y_m'] + target_position(t)
        goal = np.array([STATION['panel_x_m'] - STATION['follow_gap_m'], y, STATION['panel_z_m']]) - mount

        def residual(angles):
            frames, tcp = forward(angles)
            rotation = Rotation.from_matrix(ALIGNMENT @ frames[-1,:3,:3].T)
            return np.r_[tcp-goal, rotation.as_rotvec()]

        if np.linalg.norm(residual(q)) > 1e-6:
            q = least_squares(residual, q, bounds=limits.T, method='dogbox', max_nfev=100).x
        error = residual(q)
        mm = float(np.linalg.norm(error[:3])*1000)
        deg = float(np.degrees(np.linalg.norm(error[3:])))
        margin = float(np.degrees(np.minimum(q-limits[:,0],limits[:,1]-q).min()))
        samples.append(dict(time_s=t, station_y_m=y, position_error_mm=mm,
                            orientation_error_deg=deg, joint_margin_deg=margin,
                            ik_pass=mm <= 1 and deg <= 1))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mount-xyz', nargs=3, type=float, default=STATION['mount_xyz_m'], metavar=('X','Y','Z'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    times = np.linspace(TIMES[0], TIMES[-1], int(round((TIMES[-1]-TIMES[0])*10))+1)
    report = dict(mount_xyz_m=args.mount_xyz, station=STATION, position_tolerance_mm=1,
                  orientation_tolerance_deg=1, models={})
    for name, forward, limits, seed in models():
        rows = evaluate(forward, limits, seed, args.mount_xyz, times)
        report['models'][name] = rows
        print(f'{name}: sampled IK pass {sum(r["ik_pass"] for r in rows)}/{len(rows)}')
    output = args.output or Path('results/workspace') / datetime.now().strftime('%Y%m%d-%H%M%S-%f') / 'report.json'
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2))
    print(output)


if __name__ == '__main__':
    main()
