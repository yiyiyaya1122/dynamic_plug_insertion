"""Generate Rizon4 kinematic replay with optional socket sway."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from simulation.kinematic.lateral import simulate
from workcells import STATION

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'robot_models' / 'flexiv_rizon4'
WEB = ROOT / 'robot_web'
xml = ET.parse(MODEL / 'flexiv_rizon4.xml')
bodies = xml.findall('.//worldbody//body')
joints = [b.find('joint') for b in bodies[1:]]
vec = np.fromstring
axes = np.array([vec(j.get('axis'), sep=' ') for j in joints])
limits = np.array([vec(j.get('range'), sep=' ') for j in joints])
home = vec(xml.find('.//key').get('qpos'), sep=' ')
offsets = [vec(b.get('pos'), sep=' ') for b in bodies[1:]]
rotations = [Rotation.from_quat(np.roll(vec(b.get('quat','1 0 0 0'), sep=' '),-1)).as_matrix()
             for b in bodies[1:]]
tool = np.array([0., 0., STATION["tool_z_m"]])


def forward(q):
    transforms = [np.eye(4)]
    directions = []
    for pos, rot, axis, angle in zip(offsets, rotations, axes, q):
        local = np.eye(4)
        local[:3, 3] = pos
        local[:3, :3] = rot @ Rotation.from_rotvec(axis * angle).as_matrix()
        link = transforms[-1] @ local
        transforms.append(link)
        directions.append(link[:3, :3] @ axis)
    last = transforms[-1]
    return np.array(transforms), np.array(directions), last[:3, 3] + last[:3, :3] @ tool


def solve(q, goal, orientation):
    for _ in range(12):
        links, axes_world, tcp = forward(q)
        residual = np.r_[goal-tcp, Rotation.from_matrix(orientation @ links[-1,:3,:3].T).as_rotvec()]
        if np.linalg.norm(residual) < 1e-5:
            return links, tcp
        jac = np.vstack((np.cross(axes_world, tcp-links[1:,:3,3]).T, axes_world.T))
        q[:] = np.clip(q + jac.T @ np.linalg.solve(jac @ jac.T + .00001*np.eye(6), residual),
                       limits[:,0], limits[:,1])
    raise ValueError('IK failed to converge for the selected trajectory')


def meshes():
    data = []
    parts = []
    files = {Path(m.get('file')).stem:m.get('file') for m in xml.findall('.//asset/mesh')}
    for link,b in enumerate(bodies):
        for geom in b.findall('geom'):
            vertices = []
            start = len(data)
            for line in (MODEL/'assets'/files[geom.get('mesh')]).read_text().splitlines():
                words = line.split()
                if words[:1] == ['v']:
                    vertices.append([float(x) for x in words[1:4]])
                if words[:1] == ['f']:
                    face = [vertices[int(tok.split('/')[0])-1] for tok in words[1:]]
                    for i in range(1,len(face)-1):
                        tri = np.array([face[0],face[i],face[i+1]])
                        normal = np.cross(tri[1]-tri[0],tri[2]-tri[0])
                        normal /= max(np.linalg.norm(normal),1e-12)
                        data.extend([list(p)+list(normal) for p in tri])
            parts.append([link,start,len(data)-start,geom.get('material')=='cover'])
    np.asarray(data,dtype='<f4').tofile(WEB/'mesh.bin')
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--amplitude-mm', type=float, default=8.)
    parser.add_argument('--pendulum-mm', type=float, default=155.)
    parser.add_argument('--sway-axis', choices=['x','y'], default='x')
    parser.add_argument('--socket', choices=['flat2','cn3','eu2'], default='cn3')
    parser.add_argument('--profile', action='store_true',
                        help='Write only the lateral response for a browser amplitude preset')
    parser.add_argument('--frequency-hz', type=float, default=.8)
    parser.add_argument('--start-gap-mm', type=float, default=250.)
    parser.add_argument('--follow-gap-mm', type=float, default=1000*STATION["follow_gap_m"])
    parser.add_argument('--belt-mm-s', type=float, default=18.)
    parser.add_argument('--socket-line-mm-s', type=float, default=18.,
                        help='Independent overhead socket travel speed; zero for a stationary station')
    parser.add_argument('--washer-top-gap-mm', type=float, default=240.,
                        help='Vertical distance from washer top to nominal socket center')
    args = parser.parse_args()
    if args.washer_top_gap_mm < 80:
        parser.error('Washer top gap must leave room for the hanging panel')
    if not 0 < args.follow_gap_mm <= args.start_gap_mm:
        parser.error('Require 0 < follow gap <= start gap')
    face_x, start_y, height = (STATION[k] for k in ("panel_x_m","initial_y_m","panel_z_m"))
    slot_y = {'flat2': -.090, 'cn3': 0., 'eu2': .090}[args.socket]
    # Tool Z inserts along base X; tool X and Y span the socket face.
    aligned = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    def carrier(t):
        return args.belt_mm_s * .001 * t
    def initial_error(q):
        links, _, tcp = forward(q)
        goal = [face_x-args.start_gap_mm*.001,start_y+slot_y,height]
        rotation = Rotation.from_matrix(aligned @ links[-1,:3,:3].T).as_rotvec()
        return np.r_[tcp-goal,rotation]
    seed = least_squares(initial_error, [.3,-.6,.1,2.4,.4,3.1,1.5],
                         bounds=(limits[:,0],limits[:,1]),gtol=1e-12)
    if np.linalg.norm(initial_error(seed.x)) > 1e-5:
        raise ValueError('Unreachable starting pose')

    def wave(t):
        return np.sin(2*np.pi*args.frequency_hz*t)
    length = args.pendulum_mm * .001
    if not 0 <= args.amplitude_mm < args.pendulum_mm:
        parser.error('Require amplitude smaller than the pendulum length')
    def angle(t):
        return np.arcsin(args.amplitude_mm / args.pendulum_mm) * wave(t)
    def sway(t, axis):
        return length*np.sin(angle(t)) if args.sway_axis == axis else 0.
    def hole_y(t):
        rotation_y = slot_y*(np.cos(angle(t))-1) if args.sway_axis == 'y' else 0.
        return args.socket_line_mm_s*.001*t+sway(t,'y')+rotation_y
    links, _, origin = forward(home)
    frames = {}
    for mode in ('p','p_ff'):
        q = seed.x.copy()
        sequence = []
        for r in simulate(mode=='p_ff',7,trajectory=hole_y)[::4]:
            t = r['time_s']
            # Smooth six-second axial approach after one second of acquisition.
            u = np.clip((t-1.)/6.,0.,1.)
            gap = .001*(args.start_gap_mm+(args.follow_gap_mm-args.start_gap_mm)*u*u*(3-2*u))
            # The tracking controller operates laterally with a fixed insertion orientation.
            ori = aligned
            goal = [face_x-gap,start_y+slot_y+r['tcp_m'],height]
            pose,tcp = solve(q,goal,ori)
            socket = [face_x+sway(t,'x'),start_y+slot_y+hole_y(t),height+length*(1-np.cos(angle(t)))]
            if args.sway_axis == 'y':
                socket[2] += slot_y*np.sin(angle(t))
            sequence.append(dict(t=t,links=pose.round(7).tolist(),hole=socket,
                                 carrier_y=start_y+carrier(t),
                                 socket_rail_y=start_y+args.socket_line_mm_s*.001*t,
                                 washer_top_z=height-args.washer_top_gap_mm*.001,
                                 roll_error_deg=np.rad2deg(angle(t)) if args.sway_axis=="y" else 0.,
                                 tcp=tcp.tolist(),angle=angle(t),active=r['active'],visible=r['visible']))
        frames[mode] = sequence
    if args.profile or args.socket != 'cn3':
        prefix = '' if args.socket == 'cn3' else f'target-{args.socket}'
        suffix = f'lateral-{args.amplitude_mm:g}' if args.profile else ''
        path = WEB / ('-'.join(filter(None, (prefix, suffix))) + '.json')
        data = dict(frames=frames)
    else:
        path = WEB / 'replay.json'
        data = dict(parts=meshes(),frames=frames,face_x=face_x,height=height,
                    length=length,frequency=args.frequency_hz,amplitude=args.amplitude_mm,axis=args.sway_axis)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,separators=(',',':')))
    temporary.replace(path)
    print('Generated',len(frames['p']), 'frames per controller. TCP origin',origin)

if __name__ == '__main__':
    main()
