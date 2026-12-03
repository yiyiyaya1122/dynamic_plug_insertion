"""Six-axis kinematic replay for the socket station, using a URDF chain."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# Also used by legacy per-model scripts invoked directly by path.
ROOT = Path(__file__).resolve().parents[1]
TOOL_Z = json.loads((ROOT/'workcells/washer_line/station.json').read_text())['tool_z_m']

def vector(node, attr):
    return np.fromstring(node.get(attr, '0 0 0'), sep=' ')


class StationArm:
    def __init__(self, urdf, flange_link, initial_degrees, elbow_degrees=None):
        root = ET.parse(urdf)
        by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
        chain = []
        link = flange_link
        while link != 'base_link':
            joint = by_child[link]
            chain.append(joint)
            link = joint.find('parent').get('link')
        chain.reverse()
        moving = [j for j in chain if j.get('type') == 'revolute']
        if len(moving) != 6 or chain[:6] != moving or len(chain) > 7:
            raise ValueError('Expected six revolute joints and an optional fixed flange')
        self.axis = np.array([vector(j.find('axis'),'xyz') for j in moving])
        self.limits = np.array([[float(j.find('limit').get(k)) for k in ('lower','upper')] for j in moving])
        if elbow_degrees is not None:
            self.limits[2] = np.radians([-elbow_degrees, elbow_degrees])
        self.speeds = np.array([float(j.find('limit').get('velocity')) for j in moving])
        self.initial = np.radians(initial_degrees)
        self.origins = np.tile(np.eye(4),(7,1,1))
        for m,j in zip(self.origins,chain):
            origin=j.find('origin')
            m[:3,3] = vector(origin,'xyz')
            m[:3,:3] = Rotation.from_euler('xyz',vector(origin,'rpy')).as_matrix()

    def forward(self,q):
        local = self.origins.copy()
        local[:6,:3,:3] = local[:6,:3,:3] @ Rotation.from_rotvec(q[:,None]*self.axis).as_matrix()
        frames = [np.eye(4)]
        for m in local:
            frames.append(frames[-1] @ m)
        flange = frames[-1]
        return np.array(frames), flange[:3,3]+TOOL_Z*flange[:3,2]

    def retarget(self,rows):
        # Both controllers in the station replay approach along world +X.
        orientation = np.array([[0,0,1],[1,0,0],[0,1,0]])
        q = self.initial.copy()
        for i,row in enumerate(rows):
            goal=np.asarray(row['tcp'])
            def error(frames,tcp):
                return np.r_[goal-tcp,Rotation.from_matrix(orientation@frames[-1,:3,:3].T).as_rotvec()]
            if i==0:
                q = least_squares(lambda a:error(*self.forward(a)),q,bounds=self.limits.T,gtol=1e-12).x
            previous=q.copy()
            for _ in range(12):
                frames,tcp=self.forward(q)
                residual=error(frames,tcp)
                if np.linalg.norm(residual)<1e-6:
                    break
                axes=np.einsum('ijk,ik->ij',frames[1:7,:3,:3],self.axis)
                jac=np.vstack([np.cross(axes,tcp-frames[1:7,:3,3]).T,axes.T])
                delta=jac.T@np.linalg.solve(jac@jac.T+1e-7*np.eye(6),residual)
                q=np.clip(q+delta,*self.limits.T)
            else:
                raise ValueError(f'IK failed at {row["t"]} s with residual {residual}')
            if i and np.any(np.abs(q-previous)>self.speeds*(row['t']-rows[i-1]['t'])+1e-7):
                raise ValueError(f'Joint speed limit at {row["t"]} s')
            row.update(links=frames.round(7).tolist(),tcp=tcp.tolist())


def write_profiles(station,output,arm,parts):
    station,output=Path(station),Path(output)
    for source in [station/'replay.json',*sorted(station.glob('target-*.json')),*sorted(station.glob('lateral-*.json'))]:
        data=json.loads(source.read_text())
        for rows in data['frames'].values():
            arm.retarget(rows)
        if 'parts' in data:
            data['parts']=parts
        (output/source.name).write_text(json.dumps(data,separators=(',',':')))
        print(source.name,flush=True)
