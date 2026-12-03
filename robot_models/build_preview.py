"""Generate robot_web/models/catalog.json using the station meshes and source joint frames."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

MODELS = Path(__file__).resolve().parent
REGISTRY = [
    ('flexiv_rizon4', 'Flexiv Rizon4', 'flexiv_rizon4.xml', ''),
    ('dobot_pulsa7', 'DOBOT PULSA 7', 'pulsa7.urdf', 'replays/dobot_pulsa7/'),
    ('aubo_is7(FT)', 'AUBO-iS7(FT)', 'urdf/aubo_iS7.urdf', 'replays/aubo_is7(FT)/'),
]


def numbers(node, key, default):
    return [float(v) for v in node.get(key, default).split()]


def frame(xyz, rotation, joint, axis, limits):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.as_matrix()
    matrix[:3, 3] = xyz
    return dict(matrix=matrix.T.flatten().tolist(), name=joint, axis=axis, limits=limits)


def frames(model, file):
    root = ET.parse(MODELS/model/file)
    result = []
    if root.getroot().tag == 'mujoco':
        for body in root.findall('.//worldbody//body')[1:]:
            joint = body.find('joint')
            quaternion = np.roll(numbers(body,'quat','1 0 0 0'), -1)
            result.append(frame(numbers(body,'pos','0 0 0'),Rotation.from_quat(quaternion),
                                joint.get('name'),numbers(joint,'axis','0 0 1'),numbers(joint,'range','')))
    else:
        chain = {j.find('parent').get('link'):j for j in root.findall('joint')}
        parent = 'base_link'
        while parent in chain:
            joint = chain[parent]
            origin = joint.find('origin')
            moving = joint.get('type')=='revolute'
            limits = [float(joint.find('limit').get(k)) for k in ('lower','upper')] if moving else []
            if model=='aubo_is7(FT)' and joint.get('name')=='foreArm_joint':
                limits = np.radians([-162,162]).tolist()
            result.append(frame(numbers(origin,'xyz','0 0 0'),Rotation.from_euler('xyz',numbers(origin,'rpy','0 0 0')),
                                joint.get('name'),numbers(joint.find('axis'),'xyz','0 0 1') if moving else [],limits))
            parent = joint.find('child').get('link')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('web_root',type=Path)
    web=parser.parse_args().web_root
    catalog={}
    for model,label,file,prefix in REGISTRY:
        parts=json.loads((web/prefix/'replay.json').read_text())['parts']
        catalog[model]=dict(label=label,mesh='../'+prefix+'mesh.bin',parts=parts,joints=frames(model,file))
    (web/'models').mkdir(exist_ok=True)
    (web/'models/catalog.json').write_text(json.dumps(catalog,separators=(',',':')))
