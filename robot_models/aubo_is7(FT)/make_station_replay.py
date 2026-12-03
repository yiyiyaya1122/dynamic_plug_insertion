"""Generate the station's WebGL mesh and six-axis replay from AUBO's iS7 files."""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

MODEL = Path(__file__).resolve().parent
sys.path.insert(0,str(MODEL.parent))
from station_kinematics import StationArm, write_profiles


def visual_triangles(path):
    """Expand the vendor DAE triangles in their transformed link frame."""
    doc = ET.parse(path)
    for node in doc.iter():
        node.tag = node.tag.rsplit('}',1)[-1]
    if doc.findtext('asset/up_axis') != 'Z_UP' or float(doc.find('asset/unit').get('meter')) != 1:
        raise ValueError(f'Unexpected units or up direction in {path}')
    ids = {e.get('id'):e for e in doc.iter() if e.get('id')}
    def ref(node,attr):
        return ids[node.get(attr).lstrip('#')]
    def array(node):
        stride=int(node.find('technique_common/accessor').get('stride'))
        return np.fromstring(node.findtext('float_array'),sep=' ').reshape(-1,stride)
    def visit(node,parent):
        matrix=np.fromstring(node.findtext('matrix'),sep=' ').reshape(4,4)
        transform=parent@matrix
        for instance in node.findall('instance_geometry'):
            geometry=ref(instance,'url')
            materials={i.get('symbol'):ref(i,'target') for i in instance.findall('.//instance_material')}
            for faces in geometry.findall('mesh/triangles'):
                inputs={v.get('semantic'):v for v in faces.findall('input')}
                stride=1+max(int(v.get('offset')) for v in inputs.values())
                indices=np.fromstring(faces.findtext('p'),sep=' ',dtype=int).reshape(-1,stride)
                points=ref(inputs['VERTEX'],'source').find("input[@semantic='POSITION']")
                pos=array(ref(points,'source'))[indices[:,int(inputs['VERTEX'].get('offset'))]]
                normal=array(ref(inputs['NORMAL'],'source'))[indices[:,int(inputs['NORMAL'].get('offset'))]]
                normal=normal@np.linalg.inv(transform[:3,:3])
                normal/=np.maximum(1e-12,np.linalg.norm(normal,axis=1,keepdims=True))
                color=ref(materials[faces.get('material')].find('instance_effect'),'url').findtext('.//diffuse/color')
                yield np.column_stack((pos@transform[:3,:3].T+transform[:3,3],normal)).astype('<f4'),list(map(float,color.split()[:3]))
        for child in node.findall('node'):
            yield from visit(child,transform)
    scene=ref(doc.find('scene/instance_visual_scene'),'url')
    for node in scene.findall('node'):
        yield from visit(node,np.eye(4))


def generate(station,output):
    output.mkdir(parents=True,exist_ok=True)
    parts=[]
    first=0
    urdf=MODEL/'urdf/aubo_iS7.urdf'
    links=ET.parse(urdf).findall('link')
    with (output/'mesh.bin').open('wb') as stream:
        for i,link in enumerate(links):
            mesh=link.find('visual/geometry/mesh')
            if mesh is None:
                continue
            path=MODEL/mesh.get('filename').removeprefix('package://aubo_description/')
            # The vendor DAE coordinates are mm after scene transforms.
            scale = np.fromstring(mesh.get('scale'),sep=' ')
            bounds = []
            for vertices,color in visual_triangles(path):
                vertices[:,:3] *= scale
                bounds.extend([vertices[:,:3].min(axis=0),vertices[:,:3].max(axis=0)])
                vertices.tofile(stream)
                parts.append([i,first,len(vertices),color])
                first+=len(vertices)
            collision=link.find('collision/geometry/mesh').get('filename')
            stl=np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attribute','<u2')])
            points=np.fromfile(MODEL/collision.removeprefix('package://aubo_description/'),dtype=stl,offset=84)['vertices'].reshape(-1,3)
            # Simplified collision hulls differ slightly, but share scale and frame.
            if not (np.allclose(np.min(bounds,axis=0),points.min(axis=0),atol=.020) and
                    np.allclose(np.max(bounds,axis=0),points.max(axis=0),atol=.020)):
                raise ValueError(f'Visual and collision bounds differ for {path.name}')
    if {p[0] for p in parts} != set(range(7)):
        raise ValueError('Expected seven link meshes')
    # The published standard-model datasheet specifies ±162° for J3.
    arm=StationArm(urdf,'wrist3_Link',[10,-40,-105,30,-80,70],elbow_degrees=162)
    write_profiles(station,output,arm,parts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('station',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    generate(args.station,args.output)
