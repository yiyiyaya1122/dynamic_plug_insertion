"""Retarget the socket station TCP paths to the CAD-derived six-axis URDF."""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

MODEL = Path(__file__).resolve().parent
sys.path.insert(0,str(MODEL.parent))
from station_kinematics import StationArm, write_profiles
robot = ET.parse(MODEL/'pulsa7.urdf')


def generate(station,output):
    output.mkdir(parents=True,exist_ok=True)
    # The web renderer takes interleaved positions and face normals, in metres.
    parts=[]
    first=0
    record=np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attribute','<u2')])
    with (output/'mesh.bin').open('wb') as stream:
        for i,link in enumerate(robot.findall('link')):
            mesh=link.find('visual/geometry/mesh')
            if mesh is None:
                continue
            faces=np.fromfile(MODEL/mesh.get('filename').removeprefix('package://dobot_pulsa7_description/'),dtype=record,offset=84)
            vertices=np.empty((len(faces),3,6),dtype='<f4')
            vertices[:,:,:3]=faces['vertices']
            vertices[:,:,3:]=faces['normal'][:,None,:]
            vertices.tofile(stream)
            count=3*len(faces)
            parts.append([i,first,count,i not in (0,6)])
            first+=count
    arm = StationArm(MODEL/'pulsa7.urdf','flange',[-35,-15,135,-50,-45,130])
    write_profiles(station,output,arm,parts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('station',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    generate(args.station,args.output)
