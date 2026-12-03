"""Rebuild visual STL meshes and URDF from the September 2026 IC7 Creo assembly.

Run with cadquery-ocp-novtk and numpy. Input lengths from Open CASCADE are mm.
"""
import argparse
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

# Metres in a right-handed base frame: CAD (Z, X, Y), mounting plane at CAD Y=2.6 mm.
# Choose one point per shared cylinder axis; shifts along the axis do not change FK.
PIVOTS = np.array([(0,0,0), (0,0,.225), (0,0,.325), (0,0,.805),
                   (0,0,.9435), (0,0,1.235), (0,.125,1.3071)])
FLANGE = np.array([0,.125,1.365])
AXES = ['0 0 1','0 1 0','0 1 0','0 0 1','0 1 0','0 0 1']
RANGES = [180,165,160,200,360,360]
SPEEDS = [390,330,345,535,495,790]
NAMES = ['base_link'] + [f'link_{i}' for i in range(1,7)]
RECORD = np.dtype([('normal','<f4',3), ('vertices','<f4',(3,3)), ('attribute','<u2')])


def vector(coords):
    return ' '.join(f'{v:.8g}' for v in coords)


def export(source, output):
    doc = TDocStd_Document(TCollection_ExtendedString('XmlXCAF'))
    reader = STEPCAFControl_Reader()
    if reader.ReadFile(str(source)).value != 1 or not reader.Transfer(doc):
        raise ValueError('Unable to import STEP')
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots, children = TDF_LabelSequence(), TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    if roots.Length()!=1 or not XCAFDoc_ShapeTool.GetComponents_s(roots.Value(1),children):
        raise ValueError('Expected one IC7 assembly')
    product_names = ['IC7-BASE'] + [f'IC7-LINK{i}' for i in range(1,7)]
    seen = set()
    (output/'meshes').mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)/'component.stl'
        for i in range(1, children.Length()+1):
            instance = children.Value(i)
            definition, name = TDF_Label(), TDataStd_Name()
            XCAFDoc_ShapeTool.GetReferredShape_s(instance,definition)
            definition.FindAttribute(TDataStd_Name.GetID_s(),name)
            idx = product_names.index(name.Get().ToExtString())
            if idx in seen:
                raise ValueError('Duplicate assembly component')
            seen.add(idx)
            shape = XCAFDoc_ShapeTool.GetShape_s(instance)
            BRepMesh_IncrementalMesh(shape,.25,False,.27,True)
            writer = StlAPI_Writer()
            writer.ASCIIMode = False
            if not writer.Write(shape,str(raw)):
                raise ValueError('Mesh export failed')
            data = bytearray(raw.read_bytes())
            count = int.from_bytes(data[80:84],'little')
            if not count or len(data)!=84+50*count:
                raise ValueError('Invalid binary STL')
            triangles = np.frombuffer(data,dtype=RECORD,offset=84)
            triangles['normal'] = triangles['normal'][:,[2,0,1]]
            vertices = triangles['vertices'][:,:,[2,0,1]].astype(float)*.001
            triangles['vertices'] = vertices - [0,0,.0026] - PIVOTS[idx]
            (output/'meshes'/f'{NAMES[idx]}.stl').write_bytes(data)
            print(NAMES[idx], count)
    if seen!=set(range(7)):
        raise ValueError('Incomplete IC7 assembly')
    robot = ET.Element('robot',name='dobot_pulsa7_cad')
    robot.append(ET.Comment('STEP assembly pose defines q=0. Axis signs and flange clocking are simulation conventions. Effort=0 is an unspecified placeholder.'))
    for i,link_name in enumerate(NAMES):
        link = ET.SubElement(robot,'link',name=link_name)
        vis = ET.SubElement(link,'visual')
        geo = ET.SubElement(vis,'geometry')
        ET.SubElement(geo,'mesh',filename=f'package://dobot_pulsa7_description/meshes/{link_name}.stl')
        mat = ET.SubElement(vis,'material',name=f'finish_{i}')
        ET.SubElement(mat,'color',rgba='0.48 0.53 0.58 1' if i in (0,6) else '0.82 0.84 0.87 1')
        if i:
            joint=ET.SubElement(robot,'joint',name=f'J{i}',type='revolute')
            ET.SubElement(joint,'parent',link=NAMES[i-1])
            ET.SubElement(joint,'child',link=link_name)
            ET.SubElement(joint,'origin',xyz=vector(PIVOTS[i]-PIVOTS[i-1]))
            ET.SubElement(joint,'axis',xyz=AXES[i-1])
            angle=math.radians(RANGES[i-1])
            ET.SubElement(joint,'limit',lower=str(-angle),upper=str(angle),velocity=str(math.radians(SPEEDS[i-1])),effort='0')
    ET.SubElement(robot,'link',name='flange')
    joint=ET.SubElement(robot,'joint',name='flange_fixed',type='fixed')
    ET.SubElement(joint,'parent',link=NAMES[-1])
    ET.SubElement(joint,'child',link='flange')
    ET.SubElement(joint,'origin',xyz=vector(FLANGE-PIVOTS[-1]))
    ET.indent(robot)
    ET.ElementTree(robot).write(output/'pulsa7.urdf',encoding='utf-8',xml_declaration=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',type=Path)
    export(parser.parse_args().step,Path(__file__).resolve().parent)
