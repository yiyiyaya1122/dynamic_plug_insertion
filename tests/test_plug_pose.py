import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from algorithms.vision.plug_pose import estimate, in_base, model, templates, locate


def scene():
    K=np.array([[400.,0,320],[0,400.,240],[0,0,1]])
    D=np.zeros(5)
    dims=[19.,17.,4.]
    R=Rotation.from_euler("xyz",[8,-61,16],degrees=True)
    t=np.array([9.,5.,142.])
    xyz=R.apply(model(*dims))+t
    uv=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    rgb=np.random.default_rng(42).integers(0,255,(480,640,3),dtype=np.uint8)
    z=np.zeros((12,480,640),np.float32)
    for (x,y),p in zip(np.rint(uv).astype(int),xyz):
        z[:,y-2:y+3,x-2:x+3]=p[2]
    frame=dict(rgb=rgb,first=rgb,depth=z,K=K,D=D,calibration="test",stamps=np.arange(12))
    return frame,uv,dims,R,t


def test_pose_and_base():
    f,uv,dims,R,t=scene()
    F=np.eye(4)
    F[0,3]=.1
    d=estimate(f,uv,dims,F)
    T=np.array(d["T_camera_plug"])
    assert np.allclose(T[:3,:3],R.as_matrix(),atol=1e-5)
    assert np.allclose(T[:3,3]*1000,t)
    B=np.eye(4)
    B[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
    assert np.allclose(in_base(B,d),B@F@T)
    assert np.allclose(d["tip_flange_mm"][0],R.apply(model(*dims)[0])+t+[100,0,0])


def test_depth_rejections():
    f,uv,dims,_,_=scene()
    x,y=np.rint(uv[0]).astype(int)
    for val in (0,np.nan,300):
        f["depth"][:,y-1:y+2,x-1:x+2]=val
        with pytest.raises(ValueError):
            estimate(f,uv,dims,np.eye(4))


def test_template():
    f,uv,*_=scene()
    uv=np.rint(uv)
    patches=templates(f["rgb"],uv)
    assert np.allclose(locate(np.roll(f["rgb"],4,axis=1),uv,patches),uv+[4,0])
    with pytest.raises(ValueError):
        locate(np.zeros_like(f["rgb"]),uv,patches)
