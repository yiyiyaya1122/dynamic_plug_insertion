import json
import cv2
import numpy as np
import pytest

from algorithms.vision.face_plane import robust_plane
from tasks.ground_pin_insertion.plane_capture import save_failure


def test_sloped_face_with_outliers():
    rng = np.random.default_rng(23)
    xy = rng.uniform(-.04, .04, (800,2))
    z = .17 + .7*xy[:,1] + rng.normal(0,.001,len(xy))
    z[:225] += rng.uniform(.025,.19,225)
    points = np.column_stack((xy,z))
    trace = {"stats":{}}
    n, offset, rms, count = robust_plane(points,trace)
    truth = np.array([0.,-.7,1.])
    assert n @ truth/np.linalg.norm(truth) > .9999
    assert abs(offset-.17/np.linalg.norm(truth)) < .001
    assert .0001 < rms < .0011
    assert count == 575 and not trace["keep"][:225].any()
    np.testing.assert_array_equal(robust_plane(points)[0],n)


def test_reject_bad_depth():
    rng = np.random.default_rng(28)
    for points in [np.ones((60,3)), np.zeros((59,3)), np.full((100,3),np.nan),
                   rng.uniform(-.1,.1,(700,3))]:
        with pytest.raises(ValueError):
            robust_plane(points)


@pytest.mark.parametrize("dtype", [np.uint16,np.float32])
def test_failure_roundtrip(tmp_path,dtype):
    raw = np.arange(5*12*16,dtype=dtype).reshape(5,12,16)
    bgr = np.full((12,16,3),[9,15,20],np.uint8)
    mask = np.ones((12,16),np.uint8)*255
    trace = dict(panel_mask=mask,sample_mask=mask,pixels=np.array([[4,5],[2,4]]),
                 depth_m=np.array([.15,.22]),keep=np.array([True,False]),stats={"valid":2})
    save_failure(tmp_path,"unstable",(bgr,raw,raw[2],dict(K=np.eye(3)),trace))
    folder = tmp_path/"failure"
    np.testing.assert_array_equal(cv2.imread(str(folder/"rgb.png")),bgr)
    for key,expected in [("window",raw),("raw",raw[-1]),("median",raw[2])]:
        a = np.load(folder/f"depth_{key}.npy")
        assert a.dtype == dtype
        np.testing.assert_array_equal(a,expected)
    assert json.loads((folder/"diagnostics.json").read_text())["fit"]["valid"]==2
    np.testing.assert_array_equal(np.load(folder/"samples.npz")["inliers"],trace["keep"])


def test_missing_frame(tmp_path):
    save_failure(tmp_path,"missing",None)
    assert not json.loads((tmp_path/"failure/diagnostics.json").read_text())["synchronized_rgbd"]
