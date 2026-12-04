import unittest
from types import SimpleNamespace
import numpy as np
from algorithms.perception.socket_holes import SocketHoleTracker


class Apertures(unittest.TestCase):
    def setUp(self):
        yy,xx=np.indices((120,160))
        self.img=np.full((120,160,3),200,np.uint8)
        self.depth=np.full((120,160),0.25)
        self.masks=[]
        for x,y,a in [(80,40,0),(60,70,30),(100,70,-30)]:
            co,si=np.cos(np.radians(a)),np.sin(np.radians(a))
            mask=(abs((xx-x)*co-(yy-y)*si)<3)&(abs((xx-x)*si+(yy-y)*co)<8)
            self.img[mask]=15
            self.depth[mask]=0.60
            self.masks.append(mask)
        self.tracker=SocketHoleTracker({"socket_type":"cn3"},SimpleNamespace(depth_min_m=.07,depth_max_m=.8))

    def test_face_depth_not_hole_bottom(self):
        r=self.tracker.locate(self.img,self.depth)
        self.assertTrue(r["valid"],r)
        self.assertAlmostEqual(r["depth_m"],.25)
        np.testing.assert_allclose(r["pixel"],[80,60],atol=.2)

    def test_missing_third_slot(self):
        self.img[self.masks[0]]=200
        self.assertFalse(self.tracker.locate(self.img,self.depth)["valid"])

    def test_no_rim_depth(self):
        self.depth[:]=np.nan
        self.assertEqual(self.tracker.locate(self.img,self.depth)["reason"],"rim_depth_invalid")
