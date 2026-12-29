"""Fixed wrist model. Distances in mm, OpenCV optical frame, original pixels."""
import cv2
import numpy as np
from algorithms.vision.tool_projection import rigid, project

MARGIN = 20.0


def border(points, size):
    p = np.asarray(points, float)
    if not np.isfinite(p).all():
        raise ValueError("面板投影无效")
    return float(np.minimum(p, np.asarray(size)-1-p).min())


def check_panel(corners, size):
    p = np.asarray(corners, np.float32)
    if (p.shape != (4, 2) or not np.isfinite(p).all() or not cv2.isContourConvex(p)
            or cv2.contourArea(p) < 1000 or border(p, size) < MARGIN):
        raise ValueError("面板不完整或边缘余量不足 20 px")
    return p.astype(float)


class PanelView:
    def __init__(self, tool, socket, camera, K, D, size, corners):
        self.size = tuple(size)
        self.K, self.D = np.asarray(K, float), np.asarray(D, float)
        c = rigid(tool) @ rigid(camera)
        self.R = c[:3, :3]
        s = rigid(socket)
        n = s[:3, 0]
        p = check_panel(corners, size)
        # Sample all four sides of the enclosing rectangle, not just the bore.
        edge = p + np.linspace(0, 1, 16, endpoint=False)[:, None, None]*(np.roll(p,-1,axis=0)-p)
        xy = cv2.undistortPoints(edge.reshape(-1,2), self.K, self.D).reshape(-1,2)
        rays = np.c_[xy, np.ones(len(xy))]
        denom = rays @ self.R.T @ n
        if not np.all(denom > .05):
            raise ValueError("面板射线与平面交点无效")
        self.points = rays * (1000*((s[:3,3]-c[:3,3]) @ n)/denom)[:,None]
        self.margin(np.zeros(3))

    def pixels(self, translations):
        q = self.points[None,:,:] - (np.asarray(translations) @ self.R)[:,None,:]
        if not np.isfinite(q).all() or np.any(q[:,:,2] <= 0):
            raise ValueError("面板位于相机后方")
        return project(q.reshape(-1,3), self.K, self.D).reshape(len(q),-1,2)

    def margin(self, delta):
        # Linear MovL with fixed attitude, at most 0.5 mm between samples.
        return border(self.pixels(np.linspace(np.zeros(3), delta, 11)), self.size)


def coordinated_step(estimate, view):
    if view is None:
        raise ValueError("XYZ 规划需要当前面板视野")
    s = np.asarray(estimate["T_base_socket"])
    lateral = s[:3,1:3] @ estimate["lateral_socket_yz_mm"]
    length = np.linalg.norm(lateral)
    gap, target = estimate["gap_mm"], estimate["standoff_mm"]
    advance = max(0., gap-target)
    if length <= 1.5 and advance <= 1:
        return None
    # Stay in the far envelope until lateral error fits the 15 mm near gate.
    if length > 14 and gap > 70:
        advance = min(advance, max(0., gap-71))
        lateral *= (length-13)/length
    axial = advance*s[:3,0]
    for scale in (1., .5, .25, .125):
        for weight in (1., .5, 2., .25, 4.):
            d = axial*min(weight,1.) + lateral*min(1./weight,1.)
            norm = np.linalg.norm(d)
            if norm < .1:
                continue
            d *= min(1., 5.*scale/norm)
            if view.margin(d) >= MARGIN:
                return d
    raise ValueError("无满足 20 px 面板视野余量的接近段，停止")
