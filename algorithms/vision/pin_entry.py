"""Near-field tracker for the upright five-slot panel. No full rectangle required."""
import cv2
import numpy as np
from algorithms.vision.ground_pin import (GroundObservation, depth_to_meters, rigid,
    normalized, project, tip_in_tool)


def slots(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    contours, _ = cv2.findContours((gray < 80).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x,y,a,b = cv2.boundingRect(contour)
        if not (4 <= a <= 24 and 8 <= b <= 38 and 1.15*a < b < 4*a
                and cv2.contourArea(contour) > .36*a*b and 4 < x < w-a-4 and 4 < y < h-b-4):
            continue
        if np.percentile(gray[y-4:y+b+4,x-4:x+a+4], 85) < 110:
            continue
        candidates.append((x+a/2, y+b/2, a, b))
    return np.asarray(candidates, float).reshape(-1,4)


def pair_and_hole(bgr):
    candidates = slots(bgr)
    pairs = []
    for left in candidates:
        for right in candidates:
            spacing = right[0]-left[0]
            if not (22 <= spacing <= 70 and abs(right[1]-left[1]) < .12*spacing
                    and .75 < left[3]/right[3] < 1.3 and 1.8 < spacing/left[3] < 3.6):
                continue
            mid = (left[:2]+right[:2])/2
            # This socket has a white separator *between* the two vertical slots.
            x,y = np.rint(mid).astype(int)
            if np.mean(bgr[y-2:y+3,x-3:x+4]) < 115:
                continue
            below = [p[:2] for p in candidates if abs(p[0]-x)<.30*spacing
                     and 1.03*spacing < p[1]-y < 1.73*spacing]
            if len(below) <= 1:
                pairs.append((np.array([left[:2],right[:2]]), below[0] if below else None))
    if len(pairs) != 1:
        raise ValueError(f'Need one identifiable upper slot pair, found {len(pairs)}')
    return pairs[0]


def face_measurement(bgr, depth, K, D, rotation):
    """Fixed upright socket, axis +Base X. Fit only the plane offset on the upper face."""
    pair, direct = pair_and_hole(bgr)
    x,y = pair.mean(0)
    width = pair[1,0]-pair[0,0]
    h,w = bgr.shape[:2]
    depth = depth_to_meters(depth)
    if depth.shape != (h,w):
        raise ValueError('Aligned depth size mismatch')
    top,bottom = int(y-.55*width),int(y+1.03*width)
    left,right = int(x-1.10*width),int(x+1.10*width)
    if min(top,left)<0 or right>w or bottom>h:
        raise ValueError('Upper socket surface outside view')
    roi = depth[top:bottom,left:right]
    valid = np.isfinite(roi) & (roi>.08) & (roi<.45)
    valid &= np.min(bgr[top:bottom,left:right],axis=2)>105
    v,u = np.where(valid)
    if len(u)<100 or np.ptp(u)<1.25*width or np.ptp(v)<.8*width:
        raise ValueError('Too little aligned face depth')
    ray = np.c_[normalized(np.c_[u+left,v+top],K,D),np.ones(len(u))]
    cloud = (ray*roi[v,u,None]) @ rotation.T
    offset = np.median(cloud[:,0])
    keep = np.abs(cloud[:,0]-offset)<.004
    if keep.mean()<.60:
        raise ValueError('Inconsistent socket depth')
    offset = np.median(cloud[keep,0])
    rms = np.sqrt(np.mean((cloud[keep,0]-offset)**2))
    if rms>.0025:
        raise ValueError('High face plane residual')
    def intersect(pixels):
        rays = np.c_[normalized(pixels,K,D),np.ones(len(pixels))] @ rotation.T
        if np.min(rays[:,0])<.25:
            raise ValueError('Unobservable socket plane')
        return rays*(offset/rays[:,0:1])
    points = intersect(pair)
    separation = points[0]-points[1]
    if not .010 < separation[1] < .015 or abs(separation[2])>.0015:
        raise ValueError('Upper pair spacing or roll inconsistent')
    return points.mean(0), separation[1], None if direct is None else intersect([direct])[0], rms, pair


def visible_pin_shaft(bgr, pin_uv):
    """Check the bright shaft in this fixed cam0 grip, independently of the face depth.

    The local shaft extends about 0.15 px right per row below the tip.
    This rejects empty/shifted grips but cannot measure pin length or insertion depth.
    """
    x,y = np.rint(pin_uv).astype(int)
    if x < 10 or x+15 >= bgr.shape[1] or y < 0 or y+26 >= bgr.shape[0]:
        return False
    rows = np.arange(6,26)
    cols = x+np.rint(.15*rows).astype(int)
    patch = cv2.cvtColor(bgr[y+6:y+26,x-10:x+15],cv2.COLOR_BGR2GRAY).astype(float)
    rr = np.arange(len(rows))[:,None]
    cc = (cols-x+10)[:,None]+np.arange(-5,6)
    contrast = patch[rr,cc]-np.maximum(patch[rr,cc-4],patch[rr,cc+4])
    shift = contrast.argmax(axis=1)-5
    support = (contrast.max(axis=1) >= 20) & (np.abs(shift)<=2)
    return bool(support.sum() >= 14 and abs(np.median(shift[support])) <= 1.5)


class SlotObserver:
    """Use the directly visible socket slots, including during tip occlusion."""
    def __init__(self, reference):
        self.ref = reference
        self.tip = tip_in_tool(reference)
        self.tip_uv = np.asarray(reference['pin_px'],float)
        self.offset = np.asarray(reference['entry_geometry']['hole_from_pair_m'],float)
        self.spacing = float(reference['entry_geometry']['spacing_m'])
        self.last = None
        camera = rigid(reference['T_tool_camera'])
        prior = (np.linalg.inv(camera)@np.r_[self.tip,1])[:3]
        uv = project([prior],np.asarray(reference['K']),np.asarray(reference['D']))[0]
        self.tip_verified = bool(reference.get('tool_tip_verified') is True
                                 and np.linalg.norm(uv-self.tip_uv)<=2.
                                 and np.linalg.norm(self.tip-np.asarray(
                                     reference['entry_geometry']['candidate_tip_in_tool_m']))<=.001)
        self.first = None
        self.checked_at = None
        if (self.offset.shape!=(3,) or not np.isfinite(self.offset).all()
                or abs(self.offset[0])>1e-6 or abs(self.offset[1])>.003
                or not -.034<self.offset[2]<-.020 or not .010<self.spacing<.015):
            raise ValueError('Invalid five-slot socket geometry')

    def observe(self,bgr,depth,stamp,K,D,base_camera,base_tool,initial_y_radius=.12):
        R = rigid(base_camera)[:3,:3]
        tool = rigid(base_tool)
        center, width, direct, rms, pair = face_measurement(bgr,depth,K,D,R)
        if abs(width-self.spacing)>.00065:
            raise ValueError('Upper pair metric scale changed')
        hole = center+self.offset
        residual = None if direct is None else float(np.linalg.norm(direct-hole))
        if residual is not None and residual>.0015:
            raise ValueError('Visible ground hole disagrees with upper slots')
        hole_base = base_camera[:3,3]+hole
        if not np.isfinite(hole_base).all() or not np.isfinite(stamp):
            raise ValueError('Non-finite near-field observation')
        if self.first is not None and np.linalg.norm((hole_base-self.first)[[0,2]])>.004:
            raise ValueError('Panel displaced along X/Z; stop and reacquire')
        if self.last is not None:
            dt = stamp-self.last[0]
            if not 0<dt<.5 or abs(hole_base[1]-self.last[1][1])>.002+.06*dt or abs(hole_base[0]-self.last[1][0])>.003:
                raise ValueError('Slot target continuity lost')
        elif direct is None:
            raise ValueError('Initial acquisition requires a visible ground hole')
        camera_hole = R.T@hole
        tip_base = (tool @ np.r_[self.tip,1])[:3]
        tip_camera = R.T@(tip_base-base_camera[:3,3])
        if tip_camera[2]<.04:
            raise ValueError('Invalid tip projection')
        hole_px,tip_px = project([camera_hole,tip_camera],K,D)
        if np.any(hole_px<2) or np.any(hole_px>=np.array(bgr.shape[1::-1])-2):
            raise ValueError('Ground hole outside the visible window')
        if not np.isfinite(tip_px).all() or np.linalg.norm(tip_px-self.tip_uv)>2:
            raise ValueError("Rigid tip projection is inconsistent with the visible pin")
        if self.first is None:
            self.first = hole_base.copy()
        if direct is not None:
            self.checked_at = stamp
        elif stamp-self.checked_at>6. and hole[0]-(tip_base-base_camera[:3,3])[0] > 0:
            raise ValueError('Ground-hole occlusion exceeded the entry window')
        self.last = stamp,hole_base.copy()
        return GroundObservation(stamp,hole_base,camera_hole,hole_px,None,2 if direct is None else 3,
            tip_base,tip_camera,tip_px,float(hole[0]-(tip_base-base_camera[:3,3])[0]),float(rms),
            entry_source='pair' if direct is None else 'pair_checked', entry_check_m=residual)
