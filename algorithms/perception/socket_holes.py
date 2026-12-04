"""RGB aperture geometry and depth from the surrounding socket face."""
from itertools import combinations

import numpy as np
from scipy import ndimage


def cn3_center(holes):
    """Match the two slanted slots and perpendicular earth slot, independent of roll."""
    matches = []
    for group in combinations(holes, 3):
        for i in range(3):
            apex, left, right = group[i], group[(i+1)%3], group[(i+2)%3]
            base = right[0] - left[0]
            span = np.linalg.norm(base)
            if span < 5 or any(not 4.5 < span/item[3] < 12.5 for item in group):
                continue
            axis = base / span
            delta = apex[0] - (left[0] + right[0]) / 2
            height = abs(axis[0]*delta[1] - axis[1]*delta[0]) / span
            areas = [item[2] for item in group]
            if (not 0.45 < height < 1.4 or abs(delta @ axis) > 0.28*span
                    or max(areas) > 2.8*min(areas) or abs(apex[1] @ axis) > 0.45):
                continue
            slopes = [(v @ axis) * (axis[0]*v[1] - axis[1]*v[0]) for _, v, _, _ in (left,right)]
            if slopes[0]*slopes[1] >= -0.035:
                continue
            symmetry = abs(delta @ axis)/span + abs(slopes[0]+slopes[1])
            matches.append((symmetry, group))
    matches.sort(key=lambda item:item[0])
    if len(matches)>1 and matches[1][0]-matches[0][0]>0.18:
        matches=matches[:1]
    return [group for _,group in matches]


SOCKET_LAYOUTS = {"cn3": cn3_center}


class SocketHoleTracker:
    def __init__(self, spec, camera, locator=None):
        self.layout = SOCKET_LAYOUTS[spec["socket_type"]]
        self.camera = camera
        self.locator = locator
        self.roi = np.asarray(spec.get("search_roi_xyxy", [0,0,1,1]),dtype=float)
        if self.roi.shape!=(4,) or not np.all((0<=self.roi)&(self.roi<=1)) or np.any(self.roi[:2]>=self.roi[2:]):
            raise ValueError("search_roi_xyxy must be a nonempty normalized rectangle")
        self.allow_full_frame = spec.get("allow_full_frame", False)

    def locate(self, rgb, depth):
        h, w = depth.shape
        roi = np.rint(self.roi*[w,h,w,h]).astype(int)
        source = "geometry"
        if self.locator is not None:
            # Run S3 inside the configured station ROI to disambiguate adjacent sockets.
            xa,ya,xb,yb=roi
            bbox = self.locator.locate(rgb[ya:yb,xa:xb])
            if bbox is None and not self.allow_full_frame:
                return dict(valid=False, reason="model_socket_missing")
            if bbox is not None:
                roi = np.asarray(bbox)+[xa,ya,xa,ya]
                source = "s3_roi"
            else:
                source = "full_frame_after_model_miss"
        x, y, x1, y1 = roi
        gray = np.mean(rgb[y:y1,x:x1], axis=2)
        mask = gray < 76
        labels, _ = ndimage.label(mask)
        holes = []
        for label, rect in enumerate(ndimage.find_objects(labels), 1):
            if rect is None:
                continue
            sy,sx = rect
            if sy.start == 0 or sx.start == 0 or sy.stop == gray.shape[0] or sx.stop == gray.shape[1]:
                continue
            yy,xx = np.nonzero(labels[rect] == label)
            if not 5 <= len(xx) <= gray.size*0.035:
                continue
            points = np.column_stack((xx+sx.start+x, yy+sy.start+y))
            values, vectors = np.linalg.eigh(np.cov(points.T))
            if not 3.1 < values[1] / max(values[0],0.1) < 38:
                continue
            holes.append((points.mean(axis=0), vectors[:,1], len(points), np.sqrt(values[1])))
        # A cluttered/ambiguous view must not yield an arbitrary triplet.
        groups = self.layout(holes) if len(holes) <= 30 else []
        if len(groups) != 1:
            return dict(valid=False, reason="holes_missing_or_ambiguous", locator=source)
        points = np.array([v[0] for v in groups[0]])
        center = points.mean(axis=0)
        # Each rim supplies bright face pixels. Fit inverse depth, affine in
        # image coordinates for a plane; evaluate at the triplet centroid.
        radius = max(3, int(np.linalg.norm(np.ptp(points,axis=0))*0.22))
        samples = []
        for u,v in points:
            u,v = int(round(u)),int(round(v))
            xa,ya=max(0,u-radius),max(0,v-radius)
            xb,yb=min(w,u+radius+1),min(h,v+radius+1)
            z = depth[ya:yb,xa:xb]
            light = np.mean(rgb[ya:yb,xa:xb],axis=2)>110
            good = light & np.isfinite(z) & (z>=self.camera.depth_min_m) & (z<=self.camera.depth_max_m)
            yy,xx = np.nonzero(good)
            if len(xx)<4:
                return dict(valid=False, reason="rim_depth_invalid", locator=source, holes_px=points.tolist(), pixel=center.tolist())
            samples.extend(zip(xx+xa, yy+ya, z[good]))
        u,v,z = np.asarray(samples).T
        a = np.column_stack((u-center[0],v-center[1],np.ones_like(u)))
        inv = 1/z
        fit = np.linalg.lstsq(a,inv,rcond=None)[0]
        residual = abs(inv-a@fit)
        keep = residual <= max(0.005,3*np.median(residual))
        if keep.sum()<9 or np.linalg.matrix_rank(a[keep])<3:
            return dict(valid=False,reason="face_plane_invalid",locator=source)
        c = np.linalg.lstsq(a[keep],inv[keep],rcond=None)[0][2]
        if not 1/self.camera.depth_max_m <= c <= 1/self.camera.depth_min_m:
            return dict(valid=False,reason="face_plane_invalid",locator=source)
        return dict(valid=True, reason="holes_"+source, pixel=center.tolist(),
                    depth_m=float(1/c), holes_px=points.tolist(), locator=source)

    def close(self):
        if self.locator:
            self.locator.close()
