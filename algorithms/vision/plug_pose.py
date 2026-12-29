"""Three-pin metrology. XYZ in mm internally. Exported homogeneous transforms use metres."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from algorithms.vision.tool_projection import rigid


def model(span, height, extension):
    # Origin midway between N and L tips. +X points along insertion; +Y from N to L.
    if not np.isfinite([span,height,extension]).all() or span <= 0 or abs(height) < .1:
        raise ValueError("请输入实测针距和有符号高度")
    return np.array([[extension, 0., height], [0., -span/2, 0.], [0., span/2, 0.]])


def templates(rgb, uv):
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    return np.stack([cv2.getRectSubPix(gray, (17,17), tuple(map(float,np.rint(p)))) for p in uv])


def locate(rgb, uv, patches):
    """Use only the taught wrist view. Reject ambiguous peaks instead of guessing."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    out = []
    for (u,v), patch in zip(uv, patches):
        x,y = int(round(u))-25, int(round(v))-25
        roi = gray[max(y,0):y+51, max(x,0):x+51]
        if min(roi.shape) < 17 or patch.std() < 5:
            raise ValueError("针尖纹理不足，请重新点选")
        scores = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (i,j) = cv2.minMaxLoc(scores)
        scores[max(0,j-4):j+5, max(0,i-4):i+5] = -1
        if best < .82 or best - scores.max() < .045:
            raise ValueError("模板匹配不唯一，请重新标注三针")
        out.append([max(0,x)+i+8+u-round(u),max(0,y)+j+8+v-round(v)])
    return np.array(out, float)


def transform(T, xyz):
    return xyz @ T[:3,:3].T + T[:3,3]*1000


def in_base(T_base_flange, profile):
    return rigid(T_base_flange) @ rigid(profile["T_flange_plug"])


def estimate(frame, uv, dims, handeye):
    uv = np.asarray(uv, float)
    points = model(*dims)
    if uv.shape != (3,2) or not np.isfinite(uv).all():
        raise ValueError("依次点选 PE、N、L 三个针尖中心")
    K, D = np.asarray(frame["K"],float), np.asarray(frame["D"],float)
    z = np.asarray(frame["depth"])
    if z.ndim != 3 or len(z)<6 or z.shape[1:] != frame["rgb"].shape[:2]:
        raise ValueError("至少需要六帧对齐深度")
    if np.max(np.abs(templates(frame["first"],uv).astype(float)-templates(frame["rgb"],uv)).mean((1,2)))>12:
        raise ValueError("采集期间图像变化过大，请固定夹持后重采")
    depths, stats = [], []
    for name,(u,v) in zip(("PE","N","L"),uv):
        x,y = np.rint([u,v]).astype(int)
        if not (1<=x<z.shape[2]-1 and 1<=y<z.shape[1]-1):
            raise ValueError("针尖超出采样范围")
        patch = z[:,y-1:y+2,x-1:x+2].astype(float)
        good = np.isfinite(patch) & (patch>30) & (patch<800)
        used = good.sum((1,2))>=5
        if used.mean()<.75:
            raise ValueError(name+" 深度不足，不能用背景补齐")
        values = np.array([np.median(a[b]) for a,b in zip(patch[used],good[used])])
        spread = float(np.std(values))
        depth = float(np.median(values))
        if spread>1.0 or np.mean(abs(patch[good]-depth)<2.)<.75:
            raise ValueError(name+" 深度跳变或混入背景，请换视角")
        depths.append(depth)
        stats.append(dict(pin=name,z_mm=depth,std_mm=spread,valid=float(good.mean())))
    rays = cv2.undistortPoints(uv[:,None],K,D).reshape(-1,2)
    measured = np.c_[rays,np.ones(3)]*np.array(depths)[:,None]
    distances = lambda p: np.linalg.norm(p-np.roll(p,1,axis=0), axis=1)
    mismatch = float(np.max(abs(distances(points)-distances(measured))))
    if mismatch>1.5:
        raise ValueError(f"三针间距与型号相差 {mismatch:.2f} mm，检查深度、点序和尺寸")
    U,_,V = np.linalg.svd((points-points.mean(0)).T @ (measured-measured.mean(0)))
    R = V.T @ np.diag([1,1,np.linalg.det(V.T@U.T)]) @ U.T
    t = measured.mean(0)-R@points.mean(0)
    def residual(q):
        projected = cv2.projectPoints(points,q[:3],q[3:],K,D)[0].reshape(-1,2)
        xyz = Rotation.from_rotvec(q[:3]).apply(points)+q[3:]
        return np.r_[(projected-uv).ravel(),xyz[:,2]-depths]
    sol = least_squares(residual,np.r_[Rotation.from_matrix(R).as_rotvec(),t],loss="soft_l1")
    reproj = float(np.linalg.norm(sol.fun[:6].reshape(-1,2),axis=1).max())
    if not sol.success or reproj>1.5 or abs(sol.fun[6:]).max()>1.5:
        raise ValueError("联合拟合残差超限，请检查针尖及深度")
    T = np.eye(4)
    T[:3,:3] = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    T[:3,3] = sol.x[3:]/1000
    F = rigid(handeye) @ T
    return dict(T_camera_plug=T.tolist(), T_flange_plug=F.tolist(),
                tip_flange_mm=transform(F,points).tolist(), uv=uv.tolist(), dims_mm=list(dims),
                depth_stats=stats, max_reprojection_px=reproj, max_distance_error_mm=mismatch,
                calibration=str(frame["calibration"]), physical_success_verified=False)
