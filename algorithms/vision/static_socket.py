"""DPI-S1 static, fixed-grasp preapproach geometry. No motion commands."""
import numpy as np
from algorithms.vision.panel_view import coordinated_step
from algorithms.vision.tool_projection import rigid


def static_estimate(tool, socket, tip_tool_m, gap_mm=15.0):
    """Report a translation-only Tool 0 goal in Base, using the measured bore axis."""
    tool, socket = rigid(tool), rigid(socket)
    offset = np.asarray(tip_tool_m, float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or not .02 <= np.linalg.norm(offset) <= .40:
        raise ValueError("Invalid rigid ground-pin offset (metres)")
    if not np.isfinite(gap_mm) or not 15 <= gap_mm <= 100:
        raise ValueError("Coarse standoff must be 15–100 mm")
    normal, hole = socket[:3, 0], socket[:3, 3]
    if normal[0] <= 0 or socket[2, 2] <= 0:
        raise ValueError("Expected upright socket facing the tool along +Base X")
    tip = tool[:3, 3] + tool[:3, :3] @ offset
    relative = socket[:3, :3].T @ (hole-tip)
    goal = hole - .001*gap_mm*normal
    correction = goal-tip
    target = tool.copy()
    target[:3, 3] += correction
    return dict(hole_base_mm=hole*1000, tip_base_mm=tip*1000, goal_tip_base_mm=goal*1000,
                gap_mm=float(relative[0]*1000), lateral_socket_yz_mm=relative[1:]*1000,
                lateral_norm_mm=float(np.linalg.norm(relative[1:])*1000),
                delta_base_mm=correction*1000, goal_tool0_base_mm=target[:3,3]*1000,
                T_base_tool0_goal=target, T_base_socket=socket, standoff_mm=gap_mm,
                normal_base=normal, normal_to_base_x_deg=float(np.degrees(np.arccos(np.clip(normal[0],-1.,1.)))))


def static_window(samples):
    """Validate consecutive observations; choose a measured median-near frame for the overlay."""
    if len(samples) < 5:
        raise ValueError("Need five or more distinct exposures")
    stamps, tools, poses = zip(*samples)
    times = np.asarray(stamps, float)
    if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or np.max(np.diff(times)) > .2 or not .25 <= times[-1]-times[0] <= 2.):
        raise ValueError("Need continuous exposures spanning 0.25–2 seconds")
    tools = np.stack([rigid(tool) for tool in tools])
    sockets = np.stack([rigid(pose.T_base_socket) for pose in poses])
    rms = np.array([pose.plane_rms_m for pose in poses])
    if not np.isfinite(rms).all() or np.any(rms < 0) or rms.max() > .0025:
        raise ValueError("Unreliable face depth")
    def span_mm(T):
        return float(np.linalg.norm(np.ptp(T[:, :3, 3], axis=0))*1000)
    def rotation_deg(T):
        trace = np.trace(T[0,:3,:3].T @ T[:,:3,:3], axis1=1,axis2=2)
        return float(np.rad2deg(np.arccos(np.clip((trace-1)/2, -1, 1))).max())
    if span_mm(tools) > .7 or rotation_deg(tools) > .3:
        raise ValueError("Tool moved during static acquisition")
    spread = span_mm(sockets)
    if spread > 3 or rotation_deg(sockets) > 3:
        raise ValueError("Panel moved or hole pose unstable")
    holes = sockets[:,:3,3]
    idx = int(np.argmin(np.linalg.norm(holes-np.median(holes,axis=0),axis=1)))
    return idx, dict(frames=len(samples), duration_s=float(times[-1]-times[0]),
                     hole_span_mm=spread, max_plane_rms_mm=float(rms.max()*1000),
                     orientation_span_deg=rotation_deg(sockets))


def coarse_step(estimate, origin, initial_socket, travelled_mm, residual_px, *, wide=False, view=None):
    """Fixed-orientation correction. A new measurement is mandatory after each leg."""
    origin = rigid(origin)
    initial_socket = rigid(initial_socket)
    tool = rigid(estimate["T_base_tool0"])
    socket = rigid(estimate["T_base_socket"])
    axis = socket[:3, 0]
    gap = estimate["gap_mm"]
    standoff = estimate["standoff_mm"]
    lateral = np.asarray(estimate["lateral_socket_yz_mm"])
    if (estimate["mode"] != "live" or not estimate["static_checked"]
            or not np.isfinite([residual_px, gap, standoff, travelled_mm, *lateral]).all()
            or not 15 <= standoff <= 100):
        raise ValueError("需要真机静止观测和有效的孔前间距")
    if travelled_mm < 0 or residual_px < 0:
        raise ValueError("无效的行程或标定残差")
    if residual_px > 2:
        raise ValueError(f"TCP 投影偏差 {residual_px:.2f} px 超过 2 px，禁止自动运动")
    if np.linalg.norm(socket[:3, 3]-initial_socket[:3, 3]) > .003:
        raise ValueError("静态孔位变化超过 3 mm")
    far = wide and gap > 70
    if wide and standoff < 40:
        raise ValueError("远场粗接近必须保留至少 40 mm")
    if (axis[0] < np.cos(np.deg2rad(6 if far else 3))
            or socket[2, 2] < np.cos(np.deg2rad(7 if far else 5))
            or tool[:3, 2] @ axis < np.cos(np.deg2rad(8 if far else 3))
            or -tool[:3, 1] @ socket[:3, 2] < np.cos(np.deg2rad(8 if far else 5))
            or np.trace(origin[:3,:3].T @ tool[:3,:3]) < 1+2*np.cos(np.deg2rad(.5))):
        raise ValueError("针轴或插座方向超出固定姿态粗定位范围")
    if gap < max(14, standoff-1) or gap > (330 if wide else 100):
        raise ValueError("当前间隙超限，禁止自动回退或贴面修正")
    if np.linalg.norm(lateral) > (125 if far else 15) or gap-standoff > (300 if wide else 35):
        raise ValueError("修正量超出本段粗接近范围")
    if wide:
        delta = coordinated_step(estimate, view)
        if delta is None:
            return "hold", None
        phase = "xyz_fov"
    elif np.linalg.norm(lateral) > 1.5:
        phase = "lateral"
        delta = socket[:3, 1:3] @ lateral
    elif gap-standoff > 1:
        phase = "approach"
        delta = (gap-standoff)*axis
    else:
        return "hold", None
    length = np.linalg.norm(delta)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("无效的接近修正量")
    delta *= min(1., 5./length)
    goal = tool.copy()
    goal[:3, 3] += delta*.001
    if (travelled_mm + np.linalg.norm(delta) > (460 if wide else 50)
            or np.linalg.norm(goal[:3, 3]-origin[:3, 3]) > (.335 if wide else .040)):
        raise ValueError("累计行程或起点距离超限")
    return phase, goal


def check_path(start, goal, measured):
    """Measured Tool 0 must stay on the short commanded segment."""
    start, goal, measured = rigid(start), rigid(goal), rigid(measured)
    segment = goal[:3, 3] - start[:3, 3]
    length = np.linalg.norm(segment)
    if not 0 < length <= .005001 or not np.allclose(start[:3,:3], goal[:3,:3]):
        raise ValueError("拒绝无效的粗定位分段")
    offset = measured[:3, 3] - start[:3, 3]
    closest = segment * np.clip(offset @ segment / length**2, 0., 1.)
    angle = np.trace(start[:3,:3].T @ measured[:3,:3])
    if np.linalg.norm(offset-closest) > .001 or angle < 1+2*np.cos(np.deg2rad(.5)):
        raise ValueError("反馈偏离直线路径或固定姿态")
