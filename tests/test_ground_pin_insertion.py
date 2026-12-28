"""Geometry and closed-loop regression for the cam1 ground-pin pipeline."""
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from algorithms.vision.ground_pin import (GroundObservation, GroundRgbdObserver, ReferencePanelTracker,
    deproject_pixel, panel_points, project, solve_panel, teach_reference)
from algorithms.control.ground_pin_insertion import GroundPinInsertion, InsertionConfig


def render_depth(K, camera_panel, tip_camera, corners, tip_px, hole_px):
    depth = np.zeros((480, 640), np.uint16)
    normal = camera_panel[:3, 0]
    offset = float(normal @ camera_panel[:3, 3])
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
    ys, xs = np.where(mask > 0)
    rays = np.column_stack(((xs-K[0, 2])/K[0, 0], (ys-K[1, 2])/K[1, 1], np.ones(len(xs))))
    scales = offset/(rays @ normal)
    depth[ys, xs] = np.clip(np.rint(scales*rays[:, 2]*1000), 1, 65535).astype(np.uint16)
    cv2.circle(depth, tuple(np.rint(hole_px).astype(int)), 6, int(round(camera_panel[2, 3]*1000)), -1)
    tip_z = int(round(tip_camera[2]*1000))
    cv2.circle(depth, tuple(np.rint(tip_px).astype(int)), 5, tip_z, -1)
    return depth


def scene():
    tool = np.eye(4)
    tool[:3, 3] = [.30, 0, .20]
    camera = np.eye(4)
    camera[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    camera[:3, 3] = [-.10, 0, .04]
    panel = np.eye(4)
    panel[:3, 3] = [.42, 0, .20]
    K = np.float64([[600, 0, 320], [0, 600, 240], [0, 0, 1]])
    D = np.zeros(5)
    camera_panel = np.linalg.inv(tool@camera)@panel
    corners = project(panel_points(.086, .086)@camera_panel[:3, :3].T+camera_panel[:3, 3], K, D)
    hole = camera_panel[:3, 3]
    tip_tool = np.array([.10, 0, 0])
    tip_camera = (np.linalg.inv(camera)@np.r_[tip_tool, 1])[:3]
    clicks = np.vstack([corners, project([hole, tip_camera], K, D)])
    # Textured panel stays deterministic and has no features outside the object.
    bgr = np.full((480, 640, 3), 100, np.uint8)
    rng = np.random.default_rng(42)
    left, top = np.ceil(corners.min(axis=0)+8).astype(int)
    right, bottom = np.floor(corners.max(axis=0)-8).astype(int)
    for i in range(220):
        x,y = rng.integers([left,top], [right,bottom])
        cv2.circle(bgr, (int(x),int(y)), int(rng.integers(1,5)), (int(rng.integers(30,255)),)*3, -1)
    tip_px = tuple(np.rint(clicks[5]).astype(int))
    cv2.drawMarker(bgr, tip_px, (0, 255, 255), cv2.MARKER_CROSS, 11, 2)
    depth = render_depth(K, camera_panel, tip_camera, corners, clicks[5], clicks[4])
    reference = teach_reference(bgr, clicks, .086, .086, K, D, tool, camera, 'test-hash', depth)
    reference['tip_in_tool_m'] = tip_tool.tolist()
    return tool, camera, panel, K, D, bgr, reference, corners, depth, tip_tool


def test_reference_recovers_metric_hole_and_panel():
    tool, camera, panel, K, D, bgr, ref, corners, depth, tip_tool = scene()
    assert ref['tip_measurement'] == 'rigid_tool'
    assert np.allclose(ref['T_base_panel'], panel, atol=1e-5)
    measured_hole = (tool@camera) @ np.r_[ref['teach_hole_camera_m'], 1]
    assert np.linalg.norm(measured_hole[:3] - panel[:3, 3]) < .003
    assert ref['teach_plane_rms_m'] < .004


def test_rgbd_observer_uses_rigid_tip_and_depth_hole():
    tool, camera, panel, K, D, bgr, ref, corners, depth, tip_tool = scene()
    observer = GroundRgbdObserver(ref, bgr)
    obs = observer.observe(bgr, depth, 1., K, D, tool@camera, tool)
    assert np.linalg.norm(obs.socket_base-panel[:3, 3]) < .002
    assert np.linalg.norm(obs.tip_base-(tool @ np.r_[tip_tool, 1])[:3]) < .002
    assert obs.tip_front_m > .015


def test_rigid_tip_ignores_unusable_metal_depth():
    tool, camera, panel, K, D, bgr, ref, corners, depth, tip_tool = scene()
    camera_panel = np.linalg.inv(tool@camera)@panel
    collapsed = depth.copy()
    cv2.circle(collapsed, tuple(np.rint(ref['pin_px']).astype(int)), 5, int(round(camera_panel[2, 3]*1000)), -1)
    obs = GroundRgbdObserver(ref, bgr).observe(bgr, collapsed, 1., K, D, tool@camera, tool)
    assert np.linalg.norm(obs.tip_base-(tool @ np.r_[tip_tool, 1])[:3]) < .002
    moved = tool.copy()
    moved[:3, 3] += [-.004, .003, .001]
    moved_tip = (moved @ np.r_[tip_tool, 1])[:3]
    assert np.linalg.norm(moved_tip - obs.tip_base) > .003


def test_natural_feature_tracker_compensates_wrist_motion():
    tool, camera, panel, K, D, bgr, ref, corners, depth, tip_tool = scene()
    tracker = ReferencePanelTracker(ref, bgr)
    first = tracker.observe(bgr, 1., K, D, tool@camera)
    assert np.allclose(first.socket_base, panel[:3,3], atol=1e-5)
    moved_tool = tool.copy()
    moved_tool[:3,3] += [-.003, .002, .001]
    cp = np.linalg.inv(moved_tool@camera)@panel
    moved_corners = project(panel_points(.086,.086)@cp[:3,:3].T+cp[:3,3], K,D)
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), moved_corners.astype(np.float32))
    moved_image = cv2.warpPerspective(bgr,H,(640,480),borderValue=(100,100,100))
    obs = tracker.observe(moved_image,1.04,K,D,moved_tool@camera)
    assert np.linalg.norm(obs.socket_base-panel[:3,3]) < .001
    with pytest.raises(ValueError,match='continuity'):
        tracker.observe(moved_image,2.,K,D,moved_tool@camera)


def observation(tool, camera, socket, tip, K, D, stamp):
    camera_point = (np.linalg.inv(tool@camera)@np.r_[socket,1])[:3]
    tip_camera = (np.linalg.inv(tool@camera)@np.r_[tip,1])[:3]
    return GroundObservation(stamp, socket.copy(), camera_point, project([camera_point],K,D)[0], 0., 30,
                             tip.copy(), tip_camera, project([tip_camera],K,D)[0], socket[0]-tip[0], 0.)


def run_pipeline(ctrl, tool, camera, panel, K, D, tip_tool, speed=.0015, steps=1000):
    stages=[]
    status=None
    for i in range(steps):
        now=10+i*.04
        socket=panel[:3,3].copy()
        socket[1] += speed*(now-10)
        tip = (tool @ np.r_[tip_tool, 1])[:3]
        ctrl.observe(observation(tool,camera,socket,tip,K,D,now),speed)
        if i==0: ctrl.start(now,tool)
        status=ctrl.step(now,.04,tool)
        if not stages or stages[-1] != status['stage']: stages.append(status['stage'])
        assert status['stage'] != 'aborted', status
        command=status['command']
        assert np.allclose(command[:3,:3],tool[:3,:3])
        assert np.max(np.abs(command[:3,3]-tool[:3,3])) <= .006001
        tool=command
    return stages, status, tool


def test_complete_moving_pipeline_and_post_depth_following():
    tool,camera,panel,K,D,_,ref,_,_,tip_tool = scene()
    ctrl=GroundPinInsertion(InsertionConfig(),ref)
    # Begin farther away than the 20 mm pre-aligned pose.
    tool[0,3] -= .055
    tool[1,3] -= .008
    stages, status, _ = run_pipeline(ctrl, tool, camera, panel, K, D, tip_tool)
    assert stages == ['following','coarse_approach','ibvs_approach','inserting','inserted_following']
    assert status['geometric_depth_reached']
    assert not status['physical_success_verified']
    assert abs(status['feedforward_y_m_s']-.0015)<1e-9
    assert abs(status['velocity_command_m_s'][1]-.0015)<.0001
    assert max(np.abs(status['pixel_error'])) < 1.5


def test_pbvs_complete_moving_pipeline_inserts_and_keeps_following():
    tool,camera,panel,K,D,_,ref,_,_,tip_tool = scene()
    ctrl=GroundPinInsertion(InsertionConfig(servo_mode='pbvs', stop_at='insert'), ref)
    tool[0,3] -= .055
    tool[1,3] -= .008
    stages, status, tool = run_pipeline(ctrl, tool, camera, panel, K, D, tip_tool)
    assert stages == ['following','coarse_approach','pbvs_approach','inserting','inserted_following']
    assert status['servo_mode']=='pbvs'
    assert status['geometric_depth_reached']
    assert not status['physical_success_verified']
    assert max(np.abs(status['lateral_error_m'])) < .0015
    tip = (tool @ np.r_[tip_tool, 1])[:3]
    socket = panel[:3,3].copy(); socket[1] += .0015*(10+999*.04-10)
    assert socket[0]-tip[0] <= -0.012 + .0015
    assert abs(status['velocity_command_m_s'][1]-.0015)<.0001


def test_pbvs_preapproach_hold_stops_near_15_mm_without_inserting():
    tool,camera,panel,K,D,_,ref,_,_,tip_tool = scene()
    ctrl=GroundPinInsertion(InsertionConfig(servo_mode='pbvs', stop_at='preapproach'), ref)
    tool[0,3] -= .055
    tool[1,3] -= .008
    stages, status, tool = run_pipeline(ctrl, tool, camera, panel, K, D, tip_tool, steps=800)
    assert 'pbvs_approach' in stages
    assert stages[-1]=='preapproach_hold'
    assert 'inserting' not in stages
    assert abs(status['gap_m']-.015)<.0015
    assert max(np.abs(status['lateral_error_m'])) < .0015
    assert not status['geometric_depth_reached']


def test_pbvs_follow_only_does_not_approach():
    tool,camera,panel,K,D,_,ref,_,_,tip_tool = scene()
    ctrl=GroundPinInsertion(InsertionConfig(servo_mode='pbvs', stop_at='follow'), ref)
    start_x = tool[0,3]-.055
    tool[0,3] = start_x
    tool[1,3] -= .008
    stages, status, tool = run_pipeline(ctrl, tool, camera, panel, K, D, tip_tool, steps=200)
    assert stages[-1]=='following_hold'
    assert 'coarse_approach' not in stages
    assert abs(tool[0,3]-start_x)<.002
    assert status['stop_at']=='follow'


def test_pbvs_taught_gap_does_not_retract_to_coarse_preapproach():
    tool,camera,panel,K,D,_,ref,_,_,tip_tool = scene()
    ctrl=GroundPinInsertion(InsertionConfig(servo_mode='pbvs', stop_at='preapproach'), ref)
    start_gap = panel[0,3] - (tool @ np.r_[tip_tool, 1])[0]
    assert start_gap < .05
    stages, status, tool = run_pipeline(ctrl, tool, camera, panel, K, D, tip_tool, speed=0., steps=700)
    assert 'coarse_approach' in stages
    assert stages[-1]=='preapproach_hold'
    assert status['gap_m'] < start_gap + .001
    assert abs(status['gap_m']-.015)<.0015


def test_pbvs_loss_of_alignment_pauses_axial_motion():
    tool,camera,panel,K,D,_,ref,_,_,tip_tool=scene()
    ctrl=GroundPinInsertion(InsertionConfig(servo_mode='pbvs', stop_at='insert'),ref)
    socket=panel[:3,3].copy()
    tip=(tool @ np.r_[tip_tool, 1])[:3]
    ctrl.observe(observation(tool,camera,socket,tip,K,D,1.),0.)
    ctrl.start(1.,tool)
    ctrl.transition('inserting',1.)
    socket[1]+=.008
    ctrl.observe(observation(tool,camera,socket,tip,K,D,1.04),0.)
    status=ctrl.step(1.04,.04,tool)
    assert status['stage']=='inserting'
    assert status['velocity_command_m_s'][0] <= 0
    assert max(np.abs(status['lateral_error_m']))>.0015


def test_loss_of_alignment_pauses_axial_motion_and_stale_observation_aborts():
    tool,camera,panel,K,D,_,ref,_,_,tip_tool=scene()
    ctrl=GroundPinInsertion(InsertionConfig(),ref)
    socket=panel[:3,3].copy()
    tip=(tool @ np.r_[tip_tool, 1])[:3]
    ctrl.observe(observation(tool,camera,socket,tip,K,D,1.),0.)
    ctrl.start(1.,tool)
    ctrl.transition('inserting',1.)
    socket[1]+=.008
    ctrl.observe(observation(tool,camera,socket,tip,K,D,1.04),0.)
    status=ctrl.step(1.04,.04,tool)
    assert status['stage']=='inserting'
    assert status['velocity_command_m_s'][0] <= 0
    assert max(np.abs(status['pixel_error']))>1.5
    status=ctrl.step(1.5,.04,tool)
    assert status['stage']=='aborted' and status['command'] is None
    assert 'expired' in status['reason']


def test_wrong_tool_attitude_blocks_start():
    tool,camera,panel,K,D,_,ref,_,_,tip_tool=scene()
    ctrl=GroundPinInsertion(InsertionConfig(),ref)
    tip=(tool @ np.r_[tip_tool, 1])[:3]
    ctrl.observe(observation(tool,camera,panel[:3,3],tip,K,D,1.),0.)
    tool[:3,:3]=Rotation.from_euler('x',2,degrees=True).as_matrix()
    with pytest.raises(ValueError,match='attitude'): ctrl.start(1.,tool)


def test_blank_or_changed_target_is_rejected():
    tool,camera,panel,K,D,bgr,ref,_,depth,_=scene()
    tracker=ReferencePanelTracker(ref,bgr)
    with pytest.raises(ValueError,match='features'):
        tracker.observe(np.zeros_like(bgr),1.,K,D,tool@camera)
    displaced = tool@camera
    displaced[0,3]+=.03
    with pytest.raises(ValueError,match='X/Z'):
        tracker.observe(bgr,1.,K,D,displaced)
