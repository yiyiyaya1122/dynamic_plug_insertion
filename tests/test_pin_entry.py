"""Step 2 -- shallow entry is a distinct endpoint; no ROS or hardware."""
from dataclasses import replace
import numpy as np
import pytest

from test_ground_pin_insertion import scene, observation
from algorithms.control.ground_pin_insertion import GroundPinInsertion, InsertionConfig
from algorithms.vision.pin_entry import pair_and_hole, SlotObserver


def setup_entry():
    tool,camera,panel,K,D,_,ref,_,_,offset=scene()
    tool[1,3]-=.003
    tool[2,3]+=.002
    cfg=InsertionConfig(servo_mode='pbvs', stop_at='pin_entry')
    return GroundPinInsertion(cfg,ref),tool,camera,panel,K,D,offset


def test_pin_only_tracks_corrects_and_stops_before_full_depth():
    ctrl,tool,camera,panel,K,D,offset=setup_entry()
    stages=[]
    for i in range(480):
        now=10+i*.04
        socket=panel[:3,3].copy()
        socket[1]+=.002*(now-10)
        tip=(tool@np.r_[offset,1])[:3]
        gap=socket[0]-tip[0]
        obs=observation(tool,camera,socket,tip,K,D,now)
        obs.entry_source='pair_checked' if gap>.003 else 'pair'
        ctrl.observe(obs,.002)
        if i==0:ctrl.start(now,tool)
        result=ctrl.step(now,.04,tool)
        assert result['stage']!='aborted',result
        if not stages or stages[-1]!=result['stage']:stages.append(result['stage'])
        command=result['command']
        if np.linalg.norm((socket-tip)[1:])>.0006:
            assert command[0,3]<=tool[0,3]+1e-10
        assert command[0,3] <= tool[0,3]+.000401
        if result['stage']=='inserting':
            assert command[0,3]-tool[0,3] <= .0000401
        assert gap>=-.001501
        tool=command
    assert stages==['following','pbvs_approach','inserting','inserted_following']
    assert result['geometric_depth_reached'] and not result['physical_success_verified']
    assert .00125<=result['geometric_depth_m']<=.001501
    assert abs(result['velocity_command_m_s'][1]-.002)<1e-5


def test_no_entry_on_stale_or_inconsistent_geometry():
    ctrl,tool,camera,panel,K,D,offset=setup_entry()
    tip=(tool@np.r_[offset,1])[:3]
    obs=observation(tool,camera,panel[:3,3],tip,K,D,1.)
    ctrl.observe(obs,0.)
    with pytest.raises(ValueError,match='visible'):ctrl.start(1.,tool)
    obs.entry_source='pair_checked'
    ctrl.start(1.,tool)
    ctrl.transition('inserting',1.)
    assert ctrl.step(1.16,.04,tool)['command'] is None


def test_repeated_frame_does_not_open_axial_gate():
    ctrl,tool,camera,panel,K,D,offset=setup_entry()
    tip=(tool@np.r_[offset,1])[:3]
    obs=observation(tool,camera,tip+[.01,0,0],tip,K,D,1.)
    obs.entry_source='pair_checked'
    ctrl.observe(obs,0.)
    ctrl.start(1.,tool)
    ctrl.transition('pbvs_approach',1.)
    ctrl.command[0,3]+=.002
    for i in range(4):
        out=ctrl.step(1.+i*.03,.03,tool)
        assert out['command'][0,3]<=tool[0,3]
        assert out['independent_alignment_frames']==1


def test_profile_refuses_inconsistent_tip_and_ambiguous_pairs():
    import cv2
    tool,camera,panel,K,D,_,ref,_,_,offset=scene()
    ref.update(entry_geometry=dict(hole_from_pair_m=[0.,0.,-.027],spacing_m=.0126,
                                  candidate_tip_in_tool_m=offset.tolist()))
    ref['pin_px'][1]+=58
    assert not SlotObserver(ref).tip_verified
    im=np.full((480,640,3),200,np.uint8)
    for x in [100,140,360,400]:
        cv2.rectangle(im,(x,100),(x+8,116),(10,10,10),-1)
    with pytest.raises(ValueError,match='one identifiable'):pair_and_hole(im)
    with pytest.raises(ValueError):replace(InsertionConfig(),stop_at='pin_entry',servo_mode='pbvs',pin_entry_depth_m=.012).validate()


def test_side_error_at_entry_aborts_and_clears_forward_command():
    ctrl,tool,camera,panel,K,D,offset=setup_entry()
    tip=(tool@np.r_[offset,1])[:3]
    obs=observation(tool,camera,tip+[.01,0,0],tip,K,D,1.)
    obs.entry_source='pair_checked'
    ctrl.observe(obs,0.)
    ctrl.start(1.,tool)
    ctrl.transition('inserting',1.)
    off=observation(tool,camera,tip+[.0002,.001,0],tip,K,D,1.04)
    off.entry_source='pair'
    ctrl.observe(off,0.)
    out=ctrl.step(1.04,.04,tool)
    assert out['command'] is None and out['stage']=='aborted'


def test_feedback_compensates_camera_age_during_following():
    ctrl,tool,camera,panel,K,D,offset=setup_entry()
    tip=(tool@np.r_[offset,1])[:3]
    obs=observation(tool,camera,tip+[.01,0,0],tip,K,D,1.)
    obs.entry_source='pair_checked'
    ctrl.observe(obs,.01)
    ctrl.start(1.,tool)
    ctrl.transition('pbvs_approach',1.)
    tool[1,3]+=.001
    out=ctrl.step(1.10,.04,tool)
    assert out['lateral_norm_m']<1e-8
    assert out['command'][0,3]==tool[0,3]


def test_visual_observer_pair_checked_to_occlusion_and_loss():
    import cv2
    from algorithms.vision.pin_entry import face_measurement
    tool,camera,panel,K,D,_,ref,_,_,offset=scene()
    bgr=np.full((480,640,3),200,np.uint8)
    for x,y in [(300,180),(338,180),(319,235)]:
        cv2.rectangle(bgr,(x-4,y-8),(x+4,y+8),(10,10,10),-1)
    depth=np.full((480,640),200,np.uint16)
    K[1,1]=400.
    from algorithms.vision.ground_pin import project
    ref["pin_px"]=project([(np.linalg.inv(camera)@np.r_[offset,1])[:3]],K,D)[0].tolist()
    cam=tool@camera
    face,width,direct,rms,pair=face_measurement(bgr,depth,K,D,cam[:3,:3])
    ref.update(entry_geometry=dict(hole_from_pair_m=(direct-face).tolist(),spacing_m=width,
                                   candidate_tip_in_tool_m=offset.tolist()))
    observer=SlotObserver(ref)
    masked=bgr.copy()
    masked[220:249,305:335]=160
    with pytest.raises(ValueError,match='visible'):observer.observe(masked,depth,1.,K,D,cam,tool)
    initial=observer.observe(bgr,depth,1.,K,D,cam,tool)
    covered=observer.observe(masked,depth,1.04,K,D,cam,tool)
    assert initial.entry_source=='pair_checked' and covered.entry_source=='pair'
    assert np.allclose(initial.socket_base,covered.socket_base)
    with pytest.raises(ValueError):observer.observe(masked,depth*0,1.08,K,D,cam,tool)


def lateral_scene():
    ctrl,tool,camera,panel,K,D,offset=setup_entry()
    ctrl=GroundPinInsertion(replace(ctrl.cfg,stop_at="pin_align"),ctrl.reference)
    tip=(tool@np.r_[offset,1])[:3]
    target=tip+[.012,.001,.0012]
    def update(stamp,pose,vy=0.):
        obs=observation(pose,camera,target,(pose@np.r_[offset,1])[:3],K,D,stamp)
        obs.entry_source='pair_checked'
        obs.entry_check_m=.0002
        ctrl.observe(obs,vy)
    update(1.,tool)
    ctrl.start(1.,tool)
    return ctrl,tool,update


def test_lateral_alignment_never_advances_or_enters():
    ctrl,tool,update=lateral_scene()
    start=tool.copy()
    for i in range(60):
        now=1.+i*.04
        update(now,tool)
        out=ctrl.step(now,.04,tool)
        assert out['stage'] in ('pbvs_approach','aligned_hold'),out
        cmd=out['command']
        assert cmd[0,3]==start[0,3]
        assert np.array_equal(cmd[:3,:3],start[:3,:3])
        assert np.max(np.abs(cmd[1:3,3]-tool[1:3,3]))<=.00008001
        tool=cmd
    assert out['stage']=='aligned_hold'
    assert out['lateral_norm_m']<.0001


def test_lateral_vision_pause_then_timeout_and_freeze():
    ctrl,tool,update=lateral_scene()
    out=ctrl.step(1.132,.04,tool)
    assert out['axial_paused'] and out['command'] is None
    update(1.15,tool)
    assert ctrl.step(1.17,.04,tool)['stage']=='pbvs_approach'
    assert ctrl.step(1.36,.04,tool)['command'] is None
    assert ctrl.step(1.56,.04,tool)['stage']=='aborted'


def test_lateral_rejects_occlusion_fast_motion_and_x_drift():
    for fault in ('occlusion','speed','drift'):
        ctrl,tool,update=lateral_scene()
        update(1.04,tool,.004 if fault=='speed' else 0.)
        if fault=='occlusion':
            ctrl.observation[0].entry_source='pair'
        if fault=='drift':
            tool[0,3]+=.0007
        assert ctrl.step(1.04,.04,tool)['stage']=='aborted'


def test_wrist_pin_sanity_check_rejects_missing_or_shifted_shaft():
    from algorithms.vision.pin_entry import visible_pin_shaft
    image=np.full((480,640,3),145,np.uint8)
    assert not visible_pin_shaft(image,[363,373])
    for i in range(27):
        col=363+round(.15*i)
        image[373+i,col-1:col+2]=220
    assert visible_pin_shaft(image,[363,373])
    assert not visible_pin_shaft(image,[358,373])
    assert not visible_pin_shaft(image,[639,479])
