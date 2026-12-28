"""Bounded planning and independent hand-eye validation without hardware motion."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tasks.ground_pin_insertion.calibration_plan import (AutoConfig,build_plan,check_q,
    frustum_bound,parse_reply,validation_metrics)


def fixture_plan(cfg=None):
    cfg=cfg or AutoConfig()
    start=np.eye(4);start[:3,3]=[.4,0,.4]
    target=np.eye(4);target[:3,3]=[-.04,-.03,.50]
    points=np.array([[x,y,0] for x in [0,.08] for y in [0,.06]])
    K=np.array([[400.,0,320],[0,400.,240],[0,0,1]])
    def fk(q):
        pose=start.copy();pose[:3,3]+=np.asarray(q[:3])/1000
        pose[:3,:3]=Rotation.from_rotvec(np.radians(q[3:])).as_matrix()
        return pose
    def ik(pose,near):return np.r_[(pose[:3,3]-start[:3,3])*1000,Rotation.from_matrix(pose[:3,:3]).as_rotvec()*180/np.pi]
    return build_plan(np.zeros(6),start,target,points,K,(640,480),cfg,ik,fk),fk


def test_small_plan_has_complete_return_paths_and_disjoint_holdouts():
    plan,fk=fixture_plan()
    assert plan['train_count']==18 and plan['validation_count']==4
    train={x['candidate'] for x in plan['visits'] if x['role']=='train'}
    heldout={x['candidate'] for x in plan['visits'] if x['role']=='validation'}
    assert train.isdisjoint(heldout)
    for visit in plan['visits']:
        previous=np.zeros(6)
        for step in visit['outbound']+visit['inbound']:
            q=np.array(step['q_deg'])
            assert np.max(np.abs(q))<=8.00001
            assert np.max(np.abs(q-previous))<=1.00001
            previous=q
        assert np.allclose(previous,0)
    assert plan['rotation_diversity_singular_values_deg'][1]>=8
    assert plan['collision_check'].startswith('not_available')


def test_ik_branch_jump_is_rejected_before_motion():
    with pytest.raises(ValueError,match='excursion'):check_q(np.array([20,0,0,0,0,0]),np.zeros(6),AutoConfig())
    with pytest.raises(ValueError,match='limit'):check_q(np.array([179,0,0,0,0,0]),np.zeros(6),AutoConfig())


def test_large_speed_or_angle_cannot_bypass_low_motion_caps():
    for cfg in [AutoConfig(speed_percent=10),AutoConfig(joint_excursion_deg=90),AutoConfig(segment_deg=4),AutoConfig(rotation_deg=30)]:
        with pytest.raises(ValueError):cfg.validate()


def test_board_near_image_edge_fails_conservative_visibility_check():
    start=np.eye(4);target=np.eye(4);target[:3,3]=[-.39,0,.5]
    K=np.array([[400.,0,320],[0,400.,240],[0,0,1]])
    with pytest.raises(ValueError,match='visibility'):
        frustum_bound(start,start,target,[[0,0,0]],K,(640,480),AutoConfig())


def synthetic_samples(plan):
    handeye=np.eye(4);handeye[:3,:3]=Rotation.from_euler('xyz',[10,20,30],degrees=True).as_matrix();handeye[:3,3]=[.03,-.02,.08]
    board=np.eye(4);board[:3,3]=[.6,.02,.4]
    train=[];heldout=[]
    for visit in plan['visits']:
        base=np.asarray(visit['T_base_tool'])
        target=np.linalg.inv(base@handeye)@board
        sample=dict(T_base_tcp=base.tolist(),T_camera_target=target.tolist())
        (train if visit['role']=='train' else heldout).append(sample)
    return train,heldout,handeye


def test_independent_validation_passes_true_handeye_and_rejects_bad_holdout():
    plan,_=fixture_plan();train,heldout,handeye=synthetic_samples(plan)
    result=validation_metrics(train,heldout,handeye)
    assert result['passed'] and result['independent_holdout']
    heldout[0]['T_camera_target'][0][3]+=.005
    result=validation_metrics(train,heldout,handeye)
    assert not result['passed'] and result['position_max_mm']>4.9


def test_controller_reply_parser_rejects_errors_and_nonfinite_values():
    assert np.allclose(parse_reply(SimpleNamespace(res=0,robot_return='{1,2,3,4,5,6}')),np.arange(1,7))
    for reply in [SimpleNamespace(res=-1,robot_return='{}'),SimpleNamespace(res=0,robot_return='{nan,2,3,4,5,6}')]:
        with pytest.raises(ValueError):parse_reply(reply)
