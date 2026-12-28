"""Exercise preview approval, cancellation, solve and held-out workflow with fake hardware."""
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from anyplug_ui.calibration_geometry import solve
from tasks.ground_pin_insertion.calibration_auto import AutoCalibration
from test_auto_calibration import fixture_plan,synthetic_samples


class FakeClient:
    def __init__(self):self.calls=[]
    def service_is_ready(self):return True
    def call_async(self,request):self.calls.append(request)


class FakeSession:
    def __init__(self,path,plan):
        self.directory=path;path.mkdir(parents=True,exist_ok=True)
        self.command=Lock();self.samples=[];self.result=None;self.min_samples=15
        self.pose=np.asarray(plan['T_base_tool'])
        self.q=np.asarray(plan['initial_q_deg'])
        self.handeye=np.eye(4);self.handeye[:3,:3]=Rotation.from_euler('xyz',[10,20,30],degrees=True).as_matrix()
        self.handeye[:3,3]=[.03,-.02,.08]
        self.target=np.eye(4);self.target[:3,3]=[-.04,-.03,.50]
        self.board=self.pose@self.handeye@self.target
        self.ros=SimpleNamespace(motion_clients={n:FakeClient() for n in ['MovJ','Stop','PositiveKin','GetAngle']},
            motion_types={'Stop':SimpleNamespace(Request=lambda:object())},
            snapshot=lambda **kwargs:dict(q=self.q.copy()))
    def capture(self):
        index=len(self.samples)+1
        image=f'images/{index:03d}.png'
        path=self.directory/image;path.parent.mkdir(exist_ok=True);path.write_bytes(b'fake sample')
        self.samples.append(dict(sample_id=index,T_base_tcp=self.pose.tolist(),
            T_camera_target=(np.linalg.inv(self.pose@self.handeye)@self.board).tolist(),image=image))
        self.result=None
    def save(self):pass
    def calibrate(self):
        if len(self.samples)<self.min_samples:raise ValueError('Not enough training samples')
        self.result=solve(self.samples,'eye-in-hand')
        (self.directory/'handeye_result.json').write_text(json.dumps(self.result))


def prepared(tmp_path):
    plan,fk=fixture_plan()
    session=FakeSession(tmp_path,plan)
    auto=AutoCalibration(session,allow_motion=False)
    auto.plan=plan;auto.state='ready'
    from tasks.ground_pin_insertion.calibration_plan import AutoConfig
    auto.cfg=AutoConfig();auto.directory=tmp_path/'auto';auto.directory.mkdir()
    auto.initial_target=session.target
    auto.board=lambda:session.target.copy()
    def move(q):
        auto.check_cancel()
        session.q=np.asarray(q);session.pose=fk(q)
    auto.move=move
    return auto,session


def test_approval_and_opt_in_are_required_and_plan_id_must_match(tmp_path):
    auto,session=prepared(tmp_path)
    payload=dict(plan_id=auto.plan['plan_id'],reviewed_path=True,workcell_clear=True)
    with pytest.raises(ValueError,match='auto-motion'):auto.execute(payload)
    auto.allow_motion=True
    with pytest.raises(ValueError,match='Plan changed'):auto.execute({**payload,'plan_id':'old'})
    with pytest.raises(ValueError,match='Confirm'):auto.execute({**payload,'workcell_clear':False})
    called=[];auto.launch=lambda operation:called.append(operation)
    auto.execute(payload)
    assert len(called)==1
    assert not session.ros.motion_clients['MovJ'].calls


def test_stop_does_not_stop_unowned_robot_and_cancel_prevents_next_move(tmp_path):
    auto,session=prepared(tmp_path)
    auto.stop()
    assert not session.ros.motion_clients['Stop'].calls
    with pytest.raises(ValueError,match='cancelled'):auto.move(np.zeros(6))
    auto.owns_motion=True;auto.stop()
    assert len(session.ros.motion_clients['Stop'].calls)==1
    auto.stop()
    assert len(session.ros.motion_clients['Stop'].calls)==1


def test_full_workflow_solves_only_training_samples_and_verifies_holdouts(tmp_path):
    auto,session=prepared(tmp_path)
    auto.run_job()
    assert auto.state=='complete',auto.message
    assert len(session.samples)==18 and len(auto.heldout)==4
    assert np.allclose(session.q,auto.plan['initial_q_deg'])
    assert auto.validation['passed'] and auto.validation['independent_holdout']
    result=json.loads((tmp_path/'handeye_result.json').read_text())
    assert result['automatic_validation']['passed']
    saved=json.loads((tmp_path/'auto'/'validation_samples.json').read_text())
    assert saved['used_for_solve'] is False
    assert all(Path(tmp_path/s['image']).is_file() for s in auto.heldout)
    assert not session.ros.motion_clients['MovJ'].calls


def test_aborted_worker_stops_owned_motion_and_does_not_report_success(tmp_path):
    auto,session=prepared(tmp_path)
    auto.owns_motion=True
    def failure():raise ValueError('simulated stale feedback')
    auto.worker(failure)
    assert auto.state=='failed'
    assert len(session.ros.motion_clients['Stop'].calls)==1
    assert not (tmp_path/'handeye_result.json').exists()


def moving_fake(auto,session,monkeypatch,fast=False):
    import tasks.ground_pin_insertion.calibration_auto as module
    clock=[100.];active={'q':None,'start':100.}
    monkeypatch.setattr(module,'monotonic',lambda:clock[0])
    class Cancel:
        stopped=False
        def is_set(self):return self.stopped
        def set(self):self.stopped=True
        def wait(self,dt):clock[0]+=dt
    auto.cancelled=Cancel()
    plan,fk=fixture_plan()
    def snapshot(**kwargs):
        if active['q'] is None:q=np.zeros(6);mode=5
        else:
            fraction=min(1.,(clock[0]-active['start'])/(.001 if fast else 1.))
            q=active['q']*fraction;mode=5 if fraction>=1 else 7
        return dict(q=q,mode=mode,received=clock[0],raw_pose=fk(q))
    session.ros.snapshot=snapshot
    session.ros.motion_types['MovJ']=SimpleNamespace(Request=lambda **kwargs:SimpleNamespace(**kwargs))
    client=session.ros.motion_clients['MovJ']
    def call(request):
        client.calls.append(request)
        active['q']=np.array([getattr(request,n) for n in 'abcdef'])
        active['start']=clock[0]
        return SimpleNamespace(done=lambda:True,result=lambda:SimpleNamespace(res=0))
    client.call_async=call
    return client


def test_actual_move_logic_sends_only_one_small_low_speed_joint_command(tmp_path,monkeypatch):
    auto,session=prepared(tmp_path)
    client=moving_fake(auto,session,monkeypatch)
    AutoCalibration.move(auto,[1,0,0,0,0,0])
    assert len(client.calls)==1
    command=client.calls[0]
    assert command.mode is True
    assert command.param_value==['user=0','tool=0','v=2','a=2','cp=0']
    assert auto.owns_motion


def test_live_speed_violation_stops_owned_move(tmp_path,monkeypatch):
    auto,session=prepared(tmp_path)
    moving_fake(auto,session,monkeypatch,fast=True)
    from dataclasses import replace
    auto.cfg=replace(auto.cfg,max_joint_speed_deg_s=2.)
    auto.worker(lambda:AutoCalibration.move(auto,[1,0,0,0,0,0]))
    assert auto.state=='failed' and 'speed limit exceeded' in auto.message
    assert len(session.ros.motion_clients['Stop'].calls)==1



def test_stop_invalidates_old_confirmation(tmp_path):
    auto,session=prepared(tmp_path)
    auto.allow_motion=True
    old=dict(plan_id=auto.plan['plan_id'],reviewed_path=True,workcell_clear=True)
    auto.stop()
    with pytest.raises(ValueError,match='preview'):auto.execute(old)
    assert not session.ros.motion_clients['MovJ'].calls


def test_unvalidated_automatic_handeye_cannot_be_loaded_for_insertion(tmp_path):
    from tasks.ground_pin_insertion.__main__ import GroundPinNode
    path=tmp_path/'pending.json'
    path.write_text(json.dumps(dict(automatic_validation=dict(passed=False,state='pending'))))
    dummy=SimpleNamespace(vision_idle=lambda:None,controller=None)
    with pytest.raises(ValueError,match='independent validation'):
        GroundPinNode.load_calibration(dummy,path)
