"""Station transition tests with no ROS or hardware calls."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.vision.station_plan import StationPlan
from algorithms.vision.static_socket import static_estimate
from tasks.ground_pin_insertion import static_pose as service


def scene(gap):
    tool = np.eye(4)
    tool[:3,:3] = [[0,0,1],[-1,0,0],[0,-1,0]]
    socket = np.eye(4)
    socket[0,3] = .15+gap*.001
    return tool, socket


def observe(tool, socket, stamp):
    return dict(static_estimate(tool,socket,[0,0,.15],20.), mode="live", static_checked=True,
                T_base_tool0=tool, stamp=stamp, panel_corners_px=[], plane_rms_mm=1.,
                tip_predicted_px=[80,80])


def test_checkpoint_rejects_stale_drift_and_lost_view():
    t,s = scene(40)
    p = StationPlan(20)
    view = SimpleNamespace(margin=lambda d: 60.)
    def step(tool=t, socket=s, stamp=1.):
        return p.step(observe(tool,socket,stamp),t,s,0.,.5,view)
    assert step()==("checkpoint",None)
    with pytest.raises(ValueError,match="更新"):
        step()
    with pytest.raises(ValueError,match="变化"):
        step(tool=t+np.eye(4,k=3)*.0008,stamp=2.)
    moved = s.copy()
    moved[1,3]+=.004
    with pytest.raises(ValueError,match="孔位"):
        step(socket=moved,stamp=2.)
    view.margin=lambda d: 19 if np.linalg.norm(d)>0 else 30
    with pytest.raises(ValueError,match="视野"):
        step(stamp=2.)


@pytest.mark.parametrize("gap,single,count",[(80,False,12),(45,True,1),(40,True,1),(35,True,1),(20,False,0)])
def test_mock_driver_staged(tmp_path, monkeypatch, gap, single, count):
    t,s = scene(gap)
    state = SimpleNamespace(tool=t, tick=0)
    legs = []
    def acquire():
        state.tick+=1
        return (np.zeros((480,640,3)),None,state.tool,None,None),dict(stamp=state.tick)
    def move(tool,goal,stamp):
        assert stamp == state.tick
        assert np.linalg.norm(goal[:3,3]-tool[:3,3]) <= .005001
        legs.append(stamp)
        state.tool=goal
    monkeypatch.setattr(service,"PanelView",lambda *a:SimpleNamespace(margin=lambda d:50))
    monkeypatch.setattr(service,"report",lambda sample,meta,*a:observe(sample[2],s,meta["stamp"]))
    driver = SimpleNamespace(feedback=lambda idle:(state.tool,5),move_once=move)
    out = tmp_path/"mock"
    service.execute_static(acquire,driver,{},dict(transform=np.eye(4),size=[640,480],accepted=True),
                           .5,20.,out,wide=True,one_step=single)
    events = [json.loads(x) for x in (out/"motion.jsonl").read_text().splitlines()]
    assert len(legs)==count
    assert sum(e["event"]=="near_checkpoint" for e in events)==1
    if not single:
        assert events[-1]["event"]=="coarse_hold"
        assert observe(state.tool,s,0)["gap_mm"]==pytest.approx(20)
    if gap==80:
        assert legs[8]-legs[7]==2


def test_reject_outside_valid_target():
    for gap in (14.9,100.1,np.nan):
        with pytest.raises(ValueError):
            StationPlan(gap)
