"""Live geometry, motion gating, and static localization regressions."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from algorithms.vision.static_socket import static_estimate, static_window
from tasks.ground_pin_insertion.static_pose import load_reference, replay, report


def test_tilted_socket_and_rotated_tool():
    tool = np.eye(4)
    tool[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    tool[:3, 3] = [.5, .02, .4]
    socket = np.eye(4)
    socket[:3, :3] = Rotation.from_euler("z", 10, degrees=True).as_matrix()
    offset = np.array([0, -.01, .15])
    tip = np.array([.65, .01, .4])
    socket[:3, 3] = tip + socket[:3, :3] @ [.04, -.003, .004]
    result = static_estimate(tool, socket, offset, 20)
    assert result["gap_mm"] == pytest.approx(40)
    assert result["lateral_norm_mm"] == pytest.approx(5)
    np.testing.assert_allclose(result["tip_base_mm"], tip*1000)
    goal = result["T_base_tool0_goal"]
    np.testing.assert_allclose(goal[:3, :3], tool[:3, :3])
    np.testing.assert_allclose(goal[:3, :3] @ offset + goal[:3, 3],
                               socket[:3, 3] - .02*socket[:3, 0])


@pytest.mark.parametrize("gap", [-1, 0, 14.99, 101, np.nan])
def test_invalid_standoff(gap):
    with pytest.raises(ValueError):
        static_estimate(np.eye(4), np.eye(4), [0, 0, .15], gap)


def test_wrong_normal_and_invalid_offset():
    with pytest.raises(ValueError):
        static_estimate(np.eye(4), np.diag([-1, -1, 1, 1]), [0, 0, .15])
    with pytest.raises(ValueError):
        static_estimate(np.eye(4), np.eye(4), [0, 0, 150])


def window():
    return [(i*.04, np.eye(4), SimpleNamespace(T_base_socket=np.eye(4), plane_rms_m=.001))
            for i in range(10)]


def test_median_frame():
    samples = window()
    samples[0][2].T_base_socket[1, 3] = .002
    idx, stats = static_window(samples)
    assert idx != 0
    assert stats["hole_span_mm"] == pytest.approx(2)


@pytest.mark.parametrize("fault", ["timestamp", "arm", "socket", "depth", "rotation"])
def test_unstable_window(fault):
    samples = window()
    stamp, tool, pose = samples[-1]
    if fault == "timestamp":
        samples[-1] = (samples[-2][0], tool, pose)
    if fault == "arm":
        tool[0, 3] += .001
    if fault == "socket":
        pose.T_base_socket[1, 3] += .004
    if fault == "depth":
        pose.plane_rms_m = .003
    if fault == "rotation":
        pose.T_base_socket[:3, :3] = Rotation.from_euler("y", 4, degrees=True).as_matrix()
    with pytest.raises(ValueError):
        static_window(samples)


def test_real_capture_when_present(tmp_path):
    results = Path(__file__).resolve().parents[1]/"results"
    reference = results/"ground_pin_reference/20261226-163203-562914/reference.json"
    capture = results/"ground_hole/20261226-165336-346982/pose.json"
    if not reference.exists() or not capture.exists():
        pytest.skip("local cam0 capture unavailable")
    ref, geo, residual = load_reference(reference)
    sample, meta = replay(capture, ref, geo)
    directory = tmp_path/"result"
    report(sample, meta, geo, residual, 15, directory)
    result = json.loads((directory/"pose.json").read_text())
    assert result["execute"] is False and result["static_checked"] is False
    assert (directory/"overlay.png").is_file()
    np.testing.assert_allclose(result["hole_base_mm"], [681.287, -39.544, 541.945], atol=.01)
    np.testing.assert_allclose(result["delta_base_mm"], [1.46, 3.685, -4.507], atol=.01)
    assert result["reference_error_px"] > 12
    with pytest.raises(ValueError):
        replay(capture, dict(ref, handeye_sha256="wrong"), geo)


def fixed_sample(gap=32, y=0, z=0, standoff=15):
    tool = np.eye(4)
    tool[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    socket = np.eye(4)
    socket[:3, 3] = [.15+gap*.001, y*.001, z*.001]
    return dict(static_estimate(tool, socket, [0, 0, .15], standoff), T_base_tool0=tool,
                static_checked=True, mode="live")


def step(data, *, travelled=0., residual=1., wide=False, view=None):
    from algorithms.vision.static_socket import coarse_step
    return coarse_step(data, data["T_base_tool0"], data["T_base_socket"],
                       travelled, residual, wide=wide, view=view)


def test_lateral_then_approach_then_hold():
    phase, cmd = step(fixed_sample(y=8,z=6))
    assert phase=="lateral"
    np.testing.assert_allclose(cmd[:3,3],[0,.004,.003],atol=1e-8)
    phase, cmd = step(fixed_sample(y=.3))
    assert phase=="approach"
    np.testing.assert_allclose(cmd[:3,3],[.005,0,0],atol=1e-8)
    assert step(fixed_sample(gap=15.4)) == ("hold",None)


def test_far_requires_separate_envelope_and_fresh_tcp():
    sample = fixed_sample(285,84,-59,50)
    clear = SimpleNamespace(margin=lambda d: 60.)
    for kwargs in [{}, dict(wide=True), dict(wide=True,residual=13.07,view=clear),
                   dict(wide=True,travelled=459,view=clear)]:
        with pytest.raises(ValueError):
            step(sample,**kwargs)
    phase, cmd = step(sample,wide=True,view=clear)
    assert phase=="xyz_fov"
    assert cmd[0,3]>0 and cmd[1,3]>0 and cmd[2,3]<0
    assert np.linalg.norm(cmd[:3,3]) == pytest.approx(.005)
    phase, cmd = step(fixed_sample(285,0,0,50),wide=True,view=clear)
    assert phase=="xyz_fov"
    np.testing.assert_allclose(cmd[:3,3],[.005,0,0])
    with pytest.raises(ValueError):
        step(fixed_sample(285,0,0,15),wide=True,view=clear)


def test_view_envelope():
    from algorithms.vision.panel_view import PanelView, check_panel
    size = (640,480)
    corners = np.array([[30,80],[250,80],[250,240],[30,240]])
    with pytest.raises(ValueError):
        check_panel(corners-[11,0],size)
    with pytest.raises(ValueError):
        check_panel(np.zeros((4,2)),size)
    s = fixed_sample(80,4,-40,40)
    v = PanelView(s["T_base_tool0"],s["T_base_socket"],np.eye(4),
                  [[400,0,320],[0,400,240],[0,0,1]],np.zeros(5),size,corners)
    assert v.margin(np.zeros(3)) == pytest.approx(30)
    assert v.margin([0,-10,0]) < 20
    blocked = SimpleNamespace(margin=lambda d: 19.)
    with pytest.raises(ValueError,match="视野"):
        step(s,wide=True,view=blocked)
    shrink = SimpleNamespace(margin=lambda d: 21. if np.linalg.norm(d)<3 else 19.)
    _, cmd = step(s,wide=True,view=shrink)
    assert np.linalg.norm(cmd[:3,3]) == pytest.approx(.0025)


def test_xyz_preserves_near_gate_and_hold():
    clear = SimpleNamespace(margin=lambda d: 80.)
    _, cmd = step(fixed_sample(72,40,0,40),wide=True,view=clear)
    assert 0 < cmd[0,3] <= .001
    assert step(fixed_sample(40,0,0,40),wide=True,view=clear)==("hold",None)


@pytest.mark.parametrize("bad", [dict(mode="replay"),dict(static_checked=False),dict(gap_mm=5),
                                dict(gap_mm=np.nan),dict(gap_mm=160)])
def test_stop_conditions(bad):
    with pytest.raises(ValueError):
        step(dict(fixed_sample(),**bad))


def test_changed_socket_or_path_guard():
    from algorithms.vision.static_socket import coarse_step, check_path
    data = fixed_sample()
    start = data["T_base_tool0"]
    socket = data["T_base_socket"].copy()
    socket[1,3]+=.005
    with pytest.raises(ValueError):
        coarse_step(data,start,socket,0,1)
    _,goal=step(data)
    check_path(start,goal,goal)
    off = goal.copy()
    off[2,3]+=.002
    with pytest.raises(ValueError):
        check_path(start,goal,off)


def test_controller_rejection_triggers_stop(monkeypatch):
    from tasks.ground_pin_insertion.static_motion import StaticMotion
    from types import ModuleType
    import sys
    module = ModuleType("tasks.socket_tracking.dobot_feedback")
    module.pose_difference=lambda a,b:(0.,0.)
    monkeypatch.setitem(sys.modules,module.__name__,module)
    driver = StaticMotion.__new__(StaticMotion)
    data = fixed_sample()
    start = data["T_base_tool0"]
    _,goal=step(data)
    driver.feedback=lambda idle:(start,5)
    driver.arm=SimpleNamespace(now=lambda:10.)
    driver.request=lambda goal:goal
    driver.spin=lambda:None
    stopped=[]
    driver.halt=lambda:stopped.append(True)
    driver.move=SimpleNamespace(call_async=lambda req:SimpleNamespace(
        done=lambda:True,result=lambda:SimpleNamespace(res=-3)))
    with pytest.raises(ValueError,match="-3"):
        driver.move_once(start,goal,9.9)
    assert stopped==[True]


def test_face_selection_with_machine_background():
    from algorithms.vision.static_face import select_face
    import cv2
    image=np.zeros((480,640,3),np.uint8)
    cv2.rectangle(image,(140,40),(254,142),(210,)*3,-1)
    cv2.rectangle(image,(0,260),(540,450),(200,)*3,-1)
    for x,y in [(192,71),(208,72),(204,103)]:
        cv2.rectangle(image,(x,y),(x+2,y+7),(15,)*3,-1)
    detection,mask=select_face(image)
    assert mask[350,100]==0
    np.testing.assert_allclose(detection.hole_px,[205,106.5],atol=1.5)
    image[:,300:560]=image[:,:260]
    with pytest.raises(ValueError):
        select_face(image)


def test_coarse_run_remeasures_after_first_leg(tmp_path, monkeypatch):
    from tasks.ground_pin_insertion import static_pose as service
    moves = []
    first, second = fixed_sample(y=10), fixed_sample(y=5)
    second["T_base_tool0"][1,3] += .005
    second["T_base_socket"][1,3] += .005
    values = iter([first,second])
    def measure(*args):
        return dict(next(values), plane_rms_mm=1., tip_predicted_px=[80,80])
    monkeypatch.setattr(service, "report", measure)
    driver = SimpleNamespace(feedback=lambda idle:(np.eye(4),5),
                             move_once=lambda t,g,stamp:moves.append(g))
    service.execute_static(lambda:((np.zeros((480,640,3)),),dict(stamp=10)),
        driver, {}, dict(accepted=True), 1., 15., tmp_path/"one", one_step=True)
    assert len(moves)==1
    assert "single_step_checked" in (tmp_path/"one"/"motion.jsonl").read_text()


def test_refuse_motion_after_sight_loss(tmp_path, monkeypatch):
    from tasks.ground_pin_insertion import static_pose as service
    frames=iter([True,False])
    def capture():
        if not next(frames):
            raise ValueError("lost")
        return (np.zeros((480,640,3)),),dict(stamp=10)
    calls=[]
    driver=SimpleNamespace(move_once=lambda *a:calls.append(a))
    monkeypatch.setattr(service, "report", lambda *a: dict(fixed_sample(y=10),
                        plane_rms_mm=1.,tip_predicted_px=[80,80]))
    with pytest.raises(ValueError,match="lost"):
        service.execute_static(capture,driver,{},dict(accepted=True),1.,15.,tmp_path/"fail")
    assert len(calls)==1


def test_replay_never_starts_arm(monkeypatch):
    from tasks.ground_pin_insertion import static_pose
    import sys
    monkeypatch.setattr(sys,"argv",["s1","--replay","data","--execute"])
    monkeypatch.setattr(static_pose,"live",lambda *a,**kw:pytest.fail("replay started hardware"))
    with pytest.raises(SystemExit) as exc:
        static_pose.main()
    assert exc.value.code==2
