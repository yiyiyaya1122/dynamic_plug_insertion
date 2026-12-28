"""Opt-in, operator-confirmed automatic PULSA 7 hand-eye sampling."""
from dataclasses import asdict
import json
from pathlib import Path
from threading import Event, Lock, RLock, Thread
from time import monotonic

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from action_msgs.msg import GoalStatus, GoalStatusArray
from rclpy.qos import DurabilityPolicy, QoSProfile

from anyplug_ui.calibration_ros import CalibrationROS, PULSA
from anyplug_ui.calibration_geometry import dobot_pose
from anyplug_ui.calibration_server import save_json
from .calibration_plan import AutoConfig, build_plan, check_q, parse_reply, pose_error, validation_metrics

PREFIX='/dobot_bringup_ros2/srv/'


class AutoCalibrationROS(CalibrationROS):
    def __init__(self,*args):
        self.motion_lock=RLock()
        self.joint_feedback=None
        self.actions={}
        super().__init__(*args)
        self.motion_clients={}
        self.motion_types={}
        if self.arm_model==PULSA:
            from anyplug_interfaces.srv import GetAngle, InverseKin, PositiveKin, MovJ, Stop
            for name,kind in [('GetAngle',GetAngle),('InverseKin',InverseKin),('PositiveKin',PositiveKin),('MovJ',MovJ),('Stop',Stop)]:
                self.motion_types[name]=kind
                self.motion_clients[name]=self.create_client(kind,PREFIX+name)
            for topic in ['/task_action_server/_action/status','/anyplug/waypoint_task/_action/status']:
                self.create_subscription(GoalStatusArray,topic,lambda msg,name=topic:self.actions.update({name:any(
                    item.status in (GoalStatus.STATUS_ACCEPTED,GoalStatus.STATUS_EXECUTING,GoalStatus.STATUS_CANCELING)
                    for item in msg.status_list)}),QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def _pulsa(self,msg):
        super()._pulsa(msg)
        try:
            packet=json.loads(msg.data);q=np.asarray(packet['q_actual'],float)
            if q.shape!=(6,) or not np.isfinite(q).all():return
            tick=int(packet['controller_timer']);mode=int(packet['robot_mode'])
            raw=dobot_pose([*(float(x)/1000 for x in packet['tool_vector_actual'][:3]),*packet['tool_vector_actual'][3:]])
            with self.motion_lock:
                if self.joint_feedback is not None and tick==self.joint_feedback['tick']:return
                self.joint_feedback=dict(q=q,mode=mode,tick=tick,received=monotonic(),raw_pose=raw,
                    user=packet.get('userCoordinate'),tool=packet.get('toolCoordinate'))
        except (ValueError,TypeError,KeyError):return

    def snapshot(self,idle=False):
        with self.motion_lock:
            value=self.joint_feedback
            if value is None or monotonic()-value['received']>.25:raise ValueError('Fresh q_actual feedback is required (250 ms)')
            result={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in value.items()}
        if result['mode'] not in ((5,) if idle else (5,7)):raise ValueError(f"Robot is not enabled/idle or executing: mode {result['mode']}")
        if result['user'] not in (0,None) or result['tool'] not in (0,None):raise ValueError('User/Tool IDs must be zero')
        if any(self.actions.values()):raise ValueError('Another task is active; stop it first')
        return result

    def rpc(self,name,request,cancel=None,timeout=2.):
        client=self.motion_clients[name]
        if not client.service_is_ready():raise ValueError(f'{PREFIX+name} is unavailable')
        future=client.call_async(request);done=Event();future.add_done_callback(lambda _:done.set())
        until=monotonic()+timeout
        while not done.wait(.025):
            if cancel is not None:cancel()
            if monotonic()>until:
                client.remove_pending_request(future)
                raise ValueError(f'{name} response timed out')
        reply=future.result()
        if reply.res != 0:raise ValueError(f'{name} rejected with {reply.res}')
        return reply

    def angles(self,cancel):
        return parse_reply(self.rpc('GetAngle',self.motion_types['GetAngle'].Request(),cancel))

    def forward(self,q,cancel):
        kind=self.motion_types['PositiveKin']
        reply=self.rpc('PositiveKin',kind.Request(**{f'j{i+1}':float(x) for i,x in enumerate(q)},user='0',tool='0'),cancel)
        values=parse_reply(reply)
        return dobot_pose([*(values[:3]/1000),*values[3:]])

    def inverse(self,pose,near,cancel):
        xyz=pose[:3,3]*1000;rpy=Rotation.from_matrix(pose[:3,:3]).as_euler('xyz',degrees=True)
        kind=self.motion_types['InverseKin']
        request=kind.Request(x=float(xyz[0]),y=float(xyz[1]),z=float(xyz[2]),
            rx=float(rpy[0]),ry=float(rpy[1]),rz=float(rpy[2]),use_joint_near='1',
            joint_near='{'+','.join(f'{x:.6f}' for x in near)+'}',user='0',tool='0')
        return parse_reply(self.rpc('InverseKin',request,cancel))


class AutoCalibration:
    def __init__(self,session,allow_motion=False):
        self.session=session;self.ros=session.ros;self.allow_motion=allow_motion
        self.state='idle';self.message='手动摆好初始观察位，再生成预览。'
        self.plan=None;self.thread=None;self.cancelled=Event();self.gate=RLock();self.send_lock=RLock()
        self.owns_motion=False;self.progress=0;self.heldout=[];self.validation=None;self.directory=None
        self.cfg=None;self.configured=False

    @property
    def busy(self):return self.thread is not None and self.thread.is_alive()

    def status(self):
        return dict(state=self.state,message=self.message,busy=self.busy,motion_allowed=self.allow_motion,
            progress=self.progress,plan=self.plan,validation=self.validation,
            directory='' if self.directory is None else str(self.directory))

    def check_cancel(self):
        if self.cancelled.is_set():raise ValueError('Operator cancelled automatic calibration')

    def event(self,kind,**values):
        if self.directory is not None:
            with (self.directory/'events.jsonl').open('a') as log:
                log.write(json.dumps(dict(time_monotonic_s=monotonic(),kind=kind,**values),allow_nan=False)+'\n')

    def launch(self,operation):
        with self.gate:
            if self.busy:raise ValueError('Automatic calibration is already active')
            self.cancelled.clear()
            self.thread=Thread(target=self.worker,args=(operation,),daemon=True)
            self.thread.start()

    def worker(self,operation):
        if not self.session.command.acquire(blocking=False):
            self.message='Another calibration action is running';self.state='failed';return
        try:
            operation()
        except Exception as error:
            self.state='aborted' if self.cancelled.is_set() else 'failed';self.message=str(error)
            self.stop_motion()
            self.event('failure',message=self.message)
            if self.directory is not None:
                save_json(self.directory/'auto_summary.json',dict(state=self.state,message=self.message,
                    progress=self.progress,validation=self.validation,plan_id=None if self.plan is None else self.plan['plan_id']))
        finally:self.session.command.release()

    def generate(self,payload):
        if payload.get('mount_bound_confirmed') is not True:raise ValueError('Confirm the camera-to-Tool-0 distance upper bound')
        if self.session.samples:raise ValueError('Use a new empty session for an automatic run; existing manual samples are preserved')
        settings=payload.get('config',{})
        if not isinstance(settings,dict):raise ValueError('config must be an object')
        cfg=AutoConfig(**settings);cfg.validate()
        if cfg.train_points<self.session.min_samples:raise ValueError('Training point count must meet the session minimum')
        self.launch(lambda:self.plan_job(cfg))
        return '正在读取初始位并生成预览，不会运动。'

    def plan_job(self,cfg):
        self.state='planning';self.message='检测标定板并请求控制器逆解/正解…';self.plan=None;self.cfg=cfg
        self.directory=self.session.directory/'auto';self.directory.mkdir(parents=True,exist_ok=True)
        if self.ros.arm_model!=PULSA:raise ValueError('Automatic mode currently supports PULSA 7 only')
        if not self.ros.rectified:raise ValueError('Automatic field-of-view check requires rectified RGB')
        initial=self.ros.snapshot(idle=True)
        angles=self.ros.angles(self.check_cancel)
        if np.max(np.abs(angles-initial['q']))>.15:raise ValueError('GetAngle and q_actual disagree; no plan generated')
        start=self.ros.robot().matrix
        frame,msg,K,D=self.session._frame()
        target,_,rms=self.session._detect(frame,K,D)
        if rms>.5:raise ValueError('Initial board reprojection RMS exceeds 0.5 px')
        if np.any(np.abs(D)>1e-8):raise ValueError('Rectified calibration must use zero distortion')
        fk=self.ros.forward(initial['q'],self.check_cancel)
        raw_shift,raw_angle=pose_error(initial['raw_pose'],start)
        if raw_shift>.002 or raw_angle>.5:raise ValueError('Raw feed is not consistent with User 0 / Tool 0; automatic motion is blocked')
        shift,angle=pose_error(fk,start)
        if shift>.002 or angle>.5:raise ValueError('Controller FK and User 0 / Tool 0 feedback disagree')
        self.plan=build_plan(initial['q'],start,target,self.session.grid.object_points(),K,[msg.width,msg.height],cfg,
            lambda pose,near:self.ros.inverse(pose,near,self.check_cancel),lambda q:self.ros.forward(q,self.check_cancel),
            self.check_cancel)
        final=self.ros.snapshot(idle=True)
        if np.max(np.abs(final['q']-initial['q']))>.2:raise ValueError('Arm moved while planning; regenerate from the new initial position')
        # Bind the actual initial board and camera configuration to the approved plan.
        self.initial_target=target;self.initial_K=K;self.initial_frame=msg.header.frame_id
        self.initial_size=(msg.width,msg.height)
        self.plan.update(initial_camera_target=target.tolist(),camera_frame=msg.header.frame_id,
            initial_board_reprojection_rms_px=rms,grid=dict(cols=self.session.grid.cols,rows=self.session.grid.rows,
            spacing_m=self.session.grid.spacing_m,asymmetric=self.session.grid.asymmetric))
        # Include every displayed/input constraint in the approval token.
        import hashlib
        self.plan['plan_id']=hashlib.sha256(json.dumps(self.plan,sort_keys=True,allow_nan=False).encode()).hexdigest()
        save_json(self.directory/'plan.json',self.plan)
        with self.gate:
            self.check_cancel()
            self.state='ready';self.message='预览已生成。核对完整路径、低速和局部范围后确认执行。'
        self.event('plan_ready',plan_id=self.plan['plan_id'])

    def execute(self,payload):
        with self.gate:
            return self.execute_locked(payload)

    def execute_locked(self,payload):
        if not self.allow_motion:raise ValueError('Restart with --auto-motion to allow confirmed automatic motion')
        if self.state!='ready' or self.plan is None:raise ValueError('Generate and preview a valid plan first')
        if payload.get('plan_id')!=self.plan['plan_id']:raise ValueError('Plan changed; review the new preview')
        if payload.get('reviewed_path') is not True or payload.get('workcell_clear') is not True:
            raise ValueError('Confirm the displayed trajectory and the full-arm/workcell clearance')
        if self.session.samples:raise ValueError('Session changed since planning; regenerate in an empty session')
        self.launch(self.run_job)
        return '已确认，开始低速逐点采样。'

    def stop_motion(self):
        with self.send_lock:
            if not self.owns_motion:return
            self.owns_motion=False
            client=self.ros.motion_clients.get('Stop')
            if client is not None and client.service_is_ready():
                client.call_async(self.ros.motion_types['Stop'].Request())
            else:self.ros.get_logger().error('Stop service unavailable; stop the robot controller')

    def stop(self):
        with self.gate, self.send_lock:
            self.cancelled.set();self.stop_motion()
            if self.busy or self.state=='ready':
                self.state='aborted';self.message='已取消，需要重新生成预览后才能执行。'
        return '已取消自动流程，已对本流程拥有的运动发出 Stop。'

    def board(self):
        frame,msg,K,D=self.session._frame()
        if msg.header.frame_id!=self.initial_frame or (msg.width,msg.height)!=self.initial_size or not np.allclose(K,self.initial_K,atol=.02,rtol=0):
            raise ValueError('Camera configuration changed; regenerate and recalibrate')
        target,_,rms=self.session._detect(frame,K,D)
        if rms>.5:raise ValueError('Board RMS exceeds 0.5 px')
        return target

    def move(self,q_target):
        self.check_cancel();before=self.ros.snapshot(idle=True)
        q_target=np.asarray(q_target,float)
        origin=np.asarray(self.plan['initial_q_deg'])
        check_q(q_target,origin,self.cfg)
        if np.max(np.abs(before['q']-q_target))>self.cfg.segment_deg+.25:
            raise ValueError('Requested segment exceeds approved small joint step')
        self.board()  # No next segment unless the board is still visible.
        if np.max(np.abs(before['q']-q_target))<.04:return
        kind=self.ros.motion_types['MovJ']
        request=kind.Request(mode=True,**{name:float(x) for name,x in zip('abcdef',q_target)},
            param_value=['user=0','tool=0',f'v={self.cfg.speed_percent}',f'a={self.cfg.acceleration_percent}','cp=0'])
        # Cancellation and send are serialized so Stop cannot be followed by a late MovJ.
        with self.send_lock:
            self.check_cancel();self.owns_motion=True
            client=self.ros.motion_clients['MovJ']
            if not client.service_is_ready():raise ValueError('MovJ unavailable')
            future=client.call_async(request)
        self.event('move_sent',q_deg=q_target.tolist(),speed_percent=self.cfg.speed_percent)
        begin=monotonic();last_speed=before;settled=None;last_board=monotonic()
        while True:
            self.check_cancel();current=self.ros.snapshot()
            check_q(current['q'],origin,self.cfg)
            lower=np.minimum(before['q'],q_target)-.25
            upper=np.maximum(before['q'],q_target)+.25
            if np.any(current['q']<lower) or np.any(current['q']>upper):
                raise ValueError('Live joint feedback left the approved segment corridor')
            if np.linalg.norm(current['raw_pose'][:3,3]-np.asarray(self.plan['T_base_tool'])[:3,3])*1000>self.cfg.workspace_radius_mm+3:
                raise ValueError('Live TCP left the planned local workspace')
            if current['received']-last_speed['received']>=.12:
                dt=current['received']-last_speed['received']
                joint_speed=np.max(np.abs(current['q']-last_speed['q']))/dt
                tcp_speed=np.linalg.norm(current['raw_pose'][:3,3]-last_speed['raw_pose'][:3,3])*1000/dt
                if joint_speed>self.cfg.max_joint_speed_deg_s or tcp_speed>self.cfg.max_tcp_speed_mm_s:
                    raise ValueError(f'Measured speed limit exceeded: {joint_speed:.2f} deg/s, {tcp_speed:.2f} mm/s')
                last_speed=current
            if future.done():
                result=future.result()
                if result.res!=0:raise ValueError(f'MovJ rejected: {result.res}')
            elif monotonic()-begin>2:raise ValueError('MovJ acknowledgement timed out')
            if monotonic()-last_board>.35:
                self.board();last_board=monotonic()
            arrived=current['mode']==5 and np.max(np.abs(current['q']-q_target))<.12
            if arrived and future.done():
                settled=monotonic() if settled is None else settled
                if monotonic()-settled>.4:break
            else:settled=None
            if monotonic()-begin>15:raise ValueError('Joint segment did not settle within 15 seconds')
            self.cancelled.wait(.025)

    def capture(self,validation=False):
        self.check_cancel();self.ros.snapshot(idle=True);self.board()
        saved_result=self.session.result
        self.session.capture()
        if validation:
            sample=self.session.samples.pop()
            old=self.session.directory/sample['image']
            relative=Path('auto')/'validation_images'/f'{len(self.heldout)+1:03d}.png'
            destination=self.session.directory/relative;destination.parent.mkdir(parents=True,exist_ok=True)
            old.replace(destination);sample['image']=str(relative);sample['sample_id']=len(self.heldout)+1
            self.heldout.append(sample)
            self.session.result=saved_result;self.session.save()
            save_json(self.directory/'validation_samples.json',dict(samples=self.heldout,used_for_solve=False))
        self.event('capture',role='validation' if validation else 'train',training_count=len(self.session.samples),validation_count=len(self.heldout))

    def run_job(self):
        self.state='running';self.progress=0;self.validation=None;self.heldout=[]
        self.session.result=None
        # Check required services before the first movement.
        for name in ['MovJ','Stop','PositiveKin','GetAngle']:
            if not self.ros.motion_clients[name].service_is_ready():raise ValueError(f'{name} service unavailable')
        origin=np.asarray(self.plan['initial_q_deg'])
        current=self.ros.snapshot(idle=True)
        if np.max(np.abs(current['q']-origin))>.2:raise ValueError('Arm is no longer at the previewed initial pose')
        target=self.board();delta,angle=pose_error(target,self.initial_target)
        if delta>.003 or angle>1:raise ValueError('Board/camera moved since preview; regenerate the plan')
        for visit in self.plan['visits']:
            if visit['role']=='validation' and self.session.result is None:
                self.state='solving';self.message='训练样本已采集，正在求解；随后执行独立验证位。'
                self.session.calibrate()
                self.session.result['automatic_validation']=dict(passed=False,state='pending')
                save_json(self.session.directory/'handeye_result.json',self.session.result)
                self.check_cancel();self.state='validating'
            self.message=f"{visit['role']} {self.progress+1}/{len(self.plan['visits'])}"
            for segment in visit['outbound']:self.move(segment['q_deg'])
            # Missing/low-quality captures are logged; never count a failed sample.
            try:self.capture(validation=visit['role']=='validation')
            except (ValueError,cv2.error) as error:self.event('capture_rejected',role=visit['role'],reason=str(error))
            for segment in visit['inbound']:self.move(segment['q_deg'])
            self.progress+=1
        self.check_cancel()
        if self.session.result is None:self.session.calibrate()
        method=self.session.result['recommended_method']
        handeye=np.asarray(self.session.result['methods'][method]['T_tcp_camera'])
        self.validation=validation_metrics(self.session.samples,self.heldout,handeye,
            self.cfg.validation_position_mm,self.cfg.validation_rotation_deg)
        self.session.result['automatic_validation']=self.validation
        save_json(self.session.directory/'handeye_result.json',self.session.result)
        save_json(self.directory/'validation.json',self.validation)
        save_json(self.directory/'auto_summary.json',dict(state='complete' if self.validation['passed'] else 'validation_failed',
            validation=self.validation,handeye_path=str(self.session.directory/'handeye_result.json'),plan_id=self.plan['plan_id']))
        with self.send_lock:self.owns_motion=False
        self.state='complete' if self.validation['passed'] else 'validation_failed'
        self.message='采样、求解与独立验证完成，已回到初始观察位。' if self.validation['passed'] else '已回初始位，但独立验证未通过；不要用于跟随/插入。'

    def shutdown(self):
        self.stop()
        if self.thread is not None:self.thread.join(timeout=5)
