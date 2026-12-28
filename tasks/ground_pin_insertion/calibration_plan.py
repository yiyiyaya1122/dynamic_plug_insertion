"""Bounded calibration plans using the controller's kinematics, never simulation FK."""
from dataclasses import asdict, dataclass
import hashlib
import json
from itertools import combinations, product

import numpy as np
from scipy.spatial.transform import Rotation


LIMITS_DEG = np.array([[-180,180],[-165,165],[-160,160],[-200,200],[-360,360],[-360,360]],float)


@dataclass(frozen=True)
class AutoConfig:
    rotation_deg: float = 4.
    translation_mm: float = 8.
    joint_excursion_deg: float = 8.
    segment_deg: float = 1.
    workspace_radius_mm: float = 25.
    camera_lever_bound_mm: float = 250.
    speed_percent: int = 2
    acceleration_percent: int = 2
    max_joint_speed_deg_s: float = 8.
    max_tcp_speed_mm_s: float = 25.
    validation_points: int = 4
    train_points: int = 18
    validation_position_mm: float = 2.
    validation_rotation_deg: float = 1.

    def validate(self):
        for name,value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        caps=dict(rotation_deg=6,translation_mm=15,joint_excursion_deg=12,
            segment_deg=1,workspace_radius_mm=35,speed_percent=3,
            acceleration_percent=3,max_joint_speed_deg_s=10,max_tcp_speed_mm_s=30,
            camera_lever_bound_mm=1000,validation_points=8,train_points=40)
        for name,cap in caps.items():
            if getattr(self,name)>cap: raise ValueError(f'{name} exceeds low-motion cap {cap}')
        for name in ('speed_percent','acceleration_percent','train_points','validation_points'):
            if int(getattr(self,name)) != getattr(self,name): raise ValueError(f'{name} must be an integer')
        if self.validation_points<3 or self.train_points<15:
            raise ValueError('At least 15 training and 3 independent validation poses are required')


def vector6(values):
    value=np.asarray(values,float)
    if value.shape!=(6,) or not np.isfinite(value).all(): raise ValueError('Expected six finite joint angles in degrees')
    return value


def parse_reply(reply):
    if reply.res != 0: raise ValueError(f'Controller rejected request: {reply.res}')
    text=reply.robot_return.strip()
    if not text.startswith('{') or not text.endswith('}'): raise ValueError('Unexpected controller response')
    return vector6([float(x) for x in text[1:-1].split(',')])


def pose_error(a,b):
    return float(np.linalg.norm(a[:3,3]-b[:3,3])),float(np.degrees(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()))


def candidate_poses(start,cfg):
    yield start.copy()
    # Rotations about multiple tool axes provide hand-eye excitation without large travel.
    rotations=[]
    for axis in range(3):
        for sign in (-1,1):
            r=np.zeros(3); r[axis]=sign*cfg.rotation_deg; rotations.append(r)
    for a,b in combinations(range(3),2):
        for sa,sb in product((-1,1),repeat=2):
            r=np.zeros(3);r[a]=sa*cfg.rotation_deg/np.sqrt(2);r[b]=sb*cfg.rotation_deg/np.sqrt(2);rotations.append(r)
    for scale in (1.,.75):
        for r in rotations:
            pose=start.copy();pose[:3,:3]=start[:3,:3]@Rotation.from_rotvec(np.radians(r*scale)).as_matrix();yield pose
    for scale in (1.,.5):
        for axis in range(3):
            for sign in (-1,1):
                pose=start.copy();pose[axis,3]+=sign*scale*cfg.translation_mm/1000;yield pose


def check_q(q,origin,cfg):
    q=vector6(q)
    if np.any(q<LIMITS_DEG[:,0]+2) or np.any(q>LIMITS_DEG[:,1]-2):
        raise ValueError('Joint limit margin below 2 degrees')
    if np.max(np.abs(q-origin))>cfg.joint_excursion_deg+1e-6:
        raise ValueError('IK branch/joint excursion exceeds initial-pose bound')


def frustum_bound(start,pose,camera_target,points,K,image_size,cfg):
    # No hand-eye guess is used to solve calibration. This conservative image bound
    # covers any camera mounting rotation and a user-confirmed lever-arm upper bound.
    shift,angle=pose_error(start,pose)
    camera_points=np.asarray(points)@camera_target[:3,:3].T+camera_target[:3,3]
    margin=14.
    w,h=image_size
    for point in camera_points:
        radius=shift+2*np.sin(np.radians(angle)/2)*(np.linalg.norm(point)+cfg.camera_lever_bound_mm/1000)
        if point[2]-radius < .06: raise ValueError('Predicted observation is too close')
        for axis,limit in ((0,w),(1,h)):
            candidates=[K[axis,axis]*(point[axis]+s*radius)/(point[2]+t*radius)+K[axis,2]
                        for s,t in product((-1,1),repeat=2)]
            if min(candidates)<margin or max(candidates)>limit-margin:
                raise ValueError('Conservative full-board visibility bound failed')


def check_pose(start,pose,camera_target,points,K,image_size,cfg):
    distance,angle=pose_error(start,pose)
    if distance*1000>cfg.workspace_radius_mm+1e-6: raise ValueError('TCP left the initial local workspace')
    if angle>cfg.rotation_deg+1.: raise ValueError('Unexpected tool orientation along joint path')
    frustum_bound(start,pose,camera_target,points,K,image_size,cfg)


def diverse_order(accepted,start):
    vectors=[Rotation.from_matrix(start[:3,:3].T@item['pose'][:3,:3]).as_rotvec() for item in accepted]
    chosen=[0];left=list(range(1,len(accepted)))
    while left:
        index=max(left,key=lambda i:min(np.linalg.norm(vectors[i]-vectors[j]) for j in chosen))
        chosen.append(index);left.remove(index)
    return [accepted[i] for i in chosen]


def build_plan(q0,start,camera_target,points,K,image_size,cfg,inverse,forward,cancel=lambda:None):
    cfg.validate();q0=vector6(q0);check_q(q0,q0,cfg)
    if not np.isfinite(np.asarray(K)).all(): raise ValueError('Invalid camera intrinsics')
    accepted=[];rejected=[]
    for index,target in enumerate(candidate_poses(start,cfg)):
        cancel()
        try:
            frustum_bound(start,target,camera_target,points,K,image_size,cfg)
            q=q0.copy() if index==0 else vector6(inverse(target,q0))
            check_q(q,q0,cfg)
            if any(np.max(np.abs(q-item['q']))<.03 for item in accepted): continue
            actual=forward(q)
            error,angle=pose_error(actual,target)
            if error>.001 or angle>.3: raise ValueError('IK/FK consistency failed')
            count=max(1,int(np.ceil(np.max(np.abs(q-q0))/cfg.segment_deg)))
            path=[]
            for i in range(1,count+1):
                cancel();joint=q0+(q-q0)*i/count
                pose=forward(joint)
                check_q(joint,q0,cfg);check_pose(start,pose,camera_target,points,K,image_size,cfg)
                path.append(dict(q_deg=joint.tolist(),tcp_m=pose[:3,3].tolist()))
            accepted.append(dict(q=q,pose=actual,path=path,candidate=index))
        except ValueError as error:
            rejected.append(dict(candidate=index,reason=str(error)))
    needed=cfg.train_points+cfg.validation_points
    if len(accepted)<needed:
        raise ValueError(f'Only {len(accepted)} acceptable poses, need {needed}. Reduce motion amplitudes or improve initial board framing. Rejections: {rejected[:4]}')
    ordered=diverse_order(accepted,start)
    # Holdouts are spread through the diversity ranking and never passed to the solver.
    validation_ids=set(np.linspace(2,len(ordered)-1,cfg.validation_points,dtype=int).tolist())
    validation=[x for i,x in enumerate(ordered) if i in validation_ids][:cfg.validation_points]
    train=[x for i,x in enumerate(ordered) if i not in validation_ids][:cfg.train_points]
    if len(train)<cfg.train_points: raise ValueError('Not enough independent training poses')
    rotvecs=np.array([Rotation.from_matrix(start[:3,:3].T@x['pose'][:3,:3]).as_rotvec() for x in train])
    diversity=np.linalg.svd(rotvecs,compute_uv=False)
    if diversity[1]<np.deg2rad(8): raise ValueError('Small-motion plan has insufficient two-axis rotation diversity; improve starting posture or amplitude')
    visits=[]
    for role,items in [('train',train),('validation',validation)]:
        for item in items:
            visits.append(dict(role=role,candidate=item['candidate'],q_deg=item['q'].tolist(),
                T_base_tool=item['pose'].tolist(),outbound=item['path'],
                inbound=list(reversed([dict(q_deg=q0.tolist(),tcp_m=start[:3,3].tolist())]+item['path'][:-1]))))
    plan=dict(schema_version=1,config=asdict(cfg),initial_q_deg=q0.tolist(),T_base_tool=start.tolist(),
        train_count=len(train),validation_count=len(validation),visits=visits,rejected=rejected,
        rotation_diversity_singular_values_deg=np.degrees(diversity).tolist(),
        kinematics='controller_InverseKin_and_PositiveKin_user0_tool0',
        collision_check='not_available_operator_must_review_full_arm_and_workcell',
        returned_to_start_between_samples=True)
    plan['plan_id']=hashlib.sha256(json.dumps(plan,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return plan


def validation_metrics(train,heldout,handeye,position_mm=2.,rotation_deg=1.):
    if len(heldout)<3: raise ValueError('Need at least three held-out samples')
    def estimates(samples):
        return np.array([np.asarray(s['T_base_tcp'])@handeye@np.asarray(s['T_camera_target']) for s in samples])
    trained=estimates(train);validation=estimates(heldout)
    position=trained[:,:3,3].mean(axis=0)
    rotation=Rotation.from_matrix(trained[:,:3,:3]).mean()
    distances=1000*np.linalg.norm(validation[:,:3,3]-position,axis=1)
    angles=np.degrees((rotation.inv()*Rotation.from_matrix(validation[:,:3,:3])).magnitude())
    return dict(passed=bool(np.all(distances<=position_mm) and np.all(angles<=rotation_deg)),
        position_error_mm=distances.tolist(),rotation_error_deg=angles.tolist(),
        position_max_mm=float(distances.max()),rotation_max_deg=float(angles.max()),
        thresholds=dict(position_mm=position_mm,rotation_deg=rotation_deg),
        validation_count=len(heldout),training_count=len(train),independent_holdout=True)
