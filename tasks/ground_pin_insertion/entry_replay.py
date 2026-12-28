"""Read-only replay of a cam0 withdrawal bag. Produces a diagnostic profile, never a motor command."""
import argparse
import hashlib
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
import struct
import cv2
import numpy as np

from algorithms.vision.ground_pin import normalized, project, rigid
from algorithms.vision.pin_entry import face_measurement, SlotObserver

ROOT = Path(__file__).resolve().parents[2]


def frames(db):
    """Humble rosbag2 sqlite, little-endian CDR sensor_msgs/Image, aligned 16UC1 mm."""
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True) as conn:
        ids = {name:i for i,name in conn.execute('select id,name from topics')}
        rgb = ids['/cam_0/color/image_rect_raw']
        dep = ids['/cam_0/aligned_depth_to_color/image_raw']
        def stream(topic,encoding):
            for (blob,) in conn.execute('select data from messages where topic_id=? order by timestamp',(topic,)):
                if blob[:4]!=b'\0\1\0\0':
                    raise ValueError('Expected CDR LE image')
                sec,ns,length = struct.unpack_from('<iII',blob,4)
                start = (16+length+3)&~3
                height,width,n = struct.unpack_from('<III',blob,start)
                label = blob[start+12:start+12+n-1].decode()
                step = (start+12+n+1+3)&~3
                stride,size = struct.unpack_from('<II',blob,step)
                if (width,height)!=(640,480) or label!=encoding or size!=stride*height or blob[start+12+n]:
                    raise ValueError('Unexpected RGB-D stream format')
                dtype = np.uint8 if encoding=='rgb8' else np.uint16
                pixels = np.frombuffer(blob,dtype,offset=step+8,count=size//np.dtype(dtype).itemsize)
                yield sec*10**9+ns,pixels.reshape(height,-1)[:,:width*(3 if encoding=='rgb8' else 1)]
        for color,depth in zip(stream(rgb,'rgb8'),stream(dep,'16UC1'),strict=True):
            if color[0]!=depth[0]:
                raise ValueError('Mismatched exposures')
            yield color[0],cv2.cvtColor(color[1].reshape(480,640,3),cv2.COLOR_RGB2BGR),depth[1]


def estimate(reference, measurements):
    # The existing bag starts seated. The socket subsequently moves with the plug;
    # neither TCP travel nor a presumed insertion depth is used as the true gap.
    tool = rigid(reference['T_base_tool'])
    camera = rigid(reference['T_tool_camera'])
    R = (tool@camera)[:3,:3]
    K,D = np.asarray(reference['K']),np.asarray(reference['D'])
    visible = [m for m in measurements if m[2] is not None]
    seated = [m for m in measurements if m[0]<4 and m[2] is None]
    if min(len(visible),len(seated))<10:
        raise ValueError('Insufficient socket geometry in withdrawal bag')
    offset = np.median([m[2]-m[1] for m in visible],axis=0)
    center = np.median([m[1] for m in seated],axis=0)+offset
    ray = R@np.r_[normalized([reference['pin_px']],K,D)[0],1.]
    depth = float(ray[1:]@center[1:]/(ray[1:]@ray[1:]))
    candidate = ray*depth
    residual = float(np.linalg.norm(candidate[1:]-center[1:]))
    if not .06<depth<.3 or residual>.002 or not .002<candidate[0]-center[0]<.045:
        raise ValueError('Seated bore and visible pin ray inconsistent; no metric fit')
    tip = (camera@np.r_[R.T@candidate,1])[:3]
    old = (np.linalg.inv(camera)@np.r_[reference['tip_in_tool_m'],1])[:3]
    return dict(hole_from_pair_m=offset.tolist(),spacing_m=float(np.median([m[3] for m in measurements])),
                candidate_tip_in_tool_m=tip.tolist(),seated_ray_residual_mm=residual*1000,
                original_reprojection_error_px=float(np.linalg.norm(project([old],K,D)[0]-reference['pin_px'])),
                source='withdrawal_estimate', independent_tip_verified=False)


def run(db,reference_path,out):
    reference=json.loads(reference_path.read_text())
    K,D = np.asarray(reference['K']),np.asarray(reference['D'])
    tool = rigid(reference['T_base_tool'])
    camera = tool@rigid(reference['T_tool_camera'])
    records=[];errors=Counter();first=None
    for i,(stamp,bgr,depth) in enumerate(frames(db)):
        if first is None:
            first=stamp
        sec = (stamp-first)*1e-9
        try:
            center,width,direct,rms,pair=face_measurement(bgr,depth,K,D,camera[:3,:3])
            records.append((sec,center,direct,width,rms,pair))
        except ValueError as exc:
            errors[str(exc)]+=1
    # Keep the entire last approach distance out of the fit.
    split = records[-1][0]-3.
    fit = estimate(reference,[m for m in records if m[0]<split])
    held = [m for m in records if m[0]>=split and m[2] is not None]
    if not held:
        raise ValueError('No visible ground hole for replay consistency checks')
    offset = np.array(fit['hole_from_pair_m'])
    residuals = [1000*np.linalg.norm(m[1]+offset-m[2]) for m in held]
    out.mkdir(exist_ok=True,parents=True)
    stats=dict(reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),total=i+1,valid_pairs=len(records),direct_hole=sum(m[2] is not None for m in records),
               rejected=dict(errors),heldout_visible_frames=len(held),pair_vs_visible_mm_p50_p95_max=
               np.percentile(residuals,[50,95,100]).tolist(),geometry=fit,
               note='Same-bag image consistency only. Estimated tip is not an independently measured TCP.')
    with (out/'errors.csv').open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seconds','ground_visible','gap_mm','y_mm','z_mm','plane_rms_mm','pair_vs_visible_mm'])
        tip = (tool@np.r_[fit['candidate_tip_in_tool_m'],1])[:3]-camera[:3,3]
        for sec,center,direct,width,rms,pair in records:
            writer.writerow([sec,direct is not None,*((center+offset-tip)*1000),rms*1000,
                None if direct is None else np.linalg.norm(direct-center-offset)*1000])
    # Evaluate the live controller's observer with the actual wrist feedback.
    from scipy.spatial.transform import Rotation
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True) as conn:
        feedback = [(stamp,json.loads(blob[8:].rstrip(b'\0'))["tool_vector_actual"])
                    for stamp,blob in conn.execute(
                        "select timestamp,data from messages where topic_id=(select id from topics where name like '%/msg/FeedInfo') order by timestamp")]
    if not feedback:
        raise ValueError('No Tool 0 feedback')
    stamps=np.array([item[0] for item in feedback])
    trial = dict(reference, entry_geometry=fit, tip_in_tool_m=fit["candidate_tip_in_tool_m"])
    observer = SlotObserver(trial)
    counts = Counter()
    seen = []
    for stamp,bgr,depth in frames(db):
        seconds = (stamp-first)*1e-9
        if seconds < 18.5:
            continue
        idx = min(len(stamps)-1,int(np.searchsorted(stamps,stamp)))
        if idx and stamp-stamps[idx-1] < stamps[idx]-stamp:
            idx-=1
        if abs(stamps[idx]-stamp)>50000000:
            counts["stale_feedback"]+=1
            continue
        actual = np.asarray(feedback[idx][1],float)
        arm = np.eye(4)
        arm[:3,3] = actual[:3]/1000
        arm[:3,:3] = Rotation.from_euler("xyz",actual[3:],degrees=True).as_matrix()
        try:
            obs=observer.observe(bgr,depth,seconds,K,D,arm@np.asarray(reference['T_tool_camera']),arm)
            counts[obs.entry_source]+=1
            seen.append([seconds,*((obs.socket_base-obs.tip_base)*1000)])
        except ValueError as exc:
            counts[str(exc)]+=1
    stats["open_section_observer"] = dict(counts)
    stats["last_stationary_gap_y_z_mm"] = np.median([r[1:] for r in seen if r[0]>=split],axis=0).tolist() if any(r[0]>=split for r in seen) else None
    (out/"report.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    print(json.dumps(stats,indent=2))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('db',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'results/step2_replay')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    run(args.db,args.reference,args.out)
