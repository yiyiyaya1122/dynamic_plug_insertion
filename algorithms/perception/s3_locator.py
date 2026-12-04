"""Run task_handle's existing S3 socket model in its own Python environment."""
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np


class S3Locator:
    def __init__(self, spec):
        script = Path(__file__).resolve()
        source = Path(os.environ.get("ANYPLUG_COMPUTE_STATE", script.parents[3]/"task_handle/src/compute_state"))
        weights = source/"models/plug_angle_regression/secondary_model/best.onnx"
        python = os.environ.get("ANYPLUG_MODEL_PYTHON", str(Path.home()/"miniconda3/envs/keypoint_detection/bin/python"))
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(Path(python).resolve().parents[1]/"lib") + os.pathsep + env.get("LD_LIBRARY_PATH","")
        self.proc = subprocess.Popen([python, str(script), str(source), str(weights)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        if self.proc.stdout.readline().strip() != b"ready":
            self.close()
            raise RuntimeError(f"S3 worker failed to load {weights} with {python}")

    def locate(self, rgb):
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self.proc.stdin.write(struct.pack("<II", *rgb.shape[:2]))
        self.proc.stdin.write(rgb.tobytes())
        self.proc.stdin.flush()
        response = self.proc.stdout.readline()
        if not response:
            raise RuntimeError("S3 inference worker stopped before returning a detection")
        boxes = json.loads(response)
        if len(boxes)!=1:
            return None
        h,w = rgb.shape[:2]
        x,y,x1,y1 = boxes[0]
        pad = 0.12*max(x1-x,y1-y)
        return max(0,int(x-pad)),max(0,int(y-pad)),min(w,int(x1+pad+1)),min(h,int(y1+pad+1))

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()


def worker():
    import sys
    import onnxruntime as ort
    source,weights = sys.argv[1:]
    sys.path.insert(0,source)
    from compute_state import trt_inference as inference
    # CPU inference reuses the source preprocess/decode; no writes to the model repository.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(weights,sess_options=options,providers=["CPUExecutionProvider"])
    print("ready", flush=True)
    stream = sys.stdin.buffer
    while header := stream.read(8):
        h,w = struct.unpack("<II",header)
        rgb = np.frombuffer(stream.read(h*w*3),np.uint8).reshape(h,w,3)
        tensor,ratio,pad = inference.preprocess_yolo_image(rgb[:,:,::-1],(640,640))
        inputs = inference.build_ort_inputs(session.get_inputs(),tensor)
        output = session.run(None,inputs)[0]
        dets = inference.decode_yolo_rows(output,keypoint_count=2,conf_thres=0.25)
        dets = inference.apply_class_aware_nms(dets,iou_thres=0.7,max_det=300)
        boxes = [inference.scale_box_from_letterbox(d['box_xyxy'],ratio,pad,(h,w))
                 for d in dets if d['class_id']==0 and min(d['point_confs'])>=0.35]
        print(json.dumps(np.asarray(boxes).tolist()),flush=True)


if __name__ == "__main__":
    worker()
