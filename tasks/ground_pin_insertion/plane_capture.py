"""One bounded diagnostic snapshot per failed static acquisition."""
import json
from pathlib import Path

import cv2
import numpy as np


def save_failure(output, reason, snapshot):
    folder = Path(output)/"failure"
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(error=reason, synchronized_rgbd=snapshot is not None)
    if snapshot is not None:
        bgr, raw, smoothed, info, trace = snapshot
        meta.update(info)
        images = {"rgb": bgr}
        np.save(folder/"depth_raw.npy", raw[-1])
        np.save(folder/"depth_window.npy", raw)
        if smoothed is not None:
            np.save(folder/"depth_median.npy", smoothed)
        for key in ("panel_mask", "sample_mask"):
            if key in trace:
                images[key] = trace[key]
        if "pixels" in trace:
            pixels = trace["pixels"]
            keep = trace.get("keep", np.zeros(len(pixels), bool))
            np.savez(folder/"samples.npz", pixels=pixels, depth_m=trace["depth_m"], inliers=keep)
            overlay = bgr.copy()
            for xy, ok in zip(pixels, keep):
                cv2.circle(overlay, tuple(xy), 1, (0,210,0) if ok else (0,0,255), -1)
            images["inliers"] = overlay
        meta["fit"] = trace.get("stats", {})
        for key, image in images.items():
            if not cv2.imwrite(str(folder/(key+".png")), image):
                raise OSError("写入失败 "+key)
    (folder/"diagnostics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2,
        default=lambda x:x.tolist(), allow_nan=False)+"\n")
    print("定位失败记录", folder, meta.get("fit",{}), flush=True)
