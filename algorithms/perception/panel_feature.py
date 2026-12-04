"""Locate a rigid panel patch from RGB-D. No simulator ground truth.

The first visible frame stores no template from an externally projected pose.
A configured color selects the patch. Later frames search around the last pixel,
then the whole image if that window is empty.
"""

from __future__ import annotations

import numpy as np


class PanelFeatureTracker:
    def __init__(self, spec: dict):
        self.color = np.asarray(spec["color_rgb"], dtype=float)
        self.tolerance = float(spec["color_tolerance"])
        self.min_pixels = int(spec["min_pixels"])
        self.radius = int(spec["search_radius_px"])
        self.depth_window = int(spec["depth_window_px"])
        self.depth_min_m = float(spec.get("depth_min_m", 0.05))
        self.depth_max_m = float(spec.get("depth_max_m", 1.0))
        self.last_pixel = None

    def locate(self, rgb, depth) -> dict:
        image = np.asarray(rgb)
        distance = np.linalg.norm(image.astype(float) - self.color, axis=2)
        mask = distance <= self.tolerance
        if self.last_pixel is not None:
            window = np.zeros(mask.shape, dtype=bool)
            u, v = self.last_pixel
            radius = self.radius
            window[max(0, v - radius):v + radius + 1, max(0, u - radius):u + radius + 1] = True
            local = mask & window
            if int(local.sum()) >= self.min_pixels:
                mask = local
        count = int(mask.sum())
        if count < self.min_pixels:
            self.last_pixel = None
            return {"valid": False, "reason": "feature_not_visible", "pixels": count}
        ys, xs = np.nonzero(mask)
        pixel = (int(round(float(xs.mean()))), int(round(float(ys.mean()))))
        depth_m = self._depth(depth, pixel)
        if depth_m is None:
            return {"valid": False, "reason": "depth_invalid", "pixel": pixel, "pixels": count}
        self.last_pixel = pixel
        return {"valid": True, "reason": "visible", "pixel": pixel, "depth_m": depth_m, "pixels": count}

    def _depth(self, depth, pixel):
        u, v = pixel
        half = self.depth_window
        patch = np.asarray(depth)[max(0, v - half):v + half + 1, max(0, u - half):u + half + 1]
        values = patch[np.isfinite(patch)]
        values = values[(values >= self.depth_min_m) & (values <= self.depth_max_m)]
        if values.size < 3:
            return None
        return float(np.median(values))
