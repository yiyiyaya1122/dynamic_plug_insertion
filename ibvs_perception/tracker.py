"""Sub-pixel local ROI template tracker and reference persistence for IBVS."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT_REFERENCE_PATH = Path.home() / ".ros" / "anyplug" / "ibvs" / "reference_p1.json"


@dataclass
class IbvsReference:
    target_px: np.ndarray          # shape (2,), [u*, v*]
    approx_depth_m: float          # approximate camera-to-socket depth (m) for Jacobian scale
    template_gray: np.ndarray      # 2D uint8 grayscale patch centered on target_px
    target_point: str = "P1"
    mode: str = "reference_pixel"
    created_at: str = ""
    detail: str = ""


def crop_centered_patch(gray: np.ndarray, center_uv, radius: int = 24) -> np.ndarray:
    """Crop a (2*radius+1)x(2*radius+1) grayscale patch centered at sub-pixel center_uv."""
    u, v = float(center_uv[0]), float(center_uv[1])
    h, w = gray.shape[:2]
    size = 2 * int(radius) + 1
    if not (radius + 1 <= u <= w - radius - 2 and radius + 1 <= v <= h - radius - 2):
        raise ValueError(f"Center ({u:.1f}, {v:.1f}) too close to image border for radius={radius}")
    patch = cv2.getRectSubPix(gray, (size, size), (u, v))
    return np.asarray(patch, dtype=np.uint8)


def save_reference(path: Path, ref: IbvsReference) -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tpl_path = path.with_name(path.stem + "_template.png")
    if not cv2.imwrite(str(tpl_path), ref.template_gray):
        raise OSError(f"Failed to write IBVS template image to {tpl_path}")
    payload = {
        "schema": "anyplug.ibvs.reference.v1",
        "mode": ref.mode,
        "target_point": ref.target_point,
        "target_px": [float(ref.target_px[0]), float(ref.target_px[1])],
        "approx_depth_m": float(ref.approx_depth_m),
        "template_file": tpl_path.name,
        "template_shape": list(ref.template_gray.shape),
        "created_at": ref.created_at or datetime.now(timezone.utc).isoformat(),
        "detail": ref.detail,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_reference(path: Path) -> IbvsReference:
    path = Path(path).expanduser()
    data = json.loads(path.read_text(encoding="utf-8"))
    tpl_path = path.parent / str(data["template_file"])
    tpl = cv2.imread(str(tpl_path), cv2.IMREAD_GRAYSCALE)
    if tpl is None or tpl.ndim != 2:
        raise FileNotFoundError(f"Missing or unreadable IBVS template image: {tpl_path}")
    target_px = np.asarray(data["target_px"], dtype=float)
    if target_px.shape != (2,) or not np.isfinite(target_px).all():
        raise ValueError("Invalid target_px in IBVS reference")
    depth = float(data.get("approx_depth_m", 0.19))
    if not (0.05 <= depth <= 1.5):
        raise ValueError(f"Invalid approx_depth_m={depth} in IBVS reference")
    return IbvsReference(
        target_px=target_px,
        approx_depth_m=depth,
        template_gray=tpl,
        target_point=str(data.get("target_point", "P1")),
        mode=str(data.get("mode", "reference_pixel")),
        created_at=str(data.get("created_at", "")),
        detail=str(data.get("detail", "")),
    )


def _subpixel_offset(v_minus: float, v_zero: float, v_plus: float) -> float:
    denom = float(v_minus - 2.0 * v_zero + v_plus)
    if abs(denom) < 1e-9:
        return 0.0
    return float(np.clip(0.5 * (v_minus - v_plus) / denom, -0.5, 0.5))


class LocalRoiHoleTracker:
    """Fast sub-pixel local ROI NCC tracker resilient to partial outer-panel occlusion."""

    def __init__(
        self,
        reference: IbvsReference,
        *,
        search_radius_px: int = 64,
        wide_radius_px: int = 110,
        min_confidence: float = 0.65,
    ):
        self.reference = reference
        self.search_radius_px = int(search_radius_px)
        self.wide_radius_px = int(wide_radius_px)
        self.min_confidence = float(min_confidence)
        self.last_px: np.ndarray | None = None

    def reset(self):
        self.last_px = None

    def seed(self, uv):
        arr = np.asarray(uv, dtype=float)
        if arr.shape == (2,) and np.isfinite(arr).all():
            self.last_px = arr.copy()

    def track(self, gray: np.ndarray) -> tuple[np.ndarray | None, float, str]:
        """Track the reference patch in a grayscale image.

        Returns (current_px_or_None, confidence, detail).
        """
        if gray is None or gray.ndim != 2:
            return None, 0.0, "invalid grayscale image"
        tpl = self.reference.template_gray
        th, tw = tpl.shape[:2]
        half_w, half_h = tw // 2, th // 2
        ih, iw = gray.shape[:2]

        if self.last_px is not None:
            center = self.last_px
            radius = self.search_radius_px
        else:
            center = self.reference.target_px
            radius = self.wide_radius_px

        x0 = max(0, int(round(center[0])) - radius - half_w)
        y0 = max(0, int(round(center[1])) - radius - half_h)
        x1 = min(iw, int(round(center[0])) + radius + half_w + 1)
        y1 = min(ih, int(round(center[1])) + radius + half_h + 1)
        if (x1 - x0) <= tw + 2 or (y1 - y0) <= th + 2:
            return None, 0.0, "search ROI smaller than template"

        roi = gray[y0:y1, x0:x1]
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        conf = float(max_val)
        if not np.isfinite(conf) or conf < self.min_confidence:
            self.last_px = None
            return None, max(0.0, conf if np.isfinite(conf) else 0.0), f"roi_ncc low ({conf:.3f} < {self.min_confidence:.2f})"

        px, py = int(max_loc[0]), int(max_loc[1])
        dx = dy = 0.0
        rh, rw = res.shape[:2]
        if 1 <= px < rw - 1:
            dx = _subpixel_offset(res[py, px - 1], res[py, px], res[py, px + 1])
        if 1 <= py < rh - 1:
            dy = _subpixel_offset(res[py - 1, px], res[py, px], res[py + 1, px])

        # Center of template in full image coordinates
        u = float(x0 + px + dx + 0.5 * (tw - 1))
        v = float(y0 + py + dy + 0.5 * (th - 1))
        current = np.array([u, v], dtype=float)
        self.last_px = current.copy()
        return current, conf, f"roi_ncc={conf:.3f}"
