"""Projection of a rigid tool point into a wrist camera. Metres, OpenCV optical frame."""
import cv2
import numpy as np


def rigid(value):
    matrix = np.asarray(value, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)):
        raise ValueError("Expected a finite right-handed rigid transform")
    return matrix


def project(points, K, D):
    return cv2.projectPoints(np.asarray(points, float), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def project_tool_point(point_tool_m, T_tool_camera, K, D):
    """Return (camera XYZ in m, pixel UV). Both inputs must share one tool frame.

    T_tool_camera maps optical coordinates to tool coordinates. The wrist's
    absolute Base pose cancels, including while the wrist moves.
    """
    T = rigid(T_tool_camera)
    tip = np.asarray(point_tool_m, dtype=float)
    K = np.asarray(K, dtype=float)
    D = np.asarray(D, dtype=float).reshape(-1)
    if tip.shape != (3,) or not np.isfinite(tip).all():
        raise ValueError("Expected finite tool XYZ in metres")
    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1]) or abs(K[0, 1])+abs(K[1, 0]) > 1e-8):
        raise ValueError("Invalid pinhole camera intrinsics")
    if D.size not in (0, 4, 5, 8, 12, 14) or not np.isfinite(D).all():
        raise ValueError("Expected OpenCV pinhole distortion coefficients")
    xyz = T[:3, :3].T @ (tip - T[:3, 3])
    if xyz[2] <= 0:
        raise ValueError("Tool point is behind the camera")
    uv = project([xyz], K, D if D.size else None)[0]
    if not np.isfinite(uv).all():
        raise ValueError("Non-finite pixel projection")
    return xyz, uv
