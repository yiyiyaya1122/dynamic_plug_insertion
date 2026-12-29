"""Find one five-slot face among workshop equipment, including distant wrist views."""
import cv2
import numpy as np

from algorithms.vision.ground_hole import HoleDetection, dark_apertures, measure_hole_pose, _refine_center


def select_face(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    white = cv2.morphologyEx((gray > 120).astype(np.uint8)*255, cv2.MORPH_CLOSE,
                             np.ones((9, 9), np.uint8))
    candidates = []
    for contour in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (x > 0 and y > 0 and x+w < gray.shape[1] and y+h <= gray.shape[0]
                and 70 <= w and 65 <= h and .65 <= w/h <= 1.65
                and cv2.contourArea(contour) > .62*w*h):
            continue
        face = np.zeros_like(gray)
        cv2.drawContours(face, [contour], -1, 255, -1)
        try:
            holes = dark_apertures(bgr, face, threshold=105 if w < 160 else 85)
        except ValueError:
            continue
        slots = [item for item in holes if item["size"][1] >= 1.25*item["size"][0]]
        for left in slots:
            for right in slots:
                a, b = left["pixel"], right["pixel"]
                spacing = b[0]-a[0]
                if not (12 <= spacing <= 75 and .10*w < spacing < .22*w
                        and abs(a[1]-b[1]) <= .18*spacing):
                    continue
                mid = (a+b)/2
                if abs(mid[0]-x-w/2) > .15*w or not .1*h <= mid[1]-y < .42*h:
                    continue
                ground = [item for item in holes if abs(item["pixel"][0]-mid[0]) < .4*spacing
                          and 1.05*spacing < item["pixel"][1]-mid[1] < 2.2*spacing]
                if len(ground) != 1:
                    continue
                point = _refine_center(bgr, ground[0])
                corners = cv2.boxPoints(cv2.minAreaRect(contour))
                candidates.append((HoleDetection(point, np.stack([a, b]), corners), face))
    if len(candidates) != 1:
        raise ValueError(f"要求唯一五孔面板，当前找到 {len(candidates)} 个候选")
    return candidates[0]


def static_measure(bgr, depth, K, D, base_camera, *, trace=None):
    detection, mask = select_face(bgr)
    if trace is not None:
        trace["panel_mask"] = mask
    # Exclude bevels, the dark background and mixed-depth pixels at the rim.
    mask = cv2.erode(mask, np.ones((23, 23), np.uint8))
    face = detection, mask
    pose = measure_hole_pose(bgr, depth, K, D, base_camera, selected_face=face, trace=trace)
    if pose.normal_base[0] <= 0 or pose.normal_camera[2] <= 0:
        raise ValueError("面板朝向不符合当前工位")
    return pose
