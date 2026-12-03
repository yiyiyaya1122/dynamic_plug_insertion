import cv2


class TemplateDetector:
    """Track a user-selected socket patch at an approximately fixed scale."""

    def __init__(self, roi):
        self.roi = roi
        self.template = None

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y, width, height = self.roi
        if self.template is None:
            if min(x, y) < 0 or min(width, height) < 12 or (
                x + width > gray.shape[1] or y + height > gray.shape[0]
            ):
                raise ValueError('Template ROI must fit inside the initial frame')
            self.template = gray[y:y + height, x:x + width].copy()
            if self.template.std() < 5:
                raise ValueError('Template ROI needs visible texture')
        score_map = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (left, top) = cv2.minMaxLoc(score_map)
        score_map[max(0, top - height // 2):top + height // 2 + 1,
                  max(0, left - width // 2):left + width // 2 + 1] = -1
        second = cv2.minMaxLoc(score_map)[1]
        point = None
        reason = 'template_low_confidence'
        if score >= 0.65 and score - second >= 0.08:
            point = [left + width / 2, top + height / 2]
            reason = 'visible'
        return {
            'socket': {'alignment_xy': point, 'keypoints': {'S_front': {'source': reason}}},
            'plug': {'alignment_xy': None},
            'template_score': float(score),
        }
