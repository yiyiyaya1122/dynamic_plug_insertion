import numpy as np


class Tracker:
    def __init__(self):
        self.stamp = None
        self.position = None
        self.velocity = np.zeros(2)

    def update(self, stamp, detection):
        socket = detection['socket']['alignment_xy']
        plug = detection['plug']['alignment_xy']
        result = {'valid': False, 'reason': 'socket_keypoint_missing'}
        if 'template_score' in detection:
            result['template_score'] = detection['template_score']
        if socket is None:
            result['reason'] = detection['socket']['keypoints']['S_front']['source']
            return result
        observed = np.asarray(socket, dtype=float)
        if not np.isfinite(observed).all():
            return {'valid': False, 'reason': 'nonfinite_keypoint'}
        if self.stamp is not None and stamp <= self.stamp:
            return {'valid': False, 'reason': 'nonmonotonic_frame'}
        if self.stamp is None or stamp - self.stamp > 0.25:
            self.position = observed.copy()
            self.velocity[:] = 0
        else:
            dt = stamp - self.stamp
            prediction = self.position + self.velocity * dt
            residual = observed - prediction
            self.position = prediction + 0.65 * residual
            self.velocity += 0.08 * residual / dt
        self.stamp = stamp
        return {
            **result,
            'valid': True,
            'reason': 'ok',
            'socket_uv': observed.tolist(),
            'filtered_socket_uv': self.position.tolist(),
            'image_velocity_px_s': self.velocity.tolist(),
            'plug_uv': plug,
            'delta_uv': (observed - plug).tolist() if plug is not None else None,
        }
