"""Conservative association of a single Y-moving socket in the robot base frame."""
from dataclasses import dataclass

import numpy as np

from .socket_pose import PoseHistory


CONFIRM_FRAMES = 3
MAX_TRUSTED_GAP_S = 0.65
MAX_FRAME_GAP_S = 0.23
MAX_SPEED_M_S = 0.12
MAX_XZ_M = 0.025
MAX_Y_RESIDUAL_M = 0.045
MAX_ANGLE_RAD = np.deg2rad(22)


def orientation_distance(first, second):
    relative = first[:3, :3].T @ second[:3, :3]
    return np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))


@dataclass(frozen=True)
class Association:
    index: int | None
    reason: str
    matched_candidates: int = 0
    confirmed_frames: int = 0
    trusted_gap_s: float | None = None
    predicted_y_m: float | None = None
    trusted_vy_m_s: float | None = None

    def diagnostics(self):
        return {
            "reason": self.reason, "matched_candidates": self.matched_candidates,
            "confirmed_frames": min(self.confirmed_frames, CONFIRM_FRAMES), "required_frames": CONFIRM_FRAMES,
            "trusted_gap_s": self.trusted_gap_s, "predicted_y_m": self.predicted_y_m,
            "trusted_vy_m_s": self.trusted_vy_m_s,
        }


class BaseSocketIdentity:
    """Track one physical socket and keep the last trusted state through loss."""

    def __init__(self):
        self.trusted = PoseHistory(window_s=0.32)
        self.anchor = None
        self.last_frame = None
        self.pending = []
        self.lost = False

    @property
    def initialized(self):
        return self.anchor is not None

    def seed(self, stamp, pose):
        self.anchor = pose.copy()
        self.last_frame = stamp
        self.trusted.add(stamp, pose)

    def miss(self):
        if self.initialized:
            self.lost = True
        self.pending.clear()

    def associate(self, stamp, candidates, *, arm_holding):
        if not self.initialized:
            raise RuntimeError("Seed the initial socket before performing association")
        if not np.isfinite(stamp) or stamp <= self.last_frame:
            self.miss()
            return Association(None, "identity_stale_frame")
        if stamp - self.last_frame > MAX_FRAME_GAP_S:
            self.miss()
        self.last_frame = stamp

        trusted_stamp, last = self.trusted.samples[-1]
        gap = stamp - trusted_stamp
        velocity = self.trusted.velocity()
        vy = float(np.clip(velocity[0][1], -MAX_SPEED_M_S, MAX_SPEED_M_S)) if velocity is not None else 0.0
        predicted_y = float(last[1, 3] + vy * gap)

        def decision(index, reason, count=0, confirmed=0):
            return Association(index, reason, count, confirmed, gap, predicted_y, vy)

        if gap > MAX_TRUSTED_GAP_S:
            self.miss()
            return decision(None, "identity_lost_reset_required")

        # Validate both the physical travel bound and the displacement from
        # the previous velocity prediction. Uncertainty grows for short gaps.
        y_gate = min(MAX_Y_RESIDUAL_M, 0.012 + 0.045 * gap + 0.16 * gap ** 2)
        matches = []
        for index, pose in enumerate(candidates):
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                continue
            xz_offset = pose[[0, 2], 3] - self.anchor[[0, 2], 3]
            if (np.linalg.norm(xz_offset) <= MAX_XZ_M
                    and abs(pose[1, 3] - last[1, 3]) <= 0.008 + MAX_SPEED_M_S * gap
                    and abs(pose[1, 3] - predicted_y) <= y_gate
                    and orientation_distance(last, pose) <= MAX_ANGLE_RAD
                    and orientation_distance(self.anchor, pose) <= 1.5 * MAX_ANGLE_RAD):
                matches.append((index, pose))
        if len(matches) != 1:
            self.miss()
            state = "identity_ambiguous" if matches else "identity_no_match"
            return decision(None, state, len(matches))

        index, pose = matches[0]
        if not self.lost:
            self.trusted.add(stamp, pose)
            return decision(index, "tracking", 1)

        if self.pending:
            previous_stamp, previous = self.pending[-1]
            dt = stamp - previous_stamp
            xz_step = np.linalg.norm(pose[[0, 2], 3] - previous[[0, 2], 3])
            if (dt > MAX_FRAME_GAP_S or xz_step > 0.015
                    or abs(pose[1, 3] - previous[1, 3]) > 0.006 + MAX_SPEED_M_S * dt
                    or orientation_distance(previous, pose) > np.deg2rad(14)):
                self.pending.clear()
        self.pending.append((stamp, pose))
        # Keep a rolling confirmation window while waiting for the arm to hold.
        self.pending = self.pending[-(CONFIRM_FRAMES + 1):]
        first_stamp, first_pose = self.pending[0]
        span = stamp - first_stamp
        count = len(self.pending)
        if count < CONFIRM_FRAMES or span < 0.05:
            return decision(None, "identity_confirming", 1, count)

        measured_vy = (pose[1, 3] - first_pose[1, 3]) / span
        if abs(measured_vy - vy) > 0.035 + 0.20 * gap + 0.004 / span:
            self.pending = [(stamp, pose)]
            return decision(None, "identity_velocity_mismatch", 1, 1)
        if not arm_holding:
            return decision(None, "identity_waiting_for_hold", 1, count)

        self.trusted.reset()
        for candidate_stamp, accepted in self.pending:
            self.trusted.add(candidate_stamp, accepted)
        self.lost = False
        self.pending.clear()
        return decision(index, "identity_reacquired", 1, count)
