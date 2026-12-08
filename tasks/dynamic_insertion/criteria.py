"""Success and failure rules for one insertion trial.

Success uses tip depth, radial error, tilt, and hold time. Contact force can
explain a face collision, but it never grants success.
"""

from __future__ import annotations


def full_diameter_depth(tip_depth_m, radial_m, config) -> float:
    if radial_m > float(config["success"]["max_radial_error_m"]) or tip_depth_m <= 0:
        return 0.0
    return float(tip_depth_m) - float(config["nose_radius_m"])


def geometric_success(tip_depth_m, radial_m, tilt_rad, config) -> bool:
    limits = config["success"]
    return (
        full_diameter_depth(tip_depth_m, radial_m, config) >= float(limits["min_full_diameter_depth_m"])
        and radial_m <= float(limits["max_radial_error_m"])
        and tilt_rad <= float(limits["max_tilt_rad"])
    )


def face_block(tip_depth_m, radial_m, compressive_n, config) -> bool:
    """Nose still outside the mouth, laterally outside the bore, while pressing."""
    limits = config["success"]
    return (
        tip_depth_m <= 0.0
        and radial_m > float(limits["bore_escape_m"])
        and compressive_n >= float(limits["face_force_n"])
    )


class TrialJudge:
    """Legacy truth-based replay for archived runs. Never used by the online runner."""

    def __init__(self, config):
        self.config = config
        self.dt = float(config["control_period_s"])
        self.mode = config["mode"]
        self.state = "sync"
        self.outcome = None
        self.reason = None
        self.last_reason = "start"
        self._aligned = 0.0
        self._hold = 0.0
        self._blocked = 0.0
        self._retreat_left = 0.0
        self.release_elapsed = 0.0

    def _set(self, state: str, reason: str):
        if state != self.state:
            self.state = state
            self.last_reason = reason

    def update(
        self,
        observed_lateral_m,
        observed_tip_depth_m,
        observed_compressive_n,
        tip_depth_m,
        radial_m,
        tilt_rad,
        compressive_n,
        blades_fit=True,
        deepest_blade_m=None,
        emergency_stop=False,
        conveyor_stopped=False,
        arm_reset=False,
    ) -> str:
        physical_blades = self.config.get("geometry") == "cn3"
        if self.state in {"failed", "done"}:
            return self.state
        if self.state == "release":
            if emergency_stop or not (blades_fit and geometric_success(tip_depth_m, radial_m, tilt_rad, self.config)):
                self.outcome = "failed"
                self.reason = "conveyor_emergency_stop" if emergency_stop else "seating_lost_before_release"
                self._set("retreat", self.reason)
                return self.state
            self.release_elapsed += self.dt
            if self.release_elapsed + 1e-10 >= float(self.config["insertion"].get("gripper_open_s", .25)):
                self._set("retreat", "gripper_open_plug_retained")
            return self.state
        if self.state == "reset":
            if arm_reset:
                self._set("done", "start_joints_reached")
            return self.state
        if self.state == "retreat":
            if physical_blades:
                clearance = self.config["insertion"]["withdraw_clearance_m"]
                if self.outcome == "success":
                    clearance = self.config["insertion"].get("reset_clearance_m", .018)
                if deepest_blade_m <= -float(clearance) and (not emergency_stop or conveyor_stopped):
                    next_state = "reset" if self.outcome == "success" else "failed"
                    self._set(next_state, "withdrawal_complete")
            else:
                self._retreat_left -= self.dt
                if self._retreat_left <= 0:
                    self._set("failed", self.reason or "retreat_complete")
            return self.state
        if emergency_stop:
            self.outcome = "failed"
            self.reason = "conveyor_emergency_stop"
            self._set("retreat", self.reason)
            return self.state
        if self.mode == "follow_only":
            return self.state

        if blades_fit and geometric_success(tip_depth_m, radial_m, tilt_rad, self.config):
            self._hold += self.dt
            if self.state != "success":
                self._set("hold", "depth_and_radial_inside_limits")
            if self._hold >= float(self.config["success"]["hold_s"]):
                self.outcome = "success"
                self.reason = "depth_radial_and_hold"
                self._set("release" if physical_blades else "success", self.reason)
                return self.state
        else:
            self._hold = 0.0
            if self.state == "hold":
                self._set("insert", "hold_interrupted")

        if self.state == "success":
            return self.state

        blocked = face_block(tip_depth_m, radial_m, compressive_n, self.config)
        if physical_blades:
            blocked = not blades_fit and tip_depth_m < 0.001 and (
                compressive_n >= float(self.config["success"]["face_force_n"])
            )
        if blocked:
            self._blocked += self.dt
        else:
            self._blocked = 0.0
        if self._blocked >= float(self.config["success"]["blocked_hold_s"]):
            self.outcome = "failed"
            self.reason = "blocked_on_socket_face"
            self._retreat_left = float(self.config["insertion"]["retreat_time_s"])
            self._set("retreat", self.reason)
            return self.state

        if self.state == "sync":
            if observed_lateral_m <= float(self.config["success"]["align_tolerance_m"]):
                self._aligned += self.dt
            else:
                self._aligned = 0.0
            if self._aligned >= float(self.config["success"]["align_hold_s"]):
                self._set("approach", "observed_alignment_held")
        elif self.state == "approach" and (
            observed_tip_depth_m > 0
            or observed_compressive_n >= float(self.config["admittance"]["contact_on_n"])
        ):
            self._set("insert", "contact_or_mouth_crossing")
        return self.state

    def finish(self):
        if self.mode == "follow_only" and self.outcome is None:
            self.outcome = "tracking_completed"
            self.reason = "follow_only"
        elif self.config.get("geometry") == "cn3" and self.state in {"release", "retreat", "reset"}:
            self.outcome = "failed"
            if self.reason == "depth_radial_and_hold":
                self.reason = "withdrawal_not_completed"
            self._set("failed", "withdrawal_not_completed")
        elif self.outcome is None:
            self.outcome = "failed"
            self.reason = "insertion_depth_not_reached"
            self._set("failed", self.reason)
        return self.outcome, self.reason

    def replay(self, rows):
        for row in rows:
            self.update(
                row["observed_lateral_m"],
                row["observed_tip_depth_m"],
                row["observed_compressive_n"],
                row["tip_depth_m"],
                row["radial_error_m"],
                row["tilt_rad"],
                row["compressive_axial_force_n"],
                row.get("blades_fit", True),
                row.get("deepest_blade_m"),
                row.get("conveyor_emergency_active", False),
                row.get("conveyor_stopped", False),
                row.get("arm_reset", False),
            )
        return self.finish()
