"""Online phase decisions from measured signals and nominal connector geometry."""

from dataclasses import dataclass

from tasks.dynamic_insertion.criteria import geometric_success


@dataclass(frozen=True)
class InsertionObservation:
    time_s: float
    lateral_m: float
    tip_depth_m: float
    deepest_blade_m: float
    tilt_rad: float
    compressive_n: float
    target_valid: bool
    emergency_stop: bool
    conveyor_stopped: bool
    arm_reset: bool
    gripper_opening: float
    wrench_valid: bool = True
    limit_violation: str | None = None


class InsertionStateMachine:
    """An online seat verdict is a hypothesis, distinct from physical scoring."""

    def __init__(self, config):
        self.config = config
        self.limits = config["success"]
        self.motion = config["insertion"]
        self.state = "sync"
        self.last_reason = "start"
        self.outcome = None
        self.reason = None
        self.release_elapsed = 0.0
        self.seat_verified = False
        self.coordinated_stop_requested = False
        self.decision_status = "normal"
        self._aligned = None
        self._seated = None
        self._blocked = None
        self._release_started = None

    def _set(self, state, reason):
        if self.state != state:
            self.state, self.last_reason = state, reason

    def _abort(self, reason):
        self.outcome, self.reason = "failed", reason
        self._set("retreat", reason)

    def update(self, observation: InsertionObservation) -> str:
        o = observation
        if self.state in {"done", "failed"}:
            return self.state
        if self.state == "reset":
            if o.arm_reset:
                self._set("done", "start_joints_reached")
            return self.state
        if self.state == "retreat":
            clearance = self.motion.get("reset_clearance_m", .018) if self.outcome == "success" else self.motion["withdraw_clearance_m"]
            wait_for_stop = o.emergency_stop or self.coordinated_stop_requested
            if o.deepest_blade_m <= -clearance and (not wait_for_stop or o.conveyor_stopped):
                self._set("reset" if self.outcome == "success" else "failed", "withdrawal_complete")
            return self.state
        if o.emergency_stop:
            self._abort("conveyor_emergency_stop")
            return self.state
        contact_phase = self.state in {"insert", "hold", "release"} or (
            self.state == "approach" and (
                o.tip_depth_m > 0.0
                or (o.wrench_valid and o.compressive_n >= self.config["admittance"]["contact_on_n"])
            )
        )
        if o.limit_violation is not None:
            self.decision_status = "limit_exceeded"
            self.coordinated_stop_requested = contact_phase
            self._abort(o.limit_violation)
            return self.state
        if not o.target_valid or not o.wrench_valid:
            reason = "target_observation_lost" if not o.target_valid else "force_observation_lost"
            self.decision_status = reason
            self._aligned = self._seated = self._blocked = None
            if contact_phase:
                self.coordinated_stop_requested = True
                self._abort(f"{reason}_during_contact")
            elif self.state == "approach":
                self._set("sync", f"{reason}_before_contact")
            return self.state
        self.decision_status = "normal"
        if self.config["mode"] == "follow_only":
            return self.state

        seated = geometric_success(o.tip_depth_m, o.lateral_m, o.tilt_rad, self.config)
        if self.state == "release":
            if not seated:
                self._abort("seating_lost_before_release")
            elif o.gripper_opening >= 1.0:
                self._set("retreat", "gripper_open_confirmed")
            else:
                self.release_elapsed = o.time_s - self._release_started
            return self.state

        if self.state == "sync":
            if o.lateral_m <= self.limits["align_tolerance_m"]:
                if self._aligned is None:
                    self._aligned = o.time_s
                if o.time_s - self._aligned + 1e-10 >= self.limits["align_hold_s"]:
                    self._set("approach", "observed_alignment_held")
            else:
                self._aligned = None
            return self.state

        if self.state == "approach" and (
            o.tip_depth_m > 0.0 or o.compressive_n >= self.config["admittance"]["contact_on_n"]
        ):
            self._set("insert", "contact_or_mouth_crossing")

        if self.state not in {"insert", "hold"}:
            return self.state
        if seated:
            if self._seated is None:
                self._seated = o.time_s
            self._set("hold", "depth_and_radial_inside_limits")
            if o.time_s - self._seated + 1e-10 >= self.limits["hold_s"]:
                self.seat_verified = True
                self.outcome, self.reason = "success", "depth_radial_and_hold"
                self._release_started = o.time_s
                self._set("release", self.reason)
                return self.state
        else:
            self._seated = None
            if self.state == "hold":
                self._set("insert", "hold_interrupted")

        if o.tip_depth_m < .001 and o.compressive_n >= self.limits["face_force_n"]:
            if self._blocked is None:
                self._blocked = o.time_s
            if o.time_s - self._blocked + 1e-10 >= self.limits["blocked_hold_s"]:
                self._abort("blocked_on_socket_face")
        else:
            self._blocked = None
        return self.state

    def finish(self):
        if self.config["mode"] == "follow_only" and self.outcome is None:
            return "tracking_completed", "follow_only"
        if self.state == "done":
            return self.outcome, self.reason
        reason = self.reason
        if self.state in {"release", "retreat", "reset"} and self.outcome != "failed":
            reason = "withdrawal_not_completed"
        if reason is None:
            reason = "insertion_depth_not_reached"
        self._set("failed", reason)
        return "failed", reason
