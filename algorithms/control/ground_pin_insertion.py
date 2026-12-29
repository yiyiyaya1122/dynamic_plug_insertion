"""Fixed-attitude dynamic ground-pin insertion with Y feedforward and selectable IBVS/PBVS."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from algorithms.control.y_follow import SingleAxisYFollower, YFollowerConfig
from algorithms.vision.ground_pin import rigid


SERVO_MODES = ("ibvs", "pbvs")
STOP_AT = ("follow", "preapproach", "near_hole", "pin_align", "pin_entry", "insert")
HOLD_STAGES = ("following_hold", "preapproach_hold", "aligned_hold", "inserted_following")
NEAR_STAGES = ("ibvs_approach", "pbvs_approach", "inserting",
               "preapproach_hold", "aligned_hold", "inserted_following")


@dataclass(frozen=True)
class InsertionConfig:
    follow_seconds: float = 1.5
    preapproach_gap_m: float = .05
    entry_gap_m: float = .003
    hold_gap_m: float = .015
    pin_entry_depth_m: float = .0015
    insertion_depth_m: float = .012
    insertion_hold_s: float = .5
    phase_timeout_s: float = 30.
    max_observation_age_s: float = .25
    max_prediction_s: float = .12
    pixel_tolerance: float = 1.5
    alignment_hold_s: float = .25
    metric_tolerance_m: float = .0015
    kp_s: float = 2.
    max_xy_speed_m_s: float = .025
    max_z_speed_m_s: float = .012
    approach_speed_m_s: float = .008
    insertion_speed_m_s: float = .002
    max_accel_m_s2: float = .08
    max_command_lead_m: float = .006
    workspace_half_m: tuple = (.10, .12, .06)
    servo_mode: str = "ibvs"
    stop_at: str = "insert"

    def validate(self):
        for name, value in self.__dict__.items():
            if name in ("workspace_half_m", "servo_mode", "stop_at"):
                continue
            values = np.asarray([value], float)
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(f"{name} must be finite and positive")
        half = np.asarray(self.workspace_half_m, float)
        if half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0):
            raise ValueError("workspace_half_m must contain three finite positive values")
        if self.preapproach_gap_m <= self.entry_gap_m:
            raise ValueError("Invalid workspace or approach gaps")
        if not self.entry_gap_m <= self.hold_gap_m <= self.preapproach_gap_m:
            raise ValueError("hold_gap_m must lie between the entry and preapproach gaps")
        if self.max_prediction_s > self.max_observation_age_s:
            raise ValueError("Prediction horizon must not exceed the observation-age limit")
        if self.stop_at in ("pin_entry","pin_align"):
            if self.servo_mode != "pbvs" or self.pin_entry_depth_m > .002 or self.pin_entry_depth_m >= self.insertion_depth_m:
                raise ValueError("Step 2 needs PBVS and a separate shallow pin depth of at most 2 mm")
        if self.servo_mode not in SERVO_MODES:
            raise ValueError("servo_mode must be ibvs or pbvs")
        if self.stop_at not in STOP_AT:
            raise ValueError("Unknown stop_at stage")


class GroundPinInsertion:
    """One controller owns all axes. Completion stays in synchronized following.

    Insertion depth is a geometric result, not a physical/electrical success
    classifier. Ground-pin alignment constrains Y/Z; the socket and tool
    attitudes are fixed by the task contract. IBVS uses the local image
    Jacobian. PBVS uses the metric pin-to-hole error in Base coordinates.
    """

    def __init__(self, config, reference):
        config.validate()
        self.cfg = config
        self.reference = reference
        self.tool_camera = rigid(reference["T_tool_camera"])
        self.reference_tool = rigid(reference["T_base_tool"])
        half = np.asarray(config.workspace_half_m, float)
        self.minimum = self.reference_tool[:3, 3]-half
        self.maximum = self.reference_tool[:3, 3]+half
        self.stage = "idle"
        self.reason = "not_started"
        self.observation = None
        self.follower = None
        self.command = None
        self.velocity = np.zeros(3)
        self.phase_started = None
        self.aligned_since = None
        self.depth_since = None
        self.depth_reached = False
        self.entry_frame = None
        self.entry_frames = 0

    @property
    def approach_stage(self):
        return "pbvs_approach" if self.cfg.servo_mode == "pbvs" else "ibvs_approach"

    def observe(self, observation, velocity_y):
        if self.observation is not None and observation.stamp <= self.observation[0].stamp:
            return
        self.observation = observation, float(velocity_y)
        if self.follower is not None:
            self.follower.update_observation(observation.stamp, observation.socket_base[1], velocity_y)

    def start(self, now, tool):
        tool = rigid(tool)
        if self.stage not in ("idle", "aborted", "stopped"):
            raise ValueError("A pipeline is already running")
        if self.observation is None or not 0 <= now-self.observation[0].stamp <= self.cfg.max_observation_age_s:
            raise ValueError("Fresh socket observation is required")
        self.check_tool(tool)
        tip_base = self._tip_base(self.observation[0])
        start_gap = self.observation[0].socket_base[0]-tip_base[0]
        if not self.cfg.entry_gap_m <= start_gap <= .15:
            raise ValueError("Start with a visible positive axial gap of 3 to 150 mm")
        if self.cfg.stop_at in ("pin_entry","pin_align"):
            if self.observation[0].entry_source != "pair_checked":
                raise ValueError("Step 2 must acquire the visible ground hole before occlusion")
            self.entry_frame = None
            self.entry_frames = 0
        if self.cfg.stop_at == "pin_align":
            # Use only the visible free-space window. This endpoint never commands X motion.
            if not .008 <= start_gap <= .030:
                raise ValueError("Lateral-only alignment needs 8–30 mm estimated clearance")
            if np.linalg.norm((self.observation[0].socket_base-tip_base)[1:]) > .003:
                raise ValueError("Initial lateral error exceeds the 3 mm correction window")
        self.alignment_start = now
        self.lateral_samples = []
        self.start_tool = tool.copy()
        self.command = tool.copy()
        self.velocity[:] = 0
        self.depth_reached = False
        self.depth_since = self.aligned_since = None
        obs, vy = self.observation
        self.follower = SingleAxisYFollower(tool[1, 3], tool[1, 3]-obs.socket_base[1], YFollowerConfig(
            kp_s=self.cfg.kp_s, max_speed_m_s=self.cfg.max_xy_speed_m_s,
            max_accel_m_s2=self.cfg.max_accel_m_s2, y_min_m=self.minimum[1], y_max_m=self.maximum[1],
            max_obs_age_s=self.cfg.max_observation_age_s, max_prediction_s=self.cfg.max_prediction_s,
            velocity_deadband_m_s=.0005, max_lead_m=self.cfg.max_command_lead_m))
        self.follower.update_observation(obs.stamp, obs.socket_base[1], vy)
        self.transition("following", now)

    def check_tool(self, tool):
        if np.any(tool[:3, 3] < self.minimum) or np.any(tool[:3, 3] > self.maximum):
            raise ValueError("Tool 0 left the taught workspace")
        angular = Rotation.from_matrix(self.reference_tool[:3, :3].T @ tool[:3, :3]).magnitude()
        if angular > np.deg2rad(1.):
            raise ValueError("Tool attitude differs from the taught fixed attitude")

    def transition(self, stage, now):
        self.stage, self.reason, self.phase_started = stage, "ok", now
        self.aligned_since = None

    def abort(self, reason):
        self.stage, self.reason = "aborted", reason
        self.velocity[:] = 0

    def stop(self):
        self.stage, self.reason = "stopped", "operator_stop"
        self.velocity[:] = 0

    def _tip_base(self, observation):
        if observation.tip_base is None:
            raise ValueError("Rigid ground-pin tip measurement is required")
        return np.asarray(observation.tip_base, float)

    def _tip_camera(self, observation):
        if observation.tip_camera is None:
            raise ValueError("Rigid ground-pin tip measurement is required")
        return np.asarray(observation.tip_camera, float)

    def _project_error(self, tool, target_base, gap, tip_camera):
        base_camera = tool @ self.tool_camera
        camera_base = np.linalg.inv(base_camera)
        socket_camera = (camera_base @ np.r_[target_base, 1])[:3]
        normal_camera = base_camera[:3, :3].T @ np.array([1., 0, 0])
        desired = np.asarray(tip_camera, float) + gap*normal_camera
        if min(socket_camera[2], desired[2]) <= .03:
            raise ValueError("Ground-pin projection is behind/too close to the camera")
        error = socket_camera[:2]/socket_camera[2] - desired[:2]/desired[2]
        K = np.asarray(self.reference["K"])
        return socket_camera, desired, error*np.array([K[0, 0], K[1, 1]])

    def _ibvs(self, tool, target_base, gap, tip_camera):
        # Work with normalized undistorted coordinates. The camera moves with the
        # tool, hence the minus sign in d(socket_camera)/d(tool_base).
        socket_camera, desired, pixel_error = self._project_error(tool, target_base, gap, tip_camera)
        base_camera = tool @ self.tool_camera
        x, y, z = socket_camera
        projection_jacobian = np.array([[1/z, 0, -x/z**2], [0, 1/z, -y/z**2]])
        jacobian = projection_jacobian @ (-base_camera[:3, :3].T[:, 1:3])
        if np.linalg.cond(jacobian) > 40:
            raise ValueError("Y/Z image servo is poorly observable at this view")
        error = socket_camera[:2]/z - desired[:2]/desired[2]
        correction = -self.cfg.kp_s*np.linalg.solve(jacobian, error)
        return correction, pixel_error

    def _pbvs(self, tip_base, target_base):
        lateral = target_base[[1, 2]]-tip_base[[1, 2]]
        correction = self.cfg.kp_s*lateral
        return correction, lateral

    def _aligned(self, pixel_error, lateral_error):
        if self.cfg.servo_mode == "pbvs":
            return bool(np.max(np.abs(lateral_error)) <= self.cfg.metric_tolerance_m)
        return bool(np.max(np.abs(pixel_error)) <= self.cfg.pixel_tolerance)

    def _hold_gap(self):
        if self.stage == "preapproach_hold" or self.cfg.stop_at == "preapproach":
            return self.cfg.hold_gap_m
        if self.stage == "aligned_hold" or self.cfg.stop_at == "near_hole":
            return self.cfg.entry_gap_m
        return None

    def step(self, now, dt, tool, *, entry_permitted=True):
        if self.stage in ("idle", "aborted", "stopped"):
            return {"stage": self.stage, "reason": self.reason, "command": None}
        try:
            if not .001 <= dt <= .15 or not np.isfinite(dt):
                raise ValueError("Servo tick delayed")
            tool = rigid(tool)
            self.check_tool(tool)
            obs, vy = self.observation
            age = now-obs.stamp
            if not -.01 <= age <= self.cfg.max_observation_age_s:
                raise ValueError("Socket observation expired")
            if self.stage not in HOLD_STAGES and now-self.phase_started > self.cfg.phase_timeout_s:
                raise ValueError("Pipeline phase timed out")
            target = obs.socket_base.copy()
            target[1] += vy*np.clip(age, 0, self.cfg.max_prediction_s)
            lateral_only = self.cfg.stop_at == "pin_align"
            shallow = self.cfg.stop_at in ("pin_entry","pin_align")
            tip_base = self._tip_base(obs)
            if shallow:
                if (obs.entry_source not in ("pair_checked","pair") or obs.plane_rms_m is None
                        or not np.isfinite(obs.plane_rms_m) or obs.plane_rms_m > .0025
                        or not np.isfinite(target).all() or not np.isfinite(vy)
                        or abs(vy) > self.cfg.max_xy_speed_m_s):
                    raise ValueError("Step 2 rejected socket measurement or target speed")
                if lateral_only:
                    if (obs.entry_source != "pair_checked" or obs.entry_check_m is None
                            or not 0 <= obs.entry_check_m <= .0008 or abs(vy) > .003
                            or abs(tool[0,3]-self.start_tool[0,3]) > .0006
                            or np.max(np.abs(tool[1:3,3]-self.start_tool[1:3,3])) > .0035):
                        raise ValueError("Lateral-only alignment lost hole consistency, speed or travel bounds")
                    if now-self.alignment_start > 6.:
                        raise ValueError("Lateral-only alignment timed out after 6 seconds")
                if age > self.cfg.max_prediction_s or (lateral_only and abs(vy) > .0015):
                    if (self.stage in ("inserting","inserted_following") or
                            (not lateral_only and (age > .20 or abs(vy) > .002))):
                        raise ValueError("Step 2 stale observation during motion or entry")
                    self.entry_frames = 0
                    self.aligned_since = None
                    self.velocity[:] = 0.
                    self.command[:3,3] = tool[:3,3]
                    if lateral_only:
                        self.command[0,3] = self.start_tool[0,3]
                        self.lateral_samples.clear()
                    # ServoP targets expire after 40 ms. Send nothing on stale data.
                    return dict(stage=self.stage,reason="waiting_for_fresh_frame",
                                command=None,age_s=age,axial_paused=True)
                # Predict the socket and use current, not exposure-time, wrist feedback.
                tip_base = (tool @ np.r_[self.reference["tip_in_tool_m"], 1])[:3]
                if not np.isfinite(tip_base).all():
                    raise ValueError("Invalid pin position")
            gap = float(target[0]-tip_base[0])
            if lateral_only:
                if not .007 <= gap <= .032:
                    raise ValueError("X clearance changed in lateral-only mode")
            insertion_depth = max(0., -gap)
            depth_goal = self.cfg.pin_entry_depth_m if shallow else self.cfg.insertion_depth_m
            if shallow and self.stage == "inserted_following" and insertion_depth < depth_goal-.0007:
                raise ValueError("Ground pin lost geometric engagement")
            if shallow and insertion_depth > depth_goal + .0007:
                raise ValueError("Ground pin exceeded the shallow entry limit")
            rates = np.zeros(3)
            pixel_error = None
            lateral_error = target[[1, 2]]-tip_base[[1, 2]]
            aligned = settled = False

            if shallow and self.stage in ("inserting", "inserted_following") and not entry_permitted:
                raise ValueError("S2 station moved or stop could not be verified")
            if shallow and self.stage == "following" and gap < self.cfg.entry_gap_m:
                raise ValueError("Step 2 started too close to the face")
            if lateral_only:
                # The panel is stationary in this local check. Reject depth spikes
                # by filtering base-frame hole coordinates, never the moving wrist.
                if not self.lateral_samples or self.lateral_samples[-1][0] != obs.stamp:
                    self.lateral_samples.append((obs.stamp,obs.socket_base.copy()))
                self.lateral_samples = [(t,p) for t,p in self.lateral_samples[-5:] if obs.stamp-t <= .18]
                target[1:] = np.median([p[1:] for _,p in self.lateral_samples], axis=0)
                rates[1:], lateral_error = self._pbvs(tip_base,target)
                aligned = bool(np.linalg.norm(lateral_error) <= .0006 and obs.plane_rms_m <= .002
                               and np.linalg.norm(obs.socket_base[1:]-tip_base[1:]) <= .0008)
                if self.entry_frame != obs.stamp:
                    self.entry_frames = self.entry_frames+1 if aligned else 0
                    self.entry_frame = obs.stamp
                self.aligned_since = (now if self.aligned_since is None else self.aligned_since) if aligned else None
                if (self.stage != "aligned_hold" and aligned and self.entry_frames >= 4
                        and now-self.aligned_since >= self.cfg.alignment_hold_s):
                    self.transition("aligned_hold", now)
                elif self.stage == "aligned_hold" and not aligned:
                    self.transition("pbvs_approach", now)
                # The start pose owns X; skip every axial stage.
                if self.stage == "following":
                    self.transition("pbvs_approach",now)
            elif self.stage in ("following", "following_hold"):
                follow = self.follower.step(now, dt, tool[1, 3])
                rates[1] = follow.v_cmd_m_s
                if follow.clamped_limit or follow.reason != "ok":
                    raise ValueError(f"Y follow stopped: {follow.reason}")
                synchronized = (follow.y_error_m is not None
                    and abs(follow.y_error_m) <= self.cfg.metric_tolerance_m
                    and abs(follow.v_cmd_m_s-vy) <= .002)
                self.aligned_since = (now if self.aligned_since is None else self.aligned_since) if synchronized else None
                if (self.stage == "following"
                        and now-self.phase_started >= self.cfg.follow_seconds
                        and self.aligned_since is not None
                        and now-self.aligned_since >= self.cfg.alignment_hold_s):
                    self.follower.y_offset_m = -float(tip_base[1]-tool[1, 3])
                    if self.cfg.stop_at == "follow":
                        self.transition("following_hold", now)
                    else:
                        self.transition(self.approach_stage if shallow else "coarse_approach", now)
            elif self.stage == "coarse_approach":
                follow = self.follower.step(now, dt, tool[1, 3])
                rates[1] = follow.v_cmd_m_s
                rates[2] = self.cfg.kp_s*(target[2]-tip_base[2])
                if gap > self.cfg.preapproach_gap_m:
                    rates[0] = self.cfg.kp_s*(gap-self.cfg.preapproach_gap_m)
                    close = (abs(gap-self.cfg.preapproach_gap_m) < self.cfg.metric_tolerance_m
                             and np.linalg.norm(lateral_error) < self.cfg.metric_tolerance_m)
                    if close:
                        self.transition(self.approach_stage, now)
                else:
                    # Already closer than the coarse gap: do not retract from a taught 15 mm pose.
                    self.transition(self.approach_stage, now)
            else:
                if self.cfg.servo_mode == "pbvs":
                    correction, lateral_error = self._pbvs(tip_base, target)
                    _, _, pixel_error = self._project_error(tool, target, gap, self._tip_camera(obs))
                    rates[1:] = correction
                else:
                    correction, pixel_error = self._ibvs(tool, target, gap, self._tip_camera(obs))
                    rates[1:] = correction
                rates[1] += vy
                aligned = self._aligned(pixel_error, lateral_error)
                if shallow:
                    aligned = bool(np.linalg.norm(lateral_error) <= .0006 and obs.plane_rms_m <= .002
                                   and (obs.entry_check_m is None or obs.entry_check_m <= .0008))
                    if not aligned:
                        self.entry_frames = 0
                    elif self.entry_frame != obs.stamp:
                        self.entry_frames += 1
                        self.entry_frame = obs.stamp
                self.aligned_since = (now if self.aligned_since is None else self.aligned_since) if aligned else None
                settled = aligned and self.aligned_since is not None and now-self.aligned_since >= self.cfg.alignment_hold_s
                if shallow:
                    settled = settled and self.entry_frames >= 4
                hold_gap = self._hold_gap()
                if self.stage in ("ibvs_approach", "pbvs_approach"):
                    target_gap = self.cfg.hold_gap_m if self.cfg.stop_at == "preapproach" else self.cfg.entry_gap_m
                    if settled:
                        rates[0] = min(self.cfg.approach_speed_m_s,
                                       self.cfg.kp_s*max(0., gap-target_gap))
                        if gap < target_gap-self.cfg.metric_tolerance_m:
                            rates[0] = max(-self.cfg.approach_speed_m_s,
                                           self.cfg.kp_s*(gap-target_gap))
                    if settled and abs(gap-target_gap) < (.0004 if shallow else self.cfg.metric_tolerance_m):
                        if self.cfg.stop_at == "preapproach":
                            self.transition("preapproach_hold", now)
                        elif self.cfg.stop_at == "near_hole":
                            self.transition("aligned_hold", now)
                        elif entry_permitted:
                            self.transition("inserting", now)
                        else:
                            rates[0] = 0.
                            self.velocity[0] = 0.
                            self.command[0,3] = tool[0,3]
                elif self.stage == "inserting":
                    if settled:
                        rates[0] = min(self.cfg.insertion_speed_m_s,
                                       self.cfg.kp_s*max(0., gap+depth_goal))
                    reached = insertion_depth >= depth_goal-(.00025 if shallow else self.cfg.metric_tolerance_m)
                    self.depth_since = (now if self.depth_since is None else self.depth_since) if reached and settled else None
                    if self.depth_since is not None and now-self.depth_since >= self.cfg.insertion_hold_s:
                        self.depth_reached = True
                        self.transition("inserted_following", now)
                elif self.stage in ("preapproach_hold", "aligned_hold", "inserted_following"):
                    if self.stage != "inserted_following" and hold_gap is not None and settled:
                        rates[0] = np.clip(self.cfg.kp_s*(gap-hold_gap),
                                           -self.cfg.approach_speed_m_s, self.cfg.approach_speed_m_s)
                    elif self.stage == "inserted_following":
                        rates[0] = 0.

            limits = np.array([self.cfg.approach_speed_m_s, self.cfg.max_xy_speed_m_s, self.cfg.max_z_speed_m_s])
            if lateral_only:
                limits[1:] = np.minimum(limits[1:], .002)
                if np.linalg.norm(lateral_error)>.0035:
                    raise ValueError("Lateral-only target moving too fast or outside local window")
            rates = np.clip(rates, -limits, limits)
            self.velocity += np.clip(rates-self.velocity, -self.cfg.max_accel_m_s2*dt, self.cfg.max_accel_m_s2*dt)
            # Pause axial advancement as soon as the selected alignment gate fails.
            if self.stage in NEAR_STAGES and not aligned:
                self.velocity[0] = min(0., self.velocity[0])
            if shallow:
                if self.stage == "inserting":
                    self.velocity[0] = min(self.velocity[0], .001, self.cfg.insertion_speed_m_s)
                elif self.stage == "pbvs_approach":
                    self.velocity[0] = min(self.velocity[0], self.cfg.approach_speed_m_s, .003)
                if self.stage in NEAR_STAGES and gap <= self.cfg.entry_gap_m and not aligned:
                    raise ValueError("Step 2 lost lateral alignment at the bore")
                if self.stage == "inserted_following" or (self.stage in NEAR_STAGES and not settled):
                    self.velocity[0] = 0.
                    self.command[0, 3] = tool[0, 3]
            next_position = self.command[:3, 3]+self.velocity*dt
            if shallow:
                # The actual Tool 0 feedback, not a queued setpoint, bounds remaining travel.
                clearance = gap + depth_goal if self.stage == "inserting" else gap-self.cfg.entry_gap_m
                next_position[0] = min(next_position[0], tool[0,3]+max(0.,clearance),
                                       tool[0,3]+.0004)
                if self.stage == "inserted_following":
                    next_position[0] = tool[0,3]
            if shallow and self.stage in ("inserting","pbvs_approach"):
                cap = min(.001,self.cfg.insertion_speed_m_s) if self.stage == "inserting" else .003
                next_position[0] = min(next_position[0], tool[0,3]+cap*dt)
            next_position = np.clip(next_position, tool[:3, 3]-self.cfg.max_command_lead_m,
                                    tool[:3, 3]+self.cfg.max_command_lead_m)
            if lateral_only:
                self.velocity[0] = 0.
                next_position[0] = self.start_tool[0,3]
                if (np.max(np.abs(next_position[1:]-self.start_tool[1:3,3]))>.003
                        or np.max(np.abs(next_position[1:]-tool[1:3,3]))>.0008):
                    raise ValueError("Lateral command exceeded the 3 mm window or feedback lead")
            if np.any(next_position < self.minimum) or np.any(next_position > self.maximum):
                raise ValueError("Command would leave the taught workspace")
            if np.linalg.norm(tool[:3, 3]-self.command[:3, 3]) > .012:
                raise ValueError("Robot is not following the commanded trajectory")
            self.command[:3, 3] = next_position
            return dict(stage=self.stage, reason=self.reason, command=self.command.copy(),
                        servo_mode=self.cfg.servo_mode, stop_at=self.cfg.stop_at,
                        gap_m=gap, geometric_depth_m=insertion_depth,
                        pin_entry_goal_m=depth_goal if shallow and not lateral_only else None,
                        axial_locked=lateral_only,
                        hole_source=obs.entry_source, independent_alignment_frames=self.entry_frames,
                        lateral_norm_m=float(np.linalg.norm(lateral_error)),
                        geometric_depth_reached=self.depth_reached, physical_success_verified=False,
                        pixel_error=None if pixel_error is None else pixel_error.tolist(),
                        lateral_error_m=lateral_error.tolist(),
                        velocity_command_m_s=self.velocity.tolist(), feedforward_y_m_s=vy, age_s=age)
        except (ValueError, np.linalg.LinAlgError) as error:
            self.abort(str(error))
            return {"stage": self.stage, "reason": self.reason, "command": None}
