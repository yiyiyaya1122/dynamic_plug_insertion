"""Offline-only scoring of actual seating and modeled release."""

from collections.abc import Mapping

from tasks.dynamic_insertion.criteria import geometric_success


class GroundTruthEvaluator:
    def __init__(self, config):
        self.config = config
        self._start = None
        self.seated = False
        self.release_while_seated = None
        self.modeled_pose_retained = None

    def update(self, row: Mapping) -> None:
        time_s = row["time_s"]
        if row["plug_released"]:
            self.modeled_pose_retained = bool(row["plug_blades_fit"]) and geometric_success(
                min(row["plug_blade_tip_depths_m"]), row["plug_radial_error_m"], row["plug_tilt_rad"], self.config,
            )
            if self.release_while_seated is None:
                self.release_while_seated = self.modeled_pose_retained and self.seated
            return
        geometry_inside = row["blades_fit"] and geometric_success(
            row["tip_depth_m"], row["radial_error_m"], row["tilt_rad"], self.config,
        )
        if geometry_inside:
            if self._start is None:
                self._start = time_s
            self.seated |= time_s - self._start + 1e-10 >= self.config["success"]["hold_s"]
        else:
            self._start = None

    def finish(self, online_seated: bool) -> dict:
        if self.config["mode"] == "follow_only":
            return {"applicable": False}
        classification = {
            (True, True): "true_positive",
            (True, False): "false_positive",
            (False, True): "false_negative",
            (False, False): "true_negative",
        }[(online_seated, self.seated)]
        return {
            "applicable": True,
            "classification": classification,
            "physical_seating_verified": self.seated,
            "online_seating_verified": online_seated,
            "release_while_physically_seated": self.release_while_seated,
            "modeled_pose_retained": self.modeled_pose_retained,
            "retention_model": "kinematic_retention",
        }
