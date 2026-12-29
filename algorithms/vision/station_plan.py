"""Station approach with an explicit, stationary wide-to-near checkpoint."""
import numpy as np

from algorithms.vision.panel_view import MARGIN
from algorithms.vision.static_socket import coarse_step

CHECKPOINT_MM = 40.


class StationPlan:
    def __init__(self, target):
        if not np.isfinite(target) or not 15 <= target <= 100:
            raise ValueError("孔前间距必须为 15–100 mm")
        self.target = target
        self.near_origin = None
        self.near_start = 0.
        self.near_legs = 0
        self.checkpoint_stamp = None

    def step(self, estimate, origin, socket, travel, residual, view):
        current = view.margin(np.zeros(3)) if view is not None else np.nan
        if not np.isfinite(current) or current < MARGIN:
            raise ValueError("当前面板视野无效")
        if estimate["standoff_mm"] != self.target:
            raise ValueError("运动过程中目标间距改变")
        tool = np.asarray(estimate["T_base_tool0"])
        short = self.target < CHECKPOINT_MM
        # A restarted single-step run can already be inside the near envelope.
        inside = travel == 0 and estimate["gap_mm"] < CHECKPOINT_MM-1
        if self.near_origin is None:
            if not short or not inside:
                # The wide planner uses only gap, lateral error and standoff
                # to compute the leg. Give it the guarded intermediate target.
                wide = dict(estimate, standoff_mm=max(CHECKPOINT_MM, self.target))
                phase, goal = coarse_step(wide, origin, socket, travel, residual,
                                          wide=True, view=view)
                if phase != "hold" or not short:
                    return phase, goal
            else:
                # Validate the initial near pose without issuing a command.
                coarse_step(estimate, origin, socket, travel, residual)
            self.near_origin = tool.copy()
            self.near_start = travel
            self.checkpoint_stamp = estimate["stamp"]
            return "checkpoint", None

        if not estimate["stamp"] > self.checkpoint_stamp:
            raise ValueError("近场需要更新的静止观测")
        if self.near_legs == 0:
            if (np.linalg.norm(tool[:3,3]-self.near_origin[:3,3]) > .0005
                    or estimate["gap_mm"] > CHECKPOINT_MM+1):
                raise ValueError("切换近场前位姿或间隙变化，请重新定位")
        if np.trace(np.asarray(origin)[:3,:3].T @ tool[:3,:3]) < 1+2*np.cos(np.deg2rad(.5)):
            raise ValueError("相对全程起点姿态变化超限")
        phase, goal = coarse_step(estimate, self.near_origin, socket, travel-self.near_start, residual)
        if goal is None:
            return phase, None
        delta = (goal[:3,3]-tool[:3,3])*1000
        margin = view.margin(delta)
        if not np.isfinite(margin) or margin < MARGIN:
            raise ValueError("近场面板视野余量不足")
        if (self.near_legs >= 12 or travel+np.linalg.norm(delta) > 460
                or np.linalg.norm(goal[:3,3]-np.asarray(origin)[:3,3]) > .335):
            raise ValueError("近场段数或全程行程超限")
        self.near_legs += 1
        return "near_"+phase, goal
