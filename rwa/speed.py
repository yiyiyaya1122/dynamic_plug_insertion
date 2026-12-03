"""Instantaneous TCP velocity screening, not trajectory verification."""

import numpy as np
from scipy.optimize import linprog

from .model import vector


def screen_speed(model, q, *, direction=None, twist=None):
    """Maximize fixed-orientation speed or minimize utilization for a full twist."""
    if (direction is None) == (twist is None):
        raise ValueError("Provide exactly one direction or twist")
    q = vector(q, len(model.limits))
    if not model.within_limits(q):
        raise ValueError("Speed screening configuration is outside joint limits")
    directional = direction is not None
    if directional:
        direction = vector(direction, 3)
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Expected a nonzero direction with finite norm")
        target = np.r_[direction / norm, np.zeros(3)]
    else:
        target = vector(twist, 6)

    limits = np.asarray(model.velocity_limits, dtype=float)
    report = dict(
        scope="instantaneous_model_joint_rate_limits_only",
        frame="robot_base",
        q=q.tolist(),
        joint_names=model.joint_names,
        velocity_limits=model.velocity_limits,
        mode="directional" if directional else "twist",
        **(
            {"direction": target[:3].tolist()}
            if directional
            else {"desired_twist": target.tolist()}
        ),
    )
    if not np.all(np.isfinite(limits) & (limits > 0)):
        return dict(
            report, status="unavailable", reason="missing_joint_velocity_limits"
        )

    jacobian = model.jacobian(q)
    rate_matrix = jacobian * limits
    n = len(q)
    objective = np.r_[np.zeros(n), -1 if directional else 1]
    if directional:
        solution = linprog(
            objective,
            A_eq=np.column_stack((rate_matrix, -target)),
            b_eq=np.zeros(6),
            bounds=[(-1, 1)] * n + [(0, None)],
            method="highs",
        )
    else:
        # Minimize peak utilization, allowing values above 1 to quantify shortfall.
        solution = linprog(
            objective,
            A_eq=np.column_stack((rate_matrix, np.zeros(6))),
            b_eq=target,
            A_ub=np.column_stack((np.vstack((np.eye(n), -np.eye(n))), -np.ones(2 * n))),
            b_ub=np.zeros(2 * n),
            bounds=[(None, None)] * n + [(0, None)],
            method="highs",
        )
    if not solution.success:
        status = (
            "twist_outside_jacobian_range"
            if not directional and solution.status == 2
            else "solver_failed"
        )
        return dict(
            report,
            status=status,
            solver_status=solution.status,
            message=solution.message,
        )

    utilization = np.abs(solution.x[:n])
    peak = float(utilization.max())
    rates = solution.x[:n] * limits
    speed = float(solution.x[-1]) if directional else None
    achieved = jacobian @ rates
    residual = float(
        np.max(np.abs(achieved - (speed * target if directional else target)))
    )
    tolerance = 1e-7
    if residual > tolerance or (directional and peak > 1 + tolerance):
        status = "solver_residual_exceeded"
    elif peak > 1 + tolerance:
        status = "infeasible_under_model_rate_limits"
    else:
        status = "optimal" if directional else "feasible_under_model_rate_limits"
    return dict(
        report,
        status=status,
        solver_status=solution.status,
        max_speed_m_s=speed,
        joint_rates=rates.tolist(),
        joint_utilization=utilization.tolist(),
        peak_utilization=peak,
        achieved_twist=achieved.tolist(),
        residual_inf=residual,
        bottleneck_joints=[
            name
            for name, value in zip(model.joint_names, utilization)
            if peak > tolerance and abs(value - peak) <= tolerance
        ],
    )
