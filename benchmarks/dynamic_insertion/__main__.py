"""Compare PID and velocity-feedforward PID. backend=mujoco."""

from tasks.dynamic_insertion.runner import run_comparison


def main():
    summary = run_comparison("scenarios/dynamic_insertion/compare.yaml")
    for name, payload in summary["controllers"].items():
        metrics = payload["metrics"]
        print(
            f"backend: mujoco  {name}: conveyor RMSE {metrics['conveyor_position_rmse_m'] * 1000:.2f} mm, "
            f"velocity RMSE {metrics['relative_velocity_rmse_m_s'] * 1000:.2f} mm/s, "
            f"outcome {metrics['outcome']}"
        )


if __name__ == "__main__":
    main()
