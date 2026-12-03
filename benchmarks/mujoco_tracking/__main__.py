"""Score MuJoCo follow from the actual TCP and the physical socket. backend=mujoco."""

import argparse

from tasks.dynamic_insertion.runner import run_scenario


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["insertion_bench", "station"], default="insertion_bench")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    result = run_scenario(
        "scenarios/dynamic_insertion/follow.yaml",
        args.output,
        seed=args.seed,
        scene=args.scene,
    )
    metrics = result["metrics"]
    print(
        f"backend: {metrics['backend']}  execution: {metrics['execution']}  scene: {metrics['scene']}\n"
        f"controller: pid_velocity_feedforward  seed: {args.seed}\n"
        f"TCP-to-socket RMSE {metrics['conveyor_position_rmse_m'] * 1000:.3f} mm "
        f"over {metrics['tracking_window_s'][0]:.2f}–{metrics['tracking_window_s'][1]:.2f} s\n"
        f"relative velocity RMSE {metrics['relative_velocity_rmse_m_s'] * 1000:.3f} mm/s\n"
        f"outcome {metrics['outcome']} ({metrics['reason']})\n"
        f"{result['output']}"
    )
    return result


if __name__ == "__main__":
    main()
