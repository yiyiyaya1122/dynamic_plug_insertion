"""One comparison figure for a vision run."""

from pathlib import Path

import numpy as np


def save_vision_plot(run_dir, output, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    streams = np.load(Path(run_dir) / "streams.npz")
    time = np.asarray(streams["time_s"])
    figure, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(time, streams["socket_position_m"][:, 1], label="socket Y truth")
    axes[0].plot(time, streams["tcp_position_m"][:, 1], label="TCP Y")
    axes[0].plot(time, streams["vision_position_m"], label="vision hole Y")
    axes[0].set_ylabel("m")
    axes[0].legend(loc="best")
    axes[1].plot(time, streams["socket_velocity_m_s"][:, 1], label="socket velocity truth")
    axes[1].plot(time, streams["vision_velocity_m_s"], label="vision velocity")
    invalid = streams["vision_valid"] < 0.5
    if invalid.any():
        axes[1].scatter(time[invalid], np.zeros(invalid.sum()), s=8, label="invalid")
    axes[1].set_ylabel("m/s")
    axes[1].legend(loc="best")
    axes[2].plot(time, streams["tcp_position_m"][:, 1] - streams["socket_position_m"][:, 1], label="TCP - socket Y")
    axes[2].set_ylabel("m")
    axes[2].set_xlabel("s")
    axes[2].legend(loc="best")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output)
    streams.close()
