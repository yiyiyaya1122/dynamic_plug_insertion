"""Basic local point-cloud viewer and headless workspace slices."""

from threading import Event

import numpy as np


def serve(data, metadata, port: int) -> None:
    import viser

    server = viser.ViserServer(host="127.0.0.1", port=port, label=metadata["robot"])
    try:
        server.scene.add_point_cloud(
            "/workspace",
            data["points_m"].astype(np.float32),
            colors=(0.16, 0.62, 0.85),
            point_size=0.006,
        )
        Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def slice_png(data, metadata, axis: str, at: float, output) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    size = metadata["resolution_m"]
    voxels = data["voxels"]
    normal = "xyz".index(axis)
    axes = [i for i in range(3) if i != normal]
    selected = voxels[:, normal] == np.floor(at / size)
    centers = (voxels[selected] + 0.5) * size
    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    if len(centers):
        cells = ax.scatter(
            centers[:, axes[0]],
            centers[:, axes[1]],
            c=data["counts"][selected],
            marker="s",
        )
        figure.colorbar(cells, ax=ax, label="Samples in voxel")
    else:
        ax.text(0.5, 0.5, "No sampled voxels", transform=ax.transAxes, ha="center")
    ax.set(
        xlabel=f"{'xyz'[axes[0]]} [m]",
        ylabel=f"{'xyz'[axes[1]]} [m]",
        aspect="equal",
        title=f"{metadata['robot']}: {axis} slice at {at:g} m",
    )
    figure.savefig(output)
