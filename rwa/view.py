"""Headless workspace slices. The station page displays the interactive cloud."""

import numpy as np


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
