"""Inextensible geometric lead with slack stored on the exposed drum."""

import numpy as np
from scipy.interpolate import PchipInterpolator


def route(start, end, segments, rear_edge_x, rim_z, exit_direction, length):
    """Lay out a continuous service bend, then spend the remaining length on the drum.

    Both ends move in world coordinates. Slack is a transverse S on the drum,
    not extra cable generated as the hand travels. No forces are applied.
    """
    x, y, z = start
    a, b, h = end
    # The relief points across the drum at pickup and down at insertion.
    down = np.clip(-exit_direction[2], 0., 1.)
    side = down * np.clip((rim_z + .074 - h) / .16, 0., 1.)
    lead = end + .029 * exit_direction
    edge = max(rear_edge_x - .029, a + .039)
    edge_h = max(rim_z + .021, h + .006 - .095 * down)
    edge_y = (1 - down) * b + down * (y - .064)
    near = np.array([edge, edge_y, edge_h])
    parked = np.clip((a - (rear_edge_x - .015)) / .055, 0., 1.)
    near += parked * np.array([-.013, -.017, -.035])
    # Pass behind the lower fascia and outside the moving carriage, then
    # curl up under the strain relief. Blend the bend out on the way up.
    bend = np.array([a + .025, b + .088, h - .041])
    under = np.array([a, b + .066, h - .052])
    offset = .089 - .002 * np.clip((a - .266) / .050, 0., 1.)
    mid = np.array([a + .062, b + offset, min(rim_z - .044, h + .083)])
    tail = np.array([near, mid, bend, under, lead, end])
    tail[1:4] = side * tail[1:4] + (1 - side) * np.linspace(near, lead, 5)[1:4]

    # Sample several candidates together. The short range of the service
    # bend is absorbed by spreading or drawing in the waves of the lead.
    def layouts(amplitudes):
        guides = np.empty((len(amplitudes), 8 + len(tail), 3))
        guides[:, 0] = start
        guides[:, 8:] = tail
        # Loose lead sags in the side channel between the rim and drum.
        sag = np.maximum(0., amplitudes - .062) * 2.8
        for i, (dx, sign) in enumerate(((.117, -1), (.280, 1)), 1):
            guides[:, i, 0] = x - dx
            guides[:, i, 1] = y - .155 + sign * amplitudes
            guides[:, i, 2] = rim_z - .009
        guides[:, 3] = [x - .390, y - .189, rim_z - .008]
        guides[:, 4] = [x - .477, y - .250, rim_z - .003]
        guides[:, 5] = [x - .478, y - .264, rim_z - .003]
        guides[:, 6] = [x - .493, y - .222, rim_z - .003]
        guides[:, 5:7, 2] -= sag[:, None]
        guides[:, 7] = [x - .492, y - .215, rim_z + .020]
        guides[:, 7] += parked * np.array([.003, -.023, -.077])
        # Use a single interpolation parameter for all candidates.
        knots = np.arange(guides.shape[1])
        dense = PchipInterpolator(knots, guides, axis=1)(np.linspace(0, knots[-1], segments*5+1))
        arc = np.cumsum(np.linalg.norm(np.diff(dense, axis=1), axis=2), axis=1)
        result = []
        for points, distances in zip(dense, arc):
            sampled = np.linspace(0, distances[-1], segments+1)
            result.append(np.stack([np.interp(sampled, np.r_[0., distances], axis)
                                    for axis in points.T], axis=1))
        paths = np.array(result)
        return paths, np.linalg.norm(np.diff(paths, axis=1), axis=2).sum(axis=1)

    amplitudes = np.linspace(0., .179, 7)
    paths, lengths = layouts(amplitudes)
    for _ in range(12):
        if length <= lengths[0]:
            return paths[0]
        if length >= lengths[-1]:
            return paths[-1]
        k = np.searchsorted(lengths, length)
        estimate = np.interp(length, lengths, amplitudes)
        path, actual = layouts(np.array([estimate]))
        if abs(actual[0]-length) < .00012:
            break
        amplitudes = np.insert(amplitudes, k, estimate)
        lengths = np.insert(lengths, k, actual[0])
        paths = np.insert(paths, k, path[0], axis=0)
    return path[0]
