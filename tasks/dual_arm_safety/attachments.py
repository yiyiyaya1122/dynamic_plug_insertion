"""Signed clearance for the connector and flexible cord at playback frames."""

import numpy as np


class AttachmentAudit:
    def __init__(self, plant, refiner, search_m=.005):
        self.plant = plant
        self.refiner = refiner
        self.search_m = search_m
        model = plant.model
        self.names = [model.geom(i).name for i in range(model.ngeom)]
        self.bodies = [model.body(int(b)).name for b in model.geom_bodyid]
        groups = []
        for product, cord in enumerate(plant.cords):
            plug = [geom for geom, name in enumerate(self.names) if name.startswith(f"plug_{product}_")]
            for label, moving in (("cord", [geom for _, geom in cord]), ("plug", plug),
                                  ("shuttles", [i for i, name in enumerate(self.names)
                                                if name.startswith(("shuttle_0_", "carriage_0"))])):
                others = [geom for geom, name in enumerate(self.names)
                          if not name.startswith(("plug_", "cord_geom_"))
                          and (label != "shuttles" or name.startswith(("shuttle_1_", "carriage_1")))]
                if label == "shuttles" and product:
                    continue
                groups.append((product, label, np.asarray(moving), np.asarray(others)))
        self.groups = groups
        self.aabb = model.geom_aabb.copy()
        self.cord_ids = np.asarray([geom for cord in plant.cords for _, geom in cord], dtype=int)
        self.samples = 0
        self.clearances = {}
        self.overlaps = {}

    def observe(self, stage):
        plant = self.plant
        model, data = plant.model, plant.data
        self.samples += 1
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        self.aabb[self.cord_ids, 5] = model.geom_size[self.cord_ids, :2].sum(axis=1)
        center = data.geom_xpos + np.einsum("nij,nj->ni", rotation, self.aabb[:, :3])
        extent = np.einsum("nij,nj->ni", np.abs(rotation), self.aabb[:, 3:])
        visible = model.geom_rgba[:, 3] > 0
        low, high = center - extent, center + extent
        for product, label, moving, fixed in self.groups:
            moving = moving[visible[moving]]
            if not moving.size:
                continue
            lower = low[moving].min(axis=0) - self.search_m
            upper = high[moving].max(axis=0) + self.search_m
            near_group = (high[fixed] >= lower).all(axis=1) & (low[fixed] <= upper).all(axis=1)
            fixed = fixed[near_group & visible[fixed]]
            left = np.repeat(moving, fixed.size)
            right = np.tile(fixed, moving.size)
            delta = np.maximum(
                0., np.abs(center[left] - center[right]) - extent[left] - extent[right],
            )
            nearby = (np.einsum("ij,ij->i", delta, delta) < self.search_m**2)
            owner = plant.owners[product][0]
            for a, b in zip(left[nearby], right[nearby]):
                first, second = self.names[a], self.names[b]
                if label == "cord" and second == f"washer_{product}_cord_gland":
                    continue
                if label == "plug" and first.endswith("_shell") and "gripper_jaw" in second:
                    # Jaws can retain or release the shell over several frames.
                    continue
                distance = plant.mujoco.mj_geomDistance(model, data, a, b, self.search_m, None)
                if abs(distance) <= .00005:
                    if label == "cord":
                        self.refiner.cache.pop(int(a), None)
                    distance = self.refiner.distance(int(a), int(b))
                if distance >= self.search_m:
                    continue
                entry = {"distance_m": distance, "pair": [first, second or self.bodies[b]],
                         "attachment": label, "owner": owner, "stage": stage, "time_s": float(data.time)}
                if label not in self.clearances or distance < self.clearances[label]["distance_m"]:
                    self.clearances[label] = entry
                if distance < -.0002:
                    key = (a, b)
                    if key not in self.overlaps or distance < self.overlaps[key]["distance_m"]:
                        self.overlaps[key] = entry

    def report(self):
        return {"samples": self.samples, "search_m": self.search_m, "max_penetration_m": .0002,
                "clearances": self.clearances,
                "overlaps": sorted(self.overlaps.values(), key=lambda item: item["distance_m"])}
