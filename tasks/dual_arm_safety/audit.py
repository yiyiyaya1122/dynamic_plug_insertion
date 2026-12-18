"""Sample actual joint and signed geometry clearances at every physics step."""

from collections import Counter

import numpy as np

from tasks.dual_arm_safety.attachments import AttachmentAudit


class DistanceRefiner:
    """Resolve ambiguous near-zero results with CAD triangles and exact primitive dimensions."""

    def __init__(self, plant):
        import coal

        self.coal = coal
        self.plant = plant
        self.cache = {}
        self.request = coal.DistanceRequest()
        self.request.enable_signed_distance = True
        self.samples = 0

    def shape(self, geom):
        if geom in self.cache:
            return self.cache[geom]
        model = self.plant.model
        types = self.plant.mujoco.mjtGeom
        kind = model.geom_type[geom]
        x, y, z = model.geom_size[geom]
        coal = self.coal
        if kind == types.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            vertices = model.mesh_vert[v:v + model.mesh_vertnum[mesh]]
            faces = model.mesh_face[f:f + model.mesh_facenum[mesh]]
            points, triangles = coal.StdVec_Vec3s(), coal.StdVec_Triangle()
            for vertex in vertices:
                points.append(vertex.astype(float))
            for face in faces:
                triangles.append(coal.Triangle(*map(int, face)))
            shape = coal.BVHModelOBBRSS()
            shape.beginModel(len(faces), len(vertices))
            shape.addSubModel(points, triangles)
            shape.endModel()
        elif kind == types.mjGEOM_BOX:
            shape = coal.Box(2*x, 2*y, 2*z)
        elif kind == types.mjGEOM_CYLINDER:
            shape = coal.Cylinder(x, 2*y)
        elif kind == types.mjGEOM_SPHERE:
            shape = coal.Sphere(x)
        elif kind == types.mjGEOM_CAPSULE:
            shape = coal.Capsule(x, 2*y)
        else:
            raise ValueError(f"No audited collision shape for geom {geom} type {kind}")
        self.cache[geom] = shape
        return shape

    def distance(self, a, b):
        data = self.plant.data
        coal = self.coal
        poses = [coal.Transform3s(data.geom_xmat[i].reshape(3, 3), data.geom_xpos[i]) for i in (a, b)]
        self.samples += 1
        return float(coal.distance(self.shape(a), poses[0], self.shape(b), poses[1],
                                   self.request, coal.DistanceResult()))


class TrajectoryAudit:
    def __init__(self, plant, search_m=.015):
        self.plant = plant
        self.search_m = search_m
        self.refiner = DistanceRefiner(plant)
        self.attachments = AttachmentAudit(plant, self.refiner)
        model = plant.model
        self.names = [model.geom(i).name for i in range(model.ngeom)]
        self.bodies = [model.body(int(body)).name for body in model.geom_bodyid]
        groups = [[], []]
        fixtures = []
        for i, (name, body) in enumerate(zip(self.names, self.bodies)):
            if body.startswith(("r1_", "r2_")):
                groups[body.startswith("r2_")].append(i)
            elif name.startswith(("floor", "belt_rail_", "leg_", "roller_", "test_rail_",
                                  "carriage_", "guard_", "washer_", "loop_", "returned_", "shuttle_",
                                  "upper_", "tester", "fence_", "r1_pedestal", "r2_pedestal")):
                # Fine connector strips lie inside the socket housing envelope.
                if "_cn3_" not in name and "_parked_" not in name and "_cord_" not in name:
                    fixtures.append(i)
        if not all(groups) or not fixtures:
            raise ValueError("Both arm models and the workcell geometry are needed for the clearance audit")

        def joint_body(geom):
            body = int(model.geom_bodyid[geom])
            while model.body_jntnum[body] == 0:
                parent = int(model.body_parentid[body])
                if parent == 0:
                    break
                body = parent
            return body

        pairs = [(a, b, "arms") for a in groups[0] for b in groups[1]]
        for k, group in enumerate(groups, 1):
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    left, right = joint_body(a), joint_body(b)
                    if left != right and model.body_parentid[left] != right and model.body_parentid[right] != left:
                        pairs.append((a, b, f"r{k}_self"))
                for b in fixtures:
                    mounted_base = model.body_jntnum[model.geom_bodyid[a]] == 0 and self.bodies[a].endswith(("base", "base_link"))
                    if mounted_base and self.names[b] == f"r{k}_pedestal":
                        continue
                    pairs.append((a, b, f"r{k}_fixture"))
        # Retain the ring workcell checks between the shuttles, conveyor and supports.
        shuttles = [i for i in fixtures if self.names[i].startswith(("shuttle_", "carriage_"))]
        washers = [i for i in fixtures if self.names[i].startswith(("washer_", "loop_washer_", "returned_"))]
        conveyor = [i for i in fixtures if self.names[i].startswith(("belt_rail_", "roller_", "leg_"))]
        workbench = [i for i in fixtures if self.names[i].startswith(("test_table_", "test_rail_", "test_dragchain_"))]
        for a in shuttles:
            for b in washers:
                pairs.append((a, b, "shuttle_washer"))
            for b in conveyor:
                pairs.append((a, b, "shuttle_conveyor"))
        for a in workbench:
            for b in conveyor:
                pairs.append((a, b, "table_conveyor"))
            for b in washers:
                pairs.append((a, b, "table_washer"))
        geom_ids = sorted({geom for a, b, _ in pairs for geom in (a, b)})
        offsets = {geom: i for i, geom in enumerate(geom_ids)}
        self.geom_ids = np.asarray(geom_ids, dtype=int)
        self.pairs = pairs
        self.left = np.array([offsets[a] for a, _, _ in pairs])
        self.right = np.array([offsets[b] for _, b, _ in pairs])
        self.aabb = model.geom_aabb[self.geom_ids].copy()
        self.stages = {}
        self.collisions = {}
        self.counts = Counter()
        self.frames = []
        self.times = []
        self.joint_bounds = {}
        self.separation = {}
        self.bounds = None

    def observe(self, stage, active_cycle):
        plant = self.plant
        model, data = plant.model, plant.data
        plant.mujoco.mj_fwdPosition(model, data)

        phase = self.stages.setdefault(stage, {"minimum_distance_m": None, "minimum_joint_margin_rad": None,
                                               "physics_samples": 0, "collision_samples": 0})
        phase["physics_samples"] += 1
        capture = []
        for name, arm in plant.arms.items():
            angles = data.qpos[arm.qpos].copy()
            capture.append(angles)
            bound = self.joint_bounds.setdefault(
                name, [arm.limits, angles.copy(), angles.copy(), np.zeros_like(angles)],
            )
            np.minimum(bound[1], angles, out=bound[1])
            np.maximum(bound[2], angles, out=bound[2])
            np.maximum(bound[3], np.abs(data.qvel[arm.dofs]), out=bound[3])
            margin = float(np.min(np.minimum(angles - arm.limits[:, 0], arm.limits[:, 1] - angles)))
            previous = phase["minimum_joint_margin_rad"]
            if previous is None or margin < previous:
                phase["minimum_joint_margin_rad"] = margin
        self.times.append(float(data.time))
        self.frames.append(np.concatenate(capture))

        rotation = data.geom_xmat[self.geom_ids].reshape(-1, 3, 3)
        center = data.geom_xpos[self.geom_ids] + np.einsum("nij,nj->ni", rotation, self.aabb[:, :3])
        extent = np.einsum("nij,nj->ni", np.abs(rotation), self.aabb[:, 3:])
        # Cache only the broad phase. Rebuild whenever any current AABB
        # leaves its padded envelope, including jaw travel or a loop reset.
        low, high = center - extent, center + extent
        if (self.bounds is None or np.any(low < self.bounds[0])
                or np.any(high > self.bounds[1])):
            lower, upper = low - .025, high + .025
            self.bounds = lower, upper
            candidates = np.arange(len(self.pairs))
            for axis in range(3):
                left, right = self.left[candidates], self.right[candidates]
                mask = ((lower[left, axis] <= upper[right, axis] + self.search_m)
                        & (lower[right, axis] <= upper[left, axis] + self.search_m))
                candidates = candidates[mask]
            self.candidates = candidates
        left, right = self.left[self.candidates], self.right[self.candidates]
        delta = np.maximum(0., np.abs(center[left] - center[right]) - extent[left] - extent[right])
        close = self.candidates[np.einsum("ij,ij->i", delta, delta) < self.search_m**2]
        probe_is_active = bool(model.geom_contype[plant.probe_tip])
        expected_probe = {plant.probe_tip, plant.metal[active_cycle]}
        any_collision = False
        for index in close:
            left, right, category = self.pairs[index]
            if model.geom_rgba[right, 3] == 0:
                continue
            if ((not probe_is_active) and (left in (plant.probe_tip, plant.probe_shaft)
                                          or right in (plant.probe_tip, plant.probe_shaft))):
                continue
            if probe_is_active and {left, right} == expected_probe:
                continue
            distance = plant.mujoco.mj_geomDistance(model, data, left, right, self.search_m, None)
            if abs(distance) <= .00005:
                distance = self.refiner.distance(left, right)
            if distance >= self.search_m:
                continue
            pair = [self.label(left), self.label(right)]
            old = phase["minimum_distance_m"]
            if old is None or distance < old:
                phase.update(minimum_distance_m=distance, nearest_pair=pair)
            entry = {"distance_m": distance, "pair": pair, "stage": stage, "time_s": float(data.time),
                     "cycle": active_cycle + 1, "category": category}
            if category not in self.separation or distance < self.separation[category]["distance_m"]:
                self.separation[category] = entry
            if distance <= 1e-5:
                any_collision = True
                self.counts[index] += 1
                if index not in self.collisions or distance < self.collisions[index]["distance_m"]:
                    self.collisions[index] = entry
        phase["collision_samples"] += any_collision

    def label(self, geom):
        return self.names[geom] or f"{self.bodies[geom]}/geom[{geom}]"

    def report(self):
        bounds = {}
        for name, (limits, minimum, maximum, velocity) in self.joint_bounds.items():
            arm = self.plant.arms[name]
            bounds[name] = [
                {"joint": joint, "min_observed_rad": float(low), "max_observed_rad": float(high),
                 "limits_rad": limit.tolist(), "margin_rad": float(min(low - limit[0], limit[1] - high)),
                 "peak_abs_velocity_rad_s": float(speed)}
                for joint, limit, low, high, speed in zip(arm.names, limits, minimum, maximum, velocity)
            ]
        collisions = sorted(
            ({**info, "samples": self.counts[index]} for index, info in self.collisions.items()),
            key=lambda info: info["distance_m"],
        )
        limits_ok = bool(bounds) and all(joint["margin_rad"] >= -1e-6 for arm in bounds.values() for joint in arm)
        return {"joint_limits_ok": limits_ok, "collision_free_at_samples": not collisions,
                "physics_samples": len(self.frames), "sample_period_s": self.plant.config["physics_period_s"],
                "distance_search_m": self.search_m, "minimum_clearance_required_m": 1e-5,
                "distance_refinement_pair_samples": self.refiner.samples,
                "joint_bounds": bounds, "phase_clearances": self.stages,
                "category_clearances": self.separation, "collisions": collisions,
                "attachment_clearance": self.attachments.report()}
