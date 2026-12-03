# Robot Workspace Analyzer

Run from the repository root via `python -m rwa`. The analyzer does not import ROS or modify the existing tracking or robot replay entry points.

- `rwa/robots/` registers model paths, provenance, frames, tool transforms and sourced limit overrides. `registry.py` also reads a local registry; built-in IDs win. `validation.py` reports asset paths and hashes, checks local FK/IK and numerical Jacobians, and only registers a local URDF after validation. Mesh lookup is not mesh parsing or collision checking.
- `model.py` evaluates a selected URDF serial chain (fixed, bounded revolute and prismatic joints) or the bundled Rizon MJCF hinge chain via its registry adapter. IK uses bounded local SciPy least squares. It is not a global reachability test. Generic MJCF/SRDF, mimic and continuous joints are not supported.
- `workspace.py` samples bounded joint configurations using uniform random or scrambled Halton points. It evaluates FK in batches, optionally across processes, and records sparse observed voxels. Each sample retains its TCP pose, joint vector and voxel index.
- `task.py` runs fixed-orientation IK on explicit base-frame points, seeding each point from the last successful solution. This does not prove continuity. `view.py` serves local Viser point clouds or renders PNG slices without a display server.
- `compare.py` uses one `ToolSpec` with optional per-model flange adapters and base placements. It transforms FK samples into the shared world frame before voxelization and transforms world task poses back into each base for IK. `membership.npz` stores sorted world voxel IDs and a Boolean membership column per robot; slices and reports count sampled occupancy, not true reachable volume. Tool mass, inertia and collision fields are metadata only.
- `speed.py` uses the TCP Jacobian at a supplied configuration. It maximizes a fixed-orientation directional speed or minimizes peak joint-rate utilization for one complete twist. Results apply only to the instantaneous model rate constraints; missing rates are not inferred.

Transforms map local coordinates into the reference frame: `T_base_tcp = T_base_flange @ T_flange_tcp`. Quaternions use `xyzw`, Jacobians are at TCP and expressed in base axes with linear rows before angular rows. Positions and prismatic joints use meters; revolute joints use radians. Joint order runs from base to flange. The bundled tool translation is the existing workcell's nominal 120 mm, not a measured flange calibration.

`workspace.npz` stores `points_m`, `quat_xyzw`, `q`, `voxels` (signed integer triples), `counts`, and `sample_voxel` (row index into `voxels`). `metadata.json` records the model hash, sampling parameters, frame definitions and capability status. Voxel IDs use `floor(point_m / resolution_m)` with the base origin as grid origin. Unobserved voxels are not classified unreachable.

Standalone workspaces use the robot-base grid and remain compatible with the station overlay. Comparison workspaces are marked `comparison_world` and cannot be exported directly to the existing station scene. Collision, continuous IK, and dynamic insertion window analysis are not implemented in this version.
