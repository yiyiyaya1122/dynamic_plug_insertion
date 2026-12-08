# Robot Workspace Analyzer implementation plan

The thirteen-tool roadmap and the two manipulation tasks are tracked in `docs/TOOLKIT.md`. The phases below remain the workspace analyzer plan.

## Phase 2 baseline and delivery gates

| Baseline | Status | Increment |
| --- | --- | --- |
| Named Conda, serial FK/IK/Jacobian, sampling, NPZ, Viser, station replay | Completed | Preserve 7-test baseline and verify native dependencies in the same environment |
| Model registry and provenance | Partial | Schema, missing-asset reporting, import, active-joint and numerical validation |
| Unified comparison and motion analysis | Missing | Shared voxel grid, slices, task poses, directional and combined speed LP |
| Dynamic insertion and mount optimization | Missing | Sampled continuous-IK screening before any installation ranking |
| Exact FT mapping, verified PULSA calibration, collision setup and some limits | Blocked | Record provenance gaps; do not certify unsupported hardware or checks |

| Phase | Scope | Acceptance |
| --- | --- | --- |
| 1 | Isolated Conda environment, registry, FK/IK/Jacobian, workspace sampling, NPZ, CLI and visualization | Generate, reload and visualize workspaces for a 7-axis and a 6-axis model; check FK/IK, Jacobian and voxels numerically |
| 2 | Orientation maps, manipulability, collision and continuous IK for dynamic insertion | Compute screened task intervals and explain rejected intervals; distinguish unavailable checks from passes |
| 3 | Directional and combined motion capability | Validate joint-speed utilization; add acceleration and torque only with sourced limits and dynamics |
| 4 | Base placement and robot comparison | Rank installation candidates on the same task and assumptions |
| 5 | Multi-branch IK, advanced simulation and benchmark export | Verify against trusted simulator or measured data |

Phase 1 uses existing repository model assets without changing their license or provenance. The agreed named Conda environment replaces Pixi. The first task check is pose-only; it cannot certify dynamic insertion.

## Phase 2 increment verification

- The isolated editable CLI installed successfully, `pip check` passed, and pytest passed 11 tests. CLI validation passed for all three bundled assets; local import was exercised against PULSA 7 with a temporary registry.
- At seed 7, 25 mm and 12,000 Halton samples per model (two workers), the Rizon, PULSA and Aubo assets occupied 11,590, 11,679 and 11,568 voxels respectively. The union contained 33,081 voxels and 40 were observed for all three. All four nominal task poses found IK for each asset. These results measure finite sampling and local IK, not hardware reachability or safe task execution.
- A separate 10,000-sample random PULSA run occupied 9,752 voxels, reloaded for PNG rendering, and exported a legacy station overlay. Browser replay was not re-tested in this increment.
- Both instantaneous LP modes were exercised on all three models at joint midpoints plus 0.1 rad. The +Y fixed-orientation results were 0.282 m/s for PULSA 7 and 0.212 m/s for the generic iS7 asset; Rizon 4 returned `unavailable` in both modes. These are model results at one configuration, not operating speeds.
- Next: speed envelopes along the task and continuous task screening. Orientation maps, comparison in the interactive viewer, collision validation, dynamics, insertion windows and base placement optimization remain open.

## Phase 1 verification

- Named Conda environment: Python 3.11.18; `python -m pip check` passed.
- `python -m unittest discover -s tests -v`: six tests passed, including the existing tracking regression.
- With 25 mm voxels, 100,000 Halton samples for Rizon 4 occupied 76,256 voxels; 10,000 uniform random samples for PULSA 7 occupied 9,752 voxels. Both runs used seed 7.
- The washer-line example found IK solutions for all four Rizon 4 poses. Collision and continuous trajectory feasibility were not tested.
- A saved Rizon 4 workspace was reloaded to render a PNG slice. The loopback Viser server returned HTTP 200; browser rendering was not independently inspected.

## Dynamic insertion credibility roadmap

The four-stage dynamic insertion work is tracked in [Simulation credibility](docs/SIMULATION_CREDIBILITY.md). Continue from the current MuJoCo implementation. Keep the existing controllers and offline workspace tools available throughout the upgrade.
