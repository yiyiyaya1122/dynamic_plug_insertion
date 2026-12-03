---
name: validate-rwa-release
description: Validate Robot Workspace Analyzer changes to serial kinematics, workspace sampling, fixed-pose task screening, and Viser or PNG output in the isolated Conda environment.
---

# Validate Robot Workspace Analyzer

Use `conda run -n dynamic_plug_insertion` without activating or changing any existing environment. Remove inherited `PYTHONPATH` and `LD_LIBRARY_PATH` and set `PYTHONNOUSERSITE=1`. Use `~/miniconda3/bin/conda` if Conda is not on PATH.

1. Run `python -m pip check` and `python -m unittest discover -s tests -v`. Check actual imported versions when changing Conda and pip constraints; pip can replace NumPy if a viewer dependency conflicts.
2. Generate workspaces for a 7-axis and a 6-axis model using new result directories. Exercise both sampling methods and use more than 8192 samples to exercise parallel FK. Reload the NPZ and render a PNG slice.
3. Run `python -m rwa task analyze --robot flexiv_rizon4 --task rwa/examples/washer_line.yaml`. Distinguish per-pose solve results from unimplemented task feasibility checks.
4. For viewer changes, test a free loopback port with `python -m rwa view`. Report HTTP startup separately from browser/WebGL rendering and do not claim the latter unless inspected.
5. For the station overlay, export with `python -m rwa station` into `robot_web/analysis/<robot>.json`. Serve only `robot_web` on loopback, open `?analysis=1`, and verify both a selected pose and the original replay. Check the exported flange against TCP FK for each model; Aubo's flange is duplicated into slot 7 for the existing station renderer.
6. For model registry or comparison changes, run `python -m rwa robot validate --all`, import a URDF under a fresh temporary `RWA_REGISTRY`, and run `python -m rwa compare` with `rwa/examples/washer_comparison.yaml` and all three IDs. Check the per-robot NPZ, voxel membership, three slice images, and JSON/CSV. Do not feed world-frame comparison NPZs into the robot-base station exporter or interpret model checks as hardware validation.
7. For speed changes, exercise `rwa speed` in both modes at an interior configuration for each model. Include an analytical test where independently feasible component speeds exceed one shared joint limit when combined. Confirm missing velocity limits return `unavailable`.
