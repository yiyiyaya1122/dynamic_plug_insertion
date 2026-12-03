# Robot asset status

| ID | DOF | Available asset | Limits and outstanding evidence |
| --- | ---: | --- | --- |
| `flexiv_rizon4` | 7 | Flexiv Rizon 4 Menagerie MJCF, Apache-2.0 | Position limits from simulation model. No verified velocity limits in this asset. |
| `dobot_pulsa7` | 6 | Vendor CAD-derived PULSA 7 URDF; original vendor terms | Position and velocity from the documented specification. CAD joint zero/sign and flange calibration are not independently verified. No certified collision model or dynamics. |
| `aubo_is7(FT)` | 6 | Official `aubo_iS7.urdf` and meshes at `47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1`, upstream manifest BSD; local mesh scaling and J3 override | The pinned tree contains several iS7 variants, but no verified correspondence between this generic iS7 asset and FT hardware. Results are labeled as an unverified-variant model, not FT validation. Need vendor mapping, flange/sensor geometry and FT limits. |

See the per-model README files for origins and derivation. The validator emits local model and mesh hashes. Collision meshes being present does not establish valid collision pairs, tool geometry, or a calibrated environment. Neither dynamics nor physical speed behavior is inferred from the XML alone.

`rwa robot validate --all` passed the offline checks for all three bundled assets: mesh references resolved, both locally seeded FK/IK round trips passed, and the numerical TCP Jacobian agreed at the tested configurations. This does not validate rendering or the physical robot. Velocity limits are available for model-only screening for PULSA 7 and the generic iS7 asset, and unavailable for Rizon 4. Collision, acceleration and dynamics remain unavailable for all three.
