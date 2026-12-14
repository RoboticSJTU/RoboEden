# Bundled FR3 simulation fixture

Source geometry and nominal gripper endpoints from `runtime/resources/robots/fr3_real` (repository-root-relative). Camera intrinsics and physical mounting match the active source calibration, including the 2026-11-16 optical update. Robot base placement matches the explicit `plates_blocks` deployment; initial joints match the one state shared by all seven source scenes. The world-fixed external-camera pose is re-expressed as `T_deployment_base @ inverse(T_source_base) @ T_source_external`; copying the source world pose unchanged would break the calibrated rig. The wrist mount remains relative to `fr3v2_1_hand`, not TCP. No hardware driver is included. Retained source notices are in `licenses/`.

When changing the active calibration, update this packaged default along with the maintained deployment profiles. `tests/test_camera_frame_binding.py` checks every maintained FR3 camera profile in physical mounting coordinates and exercises the default simulator loader and renderer.

The runtime model uses independent fingers by explicit user request; no URDF mimic tag is present. Normalized opening commands still target both nominal finger endpoints. The original source archive is retained separately in the published robot package.
