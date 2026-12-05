# FR3 RGB-D example fixture

`fr3_red_block.npz` is a measured settled SAPIEN wrist observation of the explicit
`simulation_human/scenes/plates_blocks/deployment.json` preset, captured using
`simulation_human.functions.verify_initial_views --fixture`. It includes aligned
960x540 RGB/depth, a private instance-derived target mask, measured camera and
virtual-grasp-root transforms, nominal physical finger observations, and robot/camera
identities. Depth is optical Z in meters. Intrinsics are scaled from the unchanged
FR3 calibration; the renderer compensates the source pixel-center convention.

This is a deterministic public-API example, not object identification accuracy, grasp execution,
whole-arm reachability or task-success evidence. Legacy Panda test fixtures remain
unchanged and are not silently relabeled as FR3 data.
