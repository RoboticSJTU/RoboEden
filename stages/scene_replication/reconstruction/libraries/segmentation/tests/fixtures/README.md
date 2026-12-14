# Segmentation RGB Fixture

`blue_cube.png` is a SAPIEN RGB camera observation with prompt `blue cube`.
It comes from the repository's maintained RGB-D fixture;
the image is stored here as `blue_cube.png`, and its original scene was
`archive/grasping/output/validation_libero_full_fingers/scene_0_0/`.
This fixture independently retains the image so segmentation tests do not depend on MCP or archive directories.
It contains no simulator ground-truth labels. Actual SAM 3 inference generates masks; backend consistency checks directly use the upstream processor.
