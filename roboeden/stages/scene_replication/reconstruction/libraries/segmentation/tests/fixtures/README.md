# Segmentation RGB Fixture

`blue_cube.png` is a SAPIEN RGB camera observation with prompt `blue cube`.
This fixture independently retains the image so segmentation tests do not depend on MCP or archive directories.
It contains no simulator ground-truth labels. Actual SAM 3 inference generates masks; backend consistency checks directly use the upstream processor.
