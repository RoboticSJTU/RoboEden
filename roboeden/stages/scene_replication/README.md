# 01 · Observe & Replicate

[Section III-A.1](https://arxiv.org/html/2612.08837v1) starts from a video of the
target scene. The two execution phases use the same learning ID.

1. **Scene observation** (`capture`). The trusted [demo host](../../simulation/README.md)
   exposes a public camera bridge to the [capture agent](observation/skills/robot_video_capture/SKILL.md).
   The recording includes camera calibration, synchronized views and motion of
   articulated parts. Inspect the [capture profile](observation/stage.toml).
2. **Scene reconstruction** (`reconstruct`). The [reconstruction agent](reconstruction/skills/rgbd_scene_assets/SKILL.md)
   segments the recording with SAM 3, generates objects with SAM 3D Objects,
   edits geometry and articulation in Blender and builds collision geometry
   with CuACD. Inspect the [reconstruction profile](reconstruction/stage.toml).

The [agent bundle](reconstruction/functions/scene_assets/docs/agent-bundle.md)
contains the interactive replica in the robot base frame. Pass the verified
bundle to [Task Imagination](../task_imagination/README.md). Keep the original
world private. Use the [offline commands](../../../README.md#offline-learning-pipeline)
after [installing the full environment](../../../docs/installation.md).
