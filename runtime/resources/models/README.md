# Shared Models

SAM3, GraspGenX, Python packages, and grasping APIs share this directory; do not download or copy duplicate weights.

| Path | Contents |
|---|---|
| `sam3/sam3.pt` | Local SAM3 weights or symlink, prepared separately |
| `graspgenx/release/gen/` | GraspGenX generator configuration and checkpoint |
| `graspgenx/release/dis/` | GraspGenX discriminator configuration and checkpoint |
| [provenance.json](provenance.json) | Source versions, sizes, SHA-256; preserves original download records |

Model sources are in `runtime/third_party/sam3` and `runtime/third_party/GraspGenX`. Robot gripper descriptions are in `runtime/resources/robots/fr3_real/graspgenx/`, not network weights.

Compute packages reference this directory through configuration. External SAM3 targets must exist; after machine migration, first locate existing weights, relink, and verify provenance SHA-256. Do not treat symlinks themselves as packaged model files.

The [segmentation package](../../../roboeden/stages/scene_replication/reconstruction/libraries/segmentation/README.md) reads `sam3/sam3.pt` through `roboeden/stages/scene_replication/reconstruction/libraries/config.toml` by default; `initialize(checkpoint_path=...)` can select existing weights. Models remain resident for reuse in the calling process and are excluded from Python wheels.

Git stores source/hash records and model configuration, not checkpoints. Links may not be ready after a fresh clone. Restore weights from existing storage and verify SHA-256 before using tools. `roboeden/tools/installation/bootstrap_sources.py` restores pinned source versions, not models.

Use `roboeden/tools/installation/prepare_models.py` per the [installation guide](../../../docs/installation.md) to verify and link existing weights.
