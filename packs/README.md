# RoboEden packs

## Installation

Use the [planning profile](../docs/installation.md#2-install-the-software) and
[verify the weights](../docs/installation.md#sam3-and-graspgenx) in the same
checkout. The host chooses the pack and imports its snapshot directly. Installing
a pack into the shared environment can mix skills from different scenes.

## Package layout

Each pack has a manifest and a product directory. The manifest binds the robot,
eligible scenes, method and SHA-256 of the product. The runtime checks the
manifest before launching an episode. The digest covers documentation as well
as executable code and does not establish the identity of the publisher.

| Directory | Purpose |
|---|---|
| `action_tools/` | Common perception and planning interfaces |
| `library_mcp/` | Skills and the tool interface for the planner |
| `task_planner/` | Planner entry point and instructions |

The four scene packs run with `--method learned`. The shared
[online starter](online-starter/manifest.json) runs with `--method online`.
The latter cannot take a custom learned pack. See [paired evaluation](../stages/evaluation/README.md)
for the scene and task selection. Treat third-party packs as executable code.
