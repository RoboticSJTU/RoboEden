# Action Tools

`roboeden_action_tools` provides perception, geometry, and path computation for skills. It neither executes robot commands nor exposes MCP tools to the planner.

| Module | Purpose |
|---|---|
| `box_perception`, `perception` | Box-guided depth geometry and mask association |
| `target_cloud` | Bounded target-only completion and small isolated-cluster removal, without changing masks or collision obstacles |
| `grasp`, `grasp_planning`, `lift_planning` | Grasp candidate ranking, approach, and lift paths |
| `held_geometry` | Refine the payload envelope using near-gripper depth clusters |
| `placement`, `place_planning` | Support-surface candidates, placement, and empty-gripper retreat |
| `view_planning` | Wrist-camera candidate poses and motion paths |
| `geometry`, `payload_geometry` | Point-cloud removal, collision contexts, and payload bottom-extent estimates |
| `scene_memory` | Perception summaries, local held-object geometry, and release records |
| `motion`, `timing`, `diagnostics` | Command trajectory compilation, timing, and collision diagnostics |

See [package entry point](../../../README.md#installation) for installation, [API](docs/api.md) for interfaces, and [computation modules](docs/development.md) for data flow. Caller examples are in [MCP skills](../library_mcp/README.md).

Product skills acquire target geometry through `box_perception`, using mandatory boxes, calibrated depth, support removal, and clustering.
