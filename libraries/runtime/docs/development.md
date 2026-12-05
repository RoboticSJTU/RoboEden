# Runtime support and data boundaries

This package manages scene hosts, configuration, robot sessions, communication, logs, and resource lifecycles. See [code structure](../../../stages/task_development/agent_generated/DEVELOPMENT.md) for the overall layering.

- `hosting.scene` reads robot_base scene packages and applies the robot-base transform; scene layout and initialization remain host-side only.
- `hosting.host` establishes simulation and inference services and publishes session information; `hosting.launch` configures communication and resource isolation for skill workers.
- `hosting.checkpoint` saves/restores physics state and skill memory on the host thread through a separate socket not mounted for skills; observation reads and action execution are blocked after restoration failures. See [checkpoints](checkpoints.md) for tests and scope.
- `RobotSession` provides cached observations and full-trajectory execution; its execution loop sends commands and records results without perception, planning, or task assessment.
- Socket communication checks identity, message format, and observation revisions; the host projects public fields so scene ground truth never enters skills.
- RGB and raw depth travel through sessions; depth is converted only for transport, never clipped or zeroed based on distance ranges.
- Host resource contexts manage the bridge, inference sessions, and recording; command constructors do not launch processes.
- The host determines log locations and resource mounts; these are not planner parameters.

See the [API](api.md) for interfaces.
