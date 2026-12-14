# Simulation environments

The [scene index](../../README.md#scenes-and-tasks) lists the four original scenes
and task files in website order. Each ID selects `scenes/<id>/`. The
[host loader](tools/host_setup.py) uses the scene builder, configuration,
camera calibration and initial joints. Shared object resources live in
[assets](assets/). The [robot selection](../../runtime/robot.toml) applies to the run.

A trusted host owns the world during [observation](../stages/scene_replication/README.md)
and [deployment](../stages/deployment/README.md). Only public observations
cross the worker boundary. Keep all source assets and evaluator cameras off
the worker mounts. See [simulation onboarding](../services/skills/roboeden_add_simulation/SKILL.md).
