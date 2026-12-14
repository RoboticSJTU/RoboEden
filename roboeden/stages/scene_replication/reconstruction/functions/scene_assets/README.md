# RGB-D Reconstruction Functions

Python distribution `roboeden-scene-assets` retains the implementation namespace `scene_assets_mcp`. The MCP entry point is separate in [mcps/scene_assets](../../mcps/scene_assets/pyproject.toml); RGB-only create_run/start_stage are no longer exposed.

- [Main skill](../../skills/rgbd_scene_assets/SKILL.md): observation, generation, registration, articulation reconstruction, and delivery.
- `rgbd_runs.py`: freeze authorized inputs, configuration, and budgets.
- `sam3d.py` / `sam3d_backend/`: segmentation, generation ledger, and isolated GPU workers.
- `mesh.py` / `render.py` / `operations.py`: shared model review and modification.
- [agent_bundle](docs/agent-bundle.md): robot-base-frame conversion and configurable damping; creates new bundles only.
- `jobs.py` / `worker.py`: persistent job queues and cancellation of local processes.

See the [Complete Installation Guide](../../../../../../docs/installation.md). This package does not grant real-robot control access. Source worlds, CAD, and native masks are not inputs.
