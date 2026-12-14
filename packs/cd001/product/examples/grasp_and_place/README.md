# MCP Grasp-and-Place Client Example

[run.py](run.py) connects to the installed MCP, executes a grasp or grasp-and-place sequence, and saves returned status and RGB. A separate host manages the scene, models, action logs, and recordings.

After [installation](../../../../README.md#installation), start the host from the repository root:

```bash
python -B -m roboeden_runtime.hosting.host --output runs/task_development/host-001
```

After `Ready` appears, choose one call in another terminal using the same Python environment:

```bash
# Grasp only
python -B -m stages.task_development.agent_generated.examples.grasp_and_place.run --output runs/task_development/client-001 --action grasp_with_vertical_lift --target-hints "$TARGET_BOXES_JSON"

# Or: place after grasp returns completed
python -B -m stages.task_development.agent_generated.examples.grasp_and_place.run --output runs/task_development/client-001 --action chain --target 'blue bowl' --destination 'table' --target-hints "$TARGET_BOXES_JSON" --destination-hints "$DESTINATION_BOXES_JSON"
```

The commands above are standalone seed checks, not Stage 3/4 launch procedures. In Stage 3, run the copy’s module as `agent_generated.examples.grasp_and_place.run` inside the sandbox and bind its campaign session. If the host uses a custom session file, pass `--session-file runs/task_development/host-001/session.json` to the client and when stopping the host.

Set the JSON variables from actual current images, for example a list of objects with `camera_id` and normalized `bbox_xyxy` fields. Do not reuse illustrative coordinates. For `chain`, preselected destination boxes must use a fixed camera and a destination that will not move during grasping; otherwise use the task planner to re-box the current returned images. Boxes are mandatory; semantic labels alone are insufficient.

Use fresh host and client output paths for each run; a host connects to only one skill client at a time. The example saves status in `result.json` and images as `<action>_image_<index>.png`. The sequence stops if any action does not return `completed`.

This is a basic grasp example. Design a different action skill when the task has additional grasp requirements. The place example is for flat tabletops only. Design a different action for any other situation; in particular, do not use it to drop into a container, stack bowls, or insert into a rack. The skill estimates the object bottom and opens the gripper 20 mm above the observed tabletop.

This sequence demonstrates integration, not a task strategy. See [MCP API](../../library_mcp/docs/api.md) for feedback definitions. Stop the host after the client exits:

```bash
python -B -m roboeden_runtime.hosting.host --stop
```
