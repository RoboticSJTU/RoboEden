# Object manipulation examples

Start at the MCP-named function in each file. It reads the observation, rejects insufficient geometry, requests a complete plan, and only then calls its execution helper.

| Skill | What to look for in the code |
|---|---|
| [grasp_with_vertical_lift](grasp_with_vertical_lift.py) | The target boxes describe the **whole object**. Optional contact boxes restrict only the grasp candidates. Check that the fingers can open from the measured state, then plan approach and lift together. Execution closes the gripper before the lift. This is a basic grasp example; design a different skill for additional grasp requirements. |
| [place_on_horizontal_surface](place_on_horizontal_surface.py) | Start with the remembered payload. Use gripper-local depth to refine it when possible; otherwise retain the estimate and its provenance. The destination box selects observed support, not free space. Plan descent with the payload attached and retreat with the gripper open and the object at its predicted release pose. This example is for flat tabletops only; design a different action for other supports. |

**Planning is not a command.** [The shared motion helpers](_motion.py) change finger joints in a copy of the planning state and compile named segments into one command matrix. In each execution helper, the segment list shows exactly when the fingers open or close and how long they hold. The skill binds the payload estimate before submitting the primary trajectory once. The controller owns automatic return and final observations; do not add a return segment to the skill.

The [planning tools](../../../../action_tools/docs/api.md) contain candidate sampling, batched IK and collision checks. [MCP registration](tools.py) defines the tool interface. A completed trajectory does not prove a secure grasp or stable placement: inspect the returned images as described in the [MCP API](../../../docs/api.md).
