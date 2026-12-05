# Object Manipulation

| File / MCP tool | Scope and phases |
|---|---|
| `grasp_with_vertical_lift.py` / `grasp_with_vertical_lift` | Locate an object from current RGB-D, approach, close the gripper, and lift vertically. Grasp direction may be tilted; overhead exit clearance is required. |
| `place_on_horizontal_surface.py` / `place_on_horizontal_surface` | Lower the estimated held object onto a near-horizontal support surface, release, and retreat upward. The support surface must allow approach and exit from above. |

Grasp entry clears the old held-object estimate and uses the initial observation to plan approach and lifting with an attachment. Planning keeps the gripper open; execution closes it between the two segments and maintains the closed signal during lifting.

Placement starts from measured robot state, propagates remembered gripper-relative geometry, and refines the envelope using valid near-gripper depth; when current points are missing or ambiguous it retains grasp memory and labels that provenance. It never promotes memory to fresh observation, nor reuses memory invalidated by release, reset, or discard. Retreat planning places the object at the predicted release position and uses an open-gripper robot without an attachment.

All segments are computed before gripper signals are concatenated and the trajectory executes once. `completed` means only that execution finished; assess the actual outcome from returned images. `tools.py` registers tools; see [MCP API](../../../docs/api.md) for inputs and outputs.

## Deliberate mug rim-wall grasp

`grasp_mug_rim_with_vertical_lift` approaches an upright open mug from above,
places one finger inside and the other outside the wall, and inserts below the
rim before closing and lifting vertically. This is distinct from incidental
shallow rim contact or handle grasping. Full observed mug/handle geometry remains
in payload and collision planning. Cavity, finger, palm, and complete approach
clearance are checked normally. Holding and subsequent upright placement still
require visible execution evidence; the automatic return is unchanged.

Target actions require nonempty current-image boxes. Placement requires a destination box even when its optional label is omitted. Before placement, usable gripper-local depth refines the payload; absent or ambiguous clusters retain the propagated grasp-memory geometry with explicit estimated provenance, not a claim of current observation.
