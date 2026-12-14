# Observation Motion

`view_localized_target.py` implements MCP `view_localized_target`: locate a target from current RGB-D, sample wrist-camera poses using configured distances and angles, and move the camera to face the target. The target needs usable depth in at least one selected camera.

Candidates undergo inexpensive depth, field-of-view, and known-occlusion filtering before batched IK. Valid target coverage determines ranking, with motion cost breaking ties. Paths are solved in batches; the selected trajectory executes once.

This action only moves the camera. Without a held-object estimate it preserves the current gripper signal; with an estimate it keeps the gripper closed. The shared feedback layer reads cached final-step RGB without segmenting again. The task planner decides whether observation is needed. `tools.py` registers the tool; see [MCP API](../../../docs/api.md) for inputs and outputs.
