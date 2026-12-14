# Computation Modules and Data Flow

This package reuses foundational packages for perception, IK, collision checking, and path planning, without accessing simulator bridge. See [code structure](../../../../README.md#package-layout) for the overall layers.

- `perception` uses original depth for geometric association; `box_perception` extracts target geometry from mandatory agent boxes and calibrated depth.
- `target_cloud` corrects only target membership after mask/depth association: bounded residual components can fill small omissions, and small disconnected target components are removed. Residual connectivity uses the full observed cloud, not a cropped neighborhood. Shared defaults live in `pointcloud.target_postprocess`; see the [API](api.md#target-cloud-completion-and-isolated-clusters) for safety boundaries and overrides.
- `geometry` provides point-cloud removal and collision contexts.
- `grasp_planning` plans grasping and lifting from the initial observation; `place_planning` uses the held-object estimate and current environment for placement and post-release retreat; `view_planning` computes wrist-camera motion.
- Planning applies inexpensive candidate filtering before batched IK/path solving, returning solutions and diagnostics. Placement contact segments relax only payload contact near the target plane.
- Grasp contact-width screening uses only observed points inside all three axes of the configured open sweep. Remote surfaces outside the fingers do not determine local pinch width. The original target/environment clouds remain unchanged for full-robot IK and approach collision checks; this contact estimate is not a collision or stability certificate.
- `motion.command_trajectory` compiles paths and gripper signals into a command matrix without executing it.
- `scene_memory` stores robot observation references and estimated held-object geometry. Grasp entry clears old held-object memory; new plans establish a new estimate.
- Timing and diagnostics record computation, not execution authorization. The caller supplies output locations.

See [API](api.md) for frames, data conventions, and function entry points, and [skill implementation](../../library_mcp/docs/development.md) for skill calls.

## Grasp Approach Solve Direction

The example `grasp_planning.plan_grasp` first screens grasp poses and solves open-gripper contact IK against the original observed scene. It retains those contact solutions, selects up to two arm branches per ranked pose, and warm-starts Track IK backward along the unchanged Cartesian approach grid toward pregrasp. Failed contact/track candidates do not trigger transit planning. Completed joint tracks are reversed into pregrasp-to-contact execution order; transit connects to the actual solved pregrasp joint state, and lift begins at the original contact joint state. This removes the separate pregrasp IK call without changing the candidate generator, angle preferences, tracking spacing, joint-step limit, or collision context.

All approach states and connecting segments remain checked by native Track IK. Reversal applies only to this static, fixed-open-gripper segment; closure, attachment/lift phases, command compilation, and the protected automatic return are not reversed or modified. Contact and pregrasp numerical tolerances still apply. Choosing contact-end branches changes numerical search relative to the old pregrasp-seeded method; equal success sets or a guaranteed timing improvement are not claimed. Diagnostics report solve and execution directions separately.

From the repository root, with the RoboEden Python environment selected:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider stages/task_development/agent_generated/action_tools/tests/test_reverse_grasp_approach.py
ROBOEDEN_RUN_NATIVE_TESTS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider stages/task_development/agent_generated/action_tools/tests/test_reverse_grasp_approach_native.py
```

The first suite covers frame-equivariant targets, reversed path order, endpoint reuse, candidate identity, exact transit/lift joins, fixed fingers, and rejection routing with computation stubs. The opt-in suite uses installed CUDA IK and native robot collision models for numerical/forward-path validation and an obstructed counterexample; it does not start a host, issue robot commands, or establish physical grasp success.

## Placement Descent Solve Direction

`place_planning.plan_placement` now solves the held-object placement endpoint before its freer hover. Endpoint IK checks the robot against the original environment without the attachment, then checks candidate solutions against the existing payload-contact context before choosing each pose's closest feasible arm branch. Only the established support-plane contact allowance applies to the payload; robot/support and payload/non-support obstacles remain covered. No new geometric exemptions are introduced.

The existing warm-start kinematic descent solver tracks contact-to-hover and reverses its completed joint path into hover-to-contact order. It retains the Cartesian spacing, convergence tolerances, fixed holding fingers, limits and joint-step bound. The actual solved hover is checked with the full transit attachment context; complete descent and opening segments retain separate robot/full-scene and payload/non-support checks. Transit goals use that solved hover, not the contact seed or an independent hover IK. Release and post-release retreat are unchanged. Empty-hand retreat already starts at the constrained released pose and moves into freer space, so reversing that solve would not serve the same purpose. The same applies to the grasp's lift away from contact.

This changes numerical branch search, not physical command order, and makes no guaranteed speedup or physical success claim. Tests `test_reverse_placement.py` cover target order, tilted support normals, holding/release states, candidate-branch collision filtering, continuity and early rejection. `test_reverse_placement_native.py` is opt-in via `ROBOEDEN_RUN_NATIVE_TESTS=1` and exercises CUDA kinematics plus forward native motion validation on both published robot models; it issues no robot commands. Run with the same environment and pytest options as the grasp tests above, replacing the test filename.
