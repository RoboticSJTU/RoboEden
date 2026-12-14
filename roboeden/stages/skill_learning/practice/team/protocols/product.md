# Product Boundaries

The [design contract](../design.md) applies to every layer. The development agents build the product; they must not solve its evaluation tasks by supplying reference sequences or privileged inputs.

| Layer | Responsibility | Boundary |
|---|---|---|
| Task planner | Instruction + robot RGB; select one action and simple task parameters, read results, decide what to do next | No source/config editing, scene ground truth, development checkpoints, or reference task sequences |
| Physical skills | Local observations/memory, task geometry, complete primary trajectory planning, one submission | No whole-task sequencing or implicit camera-moving observation |
| Action tools | Reusable perception, geometry, candidates, and planning computation | No product task planning or direct robot commands |
| Runtime/packages | Observation/execution transport, state consistency, recording, foundational algorithms | No product task-action selection |

MCP exposes robot manipulation and active perception actions. All task effects must result from robot execution. Internal geometry, memory correction, diagnostics, and development restoration are not product tools. The planner chooses observation motion; cache reads and depth processing are internal computation.

## Sensing and Localization

Target actions require nonempty current-image boxes; placement requires destination boxes. Existing hint lists identify one target, at most one normalized `[x_min, y_min, x_max, y_max]` box per camera. New skill-specific contracts may distinguish necessary interaction features without changing existing schemas silently. Do not invent boxes for invisible or ambiguous targets.

Use calibrated public RGB-D and distinguish current observations, memory, and action-based estimates. Local observed planes, orientations, scales, and model-local priors such as joint direction/length or handle relationships are allowed. Priors are not current poses. The robot's own kinematic/collision model is allowed. Evaluation views and scene ground truth may diagnose development problems but must not localize objects for ordinary skills/product inputs.

Target-source camera selection does not restrict the environment to that target view. `agent_generated` must not crop sensor depth by a preferred viewing range; only nonfinite/nonpositive depth may be excluded as invalid. Valid-depth margins guide observation-pose design, not removal of inconvenient obstacles. A box is an identity hint, not permission to delete its viewing frustum from the environment.

## Inputs and Feedback

The planner supplies task semantics and observation hints, not sampling budgets, approach angles, camera-tuning parameters, log paths, observation IDs, or trajectory arrays. Hint `camera_id` identifies the source image. Skill owners tune developer configuration and compute observation-dependent values internally.
Format only (use the current image): `{"camera_id":"wrist","bbox_xyxy":[0.1,0.2,0.3,0.4]}`. Coordinates are JSON numbers, not strings.

Return only TextContent (status JSON, brief explanations, phase and camera labels) and ImageContent (robot RGB: `before_return` then `after_return` for a return attempt, otherwise `final` only). No structuredContent, resource/file links, video, audio, or raw diagnostics. Detailed evidence goes to host logs. Explain actionable uncertainty/failure without making the planner debug geometry.

`completed` means trajectory execution ended, not that the intended effect occurred. Inspect images and status before retrying a partial or unknown call. Choose a useful observation or robot recovery; if no supported action can progress from the current state, stop and identify the blocker. A planning rejection alone does not establish physical impossibility.
