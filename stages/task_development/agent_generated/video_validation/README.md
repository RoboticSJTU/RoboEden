# L3 Reconstruction-Video Planning Checks

The commands below use the seed module path for standalone reproduction. Inside a Stage 3 launch, use `python -m agent_generated.video_validation` from the campaign and pass only its authorized inputs and run-local outputs.

Use public source-recording observations to check transfer without a simulator or robot client. This is a development tool, not a product action or an execution checkpoint loader. Run from the repository root in the installed RoboEden Python environment (NumPy, Pillow, robot/action packages).

## Coverage and supplemental inputs

L3 follows L2 planning and precedes L4 single-skill execution; L5 is autonomous evaluation. Check intended action modes separately: opening evidence does not validate closing. Select at most four meaningfully different reviewed frames for the check, not a mandatory four per mode.

Use suitable recorded inputs directly. When only part of the action is observable, reuse applicable L2 planning data or earlier observations for missing prerequisites and validate the recorded portion. For example, a visible placement space can be checked with an L2 object/grasp estimate even if the recorded hand is empty. Declare each supplemental input's source/version, coordinate transform and compatibility, and the tested/untested phases. This is a hybrid planning check, not evidence of recorded holding or a successful predecessor. Skip L3 only when no useful recorded evidence is available; explain missing inputs instead of inventing them.

## Select suitable, different states

The scene bundle must contain `recording/manifest.json`, RGB-D, calibration, measured robot state, segment annotations and the recorded robot deployment. Stage 2 exports these together. Do not replace absent depth/state with invented values.

```bash
python -m stages.task_development.agent_generated.video_validation \
  --bundle runs/reconstruction/pb006/agent_bundle catalog \
  --output runs/validation/video-candidates --stride 30 --camera wrist
```

Review the thumbnails, source video and segment annotations. Create a JSON candidate list in the run directory, for example:

```json
[
  {"frame_id": 60, "suitable": true, "reason": "Visible closed target and accessible handle", "variation": "closed-yellow-overview"},
  {"frame_id": 180, "suitable": true, "reason": "Other visible closed drawer and approach view", "variation": "closed-purple-side"}
]
```

IDs above are examples, not reusable task answers. Confirm the actual recording. Review whether a moving/contact state is appropriate; recorded commands and segment descriptions are not reference plans. Selection ranks only reviewed candidates using calibrated viewpoint, robot state and supplied observed-variation tags. It cannot infer task suitability or object motion from robot FK alone.

```bash
python -m stages.task_development.agent_generated.video_validation \
  --bundle runs/reconstruction/pb006/agent_bundle select \
  --candidates runs/validation/candidates.json --output runs/validation/selected
python -m stages.task_development.agent_generated.video_validation \
  --bundle runs/reconstruction/pb006/agent_bundle check \
  --selection runs/validation/selected/selection.json --output runs/validation/input-check
```

Select at most four substantially different states; fewer or none are valid when evidence is limited. `selection.json` retains source/edited timestamps, joint order, robot root and camera poses, annotations and manifest identity. `check` loads real RGB-D and verifies intrinsics and recorded camera poses against calibrated robot FK. No GPU collision planning or execution is required for this input check. Unrecorded velocities are explicitly unknown (zero placeholder); this is quasi-static planning, not dynamic replay.

## Attempt a primary plan

Create one spec per selected frame. `function`, `request_model` and `settings_model` must match the current skill's MCP registration. They are trusted local Python entry points, not remote code. Example structure:

```json
{
  "frame_id": 60,
  "action": "grasp_with_vertical_lift",
  "function": "action_skills.manipulation.grasp_with_vertical_lift:grasp_with_vertical_lift",
  "request_model": "action_skills.contracts:VerticalGraspRequest",
  "settings_model": "action_skills.settings:VerticalLiftGraspSettings",
  "request": {"target_prompt": "selected visible mug", "target_hints": [{"camera_id": "wrist", "bbox_xyxy": [0.2, 0.3, 0.4, 0.6]}]},
  "config_path": "../../libraries/config.toml"
}
```

Supply actual target boxes and a path relative to the spec file; the example is not a PB006 mug test. Optional `skill_config`, `network_source`, and `network_checkpoints` paths use that same base.

```bash
python -m stages.task_development.agent_generated.video_validation \
  --bundle runs/reconstruction/pb006/agent_bundle plan \
  --spec runs/validation/plan-spec.json --output runs/validation/primary-plan
```

`run_plan` uses a fresh isolated memory directory and the skill's normal computation. It captures the full primary command sequence at `execute_trajectory` and stops **before submission**, with no fabricated execution receipt. Online `run()` and runtime-client methods are unavailable. No protected-return source, trigger or configuration is changed; a hypothetical return is outside this check. Skills must use the existing controller execution boundary. This adapter is not an OS security sandbox for arbitrary Python that opens its own connections.

Closing and placing may require legitimate earlier-observation references or grasp-memory geometry. The Python API accepts a `prepare_memory(controller, recording)` callback and mandatory `memory_provenance`; the CLI accepts a trusted `module:function` callback. Process earlier recorded observations or load applicable L2 planning estimates, restore the selected current recorded state, and label supplemental inputs. Do not mark hypothetical holding/contact as observed or verified. A known earlier closed observation may provide a reference; a desired endpoint alone cannot. The callback supplies memory, not arbitrary scene replacement. If the full skill cannot consume the available evidence, check the supported planning portion through its planning API and report partial scope; do not relabel it as a captured full-primary plan. Missing prerequisites are unavailable evidence, not physical impossibility.

Results distinguish `primary_plan_found`, `no_primary_plan_captured`, and `input_or_planning_error`. Record actionable rejection information without removing collision checks to obtain a pass. The output includes request/frame identity, entry-point/config and generated-source hashes, command arrays, phase diagnostics and preparation/computation wall times. Source changes during a check make its result inconclusive. Retain a source-version/diff reference for external callback dependencies. These times exclude the online lifecycle and do **not** certify the production 30 s non-execution requirement.

No result establishes physical success, autonomous completion, or transfer to shape/placement variations absent from the selected footage. Schedule native/GPU planning through the campaign's normal resource owner, even without a simulator. Use a fresh output directory for every attempt.
