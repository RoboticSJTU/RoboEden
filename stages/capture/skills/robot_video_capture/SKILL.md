---
name: robot-video-capture
description: Record measured RGB-D videos for scene registration, object modeling and fixed-camera articulation.
---

# Stage 1: record the scene

Use public observations only. Deliver video. You decide whether the footage reveals enough structure for modeling; there is no visual score, required sweep, distance or angular quota.

The reconstruction will be used to learn robot manipulation skills for zero-shot transfer to the real scene. Prioritize clear RGB-D evidence of the geometry that affects grasp, fit, clearance and support: handle size and finger clearance, the boundaries and interior of openings, the length and thickness of support rods, and the overall dimensions of objects that will be handled. Choose angles that show the relevant surfaces and edges with usable depth, using a complementary view when one angle hides them.

| Video | Purpose | How to record |
|---|---|---|
| Overview | Show where the objects are relative to each other for registration. | From a view that includes the layout, film a short local `track_camera` trajectory with `kind="overview"`. Frame 0 is the calibration reference, not the overview video. |
| Object modeling | Show each object's structure, proportions and distinctive features. | Choose a useful starting view and film a short local `track_camera` trajectory. Keep the features in view as the camera moves. One clip may cover several named objects, including an overview if it genuinely shows enough detail for each. |
| Articulation | Show the moving part, its housing and how they move relative to each other. | Park before requesting the demonstration. Keep the camera fixed from request through completion; do not track during the action. |

## Workflow

1. [Bind the experiment chat](../../../../AGENTS.md#experiment-chats) and [start recording](references/runtime.md#start). Annotate visible objects in the initial wrist image.
2. **Position, then film.** If the current view works, start there. Otherwise use `observe_box`: one target box, one observation pose. Keep the image upright: level its roll, not its line of sight. Look from above, below, left or right as useful; choose pitch and viewing side freely to reveal the features. If IK or route planning reports `not_executed`, retry the same object from another angle with the new token.
3. **Use `track_camera` to film from the chosen starting view.** Move locally along one or more short straight legs; label the objects the clip is intended to show. A sideways move can reveal a bowl's profile without losing its rim. A positioning endpoint or transit does not replace this video. If a local track cannot be planned, revise it or reposition; do not replay uncertain motion.
4. Review the retained wrist footage across the movement. Can Stage 2 distinguish the manipulation features and estimate their dimensions from the recorded views? If a relevant edge, gap or support is hidden or has unusable depth, choose a better angle and film again when reachable. Report anything still unresolved in the handoff. Do not declare an object covered just because its label appears in a clip.
5. For articulated parts, [request the standard demonstration](references/coordination.md#record-the-demonstration) in ordinary language. Scene strokes are prevalidated. Confirm the whole arm is clear and the action is visible.
6. [Export](references/runtime.md#handoff-and-interruption) the overview, modeling videos and useful demonstrations in the existing Stage 2 recording format. If an object cannot be filmed adequately, report what is missing and leave the run incomplete.

**References:** [Camera tools](../../mcps/capture/README.md) · [Recorder lifecycle and handoff](references/runtime.md) · [Demonstrator coordination](references/coordination.md)
