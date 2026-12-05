---
name: rgbd-video-observation
description: Identify recorded objects and states and reuse the views that show them.
---

# Video Observation

Use the [recorded inputs](../../references/recorded-input.md). Begin with `inventory_seed.json`, its model-image hints and the delivered segment labels. Check the visible instances and key features. Keep stable IDs; record the source mapping and evidence for any correction.

For each object, identify its modeling reference and the state to reconstruct. Inspect motion clips for articulated parts. Check neighbors, a wider interval or the full timeline when the labels or images do not resolve a question. Camera motion is not object motion; cuts are not physical transitions. Keep open, moving and closed observations separate.

Return the reviewed inventory with visible features and articulation flags. Refer to delivered frame IDs and intervals directly; record only changes, uncertain boundaries and new evidence. No duplicate timeline annotation or panorama sheet is required. Apply the [frame guide](../../references/frame-selection.md) when selecting a replacement.
