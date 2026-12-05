# Distribution notes
This is a **local release candidate**, not an upstream grant of publication rights.
The maintainers must choose the first-party license and complete the asset and
native-artifact redistribution review before publishing a public remote. Do not
treat a license for a conversion script as a license for a mesh or for all code.

- Scene builders and calibrated bindings retain original display names and source
  IDs. Preserve scene-specific documentation, asset attribution and source hashes.
  In particular see the [Cluttered Tabletop source and modification notes](simulation_human/scenes_new/toy_sorting_v1/README.md)
  and [conversion notice](simulation_human/scenes_new/toy_sorting_v1/LICENSE_CONVERSION.txt).
- Retain [FR3 component notices](resources/robots/fr3_real/licenses/),
  [robot provenance](resources/robots/fr3_real/provenance.json), and the
  [VAMP license](third_party/vamp/LICENSE.txt) with the vendored code. Native
  planning files are platform-specific; no real-hardware permission is implied.
- The [pinned source inventory](third_party/sources.json) and
  [weight hashes](resources/models/provenance.json) identify external components.
  Upstream downloads require their own license/authorization. No inference
  checkpoints, provider keys or run records belong in version control.
- Do not publish runs, local host profiles, model caches, chat history, access
  tokens, user videos, research baselines, or private deployment records.
