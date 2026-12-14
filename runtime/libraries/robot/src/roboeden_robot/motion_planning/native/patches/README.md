# VAMP cross-configuration SIMD patches

Upstream source: https://github.com/KavrakiLab/vamp (Apache-2.0; license retained here).
This checkout has no Git metadata identifying an upstream commit. `manifest.json`
therefore records SHA-256 of the actual reviewed baseline files and patched files;
it does not claim an upstream revision that cannot be established.

The four unified patches provide lane-preserving CAPT queries, batched point edits, collision predicates,
a two-dimensional overload of the native `validate` interface, and pointcloud filtering
with a conservative CAPT index of robot/environment sphere centers and SIMD point queries.
The largest sphere radius bounds every indexed sphere; extra broad-phase padding
covers float roundoff, and every potential hit retains the exact original predicate.
Filtering queries the environment at most once per surviving point, preserves input
order and duplicates, and falls back to exhaustive checks outside the accelerated domain.
Aggregate/scalar and per-lane kernels are available. The Python build calls
`native_support.ensure_patched()` before hashing or compiling. It preflights all
files, applies patches only to exact baseline hashes, accepts exact patched hashes
idempotently, and rejects unknown source versions. No network access is required.
The package includes these resources in wheels.

Updatable CAPTs retain immutable split tests and stable point IDs. A batch edits
ordinary candidate-ID lists directly and shares completed subtree markers across
deletions. Only leaves losing their representative require a full neighborhood
search through the ownership index; pruning is revalidated against surviving
points. Each changed leaf is packed once. Per-leaf arena starts/ends permit reuse of
SIMD blocks without shifting all later leaves; expansion may relocate storage.
Static trees retain their packed layout. Updates require exclusive context access.

Robot kernels are generated from the published Cricket headers by the checked
`mask_header()` build transformation. It applies the configured whole-gripper attachment
exception before generating scalar and per-lane kernels, while retaining other published
collision pairs, hierarchy, geometry and manifest hashes. An unfamiliar
branch or return form fails the build. Generated mask headers are build intermediates;
robot publication and binding refresh use the same transformation automatically.

See [SIMD collision detection](../../../../../docs/vamp.md#simd-collision) for semantics,
limitations and validation.
