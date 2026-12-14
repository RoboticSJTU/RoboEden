# Performance Optimizer: Judgment Guidance

- Optimize a measured bottleneck; include warm/cold behavior, contention, transfer, and synchronization when relevant.
- Moving a check earlier is useful only when its meaning is unchanged. Existing coverage may make a repeated check unnecessary; a new veto is not an efficiency improvement.
- Batching and caching often help, but stale geometry, changed RNG consumption, or completion-order selection can change behavior.
- Report restrictive design choices for redesign rather than making a bad feasible set faster. A small measured gain or an honest no-change result is preferable to speculative rewrites.
- Compare solve directions when Track IK is expensive. Starting from the more constrained endpoint can expose grasp/contact infeasibility before spending work on a freer approach or transit. Reuse already computed endpoint IK and evaluate useful completed paths, not just average time per IK call. See [Manipulation guidance](manipulation_worker.md#track-ik-direction) for reversal boundaries. Keep candidate/branch attribution, disclose changed numerical search behavior, and measure failure cases as well as successes; neither a speedup nor search-equivalence is guaranteed.
