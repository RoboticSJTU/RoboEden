# Supervised Stage 3 framework issues

## Addressed: mutable package configuration invalidates a live held-object checkpoint

**Observed:** In the 2026-11-22 ts001 campaign, T2 verified a yellow-bus lift, then the first basket placement failed before motion with unchanged observation 317. T10 independently recorded a configuration fingerprint mismatch when using its verified red-bowl-held checkpoint at observation 219. The campaign pinned the product and reconstruction, but still read the working checkout's `runtime/libraries/config.toml`. Its contents changed between finite commands.

**Boundary:** The skill controller binds scene memory to the robot configuration fingerprint and the package configuration content hash. Rejecting mismatched held-object geometry is correct; the isolation defect is that an unrelated host edit can silently change the configuration of an already active formal run. A zero-step rejection is not a failed physical release.

**Resolution:** New production supervisors snapshot the shared libraries and their package configuration once, verify the manifest, and bind that tree read-only at its original installation path on every supervised launch and continuation. Host startup, finite skill calls, checkpoint restoration, and independent planners must all resolve the same pinned configuration. A deliberate revision should be explicit and preserve provenance. Do not weaken the fingerprint, copy held geometry across incompatible scopes, or synthesize a held state.

**Regression:** Acquire a held state under revision A, edit the external checkout to B, and run the next phase inside the same campaign. It must still use A and be able to consume the verified checkpoint. A newly started campaign using B must not silently consume A's checkpoint.

## Addressed: interrupted independent L5 can lose its terminal report and strand the lane

**Observed:** ts001 T17 L5-02 received the last skill response at 15:09:29.243 UTC and recorded `turn_aborted: interrupted` at 15:09:31.842 UTC. The GPU wrapper reported `KeyboardInterrupt`; it converts SIGTERM to the same exception. The recorded planner and lease limits were 1,800 and 2,040 seconds; the command ran approximately 160 seconds. Seven original controller receipts remain, but no planner conclusion or terminal `result.json` was produced. Delivery was classified as a malformed submission; the Lead cannot recreate a missing independent verdict. The signal sender is not established.

**Recovery contract:** Trace interruption origin and distinguish timeout, operator cancellation, supervisor stop and other signals where possible. The trusted launcher must durably register each replay before execution, preserve the original planner conclusion on normal exit, and reconcile unclean exits into a distinct host interruption record even if the runner cannot write. An interruption is not success, a planner-authored conclusion or a Lead submission error. Display the host dependency instead of marking an exited Lead as actively developing. Provide a lane-scoped reconciliation path that checks outstanding commands, terminal controller receipts, relevant processes and locks; preserve quarantine when any physical outcome is unknown. Never blindly replay a physical command. Test both interruption during a command and interruption after the last receipt but before the planner conclusion; verify no false acceptance, no duplicate Lead, and no impact on other seats.

## Open before the next formal campaign: GPU lease owner disconnects before work terminates

**Observed:** On 2026-11-23 in ts001, T18 and T6 lost their L5 client connection before the original planner wrote its conclusion. T8 lost the outer lease during offline red-bowl planning with zero execution submissions. A late result is not evidence that the work had already stopped when the connection closed. The initiating signal source is not established.

**Recovery versus prevention:** A reconciled original L5 submission can now proceed to ordinary visual review without replay. This does not prevent the initial disconnect. Before the next campaign, record the lease owner's process identity, exit or signal evidence, and intentional stop source; make the finite command and its release acknowledgment survive loss of the transient calling shell without defeating explicit cancellation or deadlines. Preserve quarantine until phase termination and controller idle are proven.

**Release gate:** Exercise caller loss during offline planning, during an outstanding controller command, and between the final controller receipt and planner termination. Verify bounded cancellation, single ownership, no repeated motion, no false acceptance, automatic lane-local recovery where evidence is complete, and uninterrupted progress on other seats.
