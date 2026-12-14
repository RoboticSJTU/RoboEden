# Supervised Stage 3

This entry develops one assigned task in one reconstructed scene. The isolated Lead's only task data are `assignment.json` (instruction and suggested action descriptions) and the mounted runtime/bundle. No campaign queue, graph, predicates or sibling runs are mounted. Start through the [scene supervisor](../../../../docs/development/campaign-supervisor.md); the existing trusted desktop trace relay and Stage 3 isolation/host are reused. The public coordinator pins the selected global provider, model and effort for the lead, specialists and planner.

- [Lead](prompts/lead.md) · [guidance](guidance/lead.md) · [wire protocol and commands](protocol.md)
- [Specialist roles, scope and read sets](team/config.toml) · [specialist model policy](team/agent_models.toml)
- [Launch allowlist](stage.toml) · [client](client.py) · [safe-stop guard](guard.py)
- [Complete product store and three-way checkout](products.py) · [independent replay assessor](replay.py)
- [Token limits](../../../services/config/stage3-development.toml) · [model settings](../../../services/config/task-design-models.toml)

## Product ownership

Each scene supervisor is the only writer to its shared product store. `shared-product.json` selects `products/<version>/agent_generated/` in its root. The first revision comes from the read-only Stage 3 seed. Each task gets a private complete working tree. Action checkpoints merge against that task's last shared base, not a blind copy. Stop all local editors and motion for these checkpoints. Deployment paths are rebound per checkout; the deployment config and protected automatic return are not publishable skill changes.

After independent acceptance, the host archives the exact tested tree and applies the local delta to the current shared head. Non-overlapping concurrent skill and planner changes survive. A conflicting edit never silently overwrites another publisher: integrate, test and resubmit. A new capability variant uses a new public registration; a compatible optimization retains the name. The head after a clean concurrent merge is an integration revision, not a claim that all prior tasks were replayed on that exact revision. Run-local caches, session logs and trials are not products. Stage 4 can select an explicit immutable product revision.

## Stops

The run-local copy of `stage3-development.toml` sets strict upper bounds on measured usage; action costs accumulate across assignment revisions of the same named action. Unknown usage is not treated as proof of overspend. The guardian checks new logs even while a supervisor model call is pending. A stop is latched, blocks new GPU work, preserves evidence, and releases the logical development seat without putting that task back in the queue. An executing physical phase finishes safely before the isolated Lead is stopped. An unknown GPU outcome remains blocked for investigation. A budget is sampled, not a provider-side hard cap on a call already in flight.
