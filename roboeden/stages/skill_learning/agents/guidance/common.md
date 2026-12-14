# Shared Judgment Guidance

Use these lessons when relevant; they are not an ordered workflow or additional acceptance conditions. Durable requirements live in the [design contract](../design.md); access/state rules live in [experiments](../protocols/experiments.md). A reasonable alternative method is not a violation of guidance.

## Think from the Robot's Perspective

Ask what physical relation must change, what the robot can sense/actuate, and which uncertainty affects the next decision. These questions need not all be resolved before trying a reasonable plan. Prefer an experiment that can change the design over another similar failed search.

Reconstructed sizes, joint relationships, and physical parameters approximate the source scene. Use the authorized resources and report tested scope. Simulation evidence is useful without pretending it is real-robot validation or waiting indefinitely for unavailable hardware.

Unknown space is neither known free nor an automatic veto. RGB visibility need not provide useful depth. A held estimate can guide geometry without proving secure contact. Use uncertainty where it matters; do not convert every unknown into a universal prerequisite.

Accept effects consistent with task semantics and subsequent use. More exact positioning, more complete geometry, or more tests are worthwhile only when they address a consequential limitation. One failure is not impossibility; one success is not broad reliability.

Keep temporary assumptions in the current work record. Promote a recurring observation into reusable experience only with its context, reasoning, and limits; do not turn it into a stronger user requirement.
