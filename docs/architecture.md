# Runtime boundaries

- The trusted planning host builds one of the four original worlds and owns
  reset, robot actuation and private evaluation cameras. The planner receives
  public camera inputs and skills from the selected run snapshot only.
- Stage 1 observes the demo host through the scoped capture bridge. Stage 2
  receives the synchronized public recording and reconstructs a robot-base
  bundle. Stage 3 proposes tasks and routes in the reconstruction, then runs
  physical development seats against it. Original scene builders and evaluator
  ground truth do not belong inside an offline agent sandbox.
- Studio is a loopback control plane for the same Python job coordinators as the
  CLI. Verified handoffs, supervisor acknowledgments and host action receipts
  are separate from model prose. A completed request is not a physical verdict.
- Installation and backend settings have different scopes: the former provisions
  software and licensed resources; the latter is a per-user profile pinned once
  for each job. Isolated API workers use a temporary model-scoped local relay.
  See the [public workflow](../README.md) and [dependency notes](dependencies.md).
