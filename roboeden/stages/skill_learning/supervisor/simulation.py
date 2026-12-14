"""Test-only Stage 3 peer and independent mock replay verifier. Never write to a physical run."""

from .events import lane
from .action_names import reference
from roboeden.stages.skill_learning.practice.client import send
from .store import read_json, write_atomic
from roboeden.stages.task_imagination.infra.artifacts import digest
from roboeden.stages.skill_learning.edge_io import digest as file_hash


def mock_run(root, state, jid):
    if state["simulation"] is not True:
        raise ValueError("Simulated peers are forbidden in live campaigns")
    return lane(root, state, state["jobs"][jid])


def propose(root, state, jid, start, count, replacement):
    run = mock_run(root, state, jid)
    note = "The simulated lead observed that this action span should be replaced during replay."
    write_atomic(run / "mock-observation.json", dict(observation=note))
    seq = state["jobs"][jid]["packet"]["sequence"]
    new = seq[:start] + replacement + seq[start + count :]
    send(
        run,
        "chain_change",
        dict(
            observation=note,
            evidence="mock-observation.json",
            operation="replace"
            if replacement and count
            else "delete"
            if count
            else "insert",
            before=[reference(seq, i) for i in range(start, start + count)],
            after=replacement,
            anchor={"before": reference(seq, start)}
            if start < len(seq)
            else {"after": reference(seq, len(seq) - 1)},
            working_on=reference(new, min(start, len(new) - 1)),
        ),
    )


def finish(root, state, jid):
    run = mock_run(root, state, jid)
    # The simulated peer acts on the same packet/inbox the isolated Lead would see.
    packet = read_json(run / "assignment.json")
    for p in sorted((run / "supervisor-inbox").glob("*.json")):
        ack = read_json(p)
        if ack.get("status") == "revised":
            packet["sequence"] = ack["sequence"]

    def artifact(name, fields):
        p = run / name
        write_atomic(p, fields)
        return dict(file=name, sha256=file_hash(p))

    obs = "mock:0"
    initial = artifact("mock-c0.json", dict(checkpoint="C0", observation_id=obs))
    steps = []
    for i, action in enumerate(packet["sequence"], 1):
        send(run, "action_started", dict(action=reference(packet["sequence"], i - 1)))
        key = f"trial-{i}"
        nxt = f"mock:{i}"
        receipt = artifact(
            f"host/control/logs/{key}/result.json",
            dict(
                action_id=key,
                input_observation_id=obs,
                status="completed",
                command_outcome_unknown=False,
                executions=["simulated"],
                action_steps=1,
                final_observation_id=nxt,
            ),
        )
        trial = artifact(
            f"mock-attempts/{i}.json",
            dict(
                status="completed",
                observed_outcome="Synthetic action completed",
                token_usage=dict(
                    development_tokens=dict(total_tokens=13), planner_tokens=5
                ),
            ),
        )
        send(
            run,
            "action_attempt",
            dict(action=reference(packet["sequence"], i - 1), evidence=trial["file"]),
        )
        send(
            run, "action_completed",
            dict(action=reference(packet["sequence"], i - 1),
                 receipt=receipt["file"], evidence=trial["file"]),
        )
        steps.append(dict(action=action, receipts=[receipt]))
        obs = nxt
    l5_event = send(run, "l5_started", {})
    send(run, "l5_finished", {})
    from roboeden.stages.skill_learning.practice import products

    product = products.revision(products.snapshot(run / "agent_generated"))
    final = artifact(
        "mock-terminal.json",
        dict(observation_id=obs, goal=packet["task"], simulation=True),
    )
    write_atomic(
        root / "verified-replays" / jid / "mock.json",
        dict(
            job=jid,
            assignment=digest(packet),
            environment="simulation",
            verdict="pass",
            product=product,
            l5_event=l5_event,
            initial=initial,
            steps=steps,
            final_observation_id=obs,
            evidence=[final],
        ),
    )
