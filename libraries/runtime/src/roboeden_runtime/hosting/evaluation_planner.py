"""Apply the Stage 4 completion policy without editing the product snapshot."""

SEMANTIC_COMPLETION = (
    "Judge each action and the whole task by the requested outcome, not neatness or exact placement. "
    "A crooked stack, contents protruding from a container, or a small gap in a closed drawer or "
    "cabinet counts if the observed result fulfills the instruction. Do not retry for appearance alone."
)

PERSISTENCE = f"""Stage 4 completion policy (overrides general guidance about stopping):
Do not voluntarily end the task while any part of the user's goal is unfinished.
Keep track of every remaining goal, including any previously achieved effect that
has been undone. You may change their order. On failure, reassess the latest
observations, try a different supported approach, or work on another unfinished
goal and return to this one. Repeated failure or partial progress is not a
reason to return a final answer. Do not repeat a motion of unknown outcome or
bypass tool, safety, or execution limits. If no safe movement is possible, keep
the task open without issuing unsafe motions. End as completed only when the
latest observations support the entire goal. Otherwise continue until an
external stop or a host-enforced time limit ends execution. Action count is telemetry only.

{SEMANTIC_COMPLETION}"""


def install_discovery_adapter(product):
    """Keep registration lazy for snapshots whose deadline cache requires a callable."""
    from unittest.mock import patch
    from action_skills import server

    create = server.create_server
    configure = product.codex_configuration

    def unavailable():
        raise RuntimeError("Planner metadata discovery cannot acquire a controller")

    def metadata(factory, **options):
        return create(unavailable if factory is None else factory, **options)

    def configuration(*args, **kwargs):
        with patch.object(server, "create_server", metadata):
            return configure(*args, **kwargs)

    product.codex_configuration = configuration


def install_completion_policy(product):
    import os
    if os.environ.get("ROBOEDEN_POOL_ATTEMPT"):
        from .request_retry import install
        install(product, os.environ["ROBOEDEN_TRACED_PLANNER"])
    load = product.load_prompt
    apply = product.apply_assistance_policy
    suffix = "\n\n" + PERSISTENCE + "\n"
    product.load_prompt = lambda: load().rstrip() + suffix

    def apply_policy(config, prompt, **options):
        # Keep the saved policy last even if the product adds physical-only
        # instructions with a generic permission to stop on capability gaps.
        config, prompt = apply(config, prompt.removesuffix(suffix), **options)
        return config, prompt.rstrip() + suffix

    product.apply_assistance_policy = apply_policy


def main():
    from agent_generated.task_planner import run as product

    install_discovery_adapter(product)
    install_completion_policy(product)
    raise SystemExit(product.main())


if __name__ == "__main__":
    main()
