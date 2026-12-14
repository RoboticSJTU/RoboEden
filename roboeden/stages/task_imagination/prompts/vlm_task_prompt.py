"""Legacy signature for rendering the reconstruction-only imagination prompt."""

from roboeden.stages.task_imagination.proposal.requests import build_imagination_prompt


def resolve_task_prompt_mode(prompt_mode, scene_config):
    if prompt_mode not in (None, "simulator") or scene_config is None:
        raise ValueError("Imagination requires a reconstruction object inventory")
    return "simulator"


def build_vlm_task_prompt(domain_types, domain_predicates, existing_task_names=None, graph_gaps=None,
                          scene_config=None, prompt_mode=None, imagination_phase="legacy", *,
                          status=None, confirmations=None):
    resolve_task_prompt_mode(prompt_mode, scene_config)
    if imagination_phase not in ("legacy", "clarify", "confirmed"):
        raise ValueError(f"Unknown imagination phase: {imagination_phase!r}")
    if any((domain_types, domain_predicates, existing_task_names, graph_gaps)):
        raise ValueError("The initial reconstruction input has no symbolic vocabulary or graph")
    if imagination_phase == "confirmed" and confirmations is None:
        confirmations = []
    return build_imagination_prompt(status, scene_config, clarify=imagination_phase == "clarify",
                                    confirmations=confirmations)
