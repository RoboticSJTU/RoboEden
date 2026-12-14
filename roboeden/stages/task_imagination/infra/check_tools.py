"""Select exactly one host-bound MCP implementation per model role."""


def binding(prompt):
    if "local_sequence" in prompt:
        from roboeden.services.mcps.local_sequence import server
        return server, prompt["local_sequence"], "local_checks", "patch"
    if "sequence_check" in prompt:
        from roboeden.services.mcps.sequence_check import server
        return server, prompt["sequence_check"], "sequence_checks", "draft"
    if "inventory_check" in prompt:
        from roboeden.services.mcps.imagine_inventory import server
        return server, prompt["inventory_check"]["reference_ids"], "object_checks", "by_task"
    return None
