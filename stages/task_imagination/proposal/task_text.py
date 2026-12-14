"""Read task instructions, including historical artifacts that predate the rename."""


def instruction(task, *, language=""):
    suffix = f"_{language}" if language else ""
    return task.get("instruction" + suffix) or task.get("description" + suffix, "")
