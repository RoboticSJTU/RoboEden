"""Public tool contracts and repair-agent instructions for Stage 4."""

REPAIR = "request_skill_repair"
RUN_REPAIRED = "run_repaired_skill"
INTERNAL = "stage4_execute_candidate"
OBSERVE = "stage4_observe_current"
SOURCE_LIMIT = 32768

NAME = {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,63}$"}
HASH = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
ARGS = {"type": "object"}


def schema(properties, required=()):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def string(length):
    return {"type": "string", "minLength": 1, "maxLength": length}


REQUEST_SCHEMA = schema(
    {
        "kind": {"type": "string", "enum": ["repeated_failure", "capability_gap"]},
        "goal": string(700),
        "evidence": string(2500),
        "skill": NAME,
    },
    ("kind", "goal", "evidence"),
)

RUN_SCHEMA = schema({"name": NAME, "arguments": ARGS}, ("name", "arguments"))

REPAIR_TOOLS = {
    "inspect_skills": (
        "List source paths and skill names, read a tool schema by skill, or read a numbered source excerpt.",
        schema(
            {
                "skill": NAME,
                "path": string(300),
                "start_line": {"type": "integer", "minimum": 1},
            }
        ),
    ),
    "read_skill_logs": (
        "Page through live action history and detailed diagnostics by skill, newest first.",
        schema(
            {
                "skill": NAME,
                "offset": {"type": "integer", "minimum": 0},
                "detail": {"type": "boolean"},
            }
        ),
    ),
    "observe_current": (
        "Get fresh public robot-camera RGB without moving.",
        schema({}),
    ),
    "call_existing_skill": (
        "Execute an existing tool by name using its input schema; can also obtain a better view.",
        RUN_SCHEMA,
    ),
    "save_candidate": (
        (
            "Archive a revision. Existing tool: preserve its schema and implement run(controller, request) "
            "with the original typed request. New tool: supply a description and argument_schema (object) "
            "and implement run(controller, request) receiving a JSON dict."
        ),
        schema(
            {
                "name": NAME,
                "source": string(SOURCE_LIMIT),
                "description": string(300),
                "argument_schema": ARGS,
            },
            ("name", "source"),
        ),
    ),
    "test_candidate": (
        "Execute the named saved revision once on live state. Its result includes ordinary status and public RGB.",
        schema(
            {"name": NAME, "revision": HASH, "arguments": ARGS},
            ("name", "revision", "arguments"),
        ),
    ),
}

CONCLUSION = schema(
    {
        "status": {"type": "string", "enum": ["validated", "blocked"]},
        "summary": string(1100),
    },
    ("status", "summary"),
)

REPAIR_PROMPT = """
You are the Stage 4 online skill repair agent. First review the supplied tool
catalog without calling tools or writing code. Then wait for a repair request.

On request, repair one observable effect:
1. Read the last receipt and detailed skill log. Distinguish no trajectory,
   interrupted motion, and completed motion without the intended effect. Check
   the latest public RGB for what actually changed. Stop on an unknown outcome.
2. Identify the blocker. Choose the cheapest safe test that distinguishes its
   cause: a better existing call first, a small revision second, a new skill
   only for a missing capability. Use a new view only if it answers a question.
3. Read the relevant implementation and closest example before coding.
   Implement run(controller, request); preserve the typed request and settings
   for replacements, use a JSON argument dict for new skills. Return a normal
   skill status. Use existing observation, memory and collision-checked motion.
   No private state, direct I/O, scene reset, or changes to automatic return.
4. Trials change the live scene. Refresh boxes after motion. If the same blocker
   persists, try again only with new evidence, a changed state, or a different
   mechanism that could remove it. Otherwise hand back blocked now; do not spend
   the remaining task budget proving the same rejection under a new skill name.

Return validated only when the last live receipt and its images show the
requested effect persisting after return. The host forwards that receipt and
publishes the exact tested revision when applicable. For blocked, report what
actually moved, the specific blocker (or "unknown"), and what would justify
another attempt. Do not equate a completed tool call with physical success.
"""
