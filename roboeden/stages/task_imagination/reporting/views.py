"""Render human review pages with HTML escaping, separate from model prompts."""

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined


_env = Environment(loader=FileSystemLoader(Path(__file__).with_name("templates")),
                   autoescape=True, undefined=StrictUndefined)
_env.policies["json.dumps_kwargs"] = {"sort_keys": False, "ensure_ascii": False}
_env.filters["pretty"] = lambda data: json.dumps(data, ensure_ascii=False, indent=2)


def render_view(name, **data):
    return _env.get_template(name).render(**data)
