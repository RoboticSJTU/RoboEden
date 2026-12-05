"""Render trusted, package-relative support prompts; context is always data."""

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined


ROOT = Path(__file__).resolve().parent
_env = Environment(loader=FileSystemLoader(ROOT), undefined=StrictUndefined, autoescape=False,
                   cache_size=0)
_env.filters["json"] = lambda value, indent=None: json.dumps(value, ensure_ascii=False, indent=indent)


def render_prompt(template, **context):
    """Read the current template for this request; never interpret substituted values."""
    return _env.get_template(template).render(**context)
